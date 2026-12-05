"""Strict raw-SGF identities and committed teacher-query digests, without feature values."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re

SETUP = ((),(),('pd','dp'),('pd','dp','dd'),('pd','dp','dd','pp'),
    ('pd','dp','dd','pp','jj'),('pd','dp','dd','pp','dj','pj'),
    ('pd','dp','dd','pp','dj','pj','jj'),('pd','dp','dd','pp','dj','pj','jd','jp'),
    ('pd','dp','dd','pp','dj','pj','jd','jp','jj'))


def policy_index(point):
    if point=='':
        return 361
    if not isinstance(point,str) or len(point)!=2 or any(c not in 'abcdefghijklmnopqrs' for c in point):
        raise ValueError('Invalid board coordinate')
    return (ord(point[1])-97)*19+ord(point[0])-97


@dataclass(frozen=True)
class SourceGame:
    raw_sha256: str
    hd: int
    color_semantics: str
    column_color: str
    moves: tuple
    setup: tuple
    target_color: str
    komi: float

    @classmethod
    def build(cls,sgf,color,*,color_semantics='actual'):
        if color not in ('B','W') or color_semantics not in ('actual','raw_tag'):
            raise ValueError('Explicit color semantics required')
        if not isinstance(sgf,str) or not sgf.startswith('(;') or len(sgf)>2**20 or '\x00' in sgf:
            raise ValueError('Unsupported SGF')
        pos,props = 2,{}
        while pos<len(sgf) and sgf[pos] not in ';)':
            match = re.match(r'([A-Z]+)\[',sgf[pos:])
            if not match:
                raise ValueError('Malformed root property')
            name = match[1]
            pos += len(match[0])
            start = pos
            if name not in ('HD','SZ','CA','RE') or name in props:
                raise ValueError('Unknown or repeated root property')
            while pos<len(sgf):
                if sgf[pos]=='\\':
                    pos += 2
                elif sgf[pos]==']':
                    break
                else:
                    pos += 1
            if pos>=len(sgf):
                raise ValueError('Unclosed root property')
            props[name] = sgf[start:pos]
            pos += 1
        if (not re.fullmatch('[0-9]',props.get('HD','')) or props.get('SZ','19')!='19'
                or props.get('CA','UTF-8')!='UTF-8'
                or not re.fullmatch(r'(?:;[BW]\[(?:[a-s]{2})?\])+\)',sgf[pos:])):
            raise ValueError('Unsupported root or move sequence')
        hd = int(props['HD'])
        flip = lambda c:'W' if c=='B' else 'B'
        moves = tuple((flip(c) if hd>=2 else c,point)
            for c,point in re.findall(r';([BW])\[([a-s]{2})?\]',sgf[pos:]))
        return cls(hashlib.sha256(sgf.encode()).hexdigest(),hd,color_semantics,color,moves,SETUP[hd],
            flip(color) if hd>=2 and color_semantics=='raw_tag' else color,6.5 if hd==0 else .5)

    def __post_init__(self):
        if (type(self.hd) is not int or not 0<=self.hd<=9 or self.setup!=SETUP[self.hd]
                or self.komi!=(6.5 if self.hd==0 else .5) or self.color_semantics not in ('actual','raw_tag')
                or self.column_color not in ('B','W') or not re.fullmatch('[a-f0-9]{64}',self.raw_sha256)
                or type(self.moves) is not tuple or not self.moves):
            raise ValueError('Normalized source contract differs')
        target = self.column_color
        if self.hd>=2 and self.color_semantics=='raw_tag':
            target = 'W' if target=='B' else 'B'
        if self.target_color!=target:
            raise ValueError('Target color semantics differ')
        expected = 'W' if self.hd>=2 else 'B'
        for color,point in self.moves:
            policy_index(point)
            if color!=expected:
                raise ValueError('Non-alternating original move tags')
            expected = 'W' if expected=='B' else 'B'

    def identity(self):
        return dict(schema='official_hd_japanese_v2',raw_sha256=self.raw_sha256,hd=self.hd,
            color_semantics=self.color_semantics,column_color=self.column_color,target_color=self.target_color,
            moves=self.moves,setup=self.setup,rules='japanese',komi=self.komi,initial_player=self.moves[0][0])

    def query(self,query_id,turns):
        return SourceQuery(query_id,self,turns)


@dataclass(frozen=True)
class SourceQuery:
    query_id: str
    game: SourceGame
    turns: tuple

    def __post_init__(self):
        if type(self.query_id) is not str or not 1<=len(self.query_id)<=128 or type(self.game) is not SourceGame:
            raise ValueError('Invalid query identity')
        if (type(self.turns) is not tuple or not 1<=len(self.turns)<=96
                or any(type(t) is not int or not 0<=t<len(self.game.moves) for t in self.turns)
                or list(self.turns)!=sorted(set(self.turns))
                or any(self.game.moves[t][0]!=self.game.target_color for t in self.turns)):
            raise ValueError('Invalid target indices, order or color')

    def payload(self):
        return dict(query_id=self.query_id,game=self.game.identity(),targets=[dict(turn=t,
            color=self.game.target_color,policy_index=policy_index(self.game.moves[t][1])) for t in self.turns])

    def digest(self):
        return hashlib.sha256(json.dumps(self.payload(),sort_keys=True,separators=(',',':')).encode()).hexdigest()
