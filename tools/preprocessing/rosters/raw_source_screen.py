"""Bind generated protection roots and screen raw training rows without feature inputs."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import pandas as pd

from .deep_source_inputs import build as source_plan,source_path,official_sgfs
from .generate import checked_path
from .raw_catalog import FIELDS
from .selection import balanced_parent_keys,sequence_fingerprint
from .source_sgfs import bind_raw,source_rows


@dataclass
class SourceContext:
    root: Path
    catalog: pd.DataFrame
    protected_rows: pd.DataFrame
    protected_sgfs: list
    protected_hashes: set
    excluded_players: set
    raw_paths: list
    official_paths: list
    input_plan: dict


def load_context(config,root):
    plan=source_plan(config=config,project_root=root)
    settings=json.loads(Path(config).read_bytes())
    paths={k:source_path(v,root) for k,v in settings['inputs'].items()}
    catalog=pd.read_parquet(paths['raw_catalog'])
    parent=balanced_parent_keys(json.loads(paths['cohort'].read_bytes()),catalog)
    proxy=[source_rows(catalog,pool=name,roster=pd.read_csv(paths['pool_'+name],dtype=str)) for name in ('A','B')]
    protected_rows=pd.concat([parent[['row_id','sgf_sha256']],*[f[['row_id','sgf_sha256']] for f in proxy]],ignore_index=True)
    people=set(parent.player_id)
    for frame in proxy:people.update(frame.player_id)
    strings=[]
    for record in settings['protected_sources']:
        path=source_path(record['games'],root)
        frame=pd.read_parquet(path)
        strings.extend(frame.sgf_content)
        if record['name'].startswith('move_part'):
            receipt_path=source_path(record['receipt'],root)
            receipt=json.loads(receipt_path.read_bytes())
            labels=checked_path(dict(path=(receipt_path.parent/'labels.parquet').relative_to(root).as_posix(),
                                    sha256=receipt['outputs']['labels.parquet']['sha256']),root)
            people.update(pd.read_parquet(labels,columns=['player_id']).player_id)
        else:people.update(frame.player_id)
    strings=list(dict.fromkeys(strings))
    hashes=set(protected_rows.sgf_sha256)|{hashlib.sha256(s.encode()).hexdigest() for s in strings}
    raw=[(root/r['path']).resolve() for r in plan['raw_sources']]
    official=[source_path(r,root) for r in settings['official_sources']]
    return SourceContext(root,catalog,protected_rows,strings,hashes,people,raw,official,plan)


def candidate_rows(context):
    index=context.catalog.sort_values('row_id')
    raw=index[index.hd.le(1)&~index.player_id.isin(context.excluded_players)
        &~index.sgf_sha256.isin(context.protected_hashes)&~index.sgf_sha256_v11.isin(context.protected_hashes)]
    return raw.drop_duplicates('sgf_sha256').drop_duplicates('sgf_sha256_v11').sort_values('row_id').reset_index(drop=True)


def bind_candidates(context,candidates):
    wanted=set(candidates.row_id)|set(context.protected_rows.row_id)
    bound=bind_raw(context.catalog[context.catalog.row_id.isin(wanted)],context.raw_paths,context.root).set_index('row_id',drop=False)
    protected=list(dict.fromkeys([*context.protected_sgfs,*bound.loc[context.protected_rows.row_id,'sgf_content']]))
    raw=bound.loc[candidates.row_id,FIELDS+['sgf_content']].reset_index(drop=True)
    return raw,protected


def screen_d4(raw,protected_sgfs):
    if not raw.row_id.is_unique or not raw.row_id.is_monotonic_increasing:
        raise ValueError('D4 source rows require unique increasing raw IDs')
    blocked={sequence_fingerprint(s) for s in protected_sgfs}
    seen,accepted,keys=set(),[],[]
    counts=dict(overlap_evaluation_d4=0,duplicate_new_d4=0)
    for i,row in enumerate(raw.itertuples(index=False)):
        if hashlib.sha256(row.sgf_content.encode()).hexdigest()!=row.sgf_sha256:raise ValueError('Raw SGF differs before D4 screening')
        value=sequence_fingerprint(row.sgf_content)
        if value in blocked:counts['overlap_evaluation_d4']+=1
        elif value in seen:counts['duplicate_new_d4']+=1
        else:seen.add(value);accepted.append(i);keys.append(value.hex())
        if (i+1)%50000==0:print('raw D4 screened',i+1,'accepted',len(accepted),flush=True)
    if len(accepted)+sum(counts.values())!=len(raw):raise ValueError('D4 source accounting differs')
    return raw.iloc[accepted].assign(d4_sha256=keys),dict(**counts,protected_d4=len(blocked))


def audit_official(selected,paths):
    exact=set(selected.sgf_sha256)|set(selected.sgf_sha256_v11)
    d4={bytes.fromhex(s) for s in selected.d4_sha256}
    for sgf in official_sgfs(paths):
        if hashlib.sha256(sgf.encode()).hexdigest() in exact or sequence_fingerprint(sgf) in d4:
            raise ValueError('Selected raw source overlaps an official pool')
    return True
