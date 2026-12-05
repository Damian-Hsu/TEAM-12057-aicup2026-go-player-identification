"""Rebuild the source-only Bayesian feature for the relation residual heads."""
import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.index import file_sha256
from ..features.register_archive import ro
from ..modeling.anchored_bayes import score
from ..storage import require_capacity
from .source_quality import DEPTHS, source_axes
from .source_quality_workflow import EXTRACTOR, source

OUTPUT = Path('_features/recovery/source_residual_bayes')


def source_panel(root):
    evidence, _ = source(root)
    with closing(ro(root/'_features/index.sqlite')) as db:
        key = evidence['source_key']
        rows = db.execute('''SELECT r.archive_row,r.payload_json,a.game_id,a.color,a.n_rows,s.path
            FROM historical_roster_rows r JOIN historical_view_axes a ON a.source_key=r.source_key
              AND a.game_id=json_extract(r.payload_json,'$.game_id') AND a.color=json_extract(r.payload_json,'$.color')
              AND a.extractor_id=json_extract(r.payload_json,'$.extractor_id')
            JOIN shards s ON s.shard_id=a.shard_id
            WHERE r.source_key=? ORDER BY r.archive_row''',(key,)).fetchall()
        record = db.execute('SELECT metadata_json FROM historical_sources WHERE source_key=?',(key,)).fetchone()
    candidates = np.asarray(json.loads(json.loads(record['metadata_json'])['calibration_candidates']))
    refs = np.full((250,10),-1,np.int64)
    nested = np.full((250,5),-1,np.int64)
    fields = [json.loads(row['payload_json']) for row in rows]
    owners = [item['player_id'] for item in fields]
    for row,item in zip(rows,fields,strict=True):
        axis = refs if item['quality_role']=='reference' else nested
        axis[item['player_slot'],item['role_slot']] = row['archive_row']
    queries = source_axes(candidates,owners,refs,nested)
    return evidence, rows, fields, candidates, refs, queries


def rebuild_arrays(root):
    evidence,rows,fields,candidates,refs,queries = source_panel(root)
    groups = defaultdict(list)
    for i,row in enumerate(rows):
        groups[row['path']].append(i)
    lengths = np.array([row['n_rows'] for row in rows],np.int64)
    sums = np.empty((len(rows),384),np.float64)
    gram = np.zeros((384,384),np.float64)
    is_ref = np.zeros(len(rows),bool)
    is_ref[refs.ravel()] = True
    anchor_row = rows[refs[0,0]]
    with closing(FeatureReader(EXTRACTOR,root/'_features',read_only=True,mmap_stored=True)) as reader:
        anchor = reader.get([(anchor_row['game_id'],anchor_row['color'])],['policy_centered384'])[0]['policy_centered384'][0].astype(float)
        for indices in groups.values():
            keys = [(rows[i]['game_id'],rows[i]['color']) for i in indices]
            parts = []
            for i,values in zip(indices,reader.get(keys,['policy_centered384']),strict=True):
                turns = np.asarray(values['turns'],dtype='<i4')
                centered = values['policy_centered384']
                if (centered.dtype!=np.float16 or centered.shape!=(lengths[i],384)
                        or hashlib.sha256(turns.tobytes()).hexdigest()!=fields[i]['own_turns_sha256']):
                    raise ValueError('Source residual feature or turn axis differs from its bound archive')
                block = centered.astype(float)-anchor
                sums[i] = block.sum(axis=0)
                if is_ref[i]:
                    parts.append(block)
            if parts:
                block = np.concatenate(parts)
                gram += block.T@block
    values = score(sums,lengths,gram,refs,queries)
    arrays = dict(candidates=candidates,question_ids=np.asarray([f'{depth}/{owner}' for depth in DEPTHS for owner in candidates]),
        depth=np.array([len(query) for query in queries]),turns=np.array([lengths[query].sum() for query in queries]),b=values)
    return evidence,arrays


def rebuild(root=PROJECT_ROOT):
    root = Path(root).resolve()
    out = root/OUTPUT
    pending = out.with_suffix('.pending')
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out)+'.lock',timeout=0):
        if out.exists():
            raise FileExistsError(out)
        require_capacity(root/'_features',4*2**20)
        evidence,arrays = rebuild_arrays(root)
        pending.mkdir()
        target = pending/'source_bayes.npz'
        with target.open('xb') as handle:
            np.savez(handle,**arrays)
            handle.flush()
            os.fsync(handle.fileno())
        code = ('tools/training/source_residual_bayes.py','tools/modeling/anchored_bayes.py')
        report = dict(schema='source-residual-bayes.v1',source=evidence,questions=len(arrays['depth']),
            candidates=len(arrays['candidates']),output_sha256=file_sha256(target),
            source_code_sha256={p:file_sha256(root/p) for p in code},historical_scores_loaded=False,
            historical_checkpoints_loaded=False,weights_built=False)
        with (pending/'receipt.json').open('x',encoding='utf8') as handle:
            json.dump(report,handle,indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        pending.rename(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    if args.execute:
        print(rebuild())
    else:
        evidence,_,_,candidates,_,queries = source_panel(PROJECT_ROOT)
        print(json.dumps(dict(views=evidence['views'],positions=evidence['positions'],shards=len(evidence['shards']),
            questions=len(queries),candidates=len(candidates)),indent=2))


if __name__=='__main__':
    main()
