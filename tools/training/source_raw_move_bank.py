"""Build compact source contrasts from the verified raw 3K and 9D played points."""

import argparse
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..storage import require_capacity
from .portability import project_path
from .source_kc_move_bank import OUTPUT, SHORTLIST, feature_inputs, move_streams, raw_contrasts, whiten
from .source_quality_workflow import _write
from .source_raw_move_features import played_blocks
from .source_residual_bayes import source_panel

SCHEMA = 'source-raw-move-contrasts.v1'
SOURCE_SHA256 = '23c6004faa1c4027ee4c75cf063edef0bac7d5ab555ecdf82b0c70404f4e614c'


def _reference(root, panel):
    base, proof = feature_inputs(root=root)
    norm = project_path(proof['context_normalizer']['path'],root=root)
    shortlist = project_path(SHORTLIST/'shortlist.npz',root=root)
    code = {name:file_sha256(root/name) for name in ('tools/training/source_raw_move_bank.py',
            'tools/training/source_raw_move_features.py','tools/training/source_kc_move_bank.py')}
    expected = dict(schema=SCHEMA,source=panel[0],kc_inputs_sha256=file_sha256(base),context_normalizer=proof['context_normalizer'],
                    shortlist_sha256=file_sha256(shortlist),original_producer_sha256=SOURCE_SHA256,source_code_sha256=code)
    return norm,shortlist,expected


def _build(root, panel, norm, shortlist):
    _,_,_,candidates,refs,queries = panel
    units,offsets,ply,logp = move_streams(root,panel,norm,played=True)
    raw9, offsets9, bank = played_blocks(root,panel,'9D')
    np.testing.assert_array_equal(offsets,offsets9)
    units.append(raw9.astype(np.float32))
    del raw9
    whiten(units[0],offsets,refs)
    for played in units[2:]:
        whiten(played,offsets,refs,played=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda:0')
    with np.load(shortlist,allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['candidates'],candidates)
        values = raw_contrasts(units,offsets,ply,logp,refs,queries,saved['shortlist'],device=device)
        arrays = dict(candidates=candidates,question_ids=saved['question_ids'],depth=saved['depth'],contrasts3=values)
    return arrays,bank,dict(device=torch.cuda.get_device_name(device),cuda=torch.version.cuda,precision='float32',
                            matmul_allow_tf32=False,cudnn_allow_tf32=False)


def raw_feature_inputs(*, root=PROJECT_ROOT, execute=False):
    """Build or authenticate the source 3K/9D contrast input independently of the KC fit."""
    root = Path(root).resolve()
    panel = source_panel(root)
    norm, shortlist, expected = _reference(root,panel)
    out = project_path(OUTPUT,root=root)
    target, receipt = out/'raw_inputs.npz', out/'raw_receipt.json'
    if execute and not receipt.is_file():
        require_capacity(root/'_features',8*2**20,reserve_gib=12,margin_gib=1)
        with FileLock(str(receipt)+'.lock',timeout=0):
            if not receipt.is_file():
                arrays,bank,runtime = _build(root,panel,norm,shortlist)
                pending = target.with_suffix('.pending')
                with pending.open('xb') as handle:
                    np.savez(handle,**arrays)
                    handle.flush()
                    os.fsync(handle.fileno())
                pending.replace(target)
                _write(receipt,dict(expected,source_9d=bank,runtime=runtime,output_sha256=file_sha256(target)))
    proof = json.loads(receipt.read_bytes())
    bank = proof['source_9d']
    if (proof!=dict(expected,source_9d=bank,runtime=proof['runtime'],output_sha256=file_sha256(target))
            or bank['recipe']!='historical_human_raw_paired_9d' or bank['views']!=3750 or bank['positions']!=416389):
        raise ValueError('Raw move source publication or archived position axis differs')
    for name, sha in bank['shards'].items():
        if file_sha256(project_path(name,base=root/'_features',root=root))!=sha:
            raise ValueError('Raw move source 9D shard differs: '+name)
    return target,proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    print(raw_feature_inputs(execute=args.execute)[0])


if __name__=='__main__':
    main()
