"""Explicit full-pool test that selected nonlinear scores do not read a cross-profile bank."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np

from .. import FEATURES_DIR
from ..modeling.selected_producers import PoolRegistry,produce_nonlinear_normalization


def nonlinear_dependency(registry_path, output_root=FEATURES_DIR/'validation'):
    original=PoolRegistry.read(registry_path)
    source=original.path('paired256_pool_dir')
    output_root=Path(output_root).resolve();output_root.mkdir(parents=True,exist_ok=True)
    run=Path(tempfile.mkdtemp(prefix='nonlinear_dependency_',dir=output_root))
    print('RUN_DIR',run,flush=True)
    results={};tick=time.monotonic()
    for case in ('present','absent'):
        inputs=run/case/'paired';inputs.mkdir(parents=True)
        for name in ('3k3k_game_logits.npy','game_index.csv'):
            try:os.link(source/name,inputs/name)
            except OSError:shutil.copyfile(source/name,inputs/name)
        if case=='present':
            (inputs/'3k9d_game_logits.npy').write_bytes(b'UNREADABLE DEPENDENCY TEST SENTINEL; NOT A LOGIT BANK')
        data=json.loads(json.dumps(original.data));data['paths']['paired256_pool_dir']=str(inputs)
        registry=PoolRegistry(data,original.directory)
        base=registry.numpy_view()
        class Guard:
            def __getattr__(self,key):return getattr(base,key)
            def load(self,path,*args,**kwargs):
                if Path(path).name=='3k9d_game_logits.npy':
                    raise AssertionError('Selected producer opened its dead cross-profile dependency')
                return base.load(path,*args,**kwargs)
        registry.numpy_view=lambda:Guard()
        print('START',case,flush=True)
        signals,axes,_,dependencies=produce_nonlinear_normalization(registry,run/case/'output')
        results[case]=(signals,axes,dependencies)
        print('COMPLETE',case,'seconds',time.monotonic()-tick,flush=True)
    a,b=results['present'],results['absent']
    for key in a[0]:np.testing.assert_array_equal(a[0][key],b[0][key])
    for key in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(a[1][key],b[1][key])
    for key in a[2]:np.testing.assert_array_equal(a[2][key],b[2][key])
    report=dict(passed=True,queries=len(a[1]['question_ids']),candidates=len(a[1]['candidates']),
        selected_outputs=list(a[0]),bitwise_equal=True,dependency_arrays_equal=True,cross_profile_reads=0,
        present_case='Unreadable test sentinel, never real or substitute logits',
        historical_logits_used=False,passed_artifacts_overwritten=False,
        run_dir=str(run),seconds=time.monotonic()-tick)
    (run/'receipt.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry',required=True)
    parser.add_argument('--output-root',default=str(FEATURES_DIR/'validation'))
    args=parser.parse_args()
    print(json.dumps(nonlinear_dependency(args.registry,args.output_root),indent=2),flush=True)


if __name__=='__main__':main()
