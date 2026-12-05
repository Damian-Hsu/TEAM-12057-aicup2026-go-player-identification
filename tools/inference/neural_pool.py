"""Run each official pool in an independent CUDA process and report completed models."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .. import PROJECT_ROOT, MODELS_DIR, DATA_ROOT
from ..features.official_raw import reader_recipe, use_raw_official
from ..modeling.assets import manifest_path,use_manifest
from ..progress import meter
from .workspace import current_data_root, pool_directory, use_data_root, use_run_directory


def run(pool,*,features_dir,device,archive_features):
    """Run one updated pool's neural stages in an isolated child process.

    pool selects pub2/priv2; features_dir owns the index and active run outputs.
    device is passed to the child, while archive_features selects recipe-specific
    submitted CPU/GPU runtimes. The selected asset manifest and run directory are
    forwarded explicitly. Return None after successful completion, recording the
    child's combined log under _logs/<run>/<pool>_neural.log.

    The child generates/checks CNN, paired and relation artifacts and enrolls CNN
    scores; the parent displays one completed-model bar and suppresses worker bars.
    Nonzero child exit raises CalledProcessError. This starts inference, not training
    or feature extraction, and does not mix another pool's caches into this run.
    """
    root=pool_directory(features_dir,pool)
    argv=[sys.executable,'-u','-m','tools.inference.neural_pool','--pool',pool,'--features-dir',str(features_dir),
          '--run-dir',str(root.parent),'--manifest',str(manifest_path()),'--device',device,
          '--data-root',str(current_data_root())]
    _, raw_root = reader_recipe('humansl_3k')
    if raw_root:
        argv.extend(['--raw-sgf-root', str(raw_root)])
    if archive_features:argv.append('--archive-features')
    configs=json.loads((MODELS_DIR/'neural/encoders.json').read_bytes())
    targets=[root/(name+'_scores.npz') for name in configs]
    if archive_features:targets.append(root/'temporal_cosine_a_latent.npz')
    targets += [root/(name+'.npz') for name in ('paired_same_profile','paired_cross_profile')]
    targets += [root/f'relation_{name}/scores.npz' for name in ('main','auxiliary')]
    if archive_features:targets.append(root/'relation_auxiliary_native/scores.npz')
    logs=PROJECT_ROOT/'_logs'/root.parent.name;logs.mkdir(parents=True,exist_ok=True)
    log=logs/(pool+'_neural.log')
    env=dict(os.environ,GO_PLAYER_INFERENCE_WORKER='1')
    with log.open('a',encoding='utf8') as stream,meter(desc=f'{pool} neural inference',unit='model',total=len(targets)) as bar:
        with subprocess.Popen(argv,cwd=PROJECT_ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT) as process:
            while process.poll() is None:
                if bar is not None:bar.update(sum(p.is_file() for p in targets)-bar.n)
                time.sleep(1)
            if process.returncode:raise subprocess.CalledProcessError(process.returncode,argv)
            if bar is not None:bar.update(sum(p.is_file() for p in targets)-bar.n)
    print(f'{pool}: neural inference complete; log={log.relative_to(PROJECT_ROOT)}',flush=True)


def main(argv=None):
    """Run one worker with the parent's official data, recipe and output scopes."""
    from . import neural
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool',choices=('pub2','priv2'),required=True)
    parser.add_argument('--features-dir',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,default=DATA_ROOT)
    parser.add_argument('--raw-sgf-root',type=Path)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--archive-features',action='store_true')
    args=parser.parse_args(argv)
    options=dict(device=args.device,features_dir=args.features_dir,archive_features=args.archive_features)
    with (use_manifest(args.manifest), use_run_directory(args.run_dir),
          use_data_root(args.data_root), use_raw_official(bool(args.raw_sgf_root), args.raw_sgf_root)):
        neural.encode(args.pool,**options)
        neural.encode_paired(args.pool,**options)
        neural.encode_relations(args.pool,**options)
        neural.score(args.pool,features_dir=args.features_dir,archive_features=args.archive_features)


if __name__=='__main__':
    main()
