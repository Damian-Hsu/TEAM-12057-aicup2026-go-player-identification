"""Rebuild supported derived CNNs through CUDA training and terminal publication."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from filelock import FileLock

from .. import PROJECT_ROOT
from ..progress import run_training
from . import cnn_derived as derived,cnn_derived_publication as publication


def preflight(name,*,root=PROJECT_ROOT):
    """Report derived CUDA training readiness and its newly rebuilt terminal parent.

    Return source config/run/log paths, trainer, parent_ready, status and
    can_start_training without launching work. Published artifacts are audited;
    unpublished children require the new terminal parent and an intact canonical
    configuration. An existing incomplete child is reported for explicit recovery.
    """
    root=Path(root).resolve()
    plan,published=_plan(name,root)
    if plan['status']=='published':
        publication.audit(published/'source_manifest.json',root=root)
    return plan


def _plan(name,root):
    """Locate the child run and check prerequisites before CUDA training."""
    config,_,_=publication._settings(name,root)
    run=Path('models/retrained/frozen_library/gpu')/name
    published=root/'models/retrained/frozen_library/published_gpu'/name
    if published.exists():
        status='published';parent_ready=True
    else:
        parent=derived.preflight(config.relative_to(root),root=root);parent_ready=parent['ready']
        if not parent_ready:status='missing_newly_rebuilt_terminal_parent'
        elif (root/run).exists():
            plan=publication.preflight(name,run,root=root)
            status='publication_ready' if plan['ready'] else 'training_incomplete'
        else:status='training_required'
    return dict(name=name,data_policy=derived.POLICY,status=status,parent_ready=parent_ready,
        can_start_training=status=='training_required',config=config.relative_to(root).as_posix(),
        run=run.as_posix(),log='_logs/'+name+'_derived_gpu.log',device='cuda',training_started=False,
        trainer='tools.training.deep50_fast_train'),published


def rebuild(name,*,root=PROJECT_ROOT):
    """Train/publish a derived CNN only after its newly rebuilt terminal parent is ready.

    name/root select the supported child and canonical source config. Check the
    parent inside the family lock. Launch the configured CUDA trainer
    only for a missing run, preserving its schedule, stop step and initialization;
    existing incomplete runs raise RuntimeError instead of being restarted.
    Return publication.publish's registry Path. Writes logs/checkpoints/publication
    metadata and propagates child or audit failures; no archived parent is substituted.
    """
    root=Path(root).resolve();publication._settings(name,root)
    locks=root/'_features/recovery/training_workflow';locks.mkdir(parents=True,exist_ok=True)
    with FileLock(str(locks/(name+'.lock')),timeout=0):
        plan,_=_plan(name,root)
        if not plan['parent_ready']:raise RuntimeError('Missing newly rebuilt terminal parent; complete and publish temporal_deep50 first')
        if plan['status']=='training_incomplete':
            raise RuntimeError('Existing incomplete derived run preserved; check its process before using '+plan['trainer']+' --resume: '+plan['run'])
        if plan['can_start_training']:
            log=root/plan['log'];log.parent.mkdir(parents=True,exist_ok=True)
            argv=[sys.executable,'-X','utf8','-m',plan['trainer'],'--config',plan['config'],
                '--execute','--out',plan['run']]
            with log.open('a',encoding='utf8') as handle:
                handle.write(json.dumps(dict(argv=argv,data_policy=derived.POLICY))+'\n');handle.flush()
                run_training(argv,cwd=root,env=dict(os.environ,PYTHONUTF8='1'),stdout=handle,stderr=subprocess.STDOUT,
                    metrics=root/plan['run']/'metrics.jsonl',config=root/plan['config'],desc=name)
        return publication.publish(name,plan['run'],root=root)


def main():
    """Print derived-CNN prerequisites, or run the selected CUDA rebuild with --execute."""
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--asset',required=True,choices=sorted(derived.SUPPORTED))
    parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    if not args.execute:
        print(json.dumps(preflight(args.asset),indent=2))
        return
    registry = rebuild(args.asset)
    print(registry,flush=True)


if __name__=='__main__':main()
