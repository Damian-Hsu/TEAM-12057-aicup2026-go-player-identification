"""Train supported frozen-library CNNs on CUDA and publish verified full runs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from filelock import FileLock

from .. import PROJECT_ROOT
from ..progress import run_training
from . import cnn_publication as publication
from .deep50_fast_train import FORMAL_RUN

SUPPORTED=frozenset(publication.SUPPORTED)
POLICY=publication.POLICY


def preflight(name,*,root=PROJECT_ROOT):
    """Report a supported CUDA CNN's plan without starting or resuming training.

    name selects the canonical family configuration under root. Verify a published
    asset or inspect an existing run; report published, publication_ready,
    training_incomplete or training_required plus paths, trainer and can_start_training.
    Existing incomplete runs are preserved, not implicitly restarted.
    """
    root=Path(root).resolve()
    plan,published=_plan(name,root)
    if plan['status']=='published':
        publication.audit(published/'source_manifest.json',root=root)
    return plan


def _plan(name,root):
    """Locate the run and plan its next action. Publication performs its own audit."""
    config,_,_=publication._settings(name,root)
    is_deep=name=='temporal_deep50'
    run=FORMAL_RUN if is_deep else Path('models/retrained/frozen_library/gpu')/name
    published=root/'models/retrained/frozen_library/published_gpu'/name
    if published.exists():
        status='published';start=False
    elif (root/run).exists():
        report=publication.preflight(name,run,root=root)
        status='publication_ready' if report['ready'] else 'training_incomplete';start=False
    else:status='training_required';start=True
    trainer='tools.training.deep50_fast_train' if is_deep else 'tools.training.cnn_gpu'
    return dict(name=name,data_policy=POLICY,status=status,can_start_training=start,trainer=trainer,
        config=config.relative_to(root).as_posix(),run=run.as_posix(),device='cuda',
        training_started=False,log='_logs/'+name+('_dataloader_gpu.log' if is_deep else '_workflow_gpu.log')),published


def rebuild(name,*,root=PROJECT_ROOT):
    """Train a missing supported CNN on CUDA, then audit and publish the full run.

    name/root identify a canonical recipe and project. Serialize work with its family
    lock; a missing run starts the configured trainer subprocess and log, while a
    published or publication-ready run is reused/audited. An incomplete existing run
    raises RuntimeError for explicit owner recovery. Deep50 publication requires a
    step-0 protocol. Return the asset registry Path from publication.publish.
    Worker, capacity, configuration and publication errors propagate without
    overwriting passed assets or substituting a historical model.
    """
    root=Path(root).resolve();publication._settings(name,root)
    locks=root/'_features/recovery/training_workflow';locks.mkdir(parents=True,exist_ok=True)
    with FileLock(str(locks/(name+'.lock')),timeout=0):
        plan,_=_plan(name,root)
        if plan['status']=='training_incomplete':
            raise RuntimeError('Existing incomplete CNN run preserved; check its process and log: '+plan['run'])
        if plan['can_start_training']:
            log=root/plan['log'];log.parent.mkdir(parents=True,exist_ok=True)
            argv=[sys.executable,'-X','utf8','-m',plan['trainer'],'--config',plan['config'],'--out',plan['run']]
            argv+=['--execute'] if name=='temporal_deep50' else ['--purpose','frozen-library']
            environment=dict(os.environ,PYTHONUTF8='1')
            if environment.get('CUDA_VISIBLE_DEVICES')=='-1':
                raise RuntimeError('CUDA training is disabled in this shell; expose the authorized GPU before rebuilding')
            with log.open('a',encoding='utf8') as handle:
                handle.write(json.dumps(dict(argv=argv,data_policy=POLICY))+'\n');handle.flush()
                run_training(argv,cwd=root,env=environment,stdout=handle,stderr=subprocess.STDOUT,
                    metrics=root/plan['run']/'metrics.jsonl',config=root/plan['config'],desc=name)
        if name=='temporal_deep50' and plan['status']!='published':
            protocol=json.loads((root/plan['run']/'protocol.json').read_bytes())
            if protocol['start_step']!=0:
                raise ValueError('Formal Deep50 publication requires an independent step-0 run')
        return publication.publish(name,plan['run'],root=root)


def main():
    """Print a CNN preflight, or rebuild and publish the selected asset with --execute."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset',required=True,choices=sorted(SUPPORTED))
    parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    if not args.execute:
        print(json.dumps(preflight(args.asset),indent=2))
        return
    registry = rebuild(args.asset)
    print(registry,flush=True)


if __name__=='__main__':main()
