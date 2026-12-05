"""Run raw-SGF Standard CNN training and CUDA publication."""
import json
from pathlib import Path
import subprocess
import sys

from filelock import FileLock

from .. import PROJECT_ROOT
from ..storage import require_capacity
from . import normalizer_workflow, raw_standard_cnn, raw_standard_publication as publication
from .portability import project_path


def rebuild(*, asset=raw_standard_cnn.ASSET, root=PROJECT_ROOT):
    root = Path(root).resolve()
    _, run_name, output = publication.paths(asset)
    run = project_path(run_name, root=root, must_exist=False)
    published = project_path(output, root=root, must_exist=False)
    locks = project_path('_features/recovery/training_workflow', root=root, must_exist=False)
    locks.mkdir(parents=True, exist_ok=True)
    with FileLock(str(locks/(asset+'_raw_sgf.lock')), timeout=0):
        if published.exists():
            return publication.publish(asset=asset,root=root)
        if run.exists():
            report = publication.preflight(asset=asset,root=root)
            if not report['ready']:
                raise RuntimeError(f'Existing incomplete raw-SGF CUDA run preserved: {run}')
            return publication.publish(asset=asset,root=root)

        plan = raw_standard_cnn.prepare(asset=asset,execute=True,root=root)
        if not plan['ready']:
            raise ValueError('Raw-SGF Standard CNN training requires verified source features')
        # Reserve the largest Standard recipe's measured checkpoint footprint plus margin.
        checkpoint_budget = 2**30
        budget = require_capacity(root/'_features', checkpoint_budget)
        require_capacity(run, checkpoint_budget, reserve_gib=budget['reserve_gib'], margin_gib=budget['margin_gib'])
        normalizer_workflow.rebuild({raw_standard_cnn.NORMALIZER}, root=root)
        log = project_path(f'_logs/{asset}_raw_sgf_gpu.log', root=root, must_exist=False)
        log.parent.mkdir(parents=True, exist_ok=True)
        argv = [sys.executable, '-X', 'utf8', '-m', 'tools.training.cnn_gpu', '--config',
                plan['training_config'], '--purpose', 'acceptance', '--out', run_name]
        with log.open('a', encoding='utf8') as handle:
            handle.write(json.dumps(dict(argv=argv, data_policy=publication.RAW_POLICY))+'\n')
            handle.flush()
            subprocess.run(argv, cwd=root, stdout=handle, stderr=subprocess.STDOUT, check=True)
        return publication.publish(asset=asset,root=root)
