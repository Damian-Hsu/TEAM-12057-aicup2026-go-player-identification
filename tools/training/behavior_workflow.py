"""Build the CPU geometric source statistic from versioned metadata and raw SGFs."""
import json
from pathlib import Path

from filelock import FileLock

from .. import PROJECT_ROOT
from ..preprocessing.rosters.raw_catalog import build_raw_catalog
from ..preprocessing.rosters.source_role_lineage import build as build_roles
from ..preprocessing.rosters.generate import generate
from . import geometric_behavior,source_subspaces
from .portability import checked_record,project_path
from .registry import register


def rebuild(*,root=PROJECT_ROOT):
    root=Path(root).resolve()
    recovery=root/'_features/recovery/rosters'
    recovery.mkdir(parents=True,exist_ok=True)
    with FileLock(str(recovery/'geometric_behavior_workflow.lock'),timeout=0):
        settings_path=root/'models/training/roster_generation.json'
        settings=json.loads(settings_path.read_text(encoding='utf8'))
        recipe=settings['families']['geometric_behavior_sources']
        catalog=project_path(recipe['inputs']['raw_catalog']['path'],root=root,must_exist=False)
        if not catalog.exists():
            build_raw_catalog(settings['raw_sources'],output=catalog.parent,project_root=root,execute=True)
        checked_record(recipe['inputs']['raw_catalog'],root=root)
        roles_receipt=project_path(recipe['role_generation']['receipt'],root=root,must_exist=False)
        if not roles_receipt.exists():
            build_roles(recipe['role_generation']['config']['path'],output=roles_receipt.parent.relative_to(root),
                execute=True,root=root)
        roster=recovery/'geometric_behavior_sources_generated_roles'
        if not (roster/'receipt.json').exists():
            generate(settings_path,family='geometric_behavior_sources',output=roster,execute=True,project_root=root)
        config='models/training/geometric_behavior_data.json'
        bound=recovery/'geometric_behavior_full_delivery.json'
        expected=geometric_behavior.bind_inputs(config,roster.relative_to(root),None,root=root)
        if bound.exists():
            if json.loads(bound.read_text(encoding='utf8'))!=expected:
                raise ValueError('Existing geometric source binding differs; completed outputs preserved')
        else:
            geometric_behavior.bind_inputs(config,roster.relative_to(root),bound.relative_to(root),root=root)
        data=root/'_features/inference/source_training/geometric_behavior'
        if not data.exists():
            geometric_behavior.prepare(bound.relative_to(root),output=data.relative_to(root),root=root)
        out=root/'models/retrained'/geometric_behavior.SPACE
        if not out.exists():
            source_subspaces.run((data/'fit_settings.json').relative_to(root),geometric_behavior.SPACE,out,root=root)
        return register(geometric_behavior.SPACE,(out/'statistics.npz').relative_to(root),
            (out/'receipt.json').relative_to(root),root=root)
