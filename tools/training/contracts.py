"""Require rebuilt model artifacts and reserve capacity for source training."""
from pathlib import Path
import json
from .. import MODELS_DIR
from ..storage import require_capacity,GIB

def rebuilt_input(path):
    path=Path(path).resolve();path.relative_to((MODELS_DIR/'retrained').resolve())
    receipt=path.parent/'receipt.json'
    record=json.loads(receipt.read_text(encoding='utf8'))
    if not record.get('acceptance_eligible'):raise ValueError('Parent artifact is not eligible for acceptance training')
    from .portability import comparison_output,audit_bank,project_path
    if comparison_output(path) or record.get('data_origin')!='raw_sgf_project':
        raise ValueError('Parent artifact is not from a clean project-contained raw-SGF rebuild')
    audit_bank(project_path(record['source_manifest']))
    return path

def training_output(path,additional_gib=.5):
    path=Path(path).resolve();path.relative_to((MODELS_DIR/'retrained').resolve())
    from .. import FEATURES_DIR
    needed=int(additional_gib*GIB)
    budget=require_capacity(FEATURES_DIR,needed)
    reserve=max(8.0,float(budget['reserve_gib']))
    require_capacity(path,needed,reserve_gib=reserve,margin_gib=float(budget['margin_gib']))
    return path
