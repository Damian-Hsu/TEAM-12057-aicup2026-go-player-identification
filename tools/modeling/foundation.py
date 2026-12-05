"""Strict composition of the conditional root and the three frozen refinement groups."""
import json
from .. import MODELS_DIR
from .ordered_refinement import predict_root,predict_operations


def assemble(root_inputs,depth,preanchor,capacity,later):
    recipe=json.loads((MODELS_DIR/'ensemble/foundation_root.json').read_text(encoding='utf8'))
    score=predict_root(root_inputs,depth,recipe)
    stages={'conditional_choice_root':score}
    for name,signals,key in (('preanchor',preanchor,'relation_residuals'),
                             ('capacity',capacity,'capacity_residuals'),
                             ('later',later,'refinement_foundation')):
        operations=json.loads((MODELS_DIR/f'ensemble/foundation_{name}_operations.json').read_text(encoding='utf8'))
        if set(signals)!={op['signal'] for op in operations}:
            raise ValueError('Incomplete foundation signals: '+name)
        score=predict_operations(score,depth,operations,signals)
        stages[key]=score
    return stages
