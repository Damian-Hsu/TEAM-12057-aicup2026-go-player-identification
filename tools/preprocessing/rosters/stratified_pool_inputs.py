"""Rebuild simulation and conditional source pools from verified execution parameters."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from .generate import checked_path
from .raw_catalog import source_plan
from .selection import RANKS
from .source_pool_inputs import bind_and_publish,read_template
from .source_pools import matched_pool
from .source_roles import STRATA,candidate_demands,clean_catalog,enough_colors


def build(*, config=None, output=None, execute=False, project_root=PROJECT_ROOT):
    root=Path(project_root).resolve()
    config=Path(config or root/'models/training/simulation_source_pool.json').resolve()
    config.relative_to(root)
    settings=json.loads(config.read_bytes())
    kind=settings['pool']
    if settings['schema']!='stratified-source-pool-inputs.v1' or kind not in ('simulation','conditional'):
        raise ValueError('Unknown stratified source pool recipe')
    paths={k:checked_path(v,root) for k,v in settings['inputs'].items()}
    execution=json.loads(paths['execution_parameters'].read_bytes())
    if (execution['origin']!='historical_execution_parameters' or execution['feature_values_included'] is not False
            or execution['reference_outputs_included'] is not False
            or execution['seed']!=settings['seed'] or execution['source_roles']!=settings['source_roles']):
        raise ValueError('Source pool execution parameters differ from their versioned evidence')
    lineage=json.loads(paths['role_receipt'].read_bytes())
    roles_path=paths['player_roles']
    if (lineage.get('complete') is not True or lineage.get('role_selection_rebuilt') is not True
            or lineage['inputs']['raw_catalog']!=settings['inputs']['raw_catalog']
            or roles_path.parent!=paths['role_receipt'].parent
            or lineage['files'][roles_path.name]['sha256']!=file_sha256(roles_path)):
        raise ValueError('Source pool role ancestry differs from the raw role generation')
    prior=None
    if kind=='conditional':
        prior=json.loads(paths['previous_receipt'].read_bytes())
        if prior.get('complete') is not True or prior.get('pool')!='simulation':
            raise ValueError('Conditional source pool needs a completed rebuilt simulation pool')
        if (prior.get('historical_games_or_questions_used_as_generation_inputs') is not False
                or prior.get('learned_features_read') is not False or prior.get('sqlite_written') is not False
                or prior.get('gpu') is not False):
            raise ValueError('Previous source pool must have independently rebuilt game inputs')
        for key,name in [('previous_games','games.parquet'),('previous_questions','questions.parquet')]:
            if (paths[key].parent!=paths['previous_receipt'].parent
                    or prior['outputs'][name]['sha256']!=file_sha256(paths[key])):
                raise ValueError('Previous source pool outputs differ from its receipt')
    raw_paths=source_plan(settings['raw_sources'],root,RANKS)
    template=read_template(paths['candidate_template'],paths['query_template'])
    result=dict(mode='plan',pool=kind,config_sha256=file_sha256(config),inputs=settings['inputs'],
        seed=settings['seed'],source_roles=settings['source_roles'],raw_sources=settings['raw_sources'],
        original_source_sha256=settings['original_source_sha256'],original_study_revision='unknown',
        role_assignment_rebuilt=True,historical_availability_metadata_used=True,planned_disk_peak_bytes=64*2**20,
        historical_games_or_questions_used_as_generation_inputs=False,learned_features_read=False,
        historical_weights_read=False,sqlite_written=False,gpu=False,acceptance_eligible=False,
        source_code_sha256={p:file_sha256(Path(__file__).with_name(p)) for p in
            ('stratified_pool_inputs.py','source_pool_inputs.py','source_pools.py','source_roles.py',
             'source_sgfs.py','raw_catalog.py','selection.py')})
    if not execute:return result
    if output is None:raise ValueError('A new recovery roster output directory is required')
    out=Path(output).resolve()
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():raise FileExistsError(out)
    require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    catalog=pd.read_parquet(paths['raw_catalog'])
    roles=pd.read_parquet(roles_path)
    index=clean_catalog(catalog)
    eligible=index[index.player_id.isin(roles.loc[roles.role.isin(settings['source_roles']),'player_id'])]
    eligible=eligible[eligible.player_id.isin(enough_colors(eligible,10))]
    rng=np.random.default_rng(settings['seed'])
    answers=None
    old_games=None
    if kind=='conditional':
        old_games=pd.read_parquet(paths['previous_games'])
        old_answers=set(pd.read_parquet(paths['previous_questions']).player_id)
        eligible=eligible[~eligible.row_id.isin(old_games.loc[old_games.use.eq('query'),'row_id'])]
        everyone=sorted(set(eligible.player_id))
        answers=[p for p in everyone if p not in old_answers]
        need=600-len(answers)
        if need<0:raise ValueError('Too many fresh source accounts for conditional candidate quota')
        extra=[str(p) for p in rng.choice(sorted(set(everyone)&old_answers),need,replace=False)]
        eligible=eligible[eligible.player_id.isin([*answers,*extra])]
        result.update(answer_eligible_players=len(answers),distractor_only_players=len(extra))
    demands=candidate_demands(template.candidates)
    handicap=lambda s:int(re.search(r'HD\[(\d+)\]',s).group(1))
    specs=[list(zip(q.colors,map(handicap,q.sgfs))) for q in template.questions.itertuples()]
    games,q,diagnostics=matched_pool(index,eligible,demands,specs,rng=rng,answer_players=answers)
    result.update(eligible_players=int(eligible.player_id.nunique()),
        query_available_players_min=min(diagnostics['query_available_players']),
        query_available_players_median=float(np.median(diagnostics['query_available_players'])))
    if old_games is not None:
        result.update(new_players=len(set(games.player_id)-set(old_games.player_id)),
                      games_shared_with_previous_pool=int(games.row_id.isin(old_games.row_id).sum()))
    return bind_and_publish(catalog,raw_paths,games,q,result,out,root)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())),indent=2))


if __name__=='__main__':main()
