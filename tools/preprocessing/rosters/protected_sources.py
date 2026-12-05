"""Rebuild cross-color panels and depth cohorts using raw SGF match identities."""
import argparse
import json
import os
from pathlib import Path
import time
import uuid

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from .generate import checked_path
from .protected_panels import (cross_color_candidates, cross_color_source, depth_candidates,
                              depth_source, extension_candidates, extend_queries)
from .raw_match_signatures import read_matches
from .raw_catalog import source_plan
from .selection import RANKS

SELECTION = dict(cross_color_players_per_rank=60,disjoint_cross_color_players_per_rank=50,
    prepool_extra_players_per_rank=20,source_games_per_color=10,panel_reference_games_per_color=5,
    panel_query_games_per_color=2,extension_query_games_per_color=1,depth_prepool_players_per_rank=145,
    depth_candidate_games_per_player=23,depth_players_per_rank=100,depth_extra_games_per_player=17)


def build(*, config=None, output=None, execute=False, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    config = Path(config or root/'models/training/protected_source_rosters.json').resolve()
    config.relative_to(root)
    settings = json.loads(config.read_bytes())
    if settings['schema'] != 'protected-source-rosters.v1':
        raise ValueError('Unknown protected source selection contract')
    if settings['selection'] != SELECTION:
        raise ValueError('Selection settings differ from the verified source recipe')
    order_path = checked_path(settings['source_order'], root)
    raw = source_plan(settings['raw_sources'],root,RANKS)
    parent_path = checked_path(settings['known_source_receipt'], root)
    parent = json.loads(parent_path.read_bytes())
    if (parent.get('complete') is not True or parent.get('exclusion_selection_rebuilt') is not True
            or parent['input_pins']['source_order'] != settings['source_order']):
        raise ValueError('Known-player sources must be rebuilt against the same clean order')
    cohorts = {}
    for name in ('two_stage_source','known_player_source','validation_transfer_source'):
        filename = name+'.json'
        path = checked_path(dict(path=(parent_path.parent/filename).relative_to(root).as_posix(),
                                 sha256=parent['outputs'][filename]['sha256']), root)
        cohorts[name] = json.loads(path.read_bytes())
    result = dict(mode='plan', config_sha256=file_sha256(config), raw_sources=settings['raw_sources'],
        source_order=settings['source_order'], known_source_receipt=settings['known_source_receipt'],
        planned_disk_peak_bytes=64*2**20, original_base_worker_revision_available=False,
        original_inventory_own_equals_legal_gate_rebuilt=False, validation_source_order_rebuilt=False,
        historical_cohorts_used_as_generation_inputs=False, learned_features_read=False,
        historical_weights_read=False, sqlite_written=False, gpu=False, acceptance_eligible=False,
        source_code_sha256={name: file_sha256(Path(__file__).with_name(name)) for name in
            ('protected_sources.py','protected_panels.py','raw_match_signatures.py','selection.py','raw_catalog.py')})
    if not execute:
        return result
    if output is None:
        raise ValueError('A new recovery roster output directory is required')
    out = Path(output).resolve()
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():
        raise FileExistsError(out)
    require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    order = json.loads(order_path.read_bytes())['keys']
    protected = cohorts['two_stage_source']+cohorts['validation_transfer_source']
    known = cohorts['known_player_source']
    signatures, malformed = {}, set()
    started = time.perf_counter()
    def resolve(wanted):
        wanted = set(wanted)-signatures.keys()-malformed
        if wanted:
            values, absent, invalid = read_matches(raw,wanted)
            if absent:
                raise ValueError('Raw source keys missing for D4 match audit: '+str(absent[:5]))
            signatures.update(values)
            malformed.update(invalid)
    def flatten(pool):
        return {k for colors in pool.values() for games in colors for k in games}
    fixed = {tuple(r['key']) for r in protected}
    prepool = cross_color_candidates(order,protected,per_rank=60)
    resolve(flatten(prepool)|fixed)
    base = cross_color_source(prepool,protected,signatures,per_rank=60)
    prepool = cross_color_candidates(order,[*protected,*base],per_rank=50)
    resolve(flatten(prepool)|fixed|{tuple(r['key']) for r in base})
    disjoint = cross_color_source(prepool,[*protected,*base],signatures,per_rank=50)
    prepool = depth_candidates(order,known,cohorts['two_stage_source'])
    resolve({k for games in prepool.values() for k in games}|fixed)
    depth = depth_source(prepool,known,cohorts['two_stage_source'],signatures)
    historical = [*protected,*depth['additional_games'],*disjoint]
    _,unused,fixed = extension_candidates(order,base,historical)
    resolve(unused|fixed)
    first, unresolved_first = extend_queries(order,base,historical,signatures)
    historical = [*protected,*depth['additional_games'],*first]
    _,unused,fixed = extension_candidates(order,disjoint,historical)
    resolve(unused|fixed)
    second, unresolved_second = extend_queries(order,disjoint,historical,signatures)
    payloads = dict(cross_color_source=base,disjoint_cross_color_source=disjoint,
        training_depth_source=depth,mixed_query_source=first,disjoint_mixed_query_source=second)
    pending = out.with_name(out.name+'.pending-'+uuid.uuid4().hex)
    pending.mkdir(parents=True,exist_ok=False)
    for name,value in payloads.items():
        with (pending/(name+'.json')).open('xb') as handle:
            handle.write((json.dumps(value,indent=2)+'\n').encode())
            handle.flush()
            os.fsync(handle.fileno())
    result.update(mode='generated',complete=True,generation_seconds=time.perf_counter()-started,
        resolved_match_signatures=len(signatures),unparseable_requested_matches=len(malformed),
        unresolved_historical_keys=dict(first=unresolved_first,second=unresolved_second),
        games=dict(cross_color_source=len(base),disjoint_cross_color_source=len(disjoint),
                   training_depth_source=len(depth['additional_games']),mixed_query_source=len(first),
                   disjoint_mixed_query_source=len(second)),
        selected_old_classes=len(depth['selected_old_classes']),
        outputs={p.name:dict(sha256=file_sha256(p),bytes=p.stat().st_size) for p in pending.iterdir()})
    with (pending/'receipt.json').open('xb') as handle:
        handle.write((json.dumps(result,indent=2)+'\n').encode())
        handle.flush()
        os.fsync(handle.fileno())
    pending.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())),indent=2))


if __name__ == '__main__':
    main()
