"""Rebuild clean source order from pinned coverage metadata and raw SGF validation."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter
from pathlib import Path

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from .generate import checked_path, code_receipt
from .raw_catalog import source_plan
from .selection import RANKS
from .sgf_contract import SourceGame

HD = re.compile(r'^\(;(?:[A-Z]+\[[^\]]*\])*?HD\[([^\]]*)\]')
PASS = re.compile(r';[BW]\[\]')


def clean_reason(sgf):
    """The original whole-game HD/pass rule, including strict root/move validation."""
    found = HD.match(sgf) if isinstance(sgf,str) else None
    raw_hd = found[1] if found else None
    hd = int(raw_hd) if raw_hd is not None and re.fullmatch('[0-9]',raw_hd) else None
    has_pass = bool(PASS.search(sgf)) if isinstance(sgf,str) else False
    ok = True
    try:
        SourceGame.build(sgf,'B',color_semantics='actual')
    except (ValueError,TypeError):
        ok = False
    if hd is None or not ok:
        return 'anomaly'
    if has_pass:
        return 'pass+hd2' if hd>=2 else 'pass'
    return 'hd2' if hd>=2 else 'keep'


def build(*, config=None, output=None, execute=False, coverage=None,
          coverage_sha256=None, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    config = Path(config or root/'models/training/roster_generation.json').resolve()
    config.relative_to(root)
    settings = json.loads(config.read_text(encoding='utf8'))
    record = settings['families']['balanced_player_source']['inputs']['feature_availability']
    regenerated = False
    if coverage is not None:
        if coverage_sha256 is None:
            raise ValueError('An explicit regenerated coverage SHA is required')
        path = Path(coverage).resolve()
        record = dict(path=path.relative_to(root).as_posix(), sha256=coverage_sha256)
    availability = checked_path(record,root)
    keys = [tuple(k) for k in json.loads(availability.read_text(encoding='utf8'))['keys']]
    if len(set(keys)) != len(keys) or keys != sorted(keys,key=lambda k:(RANKS.index(k[0]),k[1],k[3],k[2])):
        raise ValueError('Coverage keys must be unique and in the original rank/player/color/game order')
    paths = source_plan(settings['raw_sources'],root,RANKS)
    receipt_path = availability.parent/'receipt.json'
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding='utf8'))
        regenerated = (receipt.get('complete') is True and receipt.get('additional_selection_rebuilt') is True
            and receipt.get('raw_query_validation') == 'passed'
            and receipt.get('feature_availability_sha256') == file_sha256(availability)
            and receipt.get('total') == len(keys) and receipt.get('raw_sources') == settings['raw_sources'])
    if coverage is not None and not regenerated:
        raise ValueError('Regenerated coverage receipt or raw source roots differ')
    result = dict(mode='plan',coverage_input=record,raw_sources=settings['raw_sources'],games=len(keys),
        config_sha256=file_sha256(config),rule='Exclude whole game if any pass or HD>=2; strict root/move anomalies excluded; no length threshold',
        coverage_scope='Pinned historical coverage membership; its own snapshot reconstruction remains unresolved',
        source_order_target_used_as_input=False,learned_features_read=False,sqlite_written=False,gpu=False,
        planned_disk_peak_bytes=len(keys)*128+16*2**20,**code_receipt())
    result['source_code_sha256'][Path(__file__).name] = file_sha256(Path(__file__))
    result['source_code_sha256']['sgf_contract.py'] = file_sha256(Path(__file__).with_name('sgf_contract.py'))
    result['coverage_membership_rebuilt'] = regenerated
    if regenerated:
        result['coverage_scope'] = 'Regenerated raw-query coverage and source supplements; historical availability metadata remains versioned'
        result['coverage_receipt'] = dict(path=receipt_path.relative_to(root).as_posix(), sha256=file_sha256(receipt_path))
    if not execute:
        return result
    if output is None:
        raise ValueError('A new project-contained output directory is required')
    out = Path(output).resolve()
    out.relative_to(root)
    if out.exists():
        raise FileExistsError(out)
    require_capacity(root,result['planned_disk_peak_bytes'],reserve_gib=12,margin_gib=.25)
    wanted, flags = set(keys), {}
    csv.field_size_limit(1<<30)
    for path in paths:
        with path.open(encoding='utf-8-sig',newline='') as handle:
            for row in csv.DictReader(handle):
                key = tuple(row[k] for k in ('rank','player_id','game_id','color'))
                if key in wanted:
                    if key in flags:
                        raise ValueError('Repeated raw perspective')
                    flags[key] = clean_reason(row['sgf_content'])
        print(path.name,'source perspectives checked',len(flags),flush=True)
    if set(flags) != wanted:
        raise ValueError('Coverage game is absent from raw SGFs')
    selected = [list(k) for k in keys if flags[k]=='keep']
    out.mkdir(parents=True,exist_ok=False)
    target,pending = out/'source_order.json',out/'source_order.pending.json'
    with pending.open('x',encoding='utf8',newline='\n') as handle:
        json.dump(dict(keys=selected),handle,indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(target)
    result.update(mode='generated',selected_games=len(selected),reasons=dict(Counter(flags.values())),
        source_order_sha256=file_sha256(target),source_order_bytes=target.stat().st_size,complete=True)
    (out/'receipt.json').write_bytes((json.dumps(result,indent=2)+'\n').encode('utf8'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--coverage',type=Path)
    parser.add_argument('--coverage-sha256')
    args = parser.parse_args()
    print(json.dumps(build(config=args.config,output=args.output,execute=args.execute,
        coverage=args.coverage,coverage_sha256=args.coverage_sha256),indent=2))


if __name__ == '__main__':
    main()
