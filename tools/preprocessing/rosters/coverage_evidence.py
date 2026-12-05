"""Export minimal frozen sampling evidence without reading feature values or weights."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity


def turn_bits(turns):
    value = 0
    for turn in turns:
        if type(turn) is not int or not 0<=turn<2**20:
            raise ValueError('Invalid source turn index')
        value |= 1<<turn
    return value


def turns_from_bits(value):
    if type(value) is not int or value<0:
        raise ValueError('Invalid source turn bitmap')
    result = []
    while value:
        bit = value & -value
        result.append(bit.bit_length()-1)
        value ^= bit
    return tuple(result)


def contained(root,name):
    path = (root/name).resolve()
    path.relative_to(root)
    return path


def checked_json(root,record):
    path = contained(root,record['path'])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=record['sha256'] or len(data)!=record.get('bytes',len(data)):
        raise ValueError('Frozen metadata identity differs')
    return json.loads(data),len(data)


def head_queries(root,proof,precision):
    head,head_bytes = checked_json(root,proof['head'])
    prepared,prepared_bytes = checked_json(root,proof['prepared'])
    if (head['schema']!='normal_v2_feature_head_v1' or prepared['schema']!='normal_v2_prepared_v1'
            or head['shard_id']!=prepared['shard_id'] or head['games']!=len(prepared['mapping'])
            or head['runtime']['precision']!=precision
            or head['prepared']['sha256']!=proof['prepared']['sha256']
            or contained(root,head['prepared']['path'])!=contained(root,proof['prepared']['path'])):
        raise ValueError('Published metadata schema, identity or precision differs')
    cursor,total = 0,0
    records = []
    for i,packet in enumerate(prepared['packets']):
        if any(name not in head['files'] for name in (f'vectors_{i:03d}.npy',f'played_{i:03d}.npy')):
            raise ValueError('Expected payload was not committed by HEAD')
        count = len(packet['query_digests'])
        group = prepared['mapping'][cursor:cursor+count]
        offsets = [0]
        for item in group:
            turns = item['turns']
            if turns!=sorted(set(turns)) or not 1<=len(turns)<=96:
                raise ValueError('Invalid committed query turns')
            key = item['key'][:4]
            if len(key)!=4 or key[3] not in ('B','W') or not all(isinstance(x,str) for x in key):
                raise ValueError('Invalid committed source perspective')
            records.append(dict(key=key,content_id=item['content_id'],query_digest=item['query_digest'],
                                turn_bits=hex(turn_bits(turns))))
            offsets.append(offsets[-1]+len(turns))
        if (offsets!=packet['offsets'] or offsets[-1]!=packet['positions']
                or [bytes(d).hex() for d in packet['query_digests']]!=[r['query_digest'] for r in group]):
            raise ValueError('Packet query or offset axis differs')
        cursor += count
        total += offsets[-1]
    if cursor!=len(prepared['mapping']) or total!=prepared['positions'] or total!=head['positions']:
        raise ValueError('Published query/position totals differ')
    return records,dict(head_sha256=proof['head']['sha256'],prepared_sha256=proof['prepared']['sha256'],
        metadata_bytes=head_bytes+prepared_bytes,queries=len(records),positions=total)


def plan(source_root,catalog,feature_id,*,catalog_sha256,additional_plan=None):
    source_root = Path(source_root).resolve()
    catalog = contained(source_root,catalog)
    if file_sha256(catalog)!=catalog_sha256:
        raise ValueError('Frozen catalog checksum differs')
    document = json.loads(catalog.read_bytes())
    meta = document['feature_sets'][feature_id]
    config = next(f for f in document['configuration']['feature_sets'] if f['id']==feature_id)
    inventory = meta['head_inventory']
    if not inventory:
        raise ValueError('No committed sampling metadata')
    inventory_bytes = (json.dumps(inventory,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    if hashlib.sha256(inventory_bytes).hexdigest()!=meta['head_inventory_sha256']:
        raise ValueError('Frozen HEAD inventory checksum differs')
    paths = [contained(source_root,record['path']) for head in inventory for record in head.values()]
    paths += [contained(source_root,s['path']) for s in config['replay_audits']]
    extra = contained(source_root,additional_plan) if additional_plan else None
    if extra:
        paths.append(extra)
    total = catalog.stat().st_size+sum(p.stat().st_size for p in paths)
    result = dict(catalog_sha256=catalog_sha256,catalog_revision=document['revision'],feature_id=feature_id,
        head_inventory_sha256=meta['head_inventory_sha256'],heads=len(inventory),
        source_metadata_bytes=total,planned_disk_peak_bytes=total+32*2**20,
        additional_plan_sha256=file_sha256(extra) if extra else None,
        expected_complete=sum(p['features'][feature_id]['coverage']['legal_normal_phase_target_turns']['complete']
            for p in document['players'] if p['cleaning']['status']=='included' and p['folds']['fold_1']=='train'),
        historical_header_gate_passed=False,original_load_feature_equivalence=False,
        contains_feature_values=False,model_weights_read=False,primary_sqlite_written=False,gpu=False,
        qualification='Historical sampling metadata only; payload headers are not verified and raw-query validation is separate')
    result.update(_root=source_root,_catalog=document,_config=config,_inventory=inventory,_extra=extra)
    return result


def write_gzip(path,records):
    pending = path.with_suffix(path.suffix+'.pending')
    count = 0
    with pending.open('xb') as handle:
        with gzip.GzipFile(fileobj=handle,mode='wb',mtime=0,filename='') as compressed:
            for record in records:
                compressed.write((json.dumps(record,separators=(',',':'))+'\n').encode())
                count += 1
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(path)
    return dict(sha256=file_sha256(path),bytes=path.stat().st_size,records=count)


def export(p,output,*,project_root=PROJECT_ROOT):
    project = Path(project_root).resolve()
    out = Path(output).resolve()
    out.relative_to(project)
    if out.exists():
        raise FileExistsError(out)
    require_capacity(project,p['planned_disk_peak_bytes'],reserve_gib=12,margin_gib=.25)
    out.mkdir(parents=True,exist_ok=False)
    root,source = p['_root'],p['_catalog']
    players = [dict(player_id=v['player_id'],included=v['cleaning']['status']=='included',
        fold=v['folds']['fold_1'],expected_complete=v['features'][p['feature_id']]['coverage']['legal_normal_phase_target_turns']['complete'])
        for v in source['players']]
    payload = json.dumps(dict(players=players),separators=(',',':')).encode()
    player_path = out/'players.json'
    with player_path.open('xb') as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    files = dict(players=dict(path='players.json',sha256=file_sha256(player_path),bytes=len(payload),records=len(players)))
    receipts = []
    def queries():
        for i,proof in enumerate(p['_inventory']):
            records,receipt = head_queries(root,proof,p['_config']['precision'])
            receipts.append(receipt)
            for record in records:
                yield dict(record,source_receipt=i)
            if (i+1)%100==0:
                print(i+1,'/',len(p['_inventory']),'metadata HEADs verified',flush=True)
    files['queries'] = dict(path='queries.jsonl.gz',**write_gzip(out/'queries.jsonl.gz',queries()))
    replay_receipts = []
    def legal_records():
        for spec in p['_config']['replay_audits']:
            path = contained(root,spec['path'])
            if file_sha256(path)!=spec['sha256']:
                raise ValueError('Replay evidence checksum differs')
            replay_receipts.append(dict(sha256=spec['sha256'],bytes=path.stat().st_size))
            with path.open(encoding='utf-8-sig') as handle:
                for line in handle:
                    row = json.loads(line)
                    if row.get('status')=='passed' and 'eligible_turns' in row.get('replay',{}):
                        yield dict(key=row['key'][:4],raw_sha256=row['raw_sha256'],
                                   legal_bits=hex(turn_bits(row['replay']['eligible_turns'])))
    files['replay'] = dict(path='replay.jsonl.gz',**write_gzip(out/'replay.jsonl.gz',legal_records()))
    extra_receipt = None
    if p['_extra']:
        if file_sha256(p['_extra'])!=p['additional_plan_sha256']:
            raise ValueError('Additional sampling plan changed after preflight')
        extra_receipt = dict(sha256=file_sha256(p['_extra']),bytes=p['_extra'].stat().st_size,
                             origin='Frozen additional sampling plan; its own selection is not rebuilt by this exporter')
        def additions():
            with p['_extra'].open(encoding='utf8') as handle:
                for line in handle:
                    row = json.loads(line)
                    yield dict(key=row['key'],raw_sha256=row['raw_sha256'],
                               legal_bits=hex(turn_bits(row['eligible_turns'])))
        files['additional'] = dict(path='additional.jsonl.gz',**write_gzip(out/'additional.jsonl.gz',additions()))
    manifest = {k:v for k,v in p.items() if not k.startswith('_')}
    manifest.update(schema='historical-sampling-evidence.v1',complete=True,files=files,
        query_source_receipts=receipts,replay_source_receipts=replay_receipts,
        additional_source_receipt=extra_receipt,raw_query_validation='not_yet_performed',
        source_code_sha256=file_sha256(Path(__file__)),acceptance_eligible=False)
    pending = out/'manifest.pending.json'
    with pending.open('x',encoding='utf8') as handle:
        json.dump(manifest,handle,indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(out/'manifest.json')
    return dict(output=out.relative_to(project).as_posix(),files=files,
        original_metadata_changed=False,historical_header_gate_passed=False,
        original_load_feature_equivalence=False,feature_payload_bytes_read=0,acceptance_eligible=False)


def read_records(folder,name,manifest=None):
    folder = Path(folder).resolve()
    manifest = manifest or json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    if manifest.get('schema')!='historical-sampling-evidence.v1' or not manifest.get('complete'):
        raise ValueError('Sampling evidence is incomplete or has an unsupported schema')
    spec = manifest['files'][name]
    path = contained(folder,spec['path'])
    if file_sha256(path)!=spec['sha256']:
        raise ValueError('Portable sampling evidence checksum differs')
    if path.suffix=='.gz':
        count = 0
        with gzip.open(path,'rt',encoding='utf8') as handle:
            for line in handle:
                yield json.loads(line)
                count += 1
        if count!=spec['records']:
            raise ValueError('Portable evidence record count differs')
    else:
        document = json.loads(path.read_text(encoding='utf8'))
        if name=='players' and len(document['players'])!=spec['records']:
            raise ValueError('Portable player record count differs')
        yield document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,required=True)
    parser.add_argument('--catalog',required=True)
    parser.add_argument('--catalog-sha256',required=True)
    parser.add_argument('--feature-id',required=True)
    parser.add_argument('--additional-plan')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    p = plan(args.source_root,args.catalog,args.feature_id,catalog_sha256=args.catalog_sha256,
             additional_plan=args.additional_plan)
    summary = {k:v for k,v in p.items() if not k.startswith('_')}
    if args.execute:
        if args.output is None:
            raise ValueError('A new project-contained output directory is required')
        summary['export'] = export(p,args.output)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
