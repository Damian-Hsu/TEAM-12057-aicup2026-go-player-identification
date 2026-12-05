"""Verify historical plan, definition and asset bindings."""
from __future__ import annotations

import json
from pathlib import Path

from .index import file_sha256


def checkpoint_bindings(path,expected_sha,source_root):
    path,source_root=Path(path).resolve(),Path(source_root).resolve()
    if file_sha256(path)!=expected_sha:raise ValueError('Teacher checkpoint evidence SHA differs')
    evidence=json.loads(path.read_text(encoding='utf8'));proofs={str(path):expected_sha};plans={}
    copies=evidence.get('physical_paths',{})
    copy_root=Path(evidence['source_copy_root']).resolve() if copies else None
    for record in evidence['plans_verified']:
        docs={}
        for label in ('plan','definition','assets'):
            logical=record[label+'_path']
            original=(source_root/logical).resolve();original.relative_to(source_root)
            p=Path(copies[logical]).resolve() if logical in copies else original
            p.relative_to(source_root if p==original else copy_root)
            if label=='definition' and p!=original and not p.name.endswith('.frozen.json'):
                raise ValueError('Recovered teacher definition must be frozen')
            digest=file_sha256(p)
            if digest!=record[label+'_sha256']:raise ValueError('Teacher '+label+' SHA differs')
            proofs[str(p)]=digest;docs[label]=json.loads(p.read_text(encoding='utf8'))
        bound=False
        for stage in docs['definition']['stages']:
            binding=stage.get('bindings',{})
            plan=binding.get('plan',{}).get('artifact',{});assets=binding.get('assets',{}).get('artifact',{})
            if (plan.get('path'),plan.get('sha256'))==(record['plan_path'],record['plan_sha256']):
                if (assets.get('path'),assets.get('sha256'))!=(record['assets_path'],record['assets_sha256']):
                    raise ValueError('Teacher definition binds different model assets')
                bound=True
        if not bound:raise ValueError('Teacher plan not bound by definition')
        if docs['assets']['checkpoint']['sha256']!=record['checkpoint_sha256']:
            raise ValueError('Teacher checkpoint identity differs')
        plans[record['plan_path']]=(record,{s['shard_id'] for s in docs['plan']['shards']})
    heads={}
    for head_id,record in evidence['heads'].items():
        if record['status']=='bound':
            if record['plan_path'] not in plans:raise ValueError('Teacher HEAD refers to unverified plan')
            plan,shards=plans[record['plan_path']]
            for key in ('plan_sha256','definition_path','definition_sha256','assets_path','assets_sha256','checkpoint_sha256'):
                if record[key]!=plan[key]:raise ValueError('Teacher HEAD binding differs from verified plan')
            if head_id not in shards:raise ValueError('Teacher HEAD absent from checkpoint-bound plan')
            heads[head_id]=record['checkpoint_sha256']
        elif record['status']=='unknown':heads[head_id]='unknown'
        else:raise ValueError('Unsupported teacher checkpoint binding state')
    for head_id in evidence['unknown_head_ids']:
        if head_id in heads and heads[head_id]!='unknown':raise ValueError('Teacher HEAD is both bound and unknown')
        heads[head_id]='unknown'
    if set(evidence['unknown_head_ids'])!={h for h,sha in heads.items() if sha=='unknown'}:
        raise ValueError('Teacher unknown checkpoint inventory differs')
    return heads,proofs
