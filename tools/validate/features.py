"""Audit complete official updated-pool coverage, hashes, replay and stored precision."""
import argparse
import json
from pathlib import Path
import numpy as np
from .. import FEATURES_DIR
from ..features import FeatureReader
from ..features.recipes import EXTRACTORS, OFFICIAL_STANDARD_CNN, UPDATED_STANDARD_COMPILED
from ..features.official_raw import RAW_NAMES
from ..features.katago import REPLAY_RULES
from ..features.index import FeatureIndex, file_sha256
from ..features.provenance import TABLE as FRESH_SHARDS, validate_indexed
from .. import PROJECT_ROOT
from ..inference.pools import load_pool


UPDATED_RAW = ('humansl_3k','humansl_9d','katago_standard','katago_standard_hd')
UPDATED_FRESH_RAW = tuple(RAW_NAMES.get(name, UPDATED_STANDARD_COMPILED) for name in UPDATED_RAW)
UPDATED_POLICY = ('humansl_3k_policy_centered_fp32','humansl_9d_policy_centered_fp32')
UPDATED_FRESH_POLICY = tuple(RAW_NAMES[name] for name in UPDATED_POLICY)


def fresh_coverage(features_dir=FEATURES_DIR, *, pools=('pub2','priv2'), names=UPDATED_RAW+UPDATED_POLICY):
    """Count indexed and receipted official views without opening feature payloads.

    features_dir is read-only; pools/names select exact official memberships and
    extractor namespaces. Return per-pool/recipe total, missing, receipted and
    indexed-without-receipt counts. A missing official pool raises LookupError.
    Receipt presence alone is counted here, not validated as full numeric provenance.
    """
    counts={}
    with FeatureIndex(Path(features_dir)/'index.sqlite',read_only=True) as index:
        db=index.db
        has_receipts=db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (FRESH_SHARDS,)
        ).fetchone()
        receipt_join=f'LEFT JOIN {FRESH_SHARDS} r ON r.shard_id=f.shard_id' if has_receipts else ''
        receipt_count='COUNT(r.shard_id)' if has_receipts else '0'
        for pool in pools:
            for name in names:
                total,indexed,receipted=db.execute(f"""
                    SELECT COUNT(*), COUNT(f.shard_id), {receipt_count}
                    FROM (SELECT DISTINCT game_id,color FROM memberships
                          WHERE dataset='official' AND pool=?) m
                    LEFT JOIN extractors e ON e.name=?
                    LEFT JOIN features f ON f.game_id=m.game_id AND f.color=m.color
                                        AND f.extractor_id=e.extractor_id
                    {receipt_join}
                """,(pool,name)).fetchone()
                if not total:
                    raise LookupError(f'Official pool {pool} missing; run preprocessing.prepare() first')
                counts[f'{pool}/{name}']=dict(
                    views=total, missing_views=total-indexed,
                    indexed_without_receipt=indexed-receipted, with_receipt=receipted,
                )
    return counts


def reject_unproven_views(coverage):
    """Raise ValueError for any indexed view in the supplied coverage report lacking a fresh receipt."""
    conflicts=[f"{key}={value['indexed_without_receipt']}" for key,value in coverage.items()
               if value['indexed_without_receipt']]
    if conflicts:
        raise ValueError('Official views already indexed without raw-SGF extraction receipts: '+', '.join(conflicts))



ORIGINAL_COMPILED = "katago_standard_compiled"


def audit_original(features_dir=FEATURES_DIR, *, project_root=PROJECT_ROOT):
    """Verify independent original-format compiled coverage and shard provenance.

    Require pub/priv katago_standard_compiled views with raw-source receipts,
    original replay/batch/precision contracts and valid contained payloads. Return
    the verification report; missing or unproven views fail. This is the independent
    re-extraction audit, not the submitted mode's historical aggregate intake, and
    it does not launch extraction or write replacement features.
    """
    root = Path(features_dir).resolve()
    pools = ("pub", "priv")
    coverage = fresh_coverage(root, pools=pools, names=(ORIGINAL_COMPILED,))
    reject_unproven_views(coverage)
    missing = {key: row["missing_views"] for key, row in coverage.items() if row["missing_views"]}
    if missing:
        raise ValueError("Missing original-format compiled SGF views: " + json.dumps(missing, sort_keys=True))
    cache = {}
    verified = {}
    results = {}
    spec = EXTRACTORS[ORIGINAL_COMPILED]
    with FeatureIndex(root / "index.sqlite", read_only=True) as index:
        db = index.db
        db.execute("BEGIN")
        for pool in pools:
            roles = load_pool(pool, root)
            if (len(roles.views) != 45000 or roles.axes["reference_rows"].shape != (400, 100)
                    or roles.axes["question_ids"].shape != (400,)):
                raise ValueError("Incomplete official R100 roles: " + pool)
            rows = db.execute("""
                SELECT s.shard_id, s.forward_precision, s.storage, s.replay_rule,
                       count(*), sum(f.n_rows)
                FROM (SELECT DISTINCT game_id,color FROM memberships
                      WHERE dataset='official' AND pool=?) m
                JOIN features f ON f.game_id=m.game_id AND f.color=m.color
                JOIN extractors e ON e.extractor_id=f.extractor_id
                JOIN shards s ON s.shard_id=f.shard_id
                WHERE e.name=?
                GROUP BY s.shard_id
            """, (pool, ORIGINAL_COMPILED)).fetchall()
            if sum(row[4] for row in rows) != len(roles.views):
                raise ValueError("Compiled feature coverage changed during validation: " + pool)
            for shard, precision, storage, replay, _, _ in rows:
                if (precision != spec.precision or json.loads(storage) != spec.storage
                        or replay != REPLAY_RULES[spec.encoder]):
                    raise ValueError(f"Compiled shard precision or replay differs: {shard}")
                if shard not in verified:
                    verified[shard] = validate_indexed(index, shard, root, root=project_root, cache=cache)["route"]
                if verified[shard] != dict(dataset="official", pool=pool):
                    raise ValueError(f"Compiled raw-SGF shard belongs to another pool: {shard}")
            results[pool] = dict(views=len(roles.views), positions=sum(row[5] for row in rows), shards=len(rows))
    return dict(passed=True, extractor=ORIGINAL_COMPILED, raw_sgf_receipts_verified=True, coverage=results)

def audit(features_dir=FEATURES_DIR,pools=('pub2','priv2'),require_policy_centered=True,
          *,require_fresh=False,project_root=PROJECT_ROOT):
    """Audit updated-pool feature coverage, recipe identity, payloads and axes.

    pools selects updated official pools; require_policy_centered includes separate
    policy recipes and require_fresh selects raw namespaces plus complete producer
    evidence/fixed packet checks. project_root binds raw-source evidence. Require
    7,100 views and (600,10) references per pool. Return results after read-only
    shard/dtype/turn checks; missing/mismatched data fails without extracting it.
    The caller may persist the report, but this function does not modify the library.
    """
    root=Path(features_dir);results={};verified=set()
    raw = UPDATED_FRESH_RAW if require_fresh else UPDATED_RAW
    policy = UPDATED_FRESH_POLICY if require_fresh else UPDATED_POLICY
    names = raw + policy if require_policy_centered else raw
    if require_fresh:
        reject_unproven_views(fresh_coverage(root,pools=pools,names=names))
        from ..features.human_official_jobs import indexed_human_groups
        from ..features.standard_official_jobs import indexed_cnn_groups, indexed_groups
        fixed_packets = {UPDATED_STANDARD_COMPILED: set(indexed_groups(project_root, root)),
                         OFFICIAL_STANDARD_CNN: set(indexed_cnn_groups(root))}
        human_packets = set(indexed_human_groups(project_root, root))
        fixed_packets.update({name: human_packets for name in names if EXTRACTORS[name].replay_positions})
    dependency_cache={}
    for pool in pools:
        roles=load_pool(pool,root)
        if len(roles.views)!=7100 or roles.axes['reference_rows'].shape!=(600,10):
            raise ValueError('Incomplete official R10 roles: '+pool)
        for name in names:
            spec=EXTRACTORS[name];reader=FeatureReader(name,root,cache_shards=1,read_only=True)
            try:
                identity=reader.index.db.execute('SELECT config_sha256,weights_sha256 FROM extractors WHERE extractor_id=?',
                                                (reader.extractor_id,)).fetchone()
                if tuple(identity)!=(spec.config_sha256,file_sha256(spec.checkpoint())):
                    raise ValueError('Extractor identity mismatch: '+name)
                locations=list(reader.index.locate(reader.extractor_id,roles.views))
                if any(n<=0 for _,_,n in locations):raise ValueError('Empty own-move sequence')
                shard_paths=sorted({p for p,_,_ in locations})
                for relative in shard_paths:
                    record=reader.index.db.execute('SELECT shard_id,sha256,forward_precision,replay_rule,storage FROM shards WHERE path=?',
                                                   (relative,)).fetchone()
                    shard_id,sha,precision,replay,storage=record
                    if require_fresh:
                        receipt=validate_indexed(reader.index,shard_id,root,root=project_root,cache=dependency_cache)
                        if receipt['route']!=dict(dataset='official',pool=pool):
                            raise ValueError('Fresh extraction route differs from the official pool: '+relative)
                        if name in fixed_packets:
                            packet_order = tuple((view['game_id'], view['color']) for view in receipt['packet_views'])
                            if packet_order not in fixed_packets[name] or receipt['views'] != receipt['packet_views']:
                                raise ValueError('Fresh features changed an original replay group: '+relative)
                    if relative in verified:continue
                    if precision!=spec.precision or replay!=REPLAY_RULES[spec.encoder] or json.loads(storage)!=spec.storage:
                        raise ValueError('Wrong replay/precision metadata: '+relative)
                    path=root/relative
                    if not require_fresh and file_sha256(path)!=sha:raise ValueError('Feature SHA mismatch: '+relative)
                    with np.load(path,allow_pickle=False) as arrays:
                        n=len(arrays['turns'])
                        if 'offsets' in arrays:
                            offsets=arrays['offsets']
                            if offsets[0]!=0 or offsets[-1]!=n or np.any(np.diff(offsets)<=0):
                                raise ValueError('Invalid shard boundaries')
                            if len(arrays['game_id'])!=len(offsets)-1:raise ValueError('Misaligned shard roles')
                        # Early single-extractor shards store boundaries only in the index.
                        bounds=reader.index.db.execute('''SELECT f.row_start,f.n_rows FROM features f
                            JOIN shards s USING(shard_id) WHERE s.path=?''',(relative,)).fetchall()
                        if any(start<0 or size<=0 or start+size>n for start,size in bounds):
                            raise ValueError('Index slice exceeds shard boundaries')
                        for block,dtype in spec.storage.items():
                            value=arrays[block]
                            width=5 if block=='scalars5' else 384
                            if value.dtype!=np.dtype(dtype) or value.shape!=(n,width) or not np.isfinite(value).all():
                                raise ValueError('Invalid feature shape/dtype/values: '+relative+'/'+block)
                    verified.add(relative)
                results[f'{pool}/{name}']=dict(views=len(locations),positions=sum(n for _,_,n in locations),
                    shards=len(shard_paths),forward_precision=spec.precision,storage=spec.storage,replay_rule=REPLAY_RULES[spec.encoder],
                    policy_expectation_precision=spec.policy_expectation_precision)
                print('VERIFIED',pool,name,len(locations),'views',flush=True)
            finally:reader.close()
    return dict(passed=True,pools=list(pools),coverage=results,verified_shards=len(verified),
                all_shard_hashes_checked=True,all_stored_values_finite=True,policy_centered_fp32_required=require_policy_centered,
                raw_sgf_receipts_verified=require_fresh)


def main():
    """Inspect coverage or run the selected feature audit, then optionally write its JSON report."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features-dir',type=Path,default=FEATURES_DIR)
    parser.add_argument('--output',type=Path)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--fresh-coverage',action='store_true',help='Report indexed and receipted views without loading shards')
    group.add_argument('--require-fresh',action='store_true',help='Verify raw-SGF extraction receipts and payloads')
    group.add_argument('--original-compiled',action='store_true',help='Verify both original-format compiled SGF pools')
    args=parser.parse_args()
    if args.fresh_coverage:
        print(json.dumps(fresh_coverage(args.features_dir),indent=2),flush=True)
        return
    if args.original_compiled:
        report=audit_original(args.features_dir)
        default_output=args.features_dir/'validation/original_feature_audit.json'
    else:
        report=audit(args.features_dir,require_fresh=args.require_fresh)
        default_output=args.features_dir/'validation/updated_feature_audit.json'
    output=args.output or default_output
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
