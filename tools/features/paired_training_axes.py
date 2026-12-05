"""Bind historical paired training rows by SGF/color, independently of bank order."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT, FEATURES_DIR
from .index import file_sha256
from .register_archive import ro


def bind(metadata, catalog, archive, *, features_dir=FEATURES_DIR, project_root=PROJECT_ROOT):
    root, features = Path(project_root).resolve(), Path(features_dir).resolve()
    metadata, catalog, archive = map(lambda p:Path(p).resolve(),(metadata,catalog,archive))
    for p in (metadata,catalog,archive):p.relative_to(root)
    manifest_path=metadata/'feature_store_manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    inventory_path=metadata/'pair_inventory.json'
    inventory=json.loads(inventory_path.read_text(encoding='utf8'))
    receipt_path=metadata.parent/'paired9d_remote_source_receipt.json'
    receipt=json.loads(receipt_path.read_text(encoding='utf8'))
    source_index=metadata.parent/'paired9d_source_index.sqlite'
    if (file_sha256(source_index)!=manifest['index_sha256']
            or file_sha256(receipt_path)!=manifest['source_manifest_sha256']
            or receipt['files']['x9_raw.npy']['sha256']!=manifest['bank_sha256']):
        raise ValueError('Paired source index/receipt SHA differs')
    recipe=manifest['recipe']
    if (hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()!=manifest['recipe_sha256']
            or recipe['inverse_rank']!=1 or recipe['profile']!='9d'
            or recipe['dtype']!='float16' or recipe['dimension']!=768
            or recipe['feature_scope']!='raw_not_normalized'
            or recipe['checkpoint_sha256']!=inventory['checkpoint_sha256']
            or recipe['checkpoint_sha256']!=inventory['profiles']['9d']['checkpoint_sha256']
            or inventory['profiles']['9d']['inverse_rank']!=1
            or inventory['canonical_order_and_identity_sha256']!=receipt['canonical_order_and_identity_sha256']
            or inventory['canonical_order_and_identity_sha256']!=manifest['canonical_order_and_identity_sha256']):
        raise ValueError('Unexpected paired raw feature recipe')
    db=ro(source_index)
    try:rows=pd.read_sql_query('SELECT * FROM samples ORDER BY game_order',db)
    finally:db.close()
    if (not np.array_equal(rows.game_order,np.arange(len(rows))) or not rows.source_key.is_unique
            or not rows.feature_key.is_unique or rows.duplicated(['sgf_sha256','target_color']).any()
            or len(rows)!=manifest['samples'] or rows.split.value_counts().to_dict()!=manifest['split_counts']
            or not rows.recipe_sha256.eq(manifest['recipe_sha256']).all()
            or not rows.orientation.eq(recipe['orientation']).all()):
        raise ValueError('Paired identity/recipe/order coverage differs')
    for name in ('bounds.npy','labels.npy','train_indices.npy','holdout_indices.npy'):
        path=metadata/name;pin=receipt['files'][name]
        if path.stat().st_size!=pin['bytes'] or file_sha256(path)!=pin['sha256']:
            raise ValueError('Paired layout metadata SHA differs')
    bounds,labels,training,holdout=(np.load(metadata/name,allow_pickle=False) for name in
        ('bounds.npy','labels.npy','train_indices.npy','holdout_indices.npy'))
    if (bounds.ndim!=1 or bounds.dtype.kind not in 'iu' or len(bounds)!=len(rows)+1 or bounds[0]!=0
            or np.any(np.diff(bounds)<=0) or not np.array_equal(bounds[:-1],rows.start_row)
            or not np.array_equal(bounds[1:],rows.end_row) or not np.array_equal(labels,rows.player_label)
            or not np.array_equal(training,np.flatnonzero(rows.split.eq('gradient_train')))
            or not np.array_equal(holdout,np.flatnonzero(rows.split.eq('diagnostic_holdout')))):
        raise ValueError('Paired bounds, labels or splits differ')
    header=(metadata/'x9_raw_header.bin').read_bytes();stream=io.BytesIO(header)
    version=np.lib.format.read_magic(stream)
    if version!=(1,0):raise ValueError('Unsupported paired bank NPY header')
    shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
    if (shape!=(int(bounds[-1]),768) or dtype!=np.dtype('<f2') or fortran
            or stream.tell()!=len(header) or len(header)+int(bounds[-1])*1536!=receipt['files']['x9_raw.npy']['bytes']):
        raise ValueError('Paired bank header/layout differs')
    raw=pd.read_parquet(catalog).set_index('row_id')
    ids=rows.source_key.str.rsplit(':',n=1).str[-1].astype(np.int64)
    selected=raw.reindex(ids)
    if (not ids.is_unique or not np.array_equal(selected.sgf_sha256.to_numpy(),rows.sgf_sha256.to_numpy())
            or not np.array_equal(selected.color.to_numpy(),rows.target_color.to_numpy())):
        raise ValueError('Paired rows differ from raw catalog SGF/color')
    archive_manifest=json.loads((archive/'manifest.json').read_text(encoding='utf8'))
    pin=archive_manifest['metadata']['game_index.parquet'];archive_index=(archive/pin['path']).resolve()
    archive_index.relative_to(archive)
    if file_sha256(archive_index)!=pin['sha256']:raise ValueError('Historical turn index SHA differs')
    frame=pd.read_parquet(archive_index)
    identity=['rank','game_id','color']
    if frame.duplicated(identity).any():raise ValueError('Ambiguous archived game/color')
    aligned=frame.set_index(identity).reindex(pd.MultiIndex.from_arrays([selected['rank'],selected.game_id,rows.target_color]))
    if (aligned.row.isna().any() or len(aligned)!=len(frame)
            or not np.array_equal(aligned.player_id.to_numpy(),selected.player_id.to_numpy())
            or not np.array_equal(aligned.class_index.to_numpy(),rows.player_label.to_numpy())
            or not np.array_equal(aligned.role.map({'train':'gradient_train','holdout':'diagnostic_holdout'}).to_numpy(),rows.split.to_numpy())
            or not np.array_equal(np.asarray([len(t) for t in aligned.turns]),np.diff(bounds))):
        raise ValueError('Paired archived turns/class/role/identity differs')
    # Preserve the source digest encoding; it is distinct from binary int32 hashes.
    digests=[hashlib.sha256(json.dumps(t.tolist(),separators=(',',':')).encode()).hexdigest() for t in aligned.turns]
    if digests!=rows.ply_sha256.tolist():raise ValueError('Paired original turn digests differ')
    rows['row_id']=ids.to_numpy();rows['color']=rows.target_color
    for name in ('rank','game_id','player_id','sgf_sha256_v11','n_moves','hd','source_file','source_row'):
        rows[name if name!='game_id' else 'raw_game_id']=selected[name].to_numpy()
    rows['turns']=[np.asarray(t,np.int32) for t in aligned.turns]
    rows['archive_row']=aligned.row.to_numpy(np.int64)
    main=ro(features/'index.sqlite');games={};members={};primary=[]
    try:
        for r in rows.itertuples():
            game=main.execute('SELECT * FROM games WHERE sgf_sha256=?',(r.sgf_sha256_v11,)).fetchone()
            if game is None or (game['n_moves'],game['handicap'])!=(r.n_moves,r.hd):
                raise ValueError('Paired raw SGF not bound to primary index')
            gid=game['game_id'];games[gid]=dict(game);primary.append(gid)
            member=main.execute("SELECT * FROM memberships WHERE dataset='training' AND pool='train' AND role='train' AND game_id=? AND color=?",(gid,r.color)).fetchall()
            if len(member)!=1 or member[0]['player_id']!=r.player_id:raise ValueError('Paired training owner differs')
            members[(gid,r.color)]=dict(member[0])
    finally:main.close()
    rows['primary_game_id']=primary
    proofs={str(p):file_sha256(p) for p in [manifest_path,inventory_path,receipt_path,source_index,catalog,archive/'manifest.json',archive_index,
        *[metadata/name for name in ('bounds.npy','labels.npy','train_indices.npy','holdout_indices.npy','x9_raw_header.bin')]]}
    return dict(rows=rows,games=games,members=members,source_proofs=proofs,manifest=manifest,receipt=receipt,header=header,
        summary=dict(views=len(rows),positions=int(bounds[-1]),roles=rows.split.value_counts().to_dict(),
            source_row_identity_checks=len(rows),turn_digest_checks=len(rows),primary_identity_checks=len(rows),
            bank_sha256=manifest['bank_sha256'],bank_bytes=receipt['files']['x9_raw.npy']['bytes'],
            recipe_sha256=manifest['recipe_sha256'],raw_bank_order_preserved=True,
            archive_join='rank, raw game ID, color; archive row order is independent',
            ply_digest_encoding='SHA256(compact JSON integer list)',origin='historical_import',acceptance_eligible=False))
