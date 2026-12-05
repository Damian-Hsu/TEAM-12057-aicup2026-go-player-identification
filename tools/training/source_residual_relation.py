"""Build source residual pair features with the newly trained auxiliary relation model."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.index import file_sha256
from ..modeling.relation import HSv2, autocast_context, compare_pair_features, load_normalizer
from ..storage import require_capacity
from .acceptance import validate_record
from .asset_registries import FROZEN_POLICY, candidate_records
from .portability import project_path
from .source_residual_bayes import OUTPUT as BAYES, rebuild as rebuild_bayes, source_panel
from .source_quality_workflow import EXTRACTOR

OUTPUT = Path('_features/recovery/source_residual_relation')
DEPENDENCIES = ('relation_auxiliary', 'relation_auxiliary_normalizer')


def packed_moves(reader, rows, fields, part):
    lengths = np.asarray([rows[i]['n_rows'] for i in part])
    valid = np.arange(lengths.max())[None] < lengths[:, None]
    features = np.zeros((*valid.shape, 768), np.float16)
    turns = np.zeros(valid.shape, np.int64)
    colours = np.array([rows[i]['color']=='W' for i in part], np.int64)
    views = [(rows[i]['game_id'], rows[i]['color']) for i in part]
    blocks = reader.get(views, ['board_mean384', 'played384'])
    for j,(i, size, block) in enumerate(zip(part, lengths, blocks, strict=True)):
        ply = np.asarray(block['turns'], dtype='<i4')
        if len(ply)!=size or hashlib.sha256(ply.tobytes()).hexdigest()!=fields[i]['own_turns_sha256']:
            raise ValueError('Relation residual source own-turn order differs')
        for key, target in (('board_mean384', slice(0,384)), ('played384', slice(384,768))):
            values = block[key]
            if values.dtype!=np.float16 or values.shape!=(size,384):
                raise ValueError('Relation residual source requires raw FP16 384D blocks')
            features[j,:size,target] = values
        turns[j,:size] = ply
    return features,turns,valid,colours


@torch.inference_mode()
def score_panel(model, normalizer, reader, rows, fields, refs, queries, *, device, precision):
    sizes = np.array([len(q) for q in queries])
    descriptors = []
    scores = np.empty((len(queries),len(refs)),np.float32)
    hidden = np.empty((*scores.shape,256),np.float32)
    mu,sd = normalizer
    with autocast_context(device,precision):
        # The source replay uses balanced outer chunks of 125, unlike official chunks of 128.
        for part in np.array_split(np.arange(len(rows)),(len(rows)+127)//128):
            features,turns,mask,colours = [torch.from_numpy(x).to(device) for x in packed_moves(reader,rows,fields,part)]
            values = (features.float()-mu)/sd
            values.masked_fill_(~mask[...,None],0)
            descriptors.append(model.compress_games(values,turns,mask,colours))
        descriptors = torch.cat(descriptors)
        slots = torch.from_numpy(refs).to(device)
        references = torch.cat([model.encode_side(descriptors,part,1) for part in slots.split(64)])
        for depth in np.unique(sizes):
            selected = np.flatnonzero(sizes==depth)
            slots = torch.from_numpy(np.stack([queries[i] for i in selected])).to(device)
            query = model.encode_side(descriptors,slots,0)
            raw,features = compare_pair_features(model,query,references)
            scores[selected] = raw.cpu().numpy()
            hidden[selected] = features.cpu().numpy()
    if not np.isfinite(scores).all() or not np.isfinite(hidden).all():
        raise ValueError('Nonfinite relation source outputs')
    return scores,hidden


def preflight(root=PROJECT_ROOT):
    records = candidate_records(FROZEN_POLICY,root=root)
    return dict(missing=[name for name in DEPENDENCIES if name not in records],device='cuda',precision='bf16',
        feature_width=256,source_panel_views=3750,ready=all(name in records for name in DEPENDENCIES))


def rebuild(root=PROJECT_ROOT):
    root = Path(root).resolve()
    missing = preflight(root)['missing']
    if missing:
        raise FileNotFoundError('Publish the newly rebuilt relation inputs first: '+', '.join(missing))
    records = candidate_records(FROZEN_POLICY,root=root)
    for name in DEPENDENCIES:
        validate_record(name,records[name],root=root,data_policy=FROZEN_POLICY)
    model_file,norm_file = [project_path(records[name]['path'],root=root) for name in DEPENDENCIES]
    evidence,rows,fields,candidates,refs,queries = source_panel(root)
    out = project_path(OUTPUT,root=root,must_exist=False)
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out)+'.lock',timeout=0):
        if out.exists():
            raise FileExistsError(out)
        require_capacity(root/'_features',272*2**20,reserve_gib=12,margin_gib=1)
        bayes = root/BAYES
        if not bayes.exists():
            rebuild_bayes(root)
        receipt = json.loads((bayes/'receipt.json').read_bytes())
        axes = bayes/'source_bayes.npz'
        if evidence!=receipt['source'] or file_sha256(axes)!=receipt['output_sha256']:
            raise ValueError('Source BF1 and relation feature provenance differ')
        device = torch.device('cuda:0')
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.55,device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        config = json.loads(project_path('models/training/relation_auxiliary.json',root=root).read_bytes())
        model = HSv2(**config['model'])
        model.load_state_dict(torch.load(model_file,map_location='cpu',weights_only=True)['ema'],strict=True)
        model.to(device).eval().requires_grad_(False)
        normalizer = load_normalizer(norm_file,device)
        with closing(FeatureReader(EXTRACTOR,root/'_features',read_only=True,mmap_stored=True)) as reader:
            scores,hidden = score_panel(model,normalizer,reader,rows,fields,refs,queries,device=device,precision='bf16')
        pending = out.with_suffix('.pending')
        pending.mkdir()
        for name,values in (('native_scores.npy',scores),('pair_features.npy',hidden)):
            with (pending/name).open('xb') as handle:
                np.save(handle,values,allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
        code = ('tools/training/source_residual_relation.py','tools/modeling/relation.py')
        report = dict(schema='source-residual-relation.v1',source=evidence,bayes_sha256=receipt['output_sha256'],
            dependencies={name:records[name] for name in DEPENDENCIES},device=torch.cuda.get_device_name(device),
            forward_precision='bf16',stored_precision='float32',pairs=[len(queries),len(candidates),256],
            torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            cudnn_benchmark=torch.backends.cudnn.benchmark,torch_threads=torch.get_num_threads(),memory_fraction=.55,
            source_code_sha256={p:file_sha256(root/p) for p in code},
            outputs={p.name:file_sha256(p) for p in pending.iterdir()},historical_checkpoints_loaded=False)
        with (pending/'receipt.json').open('x',encoding='utf8') as handle:
            json.dump(report,handle,indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        pending.rename(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    print(rebuild() if args.execute else json.dumps(preflight(),indent=2))


if __name__=='__main__':
    main()
