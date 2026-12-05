"""Windows-safe ordered DataLoader for a verified Deep50 FP16 mmap."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..modeling.frozen_human_source_bank import FrozenHumanSourceBank
from .deep50_mmap import CACHE, open_cache
from .portability import project_path


def _identity(batch):
    return batch


class MmapGames(Dataset):
    def __init__(self, path, bounds, labels):
        self.path = Path(path)
        self.bounds = np.asarray(bounds)
        self.labels = np.asarray(labels)
        self.array = None

    def __len__(self):
        return len(self.labels)

    def __getstate__(self):
        return dict(self.__dict__,array=None)

    def __getitems__(self, rows):
        if self.array is None:
            self.array = np.load(self.path,mmap_mode='r',allow_pickle=False)
        indices = np.asarray(rows,dtype=np.int64)
        lengths = self.bounds[indices+1]-self.bounds[indices]
        features = np.zeros((len(rows),768,int(lengths.max())),dtype=np.float16)
        for i, (row, size) in enumerate(zip(indices,lengths,strict=True)):
            features[i,:,:size] = self.array[self.bounds[row]:self.bounds[row+1]].T
        mask = np.arange(features.shape[-1])[None,:]<lengths[:,None]
        return tuple(torch.from_numpy(v) for v in (indices,features,mask,self.labels[indices]))

    def close(self):
        if self.array is not None:
            self.array._mmap.close()
            self.array = None


def loader(dataset, schedule, *, workers, pin_memory):
    return DataLoader(dataset,batch_sampler=schedule,num_workers=workers,collate_fn=_identity,
        in_order=True,persistent_workers=bool(workers),prefetch_factor=2 if workers else None,
        multiprocessing_context='spawn' if workers else None,pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(0))


def transfer(batch, normalization, device, mask_mode='masked_fill'):
    rows, data, valid, labels = batch
    x = data.to(device,non_blocking=True).float()
    valid = valid.to(device,non_blocking=True)
    width = valid.shape[-1]
    mask = valid.as_strided((len(valid),1,width),(valid.stride(0),0,valid.stride(1)))
    mean,std = normalization
    x = (x-mean[None,:,None])/std[None,:,None]
    if mask_mode=='masked_fill':
        x = x.masked_fill(~mask,0)
    elif mask_mode=='multiply':
        x = x*mask
    else:
        raise ValueError('Unknown historical normalization mask operation')
    return rows,x,mask,labels.to(device,non_blocking=True)


def training_schedule(bank, config):
    spec = config['inputs']['schedule']
    if spec['mode']!='epoch_permutation':
        raise ValueError('Deep50 loader requires the original epoch-permutation schedule')
    train = bank.layout['training']
    batch = config['training']['batch_size']
    groups = len(train)//batch
    rng = np.random.default_rng(spec['order_seed'])
    return np.stack([rng.permutation(train)[:groups*batch].reshape(groups,batch) for _ in range(spec['epochs'])])


class MmapHumanSourceBank(FrozenHumanSourceBank):
    """Preserve the trainer's canonical input pins while prefetching exact batches."""
    def __init__(self, *args, config, start, stop, workers, **kwargs):
        self.dataset = self.iterator = self.data_loader = None
        super().__init__(*args,**kwargs)
        cache = project_path(CACHE,root=self.root)
        values = open_cache(self,cache)
        values._mmap.close()
        batches = training_schedule(self,config)
        self.schedule = batches.reshape(-1,batches.shape[-1])[start:stop]
        self.cursor = 0
        self.workers = workers
        self.training_rows = set(self.layout['training'])
        self.dataset = MmapGames(cache/'features.npy',self.bounds,self.layout['labels'])

    def batch(self, rows, normalization, device='cpu', mask_mode='masked_fill'):
        rows = np.asarray(rows,dtype=np.int64)
        if any(row in self.training_rows for row in rows):
            if self.cursor>=len(self.schedule) or not np.array_equal(rows,self.schedule[self.cursor]):
                raise ValueError('Trainer requested an out-of-order prefetched batch')
            if self.iterator is None:
                self.data_loader = loader(self.dataset,self.schedule,workers=self.workers,pin_memory=device.startswith('cuda'))
                self.iterator = iter(self.data_loader)
            result = next(self.iterator)
            if not np.array_equal(result[0].numpy(),rows) or not np.array_equal(result[3].numpy(),self.layout['labels'][rows]):
                raise ValueError('Prefetched rows or labels differ from the training schedule')
            self.cursor += 1
        else:
            result = self.dataset.__getitems__(rows)
        _,value,mask,_ = transfer(result,normalization,device,mask_mode)
        return value,mask

    def close(self):
        self.iterator = self.data_loader = None
        if self.dataset is not None:
            self.dataset.close()
        super().close()
