"""Reference-only opportunity-count regression for the main context matching branch."""
import numpy as np
EDGES=np.array([0,20,50,100,150,220,10000])


def correction(background,spans,ply):
    background=np.asarray(background,np.float64)
    bins=np.searchsorted(EDGES[1:],ply)
    n_bin=np.stack([np.bincount(bins[lo:hi],minlength=6) for lo,hi in spans]).astype(float)
    if background.shape!=n_bin.shape:raise ValueError('Reference background/count bins differ')
    zbin=np.log(n_bin+1);sd=zbin.std(0)
    zbin=np.divide(zbin-zbin.mean(0),sd,out=np.zeros_like(zbin),where=sd>1e-8)
    gbin=np.zeros_like(background)
    for b in range(6):
        v=zbin[:,b];norm=v@v
        if norm>1e-8:gbin[:,b]=(v@(background[:,b]-background[:,b].mean())/norm)*v
    table=gbin+.7*((background-background.mean(0,keepdims=True))-gbin)
    sizes=np.array([hi-lo for lo,hi in spans],float)
    length=np.log(sizes);length=(length-length.mean())/length.std()
    if not np.isfinite(table).all() or not np.isfinite(length).all():raise ValueError('Invalid reference bin correction')
    return table,gbin,length
