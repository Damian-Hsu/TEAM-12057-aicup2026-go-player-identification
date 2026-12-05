"""Reference-only BF slot used by the frozen relation residual heads."""
import numpy as np


def score(sums,lengths,gram,refs,queries):
    rs=sums[refs].sum(1);rn=lengths[refs].sum(1)
    mean=rs.sum(0)/rn.sum()
    within=(gram-rs.T@(rs/rn[:,None]))/(rn.sum()-len(refs))
    means=rs/rn[:,None]-mean
    eigen,basis=np.linalg.eigh(within)
    white=(basis*np.maximum(eigen,eigen.max()*1e-8)**-.5)@basis.T
    eigen,basis=np.linalg.eigh(white@(np.cov(means.T)-within*np.mean(1/rn))@white)
    scale=np.maximum(eigen,1e-6);transform=white@basis
    reference=(means*rn[:,None])@transform
    def evidence(values,mass):
        return .5*(values*values/(1/scale+mass[:,None])-np.log1p(scale*mass[:,None])).sum(1)
    base=evidence(reference,rn)
    count=np.array([lengths[g].sum() for g in queries])
    query=(np.stack([sums[g].sum(0) for g in queries])-count[:,None]*mean)@transform
    result=np.stack([evidence(reference+v,rn+n)-base for v,n in zip(query,count)])
    # The fixed relation-head input slot stores its row-normalized BF in FP32.
    return ((result-result.mean(1,keepdims=True))/result.std(1,keepdims=True).clip(1e-12)).astype(np.float32)
