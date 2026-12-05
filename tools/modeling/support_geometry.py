"""Shared nonlinear support geometry and NumPy gradients (no file access)."""
import math
import numpy as np

FEATURES = [
    "prototype_cosine", "mean_reference_cosine", "maximum_reference_cosine",
    "minimum_reference_cosine", "std_reference_cosine", "top3_reference_cosine_mean",
    "maximum_minus_prototype", "reference_coherence", "log1p_relative_loo_radius_squared",
    "fixed_reference_loo_radius_percentile", "same_color_fraction",
    "same_color_prototype_cosine", "same_color_mean_cosine", "same_color_maximum_cosine",
    "same_color_std_cosine", "same_color_coherence", "same_color_present",
    "same_color_at_least2"]
EPSILON = 1.
LAMBDA = .001


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True).clip(min=1e-12)


def design(z, colors):
    sign = np.where(colors == "B", .5, -.5)
    return np.concatenate((z, z * sign[..., None]), axis=-1)


def geometry(zr, cr, zq, cq):
    r = unit(design(np.asarray(zr, dtype=float), cr))
    q = unit(design(np.asarray(zq, dtype=float), cq))
    c, n, d = r.shape
    cosine = (q @ r.reshape(-1,d).T).reshape(len(q),c,n)
    mean = r.mean(axis=1)
    norm2 = (mean * mean).sum(axis=1)
    proto = q @ unit(mean).T
    average = cosine.mean(axis=2)
    maximum = cosine.max(axis=2)
    qdist2 = np.maximum(1 + norm2[None] - 2 * average, 0)
    rdist2 = np.maximum(1 + norm2[:,None] - 2*np.einsum("cnd,cd->cn",r,mean),0)
    loo = rdist2 * (n/(n-1))**2
    denominator = np.median(loo,axis=1).clip(min=1e-12)
    coherence = (n*n*norm2-n)/(n*(n-1))
    f=np.empty((len(q),c,len(FEATURES)),dtype=np.float32)
    f[:,:,0]=proto
    f[:,:,1]=average
    f[:,:,2]=maximum
    f[:,:,3]=cosine.min(axis=2)
    f[:,:,4]=cosine.std(axis=2)
    f[:,:,5]=np.partition(cosine,n-3,axis=2)[:,:,-3:].mean(axis=2)
    f[:,:,6]=maximum-proto
    f[:,:,7]=coherence[None]
    f[:,:,8]=np.log1p(qdist2/denominator[None])
    f[:,:,9]=(.5+(loo[None]<=qdist2[:,:,None]).sum(axis=2))/(n+1)
    for color in ("B","W"):
        qi=np.flatnonzero(cq==color)
        if len(qi)==0: continue
        mask=cr==color
        count=mask.sum(axis=1)
        count_safe=count.clip(min=1)
        same_sum=(r*mask[:,:,None]).sum(axis=1)
        same_cos=cosine[qi]
        avg=(same_cos*mask[None]).sum(axis=2)/count_safe[None]
        var=np.maximum((same_cos**2*mask[None]).sum(axis=2)/count_safe[None]-avg**2,0)
        high=np.where(mask[None],same_cos,-np.inf).max(axis=2)
        high[:,count==0]=0
        coh=np.zeros(c)
        enough=count>=2
        coh[enough]=((same_sum[enough]**2).sum(axis=1)-count[enough])/(count[enough]*(count[enough]-1))
        f[qi,:,10]=count[None]/n
        f[qi,:,11]=q[qi]@unit(same_sum).T
        f[qi,:,12]=avg
        f[qi,:,13]=high
        f[qi,:,14]=np.sqrt(var)
        f[qi,:,15]=coh[None]
        f[qi,:,16]=(count>0)[None]
        f[qi,:,17]=(count>=2)[None]
    assert np.isfinite(f).all()
    return f


def direct_geometry(zr,cr,zq,cq):
    """One query/candidate, explicit reference deletion and pairwise sums."""
    r=unit(design(np.asarray(zr,dtype=float),cr))
    q=unit(design(np.asarray(zq,dtype=float),np.asarray(cq)))
    n=len(r)
    cos=np.array([math.fsum(float(a)*float(b) for a,b in zip(q,row)) for row in r])
    center=np.array([math.fsum(r[:,j])/n for j in range(r.shape[1])])
    prototype=float(q@unit(center))
    coherence=sum(float(r[i]@r[j]) for i in range(n) for j in range(n) if i!=j)/(n*(n-1))
    qdistance=float(np.sum((q-center)**2))
    loo=np.array([np.sum((r[i]-np.delete(r,i,axis=0).mean(axis=0))**2) for i in range(n)])
    chosen=r[cr==cq]
    sc=cos[cr==cq]
    m=len(chosen)
    scoh=(sum(float(chosen[i]@chosen[j]) for i in range(m) for j in range(m) if i!=j)/(m*(m-1))) if m>1 else 0.
    return np.array([prototype,cos.mean(),cos.max(),cos.min(),cos.std(),
        np.mean(sorted(cos)[-3:]),
        cos.max()-prototype,coherence,np.log1p(qdistance/max(np.median(loo),1e-12)),
        (.5+sum(v<=qdistance for v in loo))/(n+1),m/n,
        float(q@unit(chosen.mean(axis=0))) if m else 0.,
        sc.mean() if m else 0.,sc.max() if m else 0.,sc.std() if m else 0.,scoh,float(m>0),float(m>=2)])


def verify_geometry(zr,cr,zq,cq,f):
    checks=[]
    for qi in sorted(set([0,len(zq)//2,len(zq)-1])):
        for ci in (0,137,599):
            exact=direct_geometry(zr[ci],cr[ci],zq[qi],cq[qi])
            err=float(abs(exact-f[qi,ci]).max())
            assert err<2e-6, (qi,ci,err)
            checks.append(dict(query=qi,candidate=ci,max_abs_error=err))
    return dict(passed=True,independent="explicit pairwise fsum and actual reference deletion",checks=checks)


def initial(d=18,h=16,seed=20261121):
    rng=np.random.default_rng(seed)
    w=rng.uniform(-np.sqrt(6/(d+h)),np.sqrt(6/(d+h)),size=(d,h))
    return np.r_[w.ravel(),np.zeros(h+h+1)]


def unpack(theta,d,h):
    k=d*h
    return theta[:k].reshape(d,h),theta[k:k+h],theta[k+h:k+2*h],theta[-1]


def correction(theta,x,h=16):
    d=x.shape[-1]
    w,b,v,a=unpack(theta,d,h)
    hidden=np.tanh(x@w+b)
    return EPSILON*np.tanh(hidden@v+a)


def loss_gradient(theta,x,base,labels,scale,h=16,regularization=LAMBDA):
    n,c,d=x.shape
    w,b,v,a=unpack(theta,d,h)
    flat=x.reshape(-1,d)
    hidden=np.tanh(flat@w+b)
    output=np.tanh(hidden@v+a)
    delta=EPSILON*output.reshape(n,c)
    logits=scale*(base+delta)
    maxs=logits.max(axis=1,keepdims=True)
    exp=np.exp(logits-maxs)
    denom=exp.sum(axis=1,keepdims=True)
    loss=float(np.mean(maxs[:,0]+np.log(denom[:,0])-logits[np.arange(n),labels]))
    loss+=regularization/2*(float(np.sum(w*w))+float(v@v))
    e=exp/denom
    e[np.arange(n),labels]-=1
    e*=scale/n
    gout=e.ravel()*EPSILON*(1-output**2)
    gv=hidden.T@gout+regularization*v
    ga=gout.sum()
    gh=(gout[:,None]*v[None])*(1-hidden**2)
    gw=flat.T@gh+regularization*w
    gb=gh.sum(axis=0)
    return loss,np.r_[gw.ravel(),gb,gv,ga]


def verify_gradient():
    rng=np.random.default_rng(916)
    d,h=6,4
    x=rng.normal(size=(5,7,d))
    base=rng.normal(size=(5,7))
    labels=np.array([0,2,4,6,1])
    theta=rng.normal(scale=.15,size=d*h+2*h+1)
    _,analytic=loss_gradient(theta,x,base,labels,1.7,h=h)
    numeric=np.zeros_like(theta)
    for j in range(len(theta)):
        plus=theta.copy();minus=theta.copy()
        plus[j]+=1e-6;minus[j]-=1e-6
        numeric[j]=(loss_gradient(plus,x,base,labels,1.7,h=h)[0]-loss_gradient(minus,x,base,labels,1.7,h=h)[0])/2e-6
    maximum=float(np.max(abs(analytic-numeric)))
    relative=float(np.linalg.norm(analytic-numeric)/np.linalg.norm(numeric))
    assert maximum<1e-7 and relative<1e-6
    zero=initial(d,h)
    assert np.array_equal(correction(zero,x,h),np.zeros(base.shape))
    return dict(passed=True,coordinates=len(theta),epsilon=1e-6,max_absolute_error=maximum,
                relative_l2_error=relative,zero_output_identity_exact=True)

