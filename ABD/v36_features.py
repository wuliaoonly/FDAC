"""Leakage-safe single-scan FC, scan-stability and FC-invariant controls.

No site, group or phenotype appears in feature functions. Inference only uses the
individual scan. All learned standardization / FC estimators reside in train folds.
"""
from __future__ import annotations
import hashlib
import numpy as np

EDGES=np.triu_indices(90,1)

def corr_matrix(a):
    a=np.asarray(a,dtype=np.float64)
    a=a-a.mean(-1,keepdims=True)
    a=a/(np.linalg.norm(a,axis=-1,keepdims=True).clip(min=1e-8))
    return np.clip(a@a.T,-.99999,.99999)

def upper_z(c):return np.arctanh(np.clip(c[EDGES],-.99999,.99999)).astype('float32')

def fc_pearson(x):
    x=np.asarray(x,dtype=np.float32)
    return np.stack([upper_z(corr_matrix(a)) for a in x])

def fc_matrix(x):
    return np.stack([corr_matrix(a) for a in x]).astype('float32')

def fc_windows(x,starts=(0,20,40),width=100):
    # Windows preserve true temporal order, unlike naive random TR subsampling.
    x=np.asarray(x)
    return np.stack([[upper_z(corr_matrix(a[:,i:i+width])) for i in starts] for a in x]).astype('float32')

def feature_quality(x):
    """6 data-derived per-scan quality summaries; no cohort or label fitting."""
    X=np.asarray(x,dtype=np.float64)
    out=[]
    for a in X:
        windows=np.stack([upper_z(corr_matrix(a[:,s:s+100])) for s in (0,20,40)])
        st=windows.std(0)
        split=float(np.corrcoef(windows[0],windows[-1])[0,1])
        ar=float(np.mean(np.sum(a[:,:-1]*a[:,1:],axis=1)/
                         (np.linalg.norm(a[:,:-1],axis=1)*np.linalg.norm(a[:,1:],axis=1)).clip(min=1e-8)))
        ps=np.abs(np.fft.rfft(a,axis=-1))**2
        low=float(ps[:,1:9].sum()/(ps[:,1:].sum()+1e-9))
        out.append([split,float(np.median(st)),float(np.mean(st)),
                    float(np.quantile(st,.9)),ar,low])
    return np.array(out,dtype='float32')

def stable_edge_views(x):
    """Per-scan edge uncertainty under overlapping contiguous 100TR segments.

    Feature vector shrinkage can later be selected using only train-fold labels.
    """
    full=fc_pearson(x)
    win=fc_windows(x)
    sd=win.std(axis=1)
    return full,sd,win.mean(axis=1)

def edge_shrink(full,sd,tau):
    return np.asarray(full,dtype='float32')/(1.+tau*np.asarray(sd,dtype='float32'))

def roi_summary(x):
    c=fc_matrix(x)
    for i in range(len(c)):np.fill_diagonal(c[i],0)
    return np.concatenate([c.mean(-1),np.abs(c).mean(-1)],axis=1).astype('float32')

def scrambled_same_time_permutation(X,seed=202611):
    """Identical 140TR permutation for every ROI: Pearson FC invariant by design."""
    perm=np.random.default_rng(seed).permutation(X.shape[-1])
    return np.ascontiguousarray(X[:,:,perm]),perm

def mild_temporal_view(x,kind):
    """Deterministic 140TR views for inference-only prediction instability.

    Replaces exactly 10TR by linear interpolation between its neighbors.
    These are deliberately mild but still can be distribution shifted.
    """
    x=np.asarray(x,dtype='float32').copy()
    start=(27,64,101)[kind]
    end=start+10
    frac=np.linspace(0,1,12,dtype='float32')[1:-1]
    x[:,:,start:end]=x[:,:,start-1:start]*(1-frac)[None,None,:]+x[:,:,end:end+1]*frac[None,None,:]
    return x

def random_scan_features(x,seed,n=5):
    """Reproducible scan-keyed RANDOM control; not a neural environment estimator."""
    out=[]
    for a in x:
        b=hashlib.sha256(np.ascontiguousarray(a,dtype='<f4').tobytes()+str(seed).encode()).digest()
        out.append(np.random.default_rng(int.from_bytes(b[:8],'little')).normal(size=n))
    return np.asarray(out,dtype='float32')
