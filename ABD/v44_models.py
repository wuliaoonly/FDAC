"""v4.4 rapid pilot: source-only statistical representation learning.
A08 = supervised block-kernel weights (alignment heuristic, not end-to-end MKL).
D16 = fixed source disease graph parameter prior, mathematically feature filtering.
"""
import numpy as np
from sklearn.covariance import oas
from v42_models import (Context, scale, penalty, fit_spectral, design_base, spectral_bank)
from v40_features import vec, D, R, spectral
from v41_geometry import site_effects
from v36_features import EDGES, fc_pearson

MODELS=['Ref01_GenericMatched','Ref02_A04Fixed','A08_DMSK','A08_UniformKernel',
        'A10_OASShrinkage','A11_Precision','D16_DiseaseGraph','D16_RandomGraph','D16_NoGraph',
        'B11_LagSym','B12_LagAnti','B14_LagShuffle','B15_LagAntiShuffle']
PRIMARY=MODELS.copy()
PAIRS={k:['Ref01_GenericMatched','Hist_J_GenericNonlinear','Hist_A04_DiseaseSpectral'] for k in MODELS if k!='Ref01_GenericMatched'}
PAIRS['Ref01_GenericMatched']=['Hist_J_GenericNonlinear','Hist_J_GenericFixedAnchor']
PAIRS['A08_DMSK']+=['A08_UniformKernel','Ref02_A04Fixed']
PAIRS['A08_UniformKernel']+=['Ref02_A04Fixed']
PAIRS['B11_LagSym']+=['B14_LagShuffle'];PAIRS['B12_LagAnti']+=['B15_LagAntiShuffle']
PAIRS['D16_DiseaseGraph']+=['D16_RandomGraph','D16_NoGraph']
C=.0003; AUX=.3; ALPHAS=(-.5,0.,.25,.5,1.)
def aware_of(k):return True

def init_data(m,X):
    spectral_bank(m)
    # Individual OAS correlation estimates; shrinkage is not fit on any cohort.
    corr=[];sh=[]
    for x in X:
        a=x.T.astype(np.float64);a-=a.mean(0);a/=a.std(0).clip(1e-8)
        b,h=oas(a,assume_centered=True);sd=np.sqrt(np.diag(b).clip(1e-8));b=b/sd[:,None]/sd[None,:]
        corr.append(.999*b+.001*np.eye(R));sh.append(h)
    corr=np.asarray(corr,dtype=np.float32);m['oas_log']=vec(spectral(corr,'log'));m['oas_shrinkage']=np.asarray(sh)
    # Fixed rho=.15 precision: isolate the connection estimator rather than combine two changes.
    pr=spectral(m['corr'],'inv');sd=np.sqrt(np.diagonal(pr,axis1=1,axis2=2).clip(1e-8));p=-pr/(sd[:,:,None]*sd[:,None,:]);m['partial']=np.arctanh(np.clip(p[:,EDGES[0],EDGES[1]],-.99999,.99999)).astype('float32')
    # Both lag channels share exact same lag and feature count. Shuffle destroys order, preserves static FC.
    xp=X[:,:,np.random.default_rng(4417).permutation(X.shape[-1])]
    err=float(np.max(np.abs(fc_pearson(xp)-m['fc'])));assert err<3e-4,err
    m['shuffle_fc_error']=err
    def lag(a):
        a=a-a.mean(-1,keepdims=True);a=a/a.std(-1,keepdims=True).clip(1e-8)
        return a[:,:,1:]@a[:,:,:-1].transpose(0,2,1)/(a.shape[-1]-1)
    l=lag(X);q=lag(xp);i,j=EDGES
    m['lag_sym']=((l+l.transpose(0,2,1))/2)[:,i,j].astype('float32')
    m['lag_anti']=((l-l.transpose(0,2,1))/2)[:,i,j].astype('float32')
    m['lag_shuffle_sym']=((q+q.transpose(0,2,1))/2)[:,i,j].astype('float32')
    m['lag_shuffle_anti']=((q-q.transpose(0,2,1))/2)[:,i,j].astype('float32')

def base(ctx):return ctx.base(True)

def readout(ctx,extra,reg=C):
    fd,sp,x=base(ctx);z=np.concatenate([x,*extra],axis=1) if extra else x
    return fd.score(sp,penalty(z,ctx.y[ctx.tr],ctx.s[ctx.tr],ctx.n,sp.hr),reg)

def dmsk(ctx,adaptive):
    # Each block is standardized separately. For a linear kernel, concatenating sqrt(weight)*Z
    # is exactly the primal representation of a nonnegative weighted sum of block kernels.
    W=ctx.W(8,True);P=W@W.T;Q=np.eye(R,dtype=np.float32)-P
    # background in fixed ROI coordinates, cross in W x Q coordinates (same for both candidates).
    groups=[[],[],[]];scores=np.zeros((3,len(ALPHAS)))
    y=ctx.y[ctx.tr];s=ctx.s[ctx.tr]
    for k,a in enumerate(ALPHAS):
        G=ctx.m['spectra'][a][ctx.ids]
        blocks=[vec(W.T@G@W),vec(Q@G@Q),(W.T@G@Q).reshape(len(G),-1)]
        for j,b in enumerate(blocks):
            z=scale(b,ctx.n,1.)
            # Stable label alignment: mean cross-site contrast agreement normalized by block dimension.
            d=np.stack([z[:ctx.n][(s==g)&(y==1)].mean(0)-z[:ctx.n][(s==g)&(y==0)].mean(0) for g in np.unique(s)])
            gram=d@d.T/D;mask=~np.eye(len(d),dtype=bool)
            scores[j,k]=float(gram[mask].mean()) if mask.any() else 0.
            groups[j].append(z)
    weights=np.ones_like(scores)/len(ALPHAS)
    if adaptive:
        # fixed regularization toward uniform; no target or outer model selection.
        t=scores-scores.mean(1,keepdims=True);t=t/(scores.std(1,keepdims=True)+1e-6);p=np.exp(np.clip(t,-10,10));p/=p.sum(1,keepdims=True);weights=.5*weights+.5*p
    # Keep total per-space kernel budget constant. Existing base scales do not change.
    extra=[z*(AUX*np.sqrt(weights[j,k])) for j,group in enumerate(groups) for k,z in enumerate(group)]
    z=readout(ctx,extra)
    return z,dict(C=C,aux=AUX,alphas=list(ALPHAS),weights=weights.tolist(),alignment=scores.tolist(),method='source contrast alignment; fixed 50% uniform shrinkage; weighted linear kernel primal')

def graph(ctx,kind):
    y=ctx.y[ctx.tr];s=ctx.s[ctx.tr];mu,_=site_effects(ctx.m['Fmat'][ctx.tr],y,s,True)
    A=mu.astype('float32');A=(A+A.T)/2;np.fill_diagonal(A,0);A/=max(float(np.linalg.norm(A,2)),1e-8)
    if kind=='D16_RandomGraph':
        ix=np.random.default_rng(ctx.seed+4401).permutation(R);A=A[ix][:,ix]
    if kind=='D16_NoGraph':A=np.eye(R,dtype=np.float32)
    F=ctx.m['Fmat'][ctx.ids];G=(A@F+F@A.T)/2
    # Equivalent to adding a structured penalty/parameter direction to a linear FC readout.
    # NoGraph duplicates F under the same scale (matched capacity and regularization control).
    return readout(ctx,[scale(vec(G),ctx.n,AUX)]),dict(C=C,aux=AUX,graph=kind,operator_norm=float(np.linalg.norm(A,2)),operator_rank=int(np.linalg.matrix_rank(A)),graph_specific='fixed source graph, no neural message passing')

def fit(ctx,k,epochs=1):
    if k=='Ref01_GenericMatched':z=readout(ctx,[]);diag=dict(C=C,aux=0,base='v42 fixed generic blocks, site rank + H')
    elif k=='Ref02_A04Fixed':
        hp=dict(C=C,aux=AUX,alpha=(.25,1.,0.));z=fit_spectral(ctx,'A04_DiseaseSpectral',hp);diag=hp
    elif k.startswith('A08_'):z,diag=dmsk(ctx,k=='A08_DMSK')
    elif k.startswith('D16_'):z,diag=graph(ctx,k)
    elif k in ('A10_OASShrinkage','A11_Precision'):
        key='oas_log' if k.startswith('A10') else 'partial'
        if k.startswith('A10'):
            # Replace only the full log block, keep Pearson and compact blocks identical.
            fd,sp,x=base(ctx);z=x.copy();p=ctx.m['fc'].shape[1];q=ctx.m['log'].shape[1]
            z[:,p:p+q]=fd.standardize(ctx.m[key][ctx.ids])/np.sqrt(2)
            z=fd.score(sp,penalty(z,ctx.y[ctx.tr],ctx.s[ctx.tr],ctx.n,sp.hr),C)
            diag=dict(C=C,feature=key,replaces='full fixed shrinkage log block',source_oas_shrinkage_quantiles=np.quantile(ctx.m['oas_shrinkage'][ctx.tr],[0,.25,.5,.75,1]).tolist())
        else:
            z=readout(ctx,[scale(ctx.m[key][ctx.ids],ctx.n,AUX)]);diag=dict(C=C,aux=AUX,feature=key)
    elif k in ('B11_LagSym','B12_LagAnti','B14_LagShuffle','B15_LagAntiShuffle'):
        # Shuffle controls use the corresponding lag channel; the
        # B14 is symmetric and B15 antisymmetric, matched respectively to B11 and B12.
        key={'B11_LagSym':'lag_sym','B12_LagAnti':'lag_anti','B14_LagShuffle':'lag_shuffle_sym','B15_LagAntiShuffle':'lag_shuffle_anti'}[k]
        z=readout(ctx,[scale(ctx.m[key][ctx.ids],ctx.n,AUX)]);diag=dict(C=C,aux=AUX,feature=key,lag_frames=1,shuffle_fc_max_error=ctx.m['shuffle_fc_error'])
    else:raise KeyError(k)
    assert z.shape==(len(ctx.va),) and np.isfinite(z).all(),k
    return z,diag
