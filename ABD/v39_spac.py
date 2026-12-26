"""SPAC2.0 low-cost linear pilot, source-site specialist gradients only.
No target data used to fit scalers, penalties, update direction or step size.
"""
import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score
from v39_models import fit_base,base_logit,loss

def balanced_weights(y):
    return np.where(y==1,.5/max(1,(y==1).sum()),.5/max(1,(y==0).sum()))

def direction(a,y,sites,w,kind,steps=6):
    unique=np.unique(sites);p=a.shape[1];ds=[]
    # Each specialist starts at shared anchor, trained on class-balanced local risk.
    # Fixed normalized learning rate, same update budget across methods.
    for s in unique:
        ii=sites==s;xx=a[ii];yy=y[ii];ww=balanced_weights(yy);v=w.copy()
        eta=.35/(np.mean(np.sum(xx**2,axis=1))+1e-8)
        for _ in range(steps):v-=eta*(xx.T@(ww*(expit(xx@v)-yy))+.1*(v-w))
        ds.append(v-w)
    D=np.stack(ds);avg=D.mean(0);norm=np.linalg.norm(D,axis=1);cos=(D@D.T)/(norm[:,None]*norm[None,:]+1e-12)
    if kind=='mean':u=avg
    elif kind=='consensus':
        # Coordinate agreement attenuates conflicting updates. Normalize to matched norm.
        agree=np.abs(np.sign(D).mean(0));u=avg*agree
        u*=np.linalg.norm(avg)/(np.linalg.norm(u)+1e-12)
    elif kind=='shared':
        v=w.copy();eta=.35/(np.mean(np.sum(a*a,axis=1))+1e-8)
        for _ in range(steps):
            gs=[]
            for s in unique:
                ii=sites==s;gs.append(a[ii].T@(balanced_weights(y[ii])*(expit(a[ii]@v)-y[ii])))
            v-=eta*(np.mean(gs,axis=0)+.1*(v-w))
        u=v-w
        u*=np.linalg.norm(avg)/(np.linalg.norm(u)+1e-12)
    else:raise ValueError(kind)
    # Common trust-region radius relative to the source anchor. This makes the
    # directional experiment meaningful rather than using vanishing tiny steps.
    # All three update methods receive exactly the same final L2 norm budget.
    radius=.10*max(np.linalg.norm(w[:-1]),1e-6)
    raw_norm=float(np.linalg.norm(u));u=u*(radius/(raw_norm+1e-12)) if raw_norm>1e-12 else u
    return u,dict(sites=unique.tolist(),delta_norm=norm.tolist(),cos=cos.tolist(),raw_direction_norm=raw_norm,trust_radius=float(radius),direction_norm=float(np.linalg.norm(u)))

def spac_fit(m,y,sites,tr,va,C,seed,kind,basekind):
    # True inner leave-one-source-site-out; each inner validation site absent from its anchor and updates.
    assert not set(sites[tr])&set(sites[va])
    assert len(np.unique(sites[tr]))>=3
    def build(ids):
        b=fit_base(m,y,ids,basekind,C,seed);a=np.c_[b['sc'].transform(m['fc'][ids])/np.sqrt(b['d']),np.ones(len(ids))]
        w=np.r_[b['clf'].coef_[0],b['clf'].intercept_[0]];u,diag=direction(a,y[ids],sites[ids],w,kind)
        return b,w,u,diag
    def design(b,ids):return np.c_[b['sc'].transform(m['fc'][ids])/np.sqrt(b['d']),np.ones(len(ids))]
    candidates=(0.,.5,1.,2.,4.);by_alpha={a:[] for a in candidates}
    for held in np.unique(sites[tr]):
        fit=tr[sites[tr]!=held];val=tr[sites[tr]==held];b,w,u,diag=build(fit);xx=design(b,val)
        for alpha in candidates:
            z=xx@(w+alpha*u);by_alpha[alpha].append(dict(site=str(held),auc=float(roc_auc_score(y[val],z)),nll=float(loss(y[val],z).mean())))
    record=[(float(np.mean([r['auc'] for r in v])), -float(np.mean([r['nll'] for r in v])),a) for a,v in by_alpha.items()]
    alpha=max(record)[2];b,w,u,diag=build(tr)
    return design(b,va)@(w+alpha*u),dict(base=b,w=w,u=u,alpha=alpha,source_validation=by_alpha,diagnostics=diag)
