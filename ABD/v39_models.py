"""Fast source-only estimators, calibrated cross-fit teachers, matched controls."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize, minimize_scalar
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score,log_loss
from v36_features import EDGES

CGRID=(.0003,.003,.03,.3)
def loss(y,z):return np.logaddexp(0,z)-y*z

def penalty(m,idx,scale,kind,seed):
    # Measure error in standardized feature coordinates; normalize geometric mean.
    u=m['var'][idx].mean(0)/np.maximum(scale**2,1e-8)
    if kind=='node':
        a=np.zeros(90);np.add.at(a,EDGES[0],u);np.add.at(a,EDGES[1],u);a/=89
        u=(a[EDGES[0]]+a[EDGES[1]])/2
    u=np.clip(u/max(np.median(u),1e-8),.1,10)
    d=np.clip((1+u)/2,.25,5);d/=np.exp(np.log(d).mean())
    if kind=='shuffled':d=d[np.random.default_rng(seed).permutation(len(d))]
    return d

def fit_base(m,y,tr,kind,C,seed):
    f=m['fc'];sc=StandardScaler().fit(f[tr]);d=np.ones(f.shape[1]);
    if kind in ('uwcr','node','shuffled','uwcr_aug'):d=penalty(m,tr,sc.scale_,kind,seed)
    a=sc.transform(f[tr])/np.sqrt(d)
    if kind=='duplicate':a=np.concatenate([a,a],axis=1)/np.sqrt(2)
    yy=y[tr]
    if kind in ('uwcr_aug','l2_aug'):
        w=sc.transform(m['windows'][tr].reshape(-1,f.shape[1]))/np.sqrt(d)
        a=np.concatenate([a,w]); yy=np.r_[yy,np.repeat(yy,3)]
        weights=np.r_[np.full(len(tr),.5),np.full(3*len(tr),.5/3)]
    else:weights=None
    clf=LogisticRegression(C=C,solver='liblinear',max_iter=250,random_state=seed).fit(a,yy,sample_weight=weights)
    return dict(sc=sc,d=d,clf=clf,kind=kind,C=C)

def base_logit(o,x):
    a=o['sc'].transform(x)/np.sqrt(o['d'])
    if o['kind']=='duplicate':a=np.concatenate([a,a],axis=1)/np.sqrt(2)
    return o['clf'].decision_function(a)

def tune_base(m,y,tr,kind,seed,fixture=False):
    i,j=next(StratifiedShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(tr,y[tr]));a,b=tr[i],tr[j]
    records=[]
    for c in (CGRID[:2] if fixture else CGRID):
        o=fit_base(m,y,a,kind,c,seed);z=base_logit(o,m['fc'][b]);records.append((roc_auc_score(y[b],z),-loss(y[b],z).mean(),c))
    c=max(records)[2];return fit_base(m,y,tr,kind,c,seed),records

def fit_aux(m,y,tr,seed,kind='lin'):
    sc=StandardScaler().fit(m[kind][tr]); a=sc.transform(m[kind][tr]);p=PCA(n_components=min(12,len(tr)-2,a.shape[1]),svd_solver='randomized',random_state=seed).fit(a)
    sc2=StandardScaler().fit(p.transform(a));clf=LogisticRegression(C=.03,solver='liblinear',random_state=seed).fit(sc2.transform(p.transform(a)),y[tr])
    return dict(sc=sc,pca=p,sc2=sc2,clf=clf)
def aux_logit(o,x):return o['clf'].decision_function(o['sc2'].transform(o['pca'].transform(o['sc'].transform(x))))

def cti_context(m,tr,base,seed):
    f=m['fc'];a=base['sc'].transform(f[tr]);fp=PCA(n_components=min(16,len(tr)-2,f.shape[1]),svd_solver='randomized',random_state=seed).fit(a)
    ls=StandardScaler().fit(m['lin'][tr]);lp=PCA(n_components=min(12,len(tr)-2,m['lin'].shape[1]),svd_solver='randomized',random_state=seed).fit(ls.transform(m['lin'][tr]));lh=lp.transform(ls.transform(m['lin'][tr]));ls2=StandardScaler().fit(lh)
    return dict(fp=fp,ls=ls,lp=lp,ls2=ls2)
def cti_design(ctx,base,m,ids):
    a=base['sc'].transform(m['fc'][ids]);f=ctx['fp'].transform(a);l=ctx['ls2'].transform(ctx['lp'].transform(ctx['ls'].transform(m['lin'][ids])));return a,f,l

def fit_cti(m,y,tr,base,seed,key='lin',conditional=True,ctx=None):
    x=m[key];sc=StandardScaler().fit(x[tr]);xp=sc.transform(x[tr]);p=PCA(n_components=min(12,len(tr)-2,x.shape[1]),svd_solver='randomized',random_state=seed).fit(xp)
    h=p.transform(xp);ctx=ctx or cti_context(m,tr,base,seed);a,fx,l=cti_design(ctx,base,m,tr)
    higher=key.startswith('high');condition=np.c_[fx,l] if higher else fx
    # Higher-order models have the SAME original linear block in original and surrogate controls.
    r=Ridge(alpha=10.).fit(condition,h) if conditional else None
    if r is not None:h=h-r.predict(condition)
    hs=StandardScaler().fit(h);h=hs.transform(h);design=np.c_[a/np.sqrt(base['d']),l,h] if higher else np.c_[a/np.sqrt(base['d']),h]
    clf=LogisticRegression(C=base['C'],solver='liblinear',max_iter=300,random_state=seed).fit(design,y[tr])
    return dict(base=base,sc=sc,p=p,ctx=ctx,r=r,hs=hs,clf=clf,key=key,higher=higher)
def cti_logit(o,m,ids):
    a,fx,l=cti_design(o['ctx'],o['base'],m,ids);h=o['p'].transform(o['sc'].transform(m[o['key']][ids]));condition=np.c_[fx,l] if o['higher'] else fx
    if o['r'] is not None:h-=o['r'].predict(condition)
    h=o['hs'].transform(h);a=a/np.sqrt(o['base']['d']);design=np.c_[a,l,h] if o['higher'] else np.c_[a,h]
    return o['clf'].decision_function(design)

def cal_fit(z,y):
    # Positive slope, shrink toward identity, fit only source OOF.
    def objective(p):return loss(y,np.exp(p[0])*z+p[1]).mean()+.015*np.sum(p*p)
    opt=minimize(objective,[0.,0.],bounds=[(-3,3),(-3,3)],method='L-BFGS-B');return opt.x

def cal_apply(p,z):return np.exp(p[0])*z+p[1]

def fixed_alpha(z,t,y):
    return float(minimize_scalar(lambda a:loss(y,z+a*(t-z)).mean()+.01*a*a,bounds=(0,1),method='bounded').x)

def meta_features(z,t,q,mode):
    s=np.c_[z,t,t-z,abs(t-z)]
    return np.c_[s,q if mode!='score' else np.zeros_like(q)]

def fit_regret(z,t,q,y,mode='real',ridge=20.,cap=.35):
    h=meta_features(z,t,q,mode);sc=StandardScaler().fit(h);h=sc.transform(h)
    d=loss(y,z)-loss(y,t);r=Ridge(alpha=ridge).fit(h,d)
    a=fixed_alpha(z,t,y)
    # Estimate global shrinkage of subject adjustment from OOF only. Fixed mapping for strict controls.
    return dict(sc=sc,r=r,alpha=a,cap=cap,mode=mode,scale=max(.1,float(np.std(d))))
def regret_pred(o,z,t,q):
    d=o['r'].predict(o['sc'].transform(meta_features(z,t,q,o['mode'])))
    # Positive predicted advantage => monotone larger aux allocation; regularize around alpha.
    a=np.clip(o['alpha']+o['cap']*np.tanh(d/o['scale']),0,1)
    return z+a*(t-z),a,d

def c5_fit(z,t,q,y,seed):
    # Lightweight analogue of C5, not an exact historical TemporalMotif replication.
    import torch
    from v37_models import ScanTemporalGate
    torch.manual_seed(seed);s=StandardScaler().fit(meta_features(z,t,q,'real'));x=torch.tensor(s.transform(meta_features(z,t,q,'real')),dtype=torch.float32)
    net=ScanTemporalGate(x.shape[1]);optim=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.04);a=fixed_alpha(z,t,y)
    za,zb,yy=[torch.tensor(v,dtype=torch.float32) for v in (z,t,y)]
    for _ in range(120):
        optim.zero_grad();p,w=net(za,zb,x,a);l=torch.nn.functional.binary_cross_entropy_with_logits(p,yy)+.07*(w-a).square().mean();l.backward();optim.step()
    return dict(sc=s,net=net,alpha=a)
def c5_pred(o,z,t,q):
    import torch
    with torch.no_grad():
        x=torch.tensor(o['sc'].transform(meta_features(z,t,q,'real')),dtype=torch.float32);p,w=o['net'](torch.tensor(z,dtype=torch.float32),torch.tensor(t,dtype=torch.float32),x,o['alpha']);return p.numpy(),w.numpy()
