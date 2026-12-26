"""RIDE-FC, MEHD and independent temporal regularization. No target fitting.
The feature encoder is source-learned; final readout is convex, not a GNN.
"""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression,Ridge,RidgeClassifier
from sklearn.svm import SVC
from v40_features import *

# Each model's tuple: representation, source-site training?, ranking?, uncertainty, H, encoder, temporal
# U: none, diag, joint, rotated. Site IDs only consumed when aware=True.
SPECS={
 'B0_DenseFC_LR':('fc',False,False,'none',False,None,None),
 'B1_DenseFC_Ridge':('fc',False,False,'none',False,None,None),
 'B2_DenseFC_RBF':('fc',False,False,'none',False,None,None),
 'G0_PartialFC':('partial',False,False,'none',False,None,None),
 'G1_LogEuclidean':('log',False,False,'none',False,None,None),
 'G2_TangentFC':('tangent',False,False,'none',False,None,None),
 'G3_MultiGeometry':('multi',False,False,'none',False,None,None),
 'U1_DiagUWCR':('fc',False,False,'diag',False,None,None),
 'U2_JointUWCR':('fc',False,False,'joint',False,None,None),
 'U3_RotatedU':('fc',False,False,'rotated',False,None,None),
 'S0_FixedC003':('fc',False,False,'none',False,None,None),
 'S0_SourceExpertMean':('fc',True,False,'none',False,None,None),
 'S1_SiteBalanced':('fc',True,False,'none',False,None,None),
 'S2_SiteRank':('fc',True,True,'none',False,None,None),
 'S3_MetaContrast':('fc',True,False,'none',False,'aware_plain',None),
 'S5_SPAC_FineStep':('fc',True,False,'none',False,None,None),
 'S6_GroupDRO':('fc',True,False,'none',False,None,None),
 'S4_Heterogeneity':('fc',True,True,'none',True,None,None),
 'S7_ShuffledH':('fc',True,True,'none','shuffled',None,None),
 'M1_U_Rank':('fc',True,True,'joint',False,None,None),
 'M2_U_H_BCE':('fc',True,False,'joint',True,None,None),
 'M3_MEHD':('fc',True,True,'joint',True,None,None),
 'R0_RandomBasis':('fc',False,False,'joint',False,'random',None),
 'R1_PCA_ROIBasis':('fc',False,False,'joint',False,'pca',None),
 'R2_DiseaseBasis':('fc',False,False,'none',False,'plain',None),
 'R3_RIDE_Blind':('fc',False,False,'joint',False,'blind',None),
 'R4_RIDE_Site':('fc',True,True,'joint',True,'aware',None),
 'R5_RIDE_Site_NoH':('fc',True,True,'joint',False,'aware_noH',None),
 'R6_RIDE_Site_NoU':('fc',True,True,'none',True,'aware_noU',None),
 'R11_RIDE_Site_LinearEncoder':('fc',True,True,'joint',True,'aware_linear',None),
 'R7_RIDE_Site_RandomBasis':('fc',True,True,'joint',True,'random',None),
 'C1_IndependentLinear':('fc',False,False,'none',False,None,'lin'),
 'C2_IndependentHigher':('fc',False,False,'none',False,None,'higher'),
 'R13_RIDE_Blind_Neural':('fc',False,False,'joint',False,'blind',None),
 'R14_RandomBasis_Neural':('fc',False,False,'joint',False,'random',None),
 'R15_RIDE_Site_Neural':('fc',True,True,'joint',True,'aware','higher'),
 'R12_RIDE_Blind_RBF':('fc',False,False,'joint',False,'blind',None),
 'R8_RIDE_Blind_CTI':('fc',False,False,'joint',False,'blind','higher'),
 'R9_RIDE_Site_CTI':('fc',True,True,'joint',True,'aware','higher'),
}
def specs(controls):
    s=dict(SPECS)
    for j in range(controls):
        s[f'C3_LinearPerm{j}']=('fc',False,False,'none',False,None,f'linperm{j}')
        s[f'C4_HigherPhase{j}']=('fc',False,False,'none',False,None,f'highphase{j}')
        s[f'C5_HigherPerm{j}']=('fc',False,False,'none',False,None,f'highperm{j}')
        s[f'R10_RIDE_Site_Phase{j}']=('fc',True,True,'joint',True,'aware',f'highphase{j}')
    return s

def fit_pca(x,tr,rank,seed):
    sc=StandardScaler().fit(x[tr]);a=sc.transform(x);p=PCA(n_components=min(rank,len(tr)-2,a.shape[1]),svd_solver='randomized',random_state=seed).fit(a[tr]);return sc,p,p.transform(a).astype('float32')

def crosscov_rows(d,rank=24):
    # d: source standardized within-scan bootstrap deviations in PCA coordinates.
    c=d.T@d/max(1,len(d));v,p=np.linalg.eigh((c+c.T)/2);ii=np.argsort(v)[-rank:];return (np.sqrt(v[ii].clip(0))[:,None]*p[:,ii].T).astype('float32')

class FoldDesign:
    """All learned objects depend on tr only. va never supplies fit statistics."""
    def __init__(self,m,y,s,tr,va,seed=42,rank=8):
        self.m=m;self.y=y;self.s=s;self.tr=np.asarray(tr);self.va=np.asarray(va);self.ids=np.r_[tr,va];self.n=len(tr);self.seed=seed;self.rank=rank;self.cache={};self.scalers={};self.bases={};self.trans={};self.ct={};self.fitids=set(tr)
        self.fcsc,self.pca,self.fcpc=fit_pca(m['fc'],tr,32,seed)
        # Project full FC measurement covariance onto source FC PCA axes. Keep diagonal separately.
        dv=m['boot'][tr]-m['boot'][tr].mean(1,keepdims=True);dv/=self.fcsc.scale_[None,None,:];self.diag=np.mean(dv**2,axis=(0,1))*m['boot'].shape[1]/(m['boot'].shape[1]-1)
        dd=dv.reshape(-1,D)@self.pca.components_.T;self.Urows=crosscov_rows(dd)*np.sqrt(m['boot'].shape[1]/(m['boot'].shape[1]-1));self.Urows=self.Urows@self.pca.components_
        self.Urows/=np.sqrt(max(float(self.diag.mean()),1e-8));self.diag/=max(float(self.diag.mean()),1e-8)
        self.fcpc_all=self.fcpc
    def static(self,rep):
        if rep in self.cache:return self.cache[rep]
        m=self.m;tr=self.tr;ids=self.ids
        if rep=='tangent':
            # arithmetic reference, valid tangent at a source SPD reference; not affine-invariant Karcher mean.
            ref=m['corr'][tr].mean(0);inv=spectral(ref,'invsqrt');a=vec(spectral(inv@m['corr'][ids]@inv,'log'));self.trans['tangent_ref']=inv
        elif rep=='multi':
            a=np.concatenate([self.static('fc'),self.static('partial'),self.static('tangent')],axis=1)/np.sqrt(3);self.cache[rep]=a;return a
        else:a=m[rep][ids]
        sc=StandardScaler().fit(a[:self.n]);self.scalers[rep]=sc;self.cache[rep]=sc.transform(a).astype('float32');return self.cache[rep]
    def encoded(self,mode):
        if mode not in self.bases:
            nonlinear=not mode.endswith('_linear');W=basis(self.m,self.tr,self.y,self.s,mode.removesuffix('_linear'),self.rank,self.seed);a=project(self.m['fc'][self.ids],W,nonlinear);sc=StandardScaler().fit(a[:self.n]);z=sc.transform(a).astype('float32')
            b=project(self.m['boot'][self.tr],W,nonlinear);d=(b-b.mean(1,keepdims=True))/sc.scale_[None,None,:];r=crosscov_rows(d.reshape(-1,d.shape[-1]),rank=16);r*=np.sqrt(self.m['boot'].shape[1]/(self.m['boot'].shape[1]-1));r/=np.sqrt(max(float(np.mean(d*d)),1e-8));self.bases[mode]=(W,sc,z,r)
        return self.bases[mode]
    def temporal(self,key):
        if key in self.ct:return self.ct[key][0]
        tr=self.tr;ids=self.ids;m=self.m;fc=self.fcpc;linear=key.startswith('lin');kind=key if linear else ('high' if key=='higher' else key)
        sc,p,h=fit_pca(m[kind],tr,16,self.seed);ls,lp,l=fit_pca(m['lin'],tr,16,self.seed)
        cond=fc if linear else np.c_[fc,l];r=Ridge(alpha=30.).fit(cond[tr],h[tr]);res=h-r.predict(cond);rs=StandardScaler().fit(res[tr]);z=rs.transform(res[ids])
        if not linear:
            lr=Ridge(alpha=30.).fit(fc[tr],l[tr]);lres=l-lr.predict(fc);lsc=StandardScaler().fit(lres[tr]);z=np.c_[lsc.transform(lres[ids]),z];extra=(ls,lp,lr,lsc)
        else:extra=None
        self.ct[key]=(z.astype('float32'),sc,p,r,rs,extra);return self.ct[key][0]
    def design(self,spec,aux):
        rep,aware,rankloss,u,h,enc,temp=spec;z=self.static(rep);base=z.shape[1];parts=[z];rows=[];diag=np.ones(base,np.float32);ur=None
        if u!='none':
            assert rep=='fc';diag+=.5*np.clip(self.diag,.1,10.)
            if u in ('joint','rotated'):
                ur=self.Urows.copy()
                if u=='rotated':ur=ur[:,np.random.default_rng(self.seed+999).permutation(base)]
        if enc:
            W,sc,zz,rr=self.encoded(enc);scale=aux*np.sqrt(base/zz.shape[1]);parts.append(zz*scale)
        if temp:
            t=self.temporal(temp);parts.append(t*aux*np.sqrt(base/t.shape[1]))
        x=np.concatenate(parts,axis=1).astype('float32');dim=x.shape[1];diag=np.r_[diag,np.ones(dim-base,dtype=np.float32)]
        if ur is not None:
            a=np.zeros((len(ur),dim),np.float32);a[:,:base]=ur*np.sqrt(.5);rows.append(a)
        if enc and u in ('joint','rotated'):
            a=np.zeros((len(rr),dim),np.float32);a[:,base:base+zz.shape[1]]=rr*np.sqrt(.5)*scale;rows.append(a)
        if h and len(np.unique(self.s[self.tr]))>1:
            d=contrast(x[:self.n],self.y[self.tr],self.s[self.tr]);d-=d.mean(0)
            if h=='shuffled':d=d[:,np.random.default_rng(self.seed+771).permutation(dim)]
            rows.append(np.sqrt(.5/len(d))*d)
        # penalty P=diag+L^T L. For row features z=x D^-1/2 (I+Q^TQ)^-1/2.
        x/=np.sqrt(diag);v=np.empty((0,dim),np.float32);coef=np.empty(0,np.float32)
        if rows:
            Q=np.concatenate(rows)/np.sqrt(diag);g=Q@Q.T;e,p=np.linalg.eigh((g+g.T)/2);ok=e>1e-7;v=(p[:,ok].T@Q)/np.sqrt(e[ok,None]);coef=(1/np.sqrt(1+e[ok])-1).astype('float32');x+=(x@v.T*coef)@v
        return x,dict(diag=diag,v=v,coef=coef,rep=rep,encoder=enc,temp=temp,aux=aux)

    def fit_readout(self,name,spec,aux,C,prepared=None):
        x,pen=prepared if prepared is not None else self.design(spec,aux);tr=self.tr;y=self.y[tr];site=self.s[tr];n=len(tr);aware,rankloss=spec[1:3];a=x[:n];b=x[n:]
        if name in ('R13_RIDE_Blind_Neural','R14_RandomBasis_Neural','R15_RIDE_Site_Neural'):
            model,history=fit_neural_readout(a,y,site if aware else None,C,self.seed)
            return model.decision_function(b),dict(model=model,pen=pen,kind='standard',history=history)
        if name=='S5_SPAC_FineStep':
            from v39_spac import direction
            model=LogisticRegression(C=.003,solver='liblinear',intercept_scaling=10,max_iter=250,random_state=self.seed).fit(a,y);w=np.r_[model.coef_[0],model.intercept_[0]];u,_=direction(np.c_[a,np.ones(n)],y,site,w,'consensus');w=w+aux*u;return np.c_[b,np.ones(len(b))]@w,dict(model=model,pen=pen,kind='spac',w=w)
        if name=='B1_DenseFC_Ridge':
            model=RidgeClassifier(alpha=1/C).fit(a,y);return model.decision_function(b),dict(model=model,pen=pen,kind='standard')
        if name in ('B2_DenseFC_RBF','R12_RIDE_Blind_RBF'):
            model=SVC(C=C*100,gamma='scale').fit(a,y);return model.decision_function(b),dict(model=model,pen=pen,kind='standard')
        if not aware:
            model=LogisticRegression(C=C,solver='liblinear',intercept_scaling=10,max_iter=250,random_state=self.seed).fit(a,y);return model.decision_function(b),dict(model=model,pen=pen,kind='standard')
        weights=np.zeros(n,np.float32);groups=np.unique(site)
        for g in groups:
            for c in (0,1):
                ii=(site==g)&(y==c);weights[ii]=n/(2*len(groups)*ii.sum())
        if name=='S0_SourceExpertMean':
            models=[]
            for g in groups:
                ii=site==g;models.append(LogisticRegression(C=C,solver='liblinear',intercept_scaling=10,max_iter=250,random_state=self.seed).fit(a[ii],y[ii],sample_weight=weights[ii]*len(groups)*ii.sum()/n))
            return np.mean([m.decision_function(b) for m in models],axis=0),dict(model=models,pen=pen,kind='ensemble')
        if name=='S6_GroupDRO':
            q=np.ones(len(groups))/len(groups)
            for _ in range(5):
                ww=weights.copy()
                for j,g in enumerate(groups):ww[site==g]*=q[j]*len(groups)
                model=LogisticRegression(C=C,solver='liblinear',intercept_scaling=10,max_iter=250,random_state=self.seed).fit(a,y,sample_weight=ww)
                l=np.logaddexp(0,model.decision_function(a))-y*model.decision_function(a);risk=np.array([np.average(l[site==g],weights=weights[site==g]) for g in groups]);q*=np.exp(np.clip(.5*risk,-3,3));q/=q.sum()
            return model.decision_function(b),dict(model=model,pen=pen,kind='standard',group_weights=q)
        if not rankloss:
            model=LogisticRegression(C=C,solver='liblinear',intercept_scaling=10,max_iter=250,random_state=self.seed).fit(a,y,sample_weight=weights);return model.decision_function(b),dict(model=model,pen=pen,kind='standard')
        # Exact site-balanced objective on sampled within-site pairs; labels used only source training.
        rng=np.random.default_rng(self.seed+600);pairs=[]
        for g in groups:
            pos=np.flatnonzero((site==g)&(y==1));neg=np.flatnonzero((site==g)&(y==0));k=256
            pairs.append(a[rng.choice(pos,k)]-a[rng.choice(neg,k)])
        p=np.concatenate(pairs);X=np.concatenate([np.c_[a,np.full(n,10,np.float32)],np.c_[p,np.zeros(len(p),np.float32)]],axis=0);yy=np.r_[y,np.ones(len(p),int)];ww=np.r_[.5*weights,np.full(len(p),.5*n/len(p))]
        model=LogisticRegression(C=C,solver='liblinear',fit_intercept=False,max_iter=250,random_state=self.seed).fit(X,yy,sample_weight=ww)
        return model.decision_function(np.c_[b,np.full(len(b),10,np.float32)]),dict(model=model,pen=pen,kind='rank')
    def export(self,name,obj):
        # Export fitted preprocessing, compact basis and penalty; no full training/eval arrays.
        p=obj['pen'];rep=p['rep'];e=p['encoder'];t=p['temp'];out=dict(readout=obj,static_scalers={k:v for k,v in self.scalers.items() if k==rep or (rep=='multi' and k in ('fc','partial','tangent'))},tangent_ref=self.trans.get('tangent_ref'))
        if e:out['encoder']=(self.bases[e][0],self.bases[e][1])
        if t:out['temporal']=self.ct[t][1:];out['fcsc']=self.fcsc;out['pca']=self.pca
        return out

def calibrate(z,y):
    z=np.asarray(z,dtype=float);y=np.asarray(y,dtype=float)
    def obj(p):return float(np.mean(np.logaddexp(0,np.exp(p[0])*z+p[1])-y*(np.exp(p[0])*z+p[1]))+.02*np.sum(p*p))
    return minimize(obj,[0.,0.],bounds=[(-3,3),(-3,3)],method='L-BFGS-B').x

def apply_cal(z,p):return expit(np.exp(p[0])*z+p[1])


import torch
from torch import nn
import torch.nn.functional as F
class RIDEReadout(nn.Module):
    """Full FC linear bypass + trainable compact residual MLP. Site never enters forward."""
    def __init__(self,dim):
        super().__init__();self.anchor=nn.Linear(D,1);self.extra=nn.Sequential(nn.Linear(dim-D,24),nn.GELU(),nn.Linear(24,1));nn.init.zeros_(self.extra[-1].weight);nn.init.zeros_(self.extra[-1].bias)
    def forward(self,x):return (self.anchor(x[:,:D])+self.extra(x[:,D:])).squeeze(-1)
    def decision_function(self,x):
        self.eval()
        with torch.inference_mode():return self(torch.as_tensor(x,dtype=torch.float32)).numpy()

def fit_neural_readout(a,y,site,C,seed):
    torch.manual_seed(seed);m=RIDEReadout(a.shape[1]);a=np.asarray(a,dtype=np.float32);n=len(a)
    wt=np.ones(n,dtype=np.float32);pairs=[];rng=np.random.default_rng(seed+601)
    if site is not None:
        groups=np.unique(site)
        for g in groups:
            for c in (0,1):
                ii=(site==g)&(y==c);wt[ii]=n/(2*len(groups)*ii.sum())
            pos=np.flatnonzero((site==g)&(y==1));neg=np.flatnonzero((site==g)&(y==0));pairs.append((rng.choice(pos,128),rng.choice(neg,128)))
    lr=LogisticRegression(C=C,solver='liblinear',intercept_scaling=10,max_iter=250,random_state=seed).fit(a[:,:D],y,sample_weight=wt)
    with torch.no_grad():m.anchor.weight.copy_(torch.as_tensor(lr.coef_,dtype=torch.float32));m.anchor.bias.copy_(torch.as_tensor(lr.intercept_,dtype=torch.float32))
    x=torch.from_numpy(a);yy=torch.tensor(y,dtype=torch.float32);w=torch.tensor(wt);opt=torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=.005);hist=[]
    if pairs:pi=torch.tensor(np.concatenate([p[0] for p in pairs]));ni=torch.tensor(np.concatenate([p[1] for p in pairs]))
    for ep in range(24):
        opt.zero_grad();z=m(x);bce=(F.binary_cross_entropy_with_logits(z,yy,reduction='none')*w).mean();obj=bce
        if pairs:obj=.5*bce+.5*F.softplus(-(z[pi]-z[ni])).mean()
        obj=obj+sum(p.square().sum() for p in m.parameters() if p.ndim>1)/(2*C*n*max(D,1));obj.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();hist.append(dict(step=ep+1,loss=float(obj.detach())))
    m.eval();return m,hist

def predict_preprocessed(bundle,X):
    """Replay any fitted statistical model on individual [N,90,140] BOLD; no target refitting."""
    o=bundle['fit'];p=o['readout']['pen'];rep=p['rep'];f=fc_pearson(X);c=shrink_corr(f);sc=o['static_scalers']
    def st(k):
        if k=='fc':a=f
        elif k=='log':a=vec(spectral(c,'log'))
        elif k=='tangent':
            inv=o['tangent_ref'];a=vec(spectral(inv@c@inv,'log'))
        elif k=='partial':
            pr=spectral(c,'inv');d=np.sqrt(np.diagonal(pr,axis1=1,axis2=2).clip(1e-5));a=np.arctanh(np.clip((-pr/(d[:,:,None]*d[:,None,:]))[:,E[0],E[1]],-.99999,.99999))
        else:raise ValueError(k)
        return sc[k].transform(a).astype('float32')
    base=np.concatenate([st(k) for k in ('fc','partial','tangent')],axis=1)/np.sqrt(3) if rep=='multi' else st(rep);parts=[base];dim=base.shape[1];aux=p['aux']
    if p['encoder']:
        W,s=o['encoder'];v=s.transform(project(f,W,not p['encoder'].endswith('_linear')));parts.append(v*aux*np.sqrt(dim/v.shape[1]))
    key=p['temp']
    if key:
        lin,high=temporal_features(X);fpc=o['pca'].transform(o['fcsc'].transform(f));s,pca,r,rs,extra=o['temporal'];x=lin if key.startswith('lin') else high
        if 'perm' in key:
            seed=4001+int(key.split('perm')[1]);xx=X[:,:,np.random.default_rng(seed).permutation(140)];a,b=temporal_features(xx);x=a if key.startswith('lin') else b
        elif 'phase' in key:
            j=int(key.split('phase')[1]);_,x=temporal_features(phase_surrogate(X,4101+j))
        h=pca.transform(s.transform(x))
        if extra:
            ls,lp,lr,lsc=extra;l=lp.transform(ls.transform(lin));v=rs.transform(h-r.predict(np.c_[fpc,l]));v=np.c_[lsc.transform(l-lr.predict(fpc)),v]
        else:v=rs.transform(h-r.predict(fpc))
        parts.append(v*aux*np.sqrt(dim/v.shape[1]))
    x=np.concatenate(parts,axis=1).astype('float32')/np.sqrt(p['diag']);v=p['v'];coef=p['coef']
    if len(v):x+=(x@v.T*coef)@v
    r=o['readout'];kind=r['kind'];model=r['model']
    if kind=='spac':z=np.c_[x,np.ones(len(x))]@r['w']
    elif kind=='ensemble':z=np.mean([v.decision_function(x) for v in model],axis=0)
    else:z=model.decision_function(np.c_[x,np.full(len(x),10,np.float32)] if kind=='rank' else x)
    return apply_cal(z,bundle['calibration'])
