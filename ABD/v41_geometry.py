"""Exploratory multi-geometry controls and compression-order coupling candidate.
No originality claim for CSP, bilinear projection, matrix log, Jensen inequality,
shrinkage, rank loss, or multi-kernel learning. All cohort fitting is source-only.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from v40_features import matrix, vec, spectral, normtrace, shrink_corr, R, D
from v40_models import FoldDesign

# ('family', site_supervised, rank, encoder H, readout H, rank loss, shrink contrasts)
@dataclass(frozen=True)
class Spec:
    family:str
    aware:bool=True
    rank:int=8
    he:float=.6
    hr:float=.5
    ranking:bool=True
    shrink:bool=False
    basis_type:str='disease'
    geo_scale:float=1.
    full:bool=True
    readout:str='linear'
    corrected:bool=False

# Fixed historical parents are handled by the original v40 implementation.
# All new recipes are development hypotheses, including literature-inspired proxies.
NEW={
 'D_NoU_Matched':Spec('old'),
 'D_NoU_OnlyRank':Spec('old',ranking='only'),
 'D_NoU_NoH':Spec('old',he=0,hr=0),
 'D_NoU_Linear':Spec('oldlinear'),
 'D_NoU_NoRank':Spec('old',ranking=False),
 'D_NoU_HEncoderOnly':Spec('old',hr=0),
 'D_NoU_HReadoutOnly':Spec('old',he=0),
 'D_NoU_ShuffledH':Spec('old',basis_type='shuffleH'),
 'D_NoU_Rank4':Spec('old',rank=4),
 'D_NoU_Rank16':Spec('old',rank=16),
 'D_NoU_Rank24':Spec('old',rank=24),
 'D_NoU_Rank32':Spec('old',rank=32),
 'G_LogRBF':Spec('log',False,he=0,hr=0,ranking=False,readout='rbf'),
 'G_DualKernel':Spec('dual',False,he=0,hr=0,ranking=False,readout='multikernel'),
 'G_PowerHalf':Spec('power',False,he=0,hr=0,ranking=False),
 'G_LogDiseaseBlind':Spec('logbasis',False,he=0,hr=0,ranking=False),
 'G_LogDiseaseSite':Spec('logbasis'),
 'G_DualFull':Spec('dual'),
 'G_DualBasis':Spec('mgdc'),
 'G_DualBasis_Blind':Spec('mgdc',False,he=0,hr=0,ranking=False),
 'G_DualBasis_GeoHalf':Spec('mgdc',geo_scale=.5),
 'H_ShrunkContrast':Spec('old',shrink=True),
 'H_MGDC_Shrunk':Spec('mgdc',shrink=True),
 'H_BasisNoiseCorrected':Spec('old',corrected=True),
 'H_MGDC_Corrected':Spec('mgdc',corrected=True),
 'H_MGDC_NoSkip':Spec('mgdc',full=False),
 'H_MGDC_Random':Spec('mgdc',basis_type='random'),
 'K_LogBilinearOnly':Spec('logbasis',False,he=0,hr=0,ranking=False,full=False),
 'K_LogBilinearSite':Spec('logbasis',full=False),
 'K_CSP':Spec('csp',False,he=0,hr=0,ranking=False,full=False),
 'K_CSP_FC':Spec('csp',False,he=0,hr=0,ranking=False),
 'J_OrderPair':Spec('pair'),
 'J_RawGap':Spec('rawgap'),
 'J_GenericNonlinear':Spec('generic'),
 'J_NormalizedGap':Spec('normgap'),
 'J_OffBlockEnergy':Spec('energy'),
 'J_NormalizedGap_Random':Spec('normgap',basis_type='random'),
 'J_NormalizedGap_Blind':Spec('normgap',False,he=0,hr=0,ranking=False),
 'J_NormalizedGap_Shrunk':Spec('normgap',shrink=True),
}

def sym(x):return (x+x.swapaxes(-1,-2))*.5

def site_effects(A,y,s,aware=True,shrink=False):
    """Source-only matrix contrasts; optional method-of-moments EB proxy.
    Entrywise sampling variance estimated across subjects, not temporal bootstrap.
    Equal-site moment estimator is deliberately labelled a heuristic comparator.
    """
    groups=np.unique(s) if aware else np.array(['pooled']);ds=[];vs=[]
    for g in groups:
        idx=(s==g) if aware else np.ones(len(y),bool)
        a=A[idx&(y==1)];b=A[idx&(y==0)];assert len(a)>=2 and len(b)>=2
        ds.append(a.mean(0)-b.mean(0));vs.append(a.var(0,ddof=1)/len(a)+b.var(0,ddof=1)/len(b))
    d=np.stack(ds);v=np.stack(vs);mu=d.mean(0)
    if shrink and len(d)>1:
        tau=np.maximum(d.var(0,ddof=1)-v.mean(0),0.)
        # Small positive floor avoids numerically infinite precision; entrywise shrinkage.
        weight=tau[None]/np.maximum(tau[None]+v,1e-10)
        d=mu+weight*(d-mu);mu=d.mean(0)
    return sym(mu),sym(d)

def learned_basis(A,y,s,spec,seed,orthogonal=True):
    if spec.basis_type=='random':return np.linalg.qr(np.random.default_rng(seed+11).normal(size=(R,spec.rank)))[0].astype('float32')
    mu,ds=site_effects(A,y,s,spec.aware,spec.shrink);h=ds-mu
    H=np.mean(h@h,axis=0) if len(ds)>1 else np.zeros((R,R))
    if spec.corrected and spec.aware and len(ds)>1:
        # Unbiased subject-sampling noise of each site contrast in ROI scatter.
        noise=[]
        for g in np.unique(s):
            v=np.zeros((R,R),float)
            for c in (0,1):
                a=A[(s==g)&(y==c)].astype(float);a-=a.mean(0);v+=np.sum(a@a,axis=0)/(len(a)*(len(a)-1))
            noise.append(v)
        H=sym(H-(1-1/len(ds))*np.mean(noise,axis=0));ev,V=np.linalg.eigh(H);H=(V*np.maximum(ev,0))@V.T
    H=normtrace(H) if np.trace(H)>1e-8 else np.zeros((R,R))
    if spec.basis_type=='shuffleH':
        ix=np.random.default_rng(seed+13).permutation(R);H=H[ix][:,ix]
    e,V=eigh(mu.astype('float64'),np.eye(R)+spec.he*H.astype('float64'))
    W=V[:,np.argsort(np.abs(e))[::-1][:spec.rank]]
    W=(np.linalg.qr(W)[0] if orthogonal else W/np.linalg.norm(W,axis=0,keepdims=True))
    return W.astype('float32')

def order_blocks(C,L,W):
    """W must be Euclidean-orthonormal for Jensen inequality.
    A=log(W'C W); B=W' log(C) W; J=A-B >=0 by operator Jensen.
    J is NOT a new mathematical result. Relative coupling is a candidate feature.
    """
    Q=sym(W.T@C@W);A=spectral(Q,'log');B=sym(W.T@L@W);J=sym(A-B)
    V=spectral(Q,'invsqrt');N=sym(V@J@V)
    CW=C@W;K=sym(CW.swapaxes(-1,-2)@CW-Q@Q)
    return A,B,J,N,K

def prepare_matrices(m):
    # Restore matrix from sqrt(2)-weighted upper triangular log vector.
    i,j=np.triu_indices(R);L=np.zeros_like(m['corr']);v=m['log'].copy();v[:,i!=j]/=np.sqrt(2);L[:,i,j]=v;L[:,j,i]=v
    m['Fmat']=matrix(m['fc']);m['Lmat']=L
    # Matrix power is fixed square root, not a tuned new geometry method.
    val,V=np.linalg.eigh(m['corr']);m['power']=vec((V*np.sqrt(np.maximum(val,1e-5))[:,None,:])@V.swapaxes(-1,-2))
    return m

class GeometryDesign:
    def __init__(self,m,y,s,tr,va,seed):
        self.m=m;self.y=y;self.s=s;self.tr=np.asarray(tr);self.va=np.asarray(va);self.ids=np.r_[tr,va];self.n=len(tr);self.seed=seed;self.static={};self.compact={};self.kernel={}
        assert not set(tr)&set(va)
    def standardize(self,a):
        sc=StandardScaler().fit(a[:self.n]);return sc.transform(a).astype('float32')
    def st(self,k):
        if k not in self.static:self.static[k]=self.standardize(self.m[k][self.ids])
        return self.static[k]
    def blocks(self,sp):
        # Cache only compact representations; large concatenations released after use.
        key=(sp.family,sp.aware,sp.rank,sp.he,sp.shrink,sp.basis_type,sp.corrected)
        if key in self.compact:return self.compact[key]
        m=self.m;tr=self.tr;ids=self.ids;Y=self.y[tr];S=self.s[tr];f=sp.family
        if f in ('log','power','dual'):return []
        if f=='csp':
            C=m['corr'][tr];a=C[Y==1].mean(0);b=C[Y==0].mean(0);e,V=eigh(a.astype('float64'),(a+b).astype('float64'));W=V[:,np.argsort(abs(e-.5))[::-1][:sp.rank]]
            z=np.log(np.diagonal(W.T@m['corr'][ids]@W,axis1=1,axis2=2).clip(1e-6));blocks=[z]
        elif f.startswith('old'):
            W=learned_basis(m['Fmat'][tr],Y,S,sp,self.seed,orthogonal=False);a=vec(W.T@m['Fmat'][ids]@W);g=vec(spectral(W.T@m['corr'][ids]@W,'log'));z=np.c_[a,g];blocks=[z if f=='oldlinear' else np.c_[z,np.tanh(z)**2]]
        elif f=='logbasis':
            W=learned_basis(m['Lmat'][tr],Y,S,sp,self.seed);blocks=[vec(W.T@m['Lmat'][ids]@W)]
        elif f=='mgdc':
            W=learned_basis(m['Fmat'][tr],Y,S,sp,self.seed);V=learned_basis(m['Lmat'][tr],Y,S,sp,self.seed+101);blocks=[vec(W.T@m['Fmat'][ids]@W),vec(V.T@m['Lmat'][ids]@V)]
        else:
            # Shared basis intentionally held fixed across all order/coupling controls.
            W=learned_basis(m['Fmat'][tr],Y,S,sp,self.seed);A,B,J,N,K=order_blocks(m['corr'][ids],m['Lmat'][ids],W)
            blocks=[vec(W.T@m['Fmat'][ids]@W),vec(A),vec(B)]
            if f=='rawgap':blocks.append(vec(J)) # redundant linear span; regularization control
            if f=='generic':blocks.append(vec(np.tanh(B)**2))
            if f=='normgap':blocks.append(vec(N))
            if f=='energy':blocks.append(vec(K))
        b=[self.standardize(a) for a in blocks];self.compact[key]=b;return b
    def design(self,sp,aux):
        f=sp.family
        if f in ('log','logbasis'):base=[self.st('log')]
        elif f=='power':base=[self.st('power')]
        elif f in ('dual','mgdc','pair','rawgap','generic','normgap','energy'):base=[self.st('fc'),self.st('log')*sp.geo_scale]
        else:base=[self.st('fc')]
        # Each full view receives separate fixed scaling; each compact block has its own scale.
        base=[a/np.sqrt(len(base)) for a in base] if sp.full else []
        blocks=self.blocks(sp);parts=base+[a*aux*np.sqrt(D/max(1,a.shape[1]))/np.sqrt(len(blocks)) for a in blocks]
        x=np.concatenate(parts,axis=1).astype('float32');assert np.isfinite(x).all()
        if sp.hr and len(np.unique(self.s[self.tr]))>1:
            yy=self.y[self.tr];ss=self.s[self.tr];d=np.stack([x[:self.n][(ss==g)&(yy==1)].mean(0)-x[:self.n][(ss==g)&(yy==0)].mean(0) for g in np.unique(ss)]);d-=d.mean(0)
            if sp.basis_type=='shuffleH':d=d[:,np.random.default_rng(self.seed+771).permutation(x.shape[1])]
            Q=d*np.sqrt(sp.hr/len(d));e,p=np.linalg.eigh(Q@Q.T);ok=e>1e-7;V=(p[:,ok].T@Q)/np.sqrt(e[ok,None]);x+=(x@V.T*(1/np.sqrt(1+e[ok])-1))@V
        return x
    def score(self,sp,x,C):
        n=self.n;y=self.y[self.tr];a=x[:n];b=x[n:];s=self.s[self.tr]
        if sp.readout=='multikernel':
            if 'dual' not in self.kernel:
                k=[]
                for key in ('fc','log'):
                    u=self.st(key);dist=cdist(u,u[:n],'sqeuclidean')/u.shape[1];k.append(np.exp(-dist))
                self.kernel['dual']=(k[0]+k[1])*.5
            q=self.kernel['dual'];return SVC(C=C*100,kernel='precomputed').fit(q[:n],y).decision_function(q[n:])
        if sp.readout=='rbf':return SVC(C=C*100,gamma='scale').fit(a,y).decision_function(b)
        if not sp.aware:return LogisticRegression(C=C,solver='liblinear',intercept_scaling=10,max_iter=300,random_state=self.seed).fit(a,y).decision_function(b)
        w=np.zeros(n);rng=np.random.default_rng(self.seed+600);pairs=[];groups=np.unique(s)
        for g in groups:
            pos=np.flatnonzero((s==g)&(y==1));neg=np.flatnonzero((s==g)&(y==0));w[pos]=n/(2*len(groups)*len(pos));w[neg]=n/(2*len(groups)*len(neg))
            if sp.ranking:pairs.append(a[rng.choice(pos,256)]-a[rng.choice(neg,256)])
        if not pairs:return LogisticRegression(C=C,solver='liblinear',intercept_scaling=10,max_iter=300,random_state=self.seed).fit(a,y,sample_weight=w).decision_function(b)
        P=np.concatenate(pairs)
        if sp.ranking=='only':
            # Symmetric oriented pairs; intercept recovered only from inner calibration.
            model=LogisticRegression(C=C,solver='liblinear',fit_intercept=False,max_iter=300,random_state=self.seed).fit(np.r_[P,-P],np.r_[np.ones(len(P),int),np.zeros(len(P),int)],sample_weight=np.full(2*len(P),n/(2*len(P))))
            return model.decision_function(b)
        Z=np.r_[np.c_[a,np.full(n,10,np.float32)],np.c_[P,np.zeros(len(P),np.float32)]];Y=np.r_[y,np.ones(len(P),int)];wt=np.r_[.5*w,np.full(len(P),.5*n/len(P))]
        return LogisticRegression(C=C,solver='liblinear',fit_intercept=False,max_iter=300,random_state=self.seed).fit(Z,Y,sample_weight=wt).decision_function(np.c_[b,np.full(len(b),10,np.float32)])
