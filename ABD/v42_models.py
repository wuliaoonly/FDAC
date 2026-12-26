"""DASC v4.2 development hypotheses, BOLD-only prediction. Source fold fitting only."""
import numpy as np
from dataclasses import replace
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from v40_features import D, R, vec, spectral
from v41_geometry import GeometryDesign, Spec, NEW, learned_basis, order_blocks
from v39_features import phase_surrogate
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
import torch.nn.functional as F
from joint_fdsyn_core import raw_pearson,topk_symmetric

BASE=Spec('generic')
ANCHOR_C=.003
ANCHOR_AUX=.6

def spectral_bank(m):
    ev,u=np.linalg.eigh(m['corr']);ev=ev.clip(1e-5)
    m['spectra']={}
    for a in [-.5,0.,.25,.5,1.]:
        v=np.log(ev) if a==0 else (ev**a-1)/a
        m['spectra'][a]=((u*v[:,None,:])@u.swapaxes(-1,-2)).astype('float32')

def scale(a,n,factor=1.):
    z=StandardScaler().fit(a[:n]).transform(a).astype('float32')
    return z*factor*np.sqrt(D/z.shape[1])

def basis_for(m,y,s,tr,seed,rank=8,aware=True,random=False):
    return learned_basis(m['Fmat'][tr],y[tr],s[tr],Spec('generic',aware=aware,rank=rank,he=.6 if aware else 0,basis_type='random' if random else 'disease'),seed)

def design_base(m,y,s,tr,va,seed,aware=True):
    # Fixed block scales: adding a block does not change previous feature scales.
    fd=GeometryDesign(m,y,s,tr,va,seed);sp=replace(BASE,aware=aware,he=.6 if aware else 0,hr=.5 if aware else 0,ranking=aware)
    x=np.concatenate([fd.st('fc')/np.sqrt(2),fd.st('log')/np.sqrt(2)]+[b*ANCHOR_AUX*np.sqrt(D/b.shape[1])/2 for b in fd.blocks(sp)],1).astype('float32')
    return fd,sp,x

def penalty(x,y,s,n,hr=.5):
    if not hr or len(np.unique(s))<2:return x
    a=x[:n];d=np.stack([a[(s==g)&(y==1)].mean(0)-a[(s==g)&(y==0)].mean(0) for g in np.unique(s)]);d-=d.mean(0);q=d*np.sqrt(hr/len(d));e,p=np.linalg.eigh(q@q.T);ok=e>1e-7
    if not ok.any():return x
    V=(p[:,ok].T@q)/np.sqrt(e[ok,None]);return (x+(x@V.T*(1/np.sqrt(1+e[ok])-1))@V).astype('float32')

def anchor(m,y,s,tr,va,seed,aware=True):
    fd,sp,x=design_base(m,y,s,tr,va,seed,aware)
    return fd.score(sp,penalty(x,y[tr],s[tr],len(tr),sp.hr),ANCHOR_C)

def crossfit_anchor(m,y,s,tr,seed,aware=True):
    # Each source training score is out-of-fold; entire site held out if possible.
    tr=np.asarray(tr);sites=np.unique(s[tr]);z=np.zeros(len(tr));seen=np.zeros(len(tr),int)
    if len(sites)>1:
        splits=[(np.flatnonzero(s[tr]!=g),np.flatnonzero(s[tr]==g)) for g in sites]
    else:
        splits=list(StratifiedKFold(min(3,int(np.bincount(y[tr]).min())),shuffle=True,random_state=seed+81).split(tr,y[tr]))
    for a,b in splits:
        z[b]=anchor(m,y,s,tr[a],tr[b],seed,aware);seen[b]+=1
    assert (seen==1).all() and np.isfinite(z).all()
    return z

def anchor_cached(ctx,aware=True):
    k=('anchor',aware)
    if k not in ctx.cache:
        ctx.cache[k]=(crossfit_anchor(ctx.m,ctx.y,ctx.s,ctx.tr,ctx.seed,aware),anchor(ctx.m,ctx.y,ctx.s,ctx.tr,ctx.va,ctx.seed,aware))
    return ctx.cache[k]

class Context:
    def __init__(self,X,m,y,s,tr,va,seed,device='cpu'):
        self.X=X;self.m=m;self.y=y;self.s=s;self.tr=np.asarray(tr);self.va=np.asarray(va);self.ids=np.r_[tr,va];self.n=len(tr);self.seed=seed;self.cache={};self.device=device
        assert not set(tr)&set(va)
    def base(self,aware=True):
        if ('base',aware) not in self.cache:self.cache[('base',aware)]=design_base(self.m,self.y,self.s,self.tr,self.va,self.seed,aware)
        return self.cache[('base',aware)]
    def W(self,r=8,aware=True,random=False):
        return basis_for(self.m,self.y,self.s,self.tr,self.seed,r,aware,random)

# A: discrete, supervised source-selected spectral function for each block. Signed transformed matrices are features, not SPD claims.
SPECTRAL_CHOICES=[(-.5,.25,.5),(.25,1.,0.),(0.,.5,-.5),(.5,0.,1.)]
UNIFORM_CHOICES=[(a,a,a) for a in [-.5,0.,.25,.5,1.]]

def spectral_parts(ctx,alphas,aware=True,random=False):
    key=('spectral_parts',tuple(alphas),aware,random)
    if key in ctx.cache:return ctx.cache[key]
    W=ctx.W(8,aware,random);P=W@W.T;Q=np.eye(R,dtype=np.float32)-P
    d,b,c=[ctx.m['spectra'][a][ctx.ids] for a in alphas]
    # All three pieces are separately standardized. Cross block uses a symmetric matrix in fixed ROI coordinates.
    small=vec(W.T@d@W);bg=vec(Q@b@Q);cross=P@c@Q;cross=vec(cross+cross.swapaxes(-1,-2))
    ctx.cache[key]=[small,bg,cross];return ctx.cache[key]

def fit_spectral(ctx,kind,hp):
    aware=kind!='A04_Blind';fd,sp,x=ctx.base(aware)
    C,aux,alpha=hp['C'],hp['aux'],tuple(hp['alpha'])
    if kind=='A_BaseMatched':parts=[]
    elif kind=='A01_UniformFull':parts=[vec(ctx.m['spectra'][alpha[0]][ctx.ids])]
    else:parts=spectral_parts(ctx,alpha,aware,kind=='A04_RandomBasis')
    z=np.concatenate([x]+[scale(a,ctx.n,aux) for a in parts],1)
    return fd.score(sp,penalty(z,ctx.y[ctx.tr],ctx.s[ctx.tr],ctx.n,sp.hr),C)

# B: third-order symmetric tensor; raw centers, no subject-label inputs.
def third(X,W):
    z=W.T@X;z=z-z.mean(-1,keepdims=True);r=z.shape[1]
    idx=np.array([(a,b,c) for a in range(r) for b in range(a,r) for c in range(b,r)])
    return (z[:,idx[:,0]]*z[:,idx[:,1]]*z[:,idx[:,2]]).mean(-1).astype('float32')

def weights(y,s,aware):
    w=np.ones(len(y),float)
    if aware:
        for g in np.unique(s):
            for c in [0,1]:
                k=(s==g)&(y==c);w[k]=len(y)/(2*len(np.unique(s))*k.sum())
    return w

def offset_fit(a,b,y,s,off,off_test,reg,aware):
    w=weights(y,s,aware);n,p=a.shape;a=a.astype(float);b=b.astype(float)
    def fun(t):
        z=off+a@t[:-1]+t[-1];loss=np.mean(w*(np.logaddexp(0,z)-y*z))+reg*np.dot(t[:-1],t[:-1])/2
        r=w*(expit(z)-y)/n
        return loss,np.r_[a.T@r+reg*t[:-1],r.sum()]
    opt=minimize(fun,np.zeros(p+1),jac=True,method='L-BFGS-B',options={'maxiter':150});assert np.isfinite(opt.x).all()
    return off_test+b@opt.x[:-1]+opt.x[-1]

def fit_hoc(ctx,kind,hp):
    aware=kind!='B03_Blind';r=hp['rank'];W=ctx.W(r,aware,kind=='B04_Random');X=ctx.X[ctx.ids];off,ot=anchor_cached(ctx,aware)
    if kind=='B05_Phase':
        X=phase_surrogate(X,ctx.seed+701)
        from v36_features import fc_pearson
        assert np.max(abs(fc_pearson(X)-ctx.m['fc'][ctx.ids]))<3e-4
    if kind=='B06_SecondNonlinear':
        A=vec(W.T@ctx.m['corr'][ctx.ids]@W);d=r*(r+1)*(r+2)//6
        terms=[A**2,np.tanh(A)**3];pairs=np.triu_indices(A.shape[1],1);terms.append(A[:,pairs[0]]*A[:,pairs[1]]);z=np.concatenate(terms,1)[:,:d]
    else:z=third(X,W)
    if kind in ('B03_HOCResidual','B03_ShuffleCheck'):
        p=np.random.default_rng(ctx.seed).permutation(X.shape[-1]);q=third(X[:,:,p],W);assert np.max(abs(q-z))<2e-5
    z=StandardScaler().fit(z[:ctx.n]).transform(z)
    return offset_fit(z[:ctx.n],z[ctx.n:],ctx.y[ctx.tr],ctx.s[ctx.tr],off,ot,hp['reg'],aware)

# C: optimize mean standardized site margin with shrinkage, dispersion and ridge.
def fit_margin(ctx,kind,hp):
    fd,sp,x=ctx.base(True);n=ctx.n;Y=ctx.y[ctx.tr];S=ctx.s[ctx.tr]
    x=penalty(x,Y,S,n,sp.hr);a=x[:n].astype(np.float64);b=x[n:].astype(np.float64)
    if kind=='C00_BalancedBCE':return fd.score(replace(sp,ranking=False),x,hp['C'])
    if kind=='C00_MatchedRank':return fd.score(sp,x,hp['C'])
    reg=1/(hp['C']*n);w=weights(Y,S,True);groups=np.unique(S);M=[];V=[];center=[]
    for g in groups:
        p=a[(S==g)&(Y==1)];q=a[(S==g)&(Y==0)];M.append(p.mean(0)-q.mean(0));V.append(p.var(0,ddof=1)+q.var(0,ddof=1));center.append((p-p.mean(0),q-q.mean(0)))
    M=np.stack(M);V=np.stack(V);init=LogisticRegression(C=hp['C'],solver='liblinear',max_iter=300,intercept_scaling=10).fit(a,Y,sample_weight=w)
    rng=np.random.default_rng(ctx.seed+111);pairs=[]
    if kind=='C02_RobustRank':
        for g in groups:
            p=a[(S==g)&(Y==1)];q=a[(S==g)&(Y==0)];pairs.append(p[rng.integers(len(p),size=128)]-q[rng.integers(len(q),size=128)])
    def fun(t):
        v=t[:-1];z=a@v+t[-1];l=np.mean(w*(np.logaddexp(0,z)-Y*z));res=w*(expit(z)-Y)/n;grad=a.T@res;g0=res.sum()
        if kind=='C02_RobustRank':
            risk=np.array([np.logaddexp(0,-p@v).mean() for p in pairs]);tau=.2;u=np.exp((risk-risk.max())/tau);u/=u.sum();obj=risk.max()+tau*np.log(np.exp((risk-risk.max())/tau).mean());g=sum(ww*(p.T@(-expit(-p@v)))/len(p) for ww,p in zip(u,pairs))
        else:
            var=[];dv=[]
            for k,(p,q) in enumerate(center):
                pp=p@v;qq=q@v
                var.append(.5*(pp@pp/(len(p)-1)+qq@qq/(len(q)-1))+.5*np.dot(V[k],v*v)+1e-4)
                dv.append((p.T@pp/(len(p)-1)+q.T@qq/(len(q)-1))+V[k]*v)
            var=np.array(var);dv=np.stack(dv);m=M@v;q=m/np.sqrt(var);dq=M/np.sqrt(var[:,None])-.5*m[:,None]*dv/var[:,None]**1.5
            diff=q-q.mean();sd=np.sqrt(np.mean(diff**2)+1e-6);lam=hp['robust'];obj=-q.mean()+lam*sd;g=-dq.mean(0)+lam*np.mean(diff[:,None]*dq,axis=0)/sd
        return .5*l+.5*obj+.5*reg*np.dot(v,v),np.r_[.5*grad+.5*g+reg*v,.5*g0]
    opt=minimize(fun,np.r_[init.coef_.ravel(),init.intercept_],jac=True,method='L-BFGS-B',options={'maxiter':100,'ftol':1e-7});assert np.isfinite(opt.x).all()
    return b@opt.x[:-1]+opt.x[-1]

class Syn(nn.Module):
    """FDSyn-inspired BGTE + SGT: framewise GRU, continuous signed edge gating, disease readout.
    Not the official architecture. All per-subject operators, no batch normalization.
    """
    def __init__(self,W,kind,seed,hidden=16):
        super().__init__();self.kind=kind;self.r=W.shape[1];self.register_buffer('W',torch.tensor(W));self.register_buffer('roi_perm',torch.tensor(np.random.default_rng(seed+44).permutation(90)));self.register_buffer('time_perm',torch.tensor(np.random.default_rng(seed+45).permutation(140)));self.register_buffer('random_W',torch.tensor(np.linalg.qr(np.random.default_rng(seed+46).normal(size=W.shape))[0].astype('float32')))
        self.gru=nn.GRU(90,16,batch_first=True,bidirectional=True);self.frames=nn.Linear(32,90);self.cond=nn.Linear(32,self.r);self.node=nn.Linear(92,hidden);self.q=nn.Linear(hidden,hidden);self.k=nn.Linear(hidden,hidden);self.v=nn.Linear(hidden,hidden);self.edge=nn.Linear(3+self.r,2);self.update=nn.Linear(hidden,hidden);self.norm=nn.LayerNorm(hidden);self.drop=nn.Dropout(.1)
        self.res=nn.Sequential(nn.Linear(2*self.r*hidden+(5+self.r)*self.r*(self.r+1)//2,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,1));nn.init.normal_(self.res[-1].weight,std=.005);nn.init.zeros_(self.res[-1].bias)
        self.register_buffer('tri',torch.triu_indices(self.r,self.r));self.gamma=nn.Parameter(torch.tensor(.1))
    def forward(self,x,static):
        # static [B,3,90,90] fixed Pearson/log/sqrt, no cohort statistics.
        B,N,T=x.shape;h,_=self.gru(x.transpose(1,2));frames=self.frames(h).transpose(1,2);node=torch.cat([static[:,0],frames.mean(-1,keepdim=True),frames.amax(-1,keepdim=True)],-1);h0=F.gelu(self.node(node));
        Wc=self.random_W if self.kind=='D08_RandomMode' else self.W
        if self.kind in ('D06_DynamicThird','D07_DynamicShuffle'):
            if self.kind=='D07_DynamicShuffle':h,_=self.gru(x[:,:,self.time_perm].transpose(1,2));g=self.cond(h).transpose(1,2)[:,:,torch.argsort(self.time_perm)]
            else:g=self.cond(h).transpose(1,2)
            g=torch.tanh(g)
        else:g=Wc.T@x
        g=g-g.mean(-1,keepdim=True);g=g/(g.square().mean(-1,keepdim=True)+1e-5).sqrt();xc=x-x.mean(-1,keepdim=True)
        M=torch.einsum('bit,bkt,bjt->bkij',xc,g,xc)/T
        if self.kind in ('D01_BinaryMask','D03_SignedFC','D04_Spectral'):M=torch.zeros_like(M)
        st=static
        if self.kind in ('D01_BinaryMask','D03_SignedFC'):st=torch.cat([static[:,:1],torch.zeros_like(static[:,1:])],1)
        E=torch.cat([st,M],1);eye=torch.eye(N,device=x.device,dtype=torch.bool)[None,None];E=E.masked_fill(eye,0);E=E/(E.square().mean((-1,-2),keepdim=True)+1e-5).sqrt();E=E.clamp(-5,5)
        # Readout identical input for graph and same-information non-graph comparator.
        edge_proj=self.W.T@E@self.W;learned_edge=self.edge(E.permute(0,2,3,1)).permute(0,3,1,2);learned_edge=learned_edge.masked_fill(eye,0);edge_proj=torch.cat([edge_proj,self.W.T@learned_edge@self.W],1);zedge=edge_proj[...,self.tri[0],self.tri[1]].flatten(1)
        if self.kind=='D09_PermutedEdge':E=E[:,:,self.roi_perm][:,:,:,self.roi_perm]
        q=self.q(h0);k=self.k(h0);v=self.v(h0);scores=q@k.transpose(-1,-2)/np.sqrt(q.shape[-1]);e=self.edge(E.permute(0,2,3,1));
        if self.kind=='D01_BinaryMask':
            scores=scores.masked_fill(~topk_symmetric(static[:,0],20),-1e6);msg=torch.softmax(scores,-1)@v
        else:
            scores=(scores+e[...,0]).masked_fill(eye[:,0],-1e6);msg=(torch.softmax(scores,-1)*torch.tanh(e[...,1]))@v
        if self.kind=='D02_NoMP':delta=torch.zeros_like(h0) # no propagation, same edge readout
        elif self.kind=='D10_EdgeMLP':delta=self.gamma*self.norm(self.update(v)) # same edge statistics, no messages
        else:delta=self.gamma*self.norm(self.update(msg))
        return self.res(self.drop(torch.cat([(self.W.T@h0).flatten(1),(self.W.T@delta).flatten(1),zedge],1))).squeeze(-1)

def fit_graph(ctx,kind,hp):
    aware=kind!='D05_Blind';off,ot=anchor_cached(ctx,aware);W=ctx.W(hp['rank'],aware);dev=ctx.device;torch.manual_seed(ctx.seed);np.random.seed(ctx.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(ctx.seed)
    model=Syn(W,kind,ctx.seed).to(dev);opt=torch.optim.AdamW(model.parameters(),lr=hp['lr'],weight_decay=.01)
    X=torch.from_numpy(ctx.X[ctx.ids]);corr=torch.from_numpy(ctx.m['corr'][ctx.ids]);L=torch.from_numpy(ctx.m['Lmat'][ctx.ids]);P=torch.from_numpy(ctx.m['spectra'][.5][ctx.ids]);Y=torch.tensor(ctx.y[ctx.tr],dtype=torch.float32);O=torch.tensor(off,dtype=torch.float32);wt=torch.tensor(weights(ctx.y[ctx.tr],ctx.s[ctx.tr],aware),dtype=torch.float32)
    # Keep feature storage on CPU, transfer only batches. Source site-balanced BCE; no target site enters forward.
    rng=np.random.default_rng(ctx.seed+3);batch=24;model.train()
    for ep in range(hp['epochs']):
        ix=rng.permutation(ctx.n)
        for start in range(0,len(ix),batch):
            j=ix[start:start+batch];xx=X[j].to(dev);st=torch.stack([corr[j],L[j],P[j]],1).to(dev);res=model(xx,st);z=O[j].to(dev)+res;loss=(F.binary_cross_entropy_with_logits(z,Y[j].to(dev),reduction='none')*wt[j].to(dev)).mean()+.01*res.square().mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step()
    model.eval();out=[]
    with torch.inference_mode():
        for start in range(ctx.n,len(X),batch):
            j=slice(start,min(start+batch,len(X)));out.append(model(X[j].to(dev),torch.stack([corr[j],L[j],P[j]],1).to(dev)).cpu().numpy())
    return ot+np.concatenate(out)

GROUPS={
 'A':['A04_DiseaseSpectral','A03_UniformBlocks','A_BaseMatched','A01_UniformFull','A04_RandomBasis','A04_Blind'],
 'B':['B03_HOCResidual','B04_Random','B05_Phase','B06_SecondNonlinear','B03_ShuffleCheck','B03_Blind'],
 'C':['C01_StandardizedMargin','C00_MatchedRank','C00_BalancedBCE','C02_RobustRank'],
 'D':['D05_StaticThird','D04_Spectral','D10_EdgeMLP','D02_NoMP','D01_BinaryMask','D03_SignedFC','D08_RandomMode','D09_PermutedEdge','D06_DynamicThird','D07_DynamicShuffle','D05_Blind']}

def grid(kind,fixture=False):
    if kind.startswith('A'):
        choices=[(0.,0.,0.)] if kind=='A_BaseMatched' else UNIFORM_CHOICES if kind in ('A01_UniformFull','A03_UniformBlocks') else SPECTRAL_CHOICES
        # Same number of trials for A03/A04 except uniform includes one extra fixed power; fixed trial count 4 for matched control.
        if kind=='A03_UniformBlocks':choices=UNIFORM_CHOICES[:4]
        h=[dict(C=c,aux=.3,alpha=a) for a in choices for c in [.0003,.003]]
    elif kind.startswith('B'):h=[dict(rank=r,reg=reg) for r in [4,8] for reg in [.1,1.]]
    elif kind.startswith('C'):h=[dict(C=c,robust=.5 if kind=='C01_StandardizedMargin' else 0.) for c in [.0003,.003,.03]]
    else:h=[dict(rank=4,lr=.0003,epochs=e) for e in [8,16]]
    if fixture:
        h=h[:1]
        if kind.startswith('D'):h[0]['epochs']=1
    return h

def fit(ctx,kind,hp):
    z={'A':fit_spectral,'B':fit_hoc,'C':fit_margin,'D':fit_graph}[kind[0]](ctx,kind,hp)
    assert z.shape==(len(ctx.va),) and np.isfinite(z).all(),kind
    return z
