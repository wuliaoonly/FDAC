"""RIDE-FC: all scan measurements independently computed, no cohort normalization."""
import hashlib
import numpy as np
from scipy.linalg import eigh
from v36_features import fc_pearson, EDGES
from v39_features import temporal_features,phase_surrogate
R=90; E=EDGES; D=4005; TRI=np.triu_indices(R)

def matrix(f,cor=False):
    f=np.asarray(f,dtype=np.float32); a=np.zeros((*f.shape[:-1],R,R),dtype=np.float32)
    a[...,E[0],E[1]]=np.tanh(f) if cor else f;a[...,E[1],E[0]]=a[...,E[0],E[1]]
    if cor:a[...,np.arange(R),np.arange(R)]=1
    return a

def shrink_corr(f):return .85*matrix(f,True)+.15*np.eye(R,dtype=np.float32)
def spectral(a,kind):
    a=(a+a.swapaxes(-1,-2))/2;v,p=np.linalg.eigh(a);v=np.maximum(v,1e-5)
    q={'log':np.log,'inv':lambda v:1/v,'invsqrt':lambda v:1/np.sqrt(v)}[kind](v)
    return (p*q[...,None,:])@p.swapaxes(-1,-2)

def vec(a,diag=True):
    i,j=np.triu_indices(a.shape[-1],0 if diag else 1);z=a[...,i,j].copy()
    if diag:z[...,i!=j]*=np.sqrt(2.)
    return z.astype('float32')

def features(X,reps=6,controls=2,seed=4001):
    f=fc_pearson(X);boot=np.empty((len(X),reps,D),np.float32);noise=np.empty((len(X),R,R),np.float32)
    for i,a in enumerate(X):
        h=hashlib.sha256(np.ascontiguousarray(a,dtype='<f4').tobytes()+str(seed).encode()).digest();rng=np.random.default_rng(int.from_bytes(h[:8],'little'))
        for j in range(reps):
            b=(10,20,35)[j%3];st=rng.integers(0,140,size=int(np.ceil(140/b)));ix=((st[:,None]+np.arange(b))%140).ravel()[:140]
            boot[i,j]=fc_pearson(a[:,ix][None])[0]
        d=matrix(boot[i]-boot[i].mean(0));noise[i]=np.mean(d@d,axis=0)
    corr=shrink_corr(f);log=vec(spectral(corr,'log'));prec=spectral(corr,'inv');ds=np.sqrt(np.diagonal(prec,axis1=1,axis2=2).clip(1e-5));partial=-prec/(ds[:,:,None]*ds[:,None,:]);part=np.arctanh(np.clip(partial[:,E[0],E[1]],-.99999,.99999)).astype('float32')
    lin,high=temporal_features(X);m=dict(fc=f,boot=boot,noise=noise,corr=corr,log=log,partial=part,lin=lin,high=high)
    checks=[]
    for j in range(controls):
        p=np.random.default_rng(seed+j).permutation(140);xp=X[:,:,p];ph=phase_surrogate(X,seed+100+j)
        lp,hp=temporal_features(xp);ls,hs=temporal_features(ph)
        m.update({f'linperm{j}':lp,f'highperm{j}':hp,f'highphase{j}':hs})
        d1=float(np.max(abs(fc_pearson(xp)-f)));d2=float(np.max(abs(fc_pearson(ph)-f)))
        a=np.fft.rfft(X[:4],axis=-1);b=np.fft.rfft(ph[:4],axis=-1);cross=lambda t:t[:,:,None,:]*t[:,None,:,:].conj();u=cross(a);er=float(np.max(abs(u-cross(b)))/max(1,np.max(abs(u))))
        assert max(d1,d2)<3e-4 and er<1e-5,(d1,d2,er);checks.append(dict(seed=seed+j,perm_fc=d1,phase_fc=d2,phase_cross_spectrum_rel=er))
    assert all(np.isfinite(v).all() for v in m.values());return m,checks

def contrast(f,y,s=None):
    if s is None:return (f[y==1].mean(0)-f[y==0].mean(0))[None]
    return np.stack([f[(s==k)&(y==1)].mean(0)-f[(s==k)&(y==0)].mean(0) for k in np.unique(s)])

def normtrace(a):return a/max(float(np.trace(a)/len(a)),1e-8)

def basis(m,tr,y,s,mode='blind',rank=8,seed=42):
    # D is signed disease-contrast matrix. N and H are PSD ROI-space nuisance scatters.
    if mode=='random':return np.linalg.qr(np.random.default_rng(seed).normal(size=(R,rank)))[0].astype('float32')
    if mode=='pca':
        _,u=np.linalg.eigh(m['corr'][tr].mean(0));return u[:,-rank:].astype('float32')
    aware=mode in ('aware','aware_noH','aware_noU','aware_plain');g=contrast(m['fc'][tr],y[tr],s[tr] if aware else None);d=matrix(g);Dbar=d.mean(0);N=normtrace(m['noise'][tr].mean(0));h=d-Dbar;H=normtrace(np.mean(h@h,axis=0)) if len(g)>1 else np.zeros((R,R))
    Rm=np.eye(R)
    if mode not in ('plain','aware_noU','aware_plain'):Rm+=.6*N
    if mode in ('aware','aware_noU'):Rm+=.6*H
    _,V=eigh(Dbar.astype('float64'),Rm.astype('float64'));ev=np.diag(V.T@Dbar@V);W=V[:,np.argsort(abs(ev))[-rank:][::-1]];W/=np.linalg.norm(W,axis=0,keepdims=True).clip(1e-8)
    return W.astype('float32')

def project(f,W,nonlinear=True):
    # Signed bilinear relation features + SPD projected geometry. Works for any one scan.
    shape=f.shape[:-1];f=f.reshape(-1,D);out=[]
    for k in range(0,len(f),128):
        t=f[k:k+128];a=vec(W.T@matrix(t)@W);g=vec(spectral(W.T@shrink_corr(t)@W,'log'));h=np.concatenate([a,g],axis=-1)
        if nonlinear:h=np.concatenate([h,np.tanh(h)**2],axis=-1)
        out.append(h.astype('float32'))
    z=np.concatenate(out);return z.reshape(*shape,z.shape[-1])
