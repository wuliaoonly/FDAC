"""Memory-bounded implementation of the v45 L2 logistic objective.
The original source remains byte-identical; only numerical solver is replaced.
Pair indices and weights exactly match GeometryDesign.score. No explicit P or Z.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from v41_geometry import GeometryDesign
ORIGINAL_SCORE=GeometryDesign.score

def score(self,sp,x,C):
    if sp.readout in ('rbf','multikernel') or sp.ranking=='only':raise ValueError('unsupported in frozen v46 solver')
    n=self.n;y=self.y[self.tr].astype(float);a=np.asarray(x[:n],dtype=np.float64,order='C');b=x[n:];p=a.shape[1];s=self.s[self.tr]
    w=np.ones(n);pos=[];neg=[]
    if sp.aware:
        w[:]=0;rng=np.random.default_rng(self.seed+600);groups=np.unique(s)
        for g in groups:
            i=np.flatnonzero((s==g)&(y==1));j=np.flatnonzero((s==g)&(y==0));w[i]=n/(2*len(groups)*len(i));w[j]=n/(2*len(groups)*len(j))
            if sp.ranking:pos.append(rng.choice(i,256));neg.append(rng.choice(j,256))
    pos=np.concatenate(pos) if pos else np.empty(0,int);neg=np.concatenate(neg) if neg else np.empty(0,int)
    if len(pos):w*=.5;pair_w=.5*n/len(pos)
    else:pair_w=0.
    def fun(t):
        z=a@t[:-1]+10*t[-1];loss=np.dot(w,np.logaddexp(0,z)-y*z);d=w*(expit(z)-y);ib=10*d.sum()
        if len(pos):
            q=z[pos]-z[neg];loss+=pair_w*np.logaddexp(0,-q).sum();r=pair_w*(expit(q)-1);d+=np.bincount(pos,weights=r,minlength=n)-np.bincount(neg,weights=r,minlength=n)
        return .5*np.dot(t,t)+C*loss, t+C*np.r_[a.T@d,ib]
    opt=minimize(fun,np.zeros(p+1),jac=True,method='L-BFGS-B',options=dict(maxiter=500,ftol=1e-13,gtol=1e-7,maxcor=10))
    if not opt.success:raise RuntimeError(f'Matrix-free logistic failed: {opt.message}; iterations={opt.nit}')
    self.solver_audit=dict(iterations=int(opt.nit),gradient_inf=float(np.max(abs(opt.jac))),objective=float(opt.fun),solver='matrix-free L-BFGS-B, same L2/BCE/ranking objective')
    return b@opt.x[:-1]+10*opt.x[-1]

def install():GeometryDesign.score=score
