"""Frozen F10 replication and predeclared mechanism/strict comparisons."""
import numpy as np
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.model_selection import StratifiedKFold
from v45_models import fit as frozen_fit, upper, sym, graph_block, C, AUX
from v42_models import scale, penalty, fit_spectral
from v41_geometry import site_effects
FULL=['F10_ABDDiseaseGraph','F00_GenericMatched','F02_RawAnti','F06_ABConcat','F11_ABDJoint','A04_FixedDevChoice','DenseFC_Ridge','LogEuclidean']
STRICT=['F10_Strict','F00_Strict','F02_Strict','F06_Strict']
MECH=['F10_ABDDiseaseGraph','F00_GenericMatched','F02_RawAnti','F06_ABConcat','F09_ABDGeneric','F10_RandomGraph','F10_LabelPermGraph','F10_DuplicateOmega','F10_Reverse_1','F10_Reverse_2','F10_Reverse_3','F10_Absolute','F10_RawGraph','F10_PartialWhiten','F10_GraphDiagonal']
GROUPS={'FULL':FULL,'STRICT':STRICT,'F10':MECH}
PAIRS={'FULL': [('F10_ABDDiseaseGraph',x) for x in FULL[1:]]+[('F02_RawAnti','F00_GenericMatched')], 'STRICT':[('F10_Strict',x) for x in STRICT[1:]]+[('F02_Strict','F00_Strict')], 'F10':[('F10_ABDDiseaseGraph',x) for x in MECH[1:]]}
def aware(k): return not k.endswith('_Strict') # Ridge/log use source-site calibration only

def strict_splits(tr,y,seed,n=2):
    # Only labels and training indices enter splitting. Randomized subject folds, no site grouping.
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed+231)
    return [(tr[a],tr[b]) for a,b in list(cv.split(tr,y[tr]))[:n]]

def source_graph(ctx,aware_flag=True,permute=False):
    yy=ctx.y[ctx.tr].copy(); ss=ctx.s[ctx.tr]
    if permute:
        rng=np.random.default_rng(ctx.seed+4611)
        for g in np.unique(ss):
            ix=np.flatnonzero(ss==g);yy[ix]=rng.permutation(yy[ix])
    G=site_effects(ctx.m['Fmat'][ctx.tr],yy,ss,aware_flag)[0].astype('float32')
    G=sym(G);np.fill_diagonal(G,0);G/=max(float(np.linalg.norm(G,2)),1e-8)
    return G

def fit(ctx,k):
    if k in ('F00_GenericMatched','F02_RawAnti','F06_ABConcat','F09_ABDGeneric','F10_ABDDiseaseGraph','F11_ABDJoint'):
        z,d=frozen_fit(ctx,k);d['solver']=ctx.base(True)[0].solver_audit;return z,d
    if k=='A04_FixedDevChoice':
        hp=dict(C=.0003,aux=.3,alpha=(.25,1.,0.))
        z=fit_spectral(ctx,'A04_DiseaseSpectral',hp);return z,dict(hp=hp,solver=ctx.base(True)[0].solver_audit,definition='fixed modal v42 development setting, not original grid selection')
    if k in ('DenseFC_Ridge','LogEuclidean'):
        from sklearn.preprocessing import StandardScaler
        raw=ctx.m['fc' if k=='DenseFC_Ridge' else 'log'][ctx.ids]; x=StandardScaler().fit(raw[:ctx.n]).transform(raw)
        model=RidgeClassifier(alpha=1/C) if k=='DenseFC_Ridge' else LogisticRegression(C=C,solver='liblinear',intercept_scaling=10,max_iter=300,random_state=ctx.seed)
        return model.fit(x[:ctx.n],ctx.y[ctx.tr]).decision_function(x[ctx.n:]),dict(C=C,fit_site_supervision=False,calibration_site_supervision=True,definition='fixed regularization baseline')
    a=aware(k);fd,sp,x=ctx.base(a);m=ctx.m;ids=ctx.ids;n=ctx.n
    raw=upper(m['anti'][ids]); O=m['omega'][ids];norm=upper(O); blocks=[]; names=[]
    def add(v,name,w=1.):blocks.append(scale(v,n,AUX*w));names.append(name)
    if k=='F00_Strict':pass
    elif k=='F02_Strict':add(raw,'raw_anti')
    else:
        if k.startswith('F10_Reverse_'):
            sd=4600+int(k[-1]);sign=np.random.default_rng(sd).choice([-1.,1.],size=len(m['anti'])).astype('float32')[ids];raw=raw*sign[:,None];O=O*sign[:,None,None];norm=upper(O)
        G=source_graph(ctx,a,k=='F10_LabelPermGraph') if k!='F06_Strict' else None
        if k=='F10_RandomGraph':
            p=np.random.default_rng(ctx.seed+4609).permutation(G.shape[0]);G=G[np.ix_(p,p)] # exact spectrum, ROI labels disrupted
        if k=='F10_RawGraph':og=m['anti'][ids]
        elif k=='F10_PartialWhiten':og=m['partial_omega'][ids]
        else:og=O
        if k=='F10_Absolute':
            # Direction-free features: abs after each odd operator, preserving magnitudes of all three blocks.
            raw=np.abs(raw);norm=np.abs(norm)
        add(raw,'raw_anti',1/np.sqrt(2));add(norm,'normalized_anti',1/np.sqrt(2))
        if k!='F06_Strict':
            J=sym(G@og-og@G);b=upper(J)
            if k=='F10_DuplicateOmega':b=norm # identical size/scale; exact extra-copy regularization comparator, not full penalty matching
            if k=='F10_Absolute':b=np.abs(b)
            if k=='F10_GraphDiagonal':
                add(b,'graph_offdiag',1/np.sqrt(2));add(np.diagonal(J,axis1=1,axis2=2),'graph_diag',1/np.sqrt(2))
            else:add(b,'graph_or_control')
    z=np.concatenate([x,*blocks],1) if blocks else x
    z=fd.score(sp,penalty(z,ctx.y[ctx.tr],ctx.s[ctx.tr],n,sp.hr),C)
    assert np.isfinite(z).all() and z.shape==(len(ctx.va),)
    return z,dict(C=C,aux=AUX,solver=fd.solver_audit,site_supervision=a,feature_names=names,block_dims=[b.shape[1] for b in blocks],graph_sha=None if not 'G' in locals() or G is None else __import__('hashlib').sha256(np.ascontiguousarray(G).tobytes()).hexdigest())
