"""FDAC-Stat: fixed functional/dynamic encoders and parity-aware interaction.
All fitted transforms use current training fold only. Fixed graph filtering is a
structured linear prior; individual C-A interactions are nonlinear in input.
"""
import numpy as np
from sklearn.covariance import oas
from v40_features import spectral, vec, R
from v36_features import EDGES, fc_pearson
from v41_geometry import site_effects
from v42_models import scale, penalty

MODELS=['F00_GenericMatched','F02_RawAnti','F03_NormalizedAnti','F06_ABConcat',
        'F07_ABDCommutator','F08_ABDAnticommutator','F09_ABDGeneric','F11_ABDJoint',
        'F01_OASFunctional','F04_RandomReverse','F05_AntiAbsolute','F10_ABDDiseaseGraph',
        'F12_AntiShuffle','F13_ABDJointBlind','F14_GenericBlind']
DEFAULT=MODELS[:12]
PRIMARY=MODELS.copy()
PAIRS={k:['F00_GenericMatched','Hist_J_GenericNonlinear','Hist_A04_DiseaseSpectral','Hist_E_ThreeParentMean'] for k in MODELS if k not in ('F00_GenericMatched','F13_ABDJointBlind','F14_GenericBlind')}
PAIRS['F00_GenericMatched']=['Hist_J_GenericNonlinear','Hist_A04_DiseaseSpectral','Hist_E_ThreeParentMean']
PAIRS['F02_RawAnti']+=['F04_RandomReverse','F05_AntiAbsolute','F12_AntiShuffle']
PAIRS['F03_NormalizedAnti']+=['F02_RawAnti']; PAIRS['F06_ABConcat']+=['F02_RawAnti','F03_NormalizedAnti']
for k in ('F07_ABDCommutator','F08_ABDAnticommutator','F09_ABDGeneric','F10_ABDDiseaseGraph','F11_ABDJoint'):
    PAIRS[k]+=['F06_ABConcat','F02_RawAnti']
for k in ('F07_ABDCommutator','F08_ABDAnticommutator','F11_ABDJoint','F10_ABDDiseaseGraph'):
    PAIRS[k]+=['F09_ABDGeneric']
PAIRS['F11_ABDJoint']+=['F07_ABDCommutator','F08_ABDAnticommutator','F10_ABDDiseaseGraph']
PAIRS['F13_ABDJointBlind']=['F14_GenericBlind','Hist_J_GenericFixedAnchorBlind']
PAIRS['F14_GenericBlind']=['Hist_J_GenericFixedAnchorBlind']
C=.0003; AUX=.3

def aware_of(k): return k not in ('F13_ABDJointBlind','F14_GenericBlind')
def upper(x): return x[:,EDGES[0],EDGES[1]].astype(np.float32)
def sym(a):return (a+a.swapaxes(-1,-2))*.5
def skew(a):return (a-a.swapaxes(-1,-2))*.5

def lag(x):
    x=x-x.mean(-1,keepdims=True);x=x/x.std(-1,keepdims=True).clip(1e-8)
    return x[:,:,1:]@x[:,:,:-1].transpose(0,2,1)/(x.shape[-1]-1)

def init_data(m,X):
    # Match v44 B12 precisely: same preprocessing, one frame, upper triangle.
    A=skew(lag(X)).astype('float32'); m['anti']=A
    B=spectral(m['corr'],'invsqrt'); O=skew(B@A@B).astype('float32');m['omega']=O
    # C and O vary by subject; use full regularized correlation in matrix products.
    co=m['corr']@O;oc=O@m['corr'];m['comm']=upper(sym(co-oc));m['anticomm']=upper(skew(co+oc));m['generic']=upper(m['corr']*O)
    # Reversal-odd algebra audit using actual reversed scan and unchanged covariance.
    ar=skew(lag(X[:,:,::-1]));orr=skew(B@ar@B);i=np.arange(min(16,len(X)))
    errors=dict(raw_reverse=float(np.max(abs(ar+A))),normalized_reverse=float(np.max(abs(orr+O))),
        comm_reverse=float(np.max(abs(upper(sym(m['corr'][i]@orr[i]-orr[i]@m['corr'][i]))+m['comm'][i]))),
        anticomm_reverse=float(np.max(abs(upper(skew(m['corr'][i]@orr[i]+orr[i]@m['corr'][i]))+m['anticomm'][i]))),
        static_reverse=float(np.max(abs(fc_pearson(X[:,:,::-1])-m['fc']))))
    assert max(errors.values())<3e-4,errors
    # Negative control: subject-specific random reversal, independent of labels/sites.
    signs=np.random.default_rng(45042).choice([-1.,1.],size=len(X)).astype('float32');m['reverse_signs']=signs
    xp=X[:,:,np.random.default_rng(4417).permutation(X.shape[-1])]
    m['shuffle']=upper(skew(lag(xp)));errors['shuffle_static']=float(np.max(abs(fc_pearson(xp)-m['fc'])));assert errors['shuffle_static']<3e-4
    m['audit']=errors
    corr=[];sh=[]
    for x in X:
        a=x.T.astype(np.float64);a-=a.mean(0);a/=a.std(0).clip(1e-8)
        b,h=oas(a,assume_centered=True);sd=np.sqrt(np.diag(b).clip(1e-8));b=b/sd[:,None]/sd[None,:]
        corr.append(.999*b+.001*np.eye(R));sh.append(h)
    m['oas_log']=vec(spectral(np.asarray(corr,dtype=np.float32),'log'));m['oas_shrinkage']=np.asarray(sh)
    for k in ('anti','omega','comm','anticomm','generic','shuffle','oas_log'):
        assert np.isfinite(m[k]).all(),k
    print('[FDAC parity checks]',errors,flush=True)

def graph_block(ctx,aware):
    mu,_=site_effects(ctx.m['Fmat'][ctx.tr],ctx.y[ctx.tr],ctx.s[ctx.tr],aware)
    G=mu.astype('float32');G=sym(G);np.fill_diagonal(G,0);G/=max(float(np.linalg.norm(G,2)),1e-8)
    O=ctx.m['omega'][ctx.ids];return upper(sym(G@O-O@G))

def fit(ctx,k,epochs=1):
    aware=aware_of(k);fd,sp,x=ctx.base(aware);m=ctx.m;ids=ctx.ids;n=ctx.n
    raw=upper(m['anti'][ids]);norm=upper(m['omega'][ids]);blocks=[];names=[];weights=[]
    def add(a,name,w=1.):blocks.append(scale(a,n,AUX*w));names.append(name);weights.append(float(w))
    if k=='F01_OASFunctional':
        x=x.copy();p=m['fc'].shape[1];q=m['log'].shape[1];x[:,p:p+q]=fd.standardize(m['oas_log'][ids])/np.sqrt(2)
    elif k=='F02_RawAnti':add(raw,'raw_anti')
    elif k=='F03_NormalizedAnti':add(norm,'fixed_rho15_whiten_anti')
    elif k=='F04_RandomReverse':add(raw*m['reverse_signs'][ids,None],'raw_anti_random_sign')
    elif k=='F05_AntiAbsolute':add(np.abs(raw),'abs_raw_anti')
    elif k=='F12_AntiShuffle':add(m['shuffle'][ids],'raw_anti_shuffle')
    elif k in ('F06_ABConcat','F07_ABDCommutator','F08_ABDAnticommutator','F09_ABDGeneric','F10_ABDDiseaseGraph','F11_ABDJoint','F13_ABDJointBlind'):
        # Fixed AB budget: two blocks with weights 1/sqrt(2). Adding D does not rescale AB.
        add(raw,'raw_anti',1/np.sqrt(2));add(norm,'normalized_anti',1/np.sqrt(2))
        if k=='F07_ABDCommutator':add(m['comm'][ids],'C_O_minus_O_C')
        elif k=='F08_ABDAnticommutator':add(m['anticomm'][ids],'C_O_plus_O_C')
        elif k=='F09_ABDGeneric':add(m['generic'][ids],'elementwise_C_times_O')
        elif k=='F10_ABDDiseaseGraph':add(graph_block(ctx,aware),'source_G_O_minus_O_G')
        elif k in ('F11_ABDJoint','F13_ABDJointBlind'):
            # Same total D budget as each single-interaction variant.
            for a,name in ((m['comm'][ids],'comm'),(m['anticomm'][ids],'anticomm'),(graph_block(ctx,aware),'disease_graph')):add(a,name,1/np.sqrt(3))
    elif k not in ('F00_GenericMatched','F14_GenericBlind'):raise KeyError(k)
    z=np.concatenate([x,*blocks],axis=1) if blocks else x
    score=fd.score(sp,penalty(z,ctx.y[ctx.tr],ctx.s[ctx.tr],n,sp.hr),C)
    assert score.shape==(len(ctx.va),) and np.isfinite(score).all(),k
    diag=dict(C=C,aux=AUX,site_supervision=aware,feature_names=names,relative_block_scales=weights,
        block_dims=[b.shape[1] for b in blocks],lag_frames=1,shrinkage=.15,parity_checks=m['audit'],
        static_base='v44 GenericMatched',readout='source-standardized full FC/log + compact static blocks; joint Logistic',
        oas_shrinkage_quantiles=np.quantile(m['oas_shrinkage'][ctx.tr],[0,.25,.5,.75,1]).tolist() if k=='F01_OASFunctional' else None)
    return score,diag
