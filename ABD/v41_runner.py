"""One-shot REST research experiment. Compact, resumable result archive (<500 MB).
No outer evaluation metrics influence model choices. No model weights or raw scans in archive.
"""
from pathlib import Path
from dataclasses import dataclass,asdict
import hashlib,zipfile,json,traceback,time,os
import numpy as np,pandas as pd,joblib
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold,StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss,average_precision_score
from threadpoolctl import threadpool_limits
from v34_loader import load_single_site as load_historical, EXPECTED_COUNTS
from v41_loader import load_single_site as load_expanded
from v40_features import features
from v40_models import FoldDesign,SPECS,calibrate,apply_cal
from v41_geometry import NEW,GeometryDesign,prepare_matrices

ZIP='fdsyn41_NOVELTY_FIRST_ALL_RESULTS.zip'
DEV=('S1','S2','S7','S9','S10','S14','S15','S20')
FULL=tuple(sorted(EXPECTED_COUNTS,key=lambda v:int(v[1:])))
HIST=('B0_DenseFC_LR','B1_DenseFC_Ridge','B2_DenseFC_RBF','G1_LogEuclidean','R2_DiseaseBasis','R6_RIDE_Site_NoU','R11_RIDE_Site_LinearEncoder')
EXACT_DEV=('R4_RIDE_Site','R5_RIDE_Site_NoH','G2_TangentFC','S0_FixedC003')
LEGACY={k:SPECS[k] for k in HIST+EXACT_DEV}
LEGACY.update({'R6_Retuned':SPECS['R6_RIDE_Site_NoU'],'R11_Retuned':SPECS['R11_RIDE_Site_LinearEncoder'], 'D_U_EncoderOnly':('fc',True,True,'none',True,'aware',None),'D_U_ReadoutOnly':('fc',True,True,'joint',True,'aware_noU',None),'B0_Retuned':SPECS['B0_DenseFC_LR'],'G1_Retuned':SPECS['G1_LogEuclidean']})
BLENDS={'E_ThreeParentMean':('R6_RIDE_Site_NoU','R11_RIDE_Site_LinearEncoder','G1_LogEuclidean'),'E_R6_R11':('R6_RIDE_Site_NoU','R11_RIDE_Site_LinearEncoder'),'E_R6_Log':('R6_RIDE_Site_NoU','G1_LogEuclidean')}
# Additional full-cohort candidates, fixed in advance; default only historical parents.
LOCKED_EXTRA=('G_DualBasis','J_NormalizedGap')
MODULES=('joint_fdsyn_core.py','v7_core.py','v34_loader.py','v36_features.py','v39_features.py','v39_models.py','v39_spac.py','v40_features.py','v40_models.py','v41_loader.py','v41_geometry.py','v41_runner.py')
@dataclass(frozen=True)
class Config:
    input_root:str='/kaggle/input'
    output_root:str='/kaggle/working/fdsyn41'
    resume_zip:str=''
    dev_sites:tuple=DEV
    full_sites:tuple=FULL
    run_full22:bool=True
    full_new_candidates:bool=False
    folds:int=5
    inner_sites:int=4
    seeds:tuple=(42,)
    reps:int=6
    threads:int=2
    max_jobs:int=0
    pack_every_models:int=0 # 0 = once per outer task; local per-model checkpoints are always saved
    fixture:bool=False

def jw(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,ensure_ascii=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)));t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arrsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def pack(root):
    p=root/ZIP;t=root/(ZIP+'.tmp')
    with zipfile.ZipFile(t,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for k in ('contracts','qc','source_code','jobs','reports'):
            for f in sorted((root/k).rglob('*')):
                if f.is_file() and f.suffix in ('.csv','.json','.py','.png','.md','.txt','.log'):
                    # Keep every per-model prediction for cross-session resume. Report aggregate also included.
                    z.write(f,f.relative_to(root))
        z.writestr('EXPORT_MANIFEST.json',json.dumps(dict(type='analysis_and_prediction_resume',raw_BOLD=False,weights=False,resume_completed_models=True,limit_bytes=500_000_000)))
    if t.stat().st_size>500_000_000:t.unlink();raise RuntimeError('ZIP exceeds 500 MB; last valid archive retained')
    with zipfile.ZipFile(t) as z:assert z.testzip() is None
    t.replace(p);return p

def restore(root,old):
    if not old:return
    with zipfile.ZipFile(old) as z:
        assert z.testzip() is None
        for f in z.infolist():
            if f.is_dir() or f.filename=='EXPORT_MANIFEST.json':continue
            p=(root/f.filename).resolve();assert root.resolve() in p.parents
            b=z.read(f);p.parent.mkdir(parents=True,exist_ok=True)
            if p.exists() and p.read_bytes()!=b:
                if f.filename.startswith('reports/'):continue
                raise RuntimeError('Resume conflict '+f.filename)
            if not p.exists():p.write_bytes(b)

def load(cfg,root):
    sites=list(dict.fromkeys((*cfg.dev_sites,*(cfg.full_sites if cfg.run_full22 else ()))))
    X=[];Y=[];M=[];sealed=None
    for j,s in enumerate(sites):
        if cfg.fixture:
            rng=np.random.default_rng(410+j);n=30 if s=='S20' else 16;y=np.arange(n)%2;x=rng.normal(size=(n,90,140)).astype('float32');x[y==1,:4]+=.15*x[y==1,4:5];x-=x.mean(-1,keepdims=True);x/=x.std(-1,keepdims=True);m=pd.DataFrame(dict(subject_id=[f'{s}-FIX-{i}' for i in range(n)],site=s,label=y));q=dict(fixture=True,n_keep=n)
        else:
            loader=load_historical if s in cfg.dev_sites else load_expanded
            x,y,m,q=loader(s,cfg.input_root,True,root/'qc'/s)
        jw(root/'qc'/s/'cohort.json',q)
        if s=='S20':
            if not cfg.fixture:assert len(x)==533,'Historical S20 cohort mismatch'
            dev,old=next(StratifiedShuffleSplit(n_splits=1,test_size=.15,random_state=20261120).split(x,y));dev=np.sort(dev);sealed=x[old].copy();jw(root/'contracts'/'S20_seal.json',dict(n=len(old),excluded_subjects_sha=hashlib.sha256('\n'.join(sorted(m.iloc[old].subject_id)).encode()).hexdigest(),development_indices=dev.tolist()));x,y,m=x[dev],y[dev],m.iloc[dev]
        X.append(x);Y.append(y);M.append(m)
    assert sealed is not None
    X=np.concatenate(X);Y=np.concatenate(Y);M=pd.concat(M,ignore_index=True);S=M.site.to_numpy();assert M.subject_id.is_unique
    dev=np.flatnonzero(np.isin(S,cfg.dev_sites));full=np.flatnonzero(np.isin(S,cfg.full_sites));
    # Replicate v40 8-site dataset exactly before extending QC to 22 sites.
    if not cfg.fixture and tuple(cfg.dev_sites)==DEV:
        assert arrsha(X[dev])=='650c89d052b4d28b47054ed96d814c3416a2c8028e46d263bd3469cbb401067b','v40 8-site cohort hash mismatch'
        assert arrsha(Y[dev])=='24b83105120dfb1fd085a86483030af44bbf9114b44760a7fabbfad7541fa972','v40 labels mismatch'
    a=np.concatenate([X,sealed]).reshape(len(X)+len(sealed),-1).astype('float32');a/=np.linalg.norm(a,axis=1,keepdims=True).clip(1e-8);pairs=[]
    for k in range(0,len(a),64):
        sim=a[k:k+64]@a.T
        for off,b in enumerate(sim):
            i=k+off
            for j in np.flatnonzero(b[i+1:]>=.999)+i+1:pairs.append((i,int(j)))
    # Remove entire linked components in expanded cohort (not select one based on diagnosis).
    # Historical eight-site cohort remains unchanged and must pass its original isolation audit.
    devset=set(dev);sealset=set(range(len(X),len(a)));bad=set()
    for i,j in pairs:
        if i in devset|sealset and j in devset|sealset:raise RuntimeError('Unexpected duplicates within historical development/seal cohort')
        bad.update([i,j])
    full=np.array([i for i in full if i not in bad],int)
    jw(root/'qc'/'cross_site_duplicates.json',dict(threshold=.999,pairs=pairs,expanded_excluded_ids=M.iloc[sorted(bad-set(range(len(X),len(a))))].subject_id.tolist(),policy='exclude all linked endpoints from expanded cohort; historical dev unchanged'))
    for k in cfg.full_sites if cfg.run_full22 else cfg.dev_sites:
        ids=full[S[full]==k] if cfg.run_full22 else dev[S[dev]==k];assert min(np.bincount(Y[ids],minlength=2))>=2,k
    return X,Y,M,S,dev,full

def splits(y,s,tr,scope,seed,n):
    if scope=='S20':return [(tr[a],tr[b]) for a,b in StratifiedShuffleSplit(n_splits=2,test_size=.25,random_state=seed+12).split(tr,y[tr])]
    sites=sorted(np.unique(s[tr]),key=lambda k:(sum(s[tr]==k),k));pick=[sites[j] for j in np.unique(np.round(np.linspace(0,len(sites)-1,min(n,len(sites)))).astype(int))]
    return [(tr[s[tr]!=k],tr[s[tr]==k]) for k in pick]

def names_for(scope,cfg):
    if scope=='LOSO22':return list(HIST)+(list(LOCKED_EXTRA) if cfg.full_new_candidates else [])+list(BLENDS)
    return list(LEGACY)+list(NEW)+list(BLENDS)

def grid(name,cfg):
    if name=='S0_FixedC003':return [(.003,1.)]
    if name in LEGACY:
        sp=LEGACY[name];aux=(.2,.6) if sp[-2] else (1.,)
        if name not in HIST+EXACT_DEV and sp[-2]:aux=(.2,.6,1.2)
        c=(.0003,.003,.03,.3)
    else:
        sp=NEW[name];aux=(.6,1.2) if sp.family not in ('dual','log','power') else (1.,)
        c=(.0003,.003,.03)
    if cfg.fixture:c=(.003,);aux=aux[:1]
    return [(C,a) for C in c for a in aux]

def fit_name(name,cfg,m,y,s,tr,va,seed,scope,cache):
    historic=name in HIST+EXACT_DEV;n=2 if historic else cfg.inner_sites;legacy=name in LEGACY
    split=splits(y,s,tr,scope,seed,n);key=(legacy,n)
    if key not in cache:
        cls=FoldDesign if legacy else GeometryDesign
        cache[key]=([cls(m,y,s,a,b,seed) for a,b in split],cls(m,y,s,tr,va,seed))
    inn,outer=cache[key];sp=LEGACY[name] if legacy else NEW[name];g=grid(name,cfg);rec={k:[] for k in g};scores={k:[] for k in g}
    def des(fd,a):return fd.design(sp,a)
    def fit(fd,C,a,x):return fd.fit_readout(name,sp,a,C,x)[0] if legacy else fd.score(sp,x,C)
    for fd,(a,b) in zip(inn,split):
        for scale in sorted({k[1] for k in g}):
            x=des(fd,scale)
            for C,k in g:
                if k!=scale:continue
                z=fit(fd,C,scale,x);rec[(C,k)].append(z);scores[(C,k)].append((float(roc_auc_score(y[b],z)),float(np.mean(np.logaddexp(0,z)-y[b]*z))))
    best=max(g,key=lambda k:(np.mean([r[0] for r in scores[k]]),-np.mean([r[1] for r in scores[k]]),-k[1],-k[0]));C,a=best
    cal=calibrate(np.concatenate(rec[best]),np.concatenate([y[b] for _,b in split]));z=fit(outer,C,a,des(outer,a));sel=dict(C=C,aux=a,inner_sites=n,inner_splits=[dict(train=f.tolist(),eval=h.tolist()) for f,h in split],calibration=cal.tolist(),search=[dict(C=k[0],aux=k[1],scores=scores[k]) for k in g],site_supervision=bool(sp[1] if legacy else sp.aware),legacy_exact=historic)
    return z,apply_cal(z,cal),sel

def job(root,cfg,m,y,M,s,j):
    tr=np.array(j['train']);va=np.array(j['eval']);seed=j['seed'];scope=j['scope'];w=root/'jobs'/j['tag'];w.mkdir(parents=True,exist_ok=True)
    assert not set(tr)&set(va)
    if scope!='S20':assert not set(s[tr])&set(s[va])
    cache={};n=0
    for name in names_for(scope,cfg):
        d=w/name;d.mkdir(exist_ok=True);p=d/'predictions.csv';done=d/'DONE.json'
        if done.exists():
            assert sha(p)==json.loads(done.read_text())['prediction_sha'];continue
        if name in BLENDS:
            p0=[pd.read_csv(w/k/'predictions.csv') for k in BLENDS[name]]
            assert all(np.array_equal(a.subject_index,va) for a in p0)
            prob=np.mean([a.prob.to_numpy() for a in p0],axis=0);z=np.log(prob.clip(1e-7,1-1e-7)/(1-prob.clip(1e-7,1-1e-7)));sel=dict(site_supervision=True,parents=BLENDS[name],weights='equal probability, prespecified')
        else:z,prob,sel=fit_name(name,cfg,m,y,s,tr,va,seed,scope,cache)
        assert prob.shape==(len(va),) and np.isfinite(prob).all()
        frame=pd.DataFrame(dict(scope=scope,job=j['tag'],seed=seed,fold=j['fold'],model=name,site=s[va],subject_id=M.iloc[va].subject_id.to_numpy(),subject_index=va,label=y[va],score=z,prob=prob,site_supervision=sel['site_supervision']));tmp=p.with_suffix('.tmp');frame.to_csv(tmp,index=False);tmp.replace(p);jw(done,dict(prediction_sha=sha(p),selection=sel));n+=1
        print(j['tag'],name,'done',flush=True)
        if cfg.pack_every_models and n%cfg.pack_every_models==0:pack(root)
    jw(w/'DONE.json',dict(n_models=len(names_for(scope,cfg)),n_eval=len(va)));print('DONE',j['tag'],flush=True)

def metrics(g):
    y=g.label.to_numpy();p=g.prob.to_numpy();return dict(auc=roc_auc_score(y,p),nll=log_loss(y,p,labels=[0,1]),brier=brier_score_loss(y,p),auprc=average_precision_score(y,p))
def report(root,cfg,plan,final=False):
    r=root/'reports';r.mkdir(exist_ok=True);done=[];frames=[]
    for j in plan:
        w=root/'jobs'/j['tag']
        if (w/'DONE.json').exists():
            done.append(j['tag']);
            for name in names_for(j['scope'],cfg):
                p=w/name/'predictions.csv';assert sha(p)==json.loads((w/name/'DONE.json').read_text())['prediction_sha'];frames.append(pd.read_csv(p))
    jw(r/'STATUS.json',dict(complete=len(done)==len(plan),completed=len(done),expected=len(plan),pending=[j['tag'] for j in plan if j['tag'] not in done],fixture=cfg.fixture,external_validated=False,novelty_confirmed=False,locked_full22=not cfg.full_new_candidates,completed_jobs=done))
    if not frames:return
    d=pd.concat(frames,ignore_index=True);assert not d.duplicated(['job','model','subject_index']).any();d.to_csv(r/'all_predictions.csv',index=False)
    f=pd.DataFrame([dict(scope=a,job=b,seed=c,model=k,site=g.site.iloc[0],n=len(g),site_supervision=bool(g.site_supervision.iloc[0]),**metrics(g)) for (a,b,c,k),g in d.groupby(['scope','job','seed','model'])]);f.to_csv(r/'fold_metrics.csv',index=False)
    ref=f[f.model=='B0_DenseFC_LR'][['job','auc','nll','brier']].rename(columns={k:'ref_'+k for k in ('auc','nll','brier')});v=f.merge(ref,on='job');v['delta_auc']=v.auc-v.ref_auc
    rank=v.groupby(['scope','model','site_supervision'],as_index=False).agg(jobs=('auc','size'),mean_auc=('auc','mean'),mean_nll=('nll','mean'),mean_brier=('brier','mean'),delta_auc=('delta_auc','mean'),win_rate=('delta_auc',lambda a:(a>1e-10).mean())).sort_values(['scope','mean_auc'],ascending=[True,False]);rank.to_csv(r/'ranking.csv',index=False)
    for b in (False,True):rank[rank.site_supervision==b].to_csv(r/('site_aware.csv' if b else 'site_blind.csv'),index=False)
    comps=[]
    for k in ('B0_DenseFC_LR','B1_DenseFC_Ridge','G1_LogEuclidean','R6_RIDE_Site_NoU','R6_Retuned','D_NoU_Matched','R11_RIDE_Site_LinearEncoder','E_ThreeParentMean','G_DualBasis','J_OrderPair','J_RawGap','J_GenericNonlinear','J_OffBlockEnergy'):
        q=f[f.model==k][['job','auc','nll','brier']].rename(columns={a:'ref_'+a for a in ('auc','nll','brier')});a=f.merge(q,on='job');a['reference']=k
        for t in ('auc','nll','brier'):a['delta_'+t]=a[t]-a['ref_'+t]
        comps.append(a)
    p=pd.concat(comps);p.to_csv(r/'paired_by_job.csv',index=False);p.groupby(['scope','model','reference'],as_index=False).agg(n=('delta_auc','size'),mean_delta_auc=('delta_auc','mean'),mean_delta_nll=('delta_nll','mean'),win_rate=('delta_auc',lambda a:(a>1e-10).mean())).to_csv(r/'paired_summary.csv',index=False)
    if all(j['tag'] in done for j in plan if j['scope']=='S20'):
        p=d[d.scope=='S20'];rows=[]
        for (seed,k),g in p.groupby(['seed','model']):assert not g.subject_id.duplicated().any();rows.append(dict(seed=seed,model=k,n=len(g),**metrics(g)))
        pd.DataFrame(rows).to_csv(r/'s20_pooled.csv',index=False)
    if final:
        paired_bootstrap(root,cfg,d,plan,done)
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        for scope,g in rank.groupby('scope'):
            g=g.nlargest(18,'mean_auc').sort_values('mean_auc');fig,ax=plt.subplots(figsize=(10,max(5,.32*len(g))));ax.barh(g.model,g.mean_auc);ax.set_xlim(min(.4,g.mean_auc.min()-.02),max(.8,g.mean_auc.max()+.02));ax.set_xlabel('Mean outer AUROC');ax.set_title(scope+' | '+('SYNTHETIC FIXTURE' if cfg.fixture else 'REST development'));fig.tight_layout();fig.savefig(r/(scope+'_ranking.png'),dpi=130);plt.close(fig)

def paired_bootstrap(root,cfg,d,plan,done):
    """Fixed-prediction, class-stratified subject bootstrap. No re-training uncertainty."""
    keypairs=[('R6_RIDE_Site_NoU','B0_DenseFC_LR'),('R6_RIDE_Site_NoU','G1_LogEuclidean'),('E_ThreeParentMean','R6_RIDE_Site_NoU'),('G_DualBasis','E_ThreeParentMean'),('J_NormalizedGap','E_ThreeParentMean'),('J_NormalizedGap','J_OrderPair'),('J_NormalizedGap','J_RawGap'),('J_NormalizedGap','J_GenericNonlinear'),('J_NormalizedGap','J_OffBlockEnergy'),('J_NormalizedGap','J_NormalizedGap_Random'),('H_BasisNoiseCorrected','D_NoU_Matched'),('H_MGDC_Corrected','G_DualBasis')]
    rows=[];B=40 if cfg.fixture else 1000
    for (scope,seed),g in d.groupby(['scope','seed']):
        if not all(j['tag'] in done for j in plan if j['scope']==scope and j['seed']==seed):continue
        boot={};points={};rng=np.random.default_rng(41000+int(seed))
        for site,h in g.groupby('site'):
            p=h.pivot(index=['subject_id','label'],columns='model',values='prob');y=p.index.get_level_values('label').to_numpy();pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
            wp=np.stack([np.bincount(rng.integers(len(pos),size=len(pos)),minlength=len(pos)) for _ in range(B)]);wn=np.stack([np.bincount(rng.integers(len(neg),size=len(neg)),minlength=len(neg)) for _ in range(B)])
            for k in {v for pair in keypairs for v in pair}&set(p.columns):
                z=p[k].to_numpy();cmp=(z[pos,None]>z[None,neg]).astype(float)+.5*(z[pos,None]==z[None,neg]);a=((wp@cmp)*wn).sum(1)/(len(pos)*len(neg));boot.setdefault(k,[]).append(a);points.setdefault(k,[]).append(roc_auc_score(y,z))
        for a,b in keypairs:
            if a in boot and b in boot and len(boot[a])==len(boot[b]):
                v=(np.stack(boot[a])-np.stack(boot[b])).mean(0);pt=float(np.mean(np.array(points[a])-np.array(points[b])));rows.append(dict(scope=scope,seed=seed,model=a,reference=b,n_sites=len(boot[a]),delta_auc=pt,lo=np.quantile(v,.025),hi=np.quantile(v,.975),note='fixed-site subject bootstrap; S20 pooled OOF, not mean fold AUC; exploratory'))
    pd.DataFrame(rows).to_csv(root/'reports'/'paired_bootstrap.csv',index=False)


def run(cfg):
    root=Path(cfg.output_root).resolve();root.mkdir(parents=True,exist_ok=True);restore(root,cfg.resume_zip);src=Path(__file__).parent;src_hash={k:sha(src/k) for k in MODULES};settings=json.loads(json.dumps({k:v for k,v in asdict(cfg).items() if k not in ('input_root','output_root','resume_zip','max_jobs','pack_every_models')}));cp=root/'contracts'/'contract.json';old=json.loads(cp.read_text()) if cp.exists() else None
    if old and (old['settings']!=settings or old['sources']!=src_hash):raise RuntimeError('Resume configuration or source mismatch')
    for k in MODULES:
        p=root/'source_code'/k;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes((src/k).read_bytes())
    with threadpool_limits(limits=cfg.threads):
        try:
            X,y,M,s,dev,full=load(cfg,root);contract=dict(settings=settings,sources=src_hash,x_hash=arrsha(X),y_hash=arrsha(y),ids=M.subject_id.tolist(),dev_indices=dev.tolist(),full_indices=full.tolist(),input_protocol='historical AAL90/140, BOLD-only inference; ROI anatomy unverified',novelty='hypothesis not established')
            if old and old!=contract:raise RuntimeError('Data mismatch on resume')
            jw(cp,contract);M.assign(in_dev8=np.isin(np.arange(len(M)),dev),in_expanded=np.isin(np.arange(len(M)),full) if cfg.run_full22 else False).to_csv(root/'contracts'/'manifest.csv',index=False)
            plan=[];t=dev[s[dev]=='S20'];
            for seed in cfg.seeds:
                a=[dict(tag=f'S20_fold{k}_seed{seed}',scope='S20',seed=seed,fold=k,train=t[i].tolist(),eval=t[j].tolist()) for k,(i,j) in enumerate(StratifiedKFold(cfg.folds,shuffle=True,random_state=1201).split(t,y[t]))]
                b=[dict(tag=f'LOSO8_{st}_seed{seed}',scope='LOSO8',seed=seed,fold=k,train=dev[s[dev]!=st].tolist(),eval=dev[s[dev]==st].tolist()) for k,st in enumerate(cfg.dev_sites)]
                plan.extend([z for k in range(max(len(a),len(b))) for z in a[k:k+1]+b[k:k+1]])
                if cfg.run_full22:plan.extend([dict(tag=f'LOSO22_{st}_seed{seed}',scope='LOSO22',seed=seed,fold=k,train=full[s[full]!=st].tolist(),eval=full[s[full]==st].tolist()) for k,st in enumerate(cfg.full_sites)])
            jw(root/'contracts'/'plan.json',plan);jw(root/'contracts'/'model_matrix.json',dict(legacy=LEGACY,new={k:asdict(v) for k,v in NEW.items()},blends=BLENDS,full_new_candidates=cfg.full_new_candidates))
            report(root,cfg,plan)
            cache=root/'feature_cache.joblib'
            if cache.exists():m=joblib.load(cache)
            else:
                m,_=features(X,reps=cfg.reps,controls=0);m=prepare_matrices(m);tmp=cache.with_suffix('.tmp');joblib.dump(m,tmp,compress=0);tmp.replace(cache)
            n=0
            for j in plan:
                if (root/'jobs'/j['tag']/'DONE.json').exists():continue
                job(root,cfg,m,y,M,s,j);n+=1;report(root,cfg,plan);print('CHECKPOINT',pack(root),flush=True)
                if cfg.max_jobs and n>=cfg.max_jobs:break
            (root/'reports'/'last_error.txt').unlink(missing_ok=True);report(root,cfg,plan,True);return pack(root)
        except BaseException:
            (root/'reports').mkdir(exist_ok=True);(root/'reports'/'last_error.txt').write_text(traceback.format_exc());pack(root);raise
