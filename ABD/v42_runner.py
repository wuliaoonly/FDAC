"""Resumable independent experiment notebooks; 200 MB decimal hard cap; no raw BOLD or weights."""
from pathlib import Path
from dataclasses import dataclass,asdict
import os,json,hashlib,zipfile,time,traceback,signal,shutil
import numpy as np,pandas as pd
from scipy.special import expit,logit
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch
import v41_runner as old
from v40_features import features
from v41_geometry import prepare_matrices
from v40_models import calibrate,apply_cal
from v42_models import Context,fit,grid,GROUPS,spectral_bank,anchor
LIMIT=200_000_000
BASES=['B0_DenseFC_LR','B1_DenseFC_Ridge','G1_LogEuclidean','R6_RIDE_Site_NoU','R11_RIDE_Site_LinearEncoder','E_ThreeParentMean','J_GenericNonlinear','R6_Matched','J_GenericFixedAnchor','J_GenericFixedAnchorBlind']
REFS=['E_ThreeParentMean','J_GenericNonlinear','R6_Matched','J_GenericFixedAnchor','J_GenericFixedAnchorBlind']
@dataclass(frozen=True)
class Config:
    group:str='ALL'
    input_root:str='/kaggle/input'
    output_root:str='/kaggle/working/fdsyn42_ALL'
    zip_path:str='/kaggle/working/fdsyn42_UNIFIED_CORE_RESULTS.zip'
    resume_zip:str=''
    scope:str='LOSO8' # LOSO8 / S20 / LOSO22; separate outputs per scope
    seeds:tuple=(42,)
    inner_sites:int=4
    threads:int=2
    device:str='auto'
    max_hours:float=7.25
    max_models:int=0
    fixture:bool=False
    dev_sites:tuple=old.DEV
    models:tuple=() # blank = all registered models; freeze per output root
    baseline_zip:str='' # optional reuse of exact v42 baselines from same scientific contract

def sha(p):return old.sha(p)
def jw(p,d):old.jw(p,d)
def canon(x):return json.loads(json.dumps(x,default=str))
def pack(root,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.zip.tmp');tmp.unlink(missing_ok=True)
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for folder in ['contracts','qc','source_code','jobs','reports']:
            for f in sorted((root/folder).rglob('*')):
                if f.is_file() and f.suffix in ('.csv','.json','.py','.md','.txt','.log'):
                    z.write(f,f.relative_to(root))
        z.writestr('EXPORT_MANIFEST.json',json.dumps(dict(limit_bytes=LIMIT,raw_BOLD=False,weights=False,model_level_resume=True)))
    if tmp.stat().st_size>LIMIT:tmp.unlink();raise RuntimeError('200 MB cap exceeded; previous valid archive kept')
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(path);print('ZIP',path,path.stat().st_size,flush=True)
    return path

def report(root,contract,plan,names):
    r=root/'reports';r.mkdir(exist_ok=True);frames=[];pending=[]
    for j in plan:
        for k in names:
            d=root/'jobs'/j['tag']/k;p=d/'predictions.csv';q=d/'DONE.json'
            if p.exists() and q.exists():
                assert sha(p)==json.loads(q.read_text())['prediction_sha'];frames.append(pd.read_csv(p))
            else:pending.append(dict(job=j['tag'],model=k))
    jw(r/'STATUS.json',dict(complete=not pending,fixture=contract['fixture'],completed=len(plan)*len(names)-len(pending),expected=len(plan)*len(names),pending=pending,external_validated=False,novelty_confirmed=False))
    if not frames:return
    d=pd.concat(frames,ignore_index=True);assert not d.duplicated(['job','model','subject_id']).any();d.to_csv(r/'all_predictions.csv',index=False)
    f=pd.DataFrame([dict(scope=a,job=b,seed=c,model=k,site=g.site.iloc[0],n=len(g),site_supervision=bool(g.site_supervision.iloc[0]),**old.metrics(g)) for (a,b,c,k),g in d.groupby(['scope','job','seed','model'])]);f.to_csv(r/'fold_metrics.csv',index=False)
    # only full matching outer jobs, averaged across seeds at subject level before site metrics.
    complete=[];expected={j['tag'] for j in plan}
    for k,g in d.groupby('model'):
        if set(g.job)==expected:complete.append(k)
    rows=[]
    for k in complete:
        g=d[d.model==k];a=g.groupby(['scope','site','fold','subject_id','label'],as_index=False).prob.mean();v=[old.metrics(h) for _,h in a.groupby(['site','fold'])];rows.append(dict(model=k,n_units=len(v),site_supervision=bool(g.site_supervision.iloc[0]),**{'mean_'+m:float(np.mean([p[m] for p in v])) for m in v[0]}))
    pd.DataFrame(rows,columns=['model','n_units','site_supervision','mean_auc','mean_nll','mean_brier','mean_auprc']).sort_values('mean_auc',ascending=False).to_csv(r/'ranking_complete.csv',index=False)
    comp=[]
    for ref in REFS:
        b=f[f.model==ref][['job','auc','nll','brier']].rename(columns={q:'ref_'+q for q in ['auc','nll','brier']});v=f.merge(b,on='job');v['reference']=ref
        for q in ['auc','nll','brier']:v['delta_'+q]=v[q]-v['ref_'+q]
        comp.append(v)
    pd.concat(comp,ignore_index=True).to_csv(r/'paired_by_job.csv',index=False)

def select(ctxs,outer,kind,fixture):
    h=grid(kind,fixture);scores=[];preds=[]
    for hp in h:
        zs=[];ms=[]
        for ctx in ctxs:
            z=fit(ctx,kind,hp);y=ctx.y[ctx.va];zs.append(z);ms.append((float(roc_auc_score(y,z)),float(np.mean(np.logaddexp(0,z)-y*z))))
        preds.append(zs);scores.append(ms)
    k=max(range(len(h)),key=lambda k:(np.mean([v[0] for v in scores[k]]),-np.mean([v[1] for v in scores[k]]),-k));cal=calibrate(np.concatenate(preds[k]),np.concatenate([c.y[c.va] for c in ctxs]));z=fit(outer,kind,h[k]);return z,apply_cal(z,cal),dict(hp=h[k],search=[dict(hp=p,scores=q) for p,q in zip(h,scores)],calibration=cal.tolist(),inner_splits=[dict(train=c.tr.tolist(),eval=c.va.tolist()) for c in ctxs],site_supervision=not kind.endswith('_Blind'))

def base_score(k,cfg,oc,m,y,s,tr,va,seed,scope,cache,ctxs,outer,w):
    if k=='E_ThreeParentMean':
        parents=['R6_RIDE_Site_NoU','R11_RIDE_Site_LinearEncoder','G1_LogEuclidean'];p=np.mean([pd.read_csv(w/a/'predictions.csv').prob.to_numpy() for a in parents],0);return logit(p.clip(1e-7,1-1e-7)),p,dict(parents=parents,site_supervision=True,weights='equal probability')
    if k=='R6_Matched':
        # Exact R6 design, matched to Generic 4 inner sites and same C/aux grid.
        from v40_models import FoldDesign,SPECS
        sp=SPECS['R6_RIDE_Site_NoU'];fds=[FoldDesign(m,y,s,c.tr,c.va,seed) for c in ctxs];fd=FoldDesign(m,y,s,tr,va,seed);g=[(.003,.6)] if cfg.fixture else [(C,a) for C in [.0003,.003,.03] for a in [.6,1.2]];scores=[];pred=[]
        for C,a in g:
            zz=[f.fit_readout('R6_RIDE_Site_NoU',sp,a,C,f.design(sp,a))[0] for f in fds];pred.append(zz);scores.append([(float(roc_auc_score(y[c.va],z)),float(np.mean(np.logaddexp(0,z)-y[c.va]*z))) for c,z in zip(ctxs,zz)])
        i=max(range(len(g)),key=lambda i:(np.mean([x[0] for x in scores[i]]),-np.mean([x[1] for x in scores[i]]),-i));C,a=g[i];cal=calibrate(np.concatenate(pred[i]),np.concatenate([y[c.va] for c in ctxs]));z=fd.fit_readout('R6_RIDE_Site_NoU',sp,a,C,fd.design(sp,a))[0];return z,apply_cal(z,cal),dict(C=C,aux=a,search=[dict(C=q[0],aux=q[1],scores=v) for q,v in zip(g,scores)],inner_splits=[dict(train=c.tr.tolist(),eval=c.va.tolist()) for c in ctxs],calibration=cal.tolist(),site_supervision=True)
    if k in ('J_GenericFixedAnchor','J_GenericFixedAnchorBlind'):
        aware=k=='J_GenericFixedAnchor';zz=[anchor(m,y,s,c.tr,c.va,seed,aware) for c in ctxs];cal=calibrate(np.concatenate(zz),np.concatenate([y[c.va] for c in ctxs]));z=anchor(m,y,s,tr,va,seed,aware);return z,apply_cal(z,cal),dict(C=.003,aux=.6,site_supervision=aware,calibration=cal.tolist(),inner_splits=[dict(train=c.tr.tolist(),eval=c.va.tolist()) for c in ctxs])
    return old.fit_name(k,oc,m,y,s,tr,va,seed,scope,cache)

def run(cfg):
    assert cfg.group=='ALL' and cfg.scope in ('LOSO8','LOSO22','S20');assert 0<cfg.max_hours<=7.5
    root=Path(cfg.output_root).resolve();root.mkdir(parents=True,exist_ok=True);path=Path(cfg.zip_path);old.restore(root,cfg.resume_zip)
    src=Path(__file__).parent;modules=tuple(old.MODULES)+('v41_split.py','v42_models.py','v42_runner.py','v42_merge.py','v42_all_report.py');source_hash={k:sha(src/k) for k in modules}
    for k in modules:
        p=root/'source_code'/k;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes((src/k).read_bytes())
    all_models=[k for models in GROUPS.values() for k in models];model_names=list(cfg.models or all_models);assert set(model_names)<=set(all_models) and len(model_names)==len(set(model_names));names=BASES+model_names
    primary=['A04_DiseaseSpectral','B03_HOCResidual','C01_StandardizedMargin','D05_StaticThird']; phase1=BASES+[k for k in primary if k in model_names]; phases=[phase1,[k for k in model_names if k not in primary]]
    oc=old.Config(input_root=cfg.input_root,output_root=str(root),dev_sites=cfg.dev_sites,run_full22=cfg.scope=='LOSO22',inner_sites=cfg.inner_sites,seeds=cfg.seeds,fixture=cfg.fixture,threads=cfg.threads)
    # Stop at 7.25h by default; asynchronous external termination cannot be handled, thus checkpoint every completed model.
    class Deadline(Exception):pass
    def alarm(*_):raise Deadline('soft session deadline reached')
    previous=signal.signal(signal.SIGALRM,alarm) if hasattr(signal,'SIGALRM') else None
    if previous is not None:signal.alarm(int(cfg.max_hours*3600))
    ready=False
    try:
        with threadpool_limits(limits=cfg.threads):
            torch.set_num_threads(cfg.threads);devname=('cuda' if torch.cuda.is_available() else 'cpu') if cfg.device=='auto' else cfg.device
            X,y,M,s,dev,full=old.load(oc,root);plan=[]
            for seed in cfg.seeds:
                if cfg.scope=='S20':
                    t=dev[s[dev]=='S20'];plan.extend(dict(tag=f'S20_fold{i}_seed{seed}',scope=cfg.scope,seed=seed,fold=i,train=t[a].tolist(),eval=t[b].tolist()) for i,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=1201).split(t,y[t])))
                else:
                    ids=full if cfg.scope=='LOSO22' else dev;sites=oc.full_sites if cfg.scope=='LOSO22' else oc.dev_sites
                    plan.extend(dict(tag=f'{cfg.scope}_{g}_seed{seed}',scope=cfg.scope,seed=seed,fold=i,train=ids[s[ids]!=g].tolist(),eval=ids[s[ids]==g].tolist()) for i,g in enumerate(sites))
            common=dict(scope=cfg.scope,fixture=cfg.fixture,seeds=list(cfg.seeds),inner_sites=cfg.inner_sites,dev_sites=list(cfg.dev_sites),x_hash=old.arrsha(X),y_hash=old.arrsha(y),ids=M.subject_id.tolist(),sources=source_hash,plan_sha=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest(),roi_mapping='historical first 90 columns; unverified anatomy',inference='individual BOLD only')
            contract=canon(dict(**common,group=cfg.group,models=names,device=devname,phases=phases));cp=root/'contracts'/'v42_contract.json'
            if cp.exists() and json.loads(cp.read_text())!=contract:raise RuntimeError('Resume contract mismatch: use a new output root')
            jw(cp,contract);jw(root/'contracts'/'plan.json',plan);M.to_csv(root/'contracts'/'manifest.csv',index=False);ready=True
            assert not cfg.baseline_zip, 'All-in-one shares baselines automatically; separate group ZIPs cannot be resumed'
            for filename in ('paired_bootstrap.csv','paired_by_unit.csv','ranking.csv','group_status.json','selections.json','summary_error.txt','last_error.txt'):
                (root/'reports'/filename).unlink(missing_ok=True)
            report(root,contract,plan,names);pack(root,path)
            m,_=features(X,reps=oc.reps,controls=0);m=prepare_matrices(m);spectral_bank(m);count=0
            for phase in phases:
                if not phase:continue
                for j in plan:
                    if all((root/'jobs'/j['tag']/k/'DONE.json').exists() and (root/'jobs'/j['tag']/k/'predictions.csv').exists() for k in phase):continue
                    tr=np.array(j['train']);va=np.array(j['eval']);seed=j['seed'];w=root/'jobs'/j['tag'];w.mkdir(parents=True,exist_ok=True)
                    assert not set(tr)&set(va)
                    if cfg.scope!='S20':assert not set(s[tr])&set(s[va])
                    splits=old.splits(y,s,tr,cfg.scope,seed,cfg.inner_sites);ctxs=[Context(X,m,y,s,a,b,seed,devname) for a,b in splits];outer=Context(X,m,y,s,tr,va,seed,devname);cache={}
                    for k in phase:
                        d=w/k;p=d/'predictions.csv';q=d/'DONE.json'
                        if p.exists() and q.exists():assert sha(p)==json.loads(q.read_text())['prediction_sha'];continue
                        print('RUN',j['tag'],k,flush=True);d.mkdir(exist_ok=True)
                        if k in BASES:z,prob,sel=base_score(k,cfg,oc,m,y,s,tr,va,seed,cfg.scope,cache,ctxs,outer,w)
                        else:z,prob,sel=select(ctxs,outer,k,cfg.fixture)
                        assert len(prob)==len(va) and np.isfinite(prob).all()
                        frame=pd.DataFrame(dict(scope=cfg.scope,job=j['tag'],seed=seed,fold=j['fold'],model=k,site=s[va],subject_id=M.iloc[va].subject_id.to_numpy(),subject_index=va,label=y[va],score=z,prob=prob,site_supervision=sel['site_supervision']));tmp=p.with_suffix('.tmp');frame.to_csv(tmp,index=False);tmp.replace(p);jw(q,dict(prediction_sha=sha(p),selection=sel));count+=1
                        report(root,contract,plan,names);pack(root,path)
                        if cfg.max_models and count>=cfg.max_models:return path
                    del ctxs,outer,cache
            return path
    except Deadline as e:
        print(e,flush=True)
        if not ready:raise
        return path
    except BaseException:
        if ready:
            (root/'reports').mkdir(exist_ok=True);(root/'reports'/'last_error.txt').write_text(traceback.format_exc())
        raise
    finally:
        if previous is not None:signal.alarm(0);signal.signal(signal.SIGALRM,previous)
        if ready:
            report(root,contract,plan,names)
            # Save first, then add more expensive paired statistics. A completed-model archive exists even if analysis is interrupted.
            pack(root,path)
            from v42_all_report import summarize
            try:
                with threadpool_limits(limits=cfg.threads):summarize(root,contract,plan,bootstrap=1000)
            except Exception:
                (root/'reports'/'summary_error.txt').write_text(traceback.format_exc());raise
            finally:pack(root,path)
