"""Single-process training worker + separate watchdog. No data/weights in output ZIP."""
import os,sys,json,time,hashlib,zipfile,traceback,signal,subprocess,shutil
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
import torch
import v41_runner as old
from v40_features import shrink_corr,spectral,vec
from v36_features import fc_pearson
from v41_geometry import prepare_matrices
from v40_models import calibrate,apply_cal
from v42_runner import pack
from v42_models import Context
from v44_models import MODELS,PRIMARY,PAIRS,aware_of,init_data,fit

HIST=['A04_DiseaseSpectral','E_ThreeParentMean','J_GenericNonlinear','J_GenericFixedAnchor','J_GenericFixedAnchorBlind','B03_HOCResidual','D05_StaticThird','R6_Matched']

def read(p):return json.loads(Path(p).read_text())
def rootof(c):return Path(c['output_root']).resolve()
def contract_paths(root):return root/'contracts'/'v44_contract.json',root/'contracts'/'plan.json'
def completed(root,j,k):
    d=root/'jobs'/j['tag']/k;p=d/'predictions.csv';q=d/'DONE.json'
    if p.exists() and q.exists():
        if old.sha(p)!=read(q)['prediction_sha']:raise RuntimeError('Prediction checksum mismatch: '+str(p))
        return True
    return False

def hist_import(root,contract,plan,refpath):
    if contract['fixture']:return
    with zipfile.ZipFile(refpath) as z:
        assert z.testzip() is None;c=json.loads(z.read('contract.json'));assert c['x_hash']==contract['x_hash'] and c['y_hash']==contract['y_hash'] and c['ids']==contract['ids'] and not c['fixture']
        hp=json.loads(z.read('plan.json'));d=pd.read_csv(z.open('predictions.csv'));m=pd.read_csv(root/'contracts'/'manifest.csv');out=[]
        for j in plan:
            site=j['site'];a=next(p for p in hp if p['tag']==f'LOSO8_{site}_seed{j["seed"]}')
            assert a['train']==j['train'] and a['eval']==j['eval']
            for k in HIST:
                g=d[(d.job==a['tag'])&(d.model==k)].copy();assert g.subject_index.tolist()==j['eval'] and g.subject_id.tolist()==m.iloc[j['eval']].subject_id.tolist() and g.label.tolist()==m.iloc[j['eval']].label.tolist()
                g['job']=j['tag'];g['scope']=contract['scope'];g['fold']=j['fold'];g['model']='Hist_'+k;g['provenance']='v42_saved_predictions_original_selection';out.append(g)
        pd.concat(out,ignore_index=True).to_csv(root/'reports'/'historical_references.csv',index=False)
        old.jw(root/'reports'/'historical_provenance.json',dict(original_result_sha=c['original_result_sha'],reference_bundle_sha=old.sha(refpath),source_protocol='LOSO8 seed42, original v42 model-specific selection; comparison only',models=HIST))

def status(root,contract,plan,session_start,session_completed,current=None,stage='RUN',detail=None):
    names=contract['models'];pending=[dict(job=j['tag'],model=k) for j in plan for k in names if not completed(root,j,k)];expected=len(plan)*len(names);done=expected-len(pending);r=root/'reports';r.mkdir(exist_ok=True)
    st=dict(scope=contract['scope'],fixture=contract['fixture'],complete=not pending,expected=expected,completed=done,pending_count=len(pending),pending=pending,session_completed=session_completed,current=current,stage=stage,elapsed_seconds=round(time.time()-session_start,1),detail=detail,external_validated=False,novelty_confirmed=False)
    old.jw(r/'STATUS.json',st);log=r/'progress.csv';pd.DataFrame([{k:st[k] for k in ['completed','expected','pending_count','session_completed','current','stage','elapsed_seconds']}|{'timestamp':time.time()}]).to_csv(log,index=False,mode='a',header=not log.exists());print(f'[Progress] {done}/{expected} | Completed={done} | Pending={len(pending)} | Session={session_completed} | Current={current} | Stage={stage} | Elapsed={st["elapsed_seconds"]:.0f}s',flush=True)
    return st

def report(root,contract,plan,bootstrap=0):
    r=root/'reports';r.mkdir(exist_ok=True);frames=[];select=[];runs=[];md=pd.read_csv(root/'contracts'/'manifest.csv')
    for j in plan:
        for k in contract['models']:
            if not completed(root,j,k):continue
            folder=root/'jobs'/j['tag']/k;g=pd.read_csv(folder/'predictions.csv');q=read(folder/'DONE.json');ix=g.subject_index.to_numpy();assert ix.tolist()==j['eval'] and g.model.eq(k).all() and g.job.eq(j['tag']).all();assert g.subject_id.tolist()==md.iloc[ix].subject_id.tolist() and g.label.tolist()==md.iloc[ix].label.tolist() and g.site.tolist()==md.iloc[ix].site.tolist();assert np.isfinite(g.prob).all() and g.prob.between(0,1).all();g['provenance']='v44_new_training';frames.append(g);select.append(dict(job=j['tag'],model=k,**q['selection']));runs.append(dict(job=j['tag'],model=k,seconds=q['seconds'],**{f'inner{i+1}_seconds':v for i,v in enumerate(q['inner_seconds'])},outer_seconds=q['outer_seconds']))
    old.jw(r/'selections.json',select);pd.DataFrame(runs).to_csv(r/'runtime_by_model.csv',index=False)
    hist=r/'historical_references.csv'
    if hist.exists():frames.append(pd.read_csv(hist))
    if not frames:return
    d=pd.concat(frames,ignore_index=True);assert not d.duplicated(['job','model','subject_id']).any();d.to_csv(r/'all_predictions.csv',index=False)
    f=pd.DataFrame([dict(job=j,model=k,site=g.site.iloc[0],n=len(g),site_supervision=bool(g.site_supervision.iloc[0]),provenance=g.provenance.iloc[0],**old.metrics(g)) for (j,k),g in d.groupby(['job','model'])]);f.to_csv(r/'fold_metrics.csv',index=False)
    rows=[];expected={j['tag'] for j in plan}
    for k,g in f.groupby('model'):
        rows.append(dict(model=k,complete=set(g.job)==expected,completed_jobs=len(g),expected_jobs=len(plan),site_supervision=bool(g.site_supervision.iloc[0]),provenance=g.provenance.iloc[0],**{'mean_'+m:g[m].mean() for m in ['auc','nll','brier','auprc']}))
    rank=pd.DataFrame(rows).sort_values(['complete','mean_auc'],ascending=False);rank.to_csv(r/'ranking.csv',index=False);rank[rank.complete].to_csv(r/'ranking_complete.csv',index=False)
    pairs=[];summ=[];rng=np.random.default_rng(43026)
    for k,refs in PAIRS.items():
        for ref in refs:
            a=d[d.model==k].merge(d[d.model==ref],on=['job','site','subject_id','label'],suffixes=('_a','_b'));deltas=[];boots=[];sites=[]
            for j,g in a.groupby('job'):
                y=g.label.to_numpy();p=g.prob_a.to_numpy();q=g.prob_b.to_numpy();delta=roc_auc_score(y,p)-roc_auc_score(y,q);deltas.append(delta);sites.append(j);pairs.append(dict(model=k,reference=ref,job=j,site=g.site.iloc[0],n=len(g),delta_auc=delta))
                if bootstrap:
                    pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);wp=rng.multinomial(len(pos),np.full(len(pos),1/len(pos)),size=bootstrap);wn=rng.multinomial(len(neg),np.full(len(neg),1/len(neg)),size=bootstrap)
                    def cmp(x):return (x[pos,None]>x[None,neg]).astype(float)+.5*(x[pos,None]==x[None,neg])
                    boots.append(((wp@(cmp(p)-cmp(q)))*wn).sum(1)/(len(pos)*len(neg)))
            if deltas:
                row=dict(model=k,reference=ref,complete_both=set(sites)==expected,n_units=len(sites),mean_delta_auc=float(np.mean(deltas)),wins=int(np.sum(np.array(deltas)>0)))
                if boots:row.update(ci_lo=float(np.quantile(np.mean(boots,0),.025)),ci_hi=float(np.quantile(np.mean(boots,0),.975)),note='fixed predictions, within-site stratified paired bootstrap; exploratory selected sites')
                summ.append(row)
    pd.DataFrame(pairs).to_csv(r/'paired_by_unit.csv',index=False);pd.DataFrame(summ).to_csv(r/'paired_summary.csv',index=False)
    if bootstrap:pd.DataFrame(summ).to_csv(r/'paired_bootstrap.csv',index=False)

def stage_log(root,stage,seconds):
    p=root/'reports'/'runtime_by_stage.csv';p.parent.mkdir(exist_ok=True);d=pd.DataFrame([dict(stage=stage,seconds=seconds,timestamp=time.time())]);d.to_csv(p,index=False,mode='a',header=not p.exists())

def worker(c):
    root=rootof(c);root.mkdir(parents=True,exist_ok=True);r=root/'reports';r.mkdir(exist_ok=True);start=c['session_start'];path=Path(c['zip_path']);src=Path(__file__).parent;plan=[];contract=None;count=0
    if c['resume_zip']:old.restore(root,c['resume_zip'])
    mods=sorted(src.glob('*.py'));source_hash={p.name:old.sha(p) for p in mods};cp,pp=contract_paths(root)
    if cp.exists():
        assert read(cp)['sources']==source_hash,'Source changed; use fresh output directory'
    for p in mods:
        dest=root/'source_code'/p.name;dest.parent.mkdir(exist_ok=True);shutil.copyfile(p,dest)
    names=c['models'];assert len(names)==len(set(names)) and set(names)<=set(MODELS)
    # All eight historical sites are loaded. Only selected sites become outer test targets.
    targets=c['targets'];assert set(targets)<=set(old.DEV) and len(targets)==len(set(targets)) and len(targets)>0
    with threadpool_limits(limits=c['threads']):
        torch.set_num_threads(c['threads']);dev='cuda' if c['device']=='auto' and torch.cuda.is_available() else 'cpu' if c['device']=='auto' else c['device'];assert dev=='cpu' or torch.cuda.is_available()
        print(f'[Setup] Real={not c["fixture"]} | Planned {len(targets)*len(names)} | target={targets} | device={dev}',flush=True);t=time.monotonic();oc=old.Config(input_root=c['input_root'],output_root=str(root),run_full22=False,fixture=c['fixture'],threads=c['threads'],seeds=(42,));X,y,M,s,ids,_=old.load(oc,root);stage_log(root,'load_and_qc',time.monotonic()-t)
        for i,g in enumerate(targets):plan.append(dict(tag=f'LOSO8_PILOT_{g}_seed42',scope='LOSO8_PILOT',seed=42,site=g,fold=i,train=ids[s[ids]!=g].tolist(),eval=ids[s[ids]==g].tolist()))
        contract=dict(version='v44',scope='LOSO8_PILOT',fixture=c['fixture'],seeds=[42],target_sites=targets,source_pool=list(old.DEV),models=names,inner_sites=c['inner_sites'],epochs=c['epochs'],threads=c['threads'],device=dev,sources=source_hash,x_hash=old.arrsha(X),y_hash=old.arrsha(y),ids=M.subject_id.tolist(),plan_sha=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest(),roi_mapping='historical first 90 columns; anatomy unverified',inference='individual BOLD only',selection='fixed C=0.0003, aux=0.3; two source-only LOSO splits for calibration; no outer tuning',history='selected targets based on v42 development observations; exploratory')
        if cp.exists():assert read(cp)==contract,'Resume contract mismatch. Change output path for new config.'
        old.jw(cp,contract);old.jw(pp,plan);M.to_csv(root/'contracts'/'manifest.csv',index=False)
        hist_import(root,contract,plan,c['refpath']);(r/'paired_bootstrap.csv').unlink(missing_ok=True);(r/'last_error.txt').unlink(missing_ok=True);old.jw(root/'validated_session.json',{'session_start':start});old.jw(r/'session_settings.json',dict(max_hours=c['max_hours'],stop_launch_seconds=c['stop_launch_seconds'],max_models=c['max_models'],session_start=start));status(root,contract,plan,start,count,stage='FEATURES');report(root,contract,plan);pack(root,path)
        t=time.monotonic();fc=fc_pearson(X);corr=shrink_corr(fc);m=prepare_matrices(dict(fc=fc,corr=corr,log=vec(spectral(corr,'log'))));init_data(m,X);stage_log(root,'static_spectral_features',time.monotonic()-t)
        # Phase order prioritizes all targets of each main hypothesis. Context caches are per outer fold.
        contexts={};runtime={};current=None
        try:
            for k in [n for n in PRIMARY if n in names]:
                for j in plan:
                    if completed(root,j,k):continue
                    elapsed=time.time()-start;estimate=np.median(runtime.get(k,[])) if runtime.get(k) else (90 if k.startswith('A08') else 30)
                    if elapsed+max(60,1.5*estimate)>c['stop_launch_seconds']:
                        status(root,contract,plan,start,count,stage='STOP_LAUNCH',detail='remaining budget insufficient');return
                    current=f'{j["site"]}/{k}';status(root,contract,plan,start,count,current,'START');t=time.monotonic();tr=np.asarray(j['train']);va=np.asarray(j['eval']);assert not set(tr)&set(va) and not set(s[tr])&set(s[va]);seed=j['seed']
                    if j['tag'] not in contexts:
                        spl=old.splits(y,s,tr,'LOSO8',seed,c['inner_sites']);contexts[j['tag']]=([Context(X,m,y,s,a,b,seed,dev) for a,b in spl],Context(X,m,y,s,tr,va,seed,dev))
                    inn,outer=contexts[j['tag']];zz=[];yy=[];di=[];times=[]
                    for i,ctx in enumerate(inn):
                        print(f'  [Inner {i+1}/{len(inn)}] {current}',flush=True);tt=time.monotonic();z,a=fit(ctx,k,c['epochs']);times.append(time.monotonic()-tt);zz.append(z);yy.append(y[ctx.va]);di.append(a)
                    cal=calibrate(np.concatenate(zz),np.concatenate(yy));print('  [Outer refit]',current,flush=True);tt=time.monotonic();z,diag=fit(outer,k,c['epochs']);outer_seconds=time.monotonic()-tt;prob=apply_cal(z,cal);assert np.isfinite(prob).all()
                    d=root/'jobs'/j['tag']/k;d.mkdir(parents=True,exist_ok=True);p=d/'predictions.csv';f=pd.DataFrame(dict(scope=contract['scope'],job=j['tag'],seed=seed,fold=j['fold'],model=k,site=s[va],subject_id=M.iloc[va].subject_id.to_numpy(),subject_index=va,label=y[va],score=z,prob=prob,site_supervision=aware_of(k)));tmp=p.with_suffix('.tmp');f.to_csv(tmp,index=False);tmp.replace(p);dur=time.monotonic()-t
                    old.jw(d/'DONE.json',dict(prediction_sha=old.sha(p),seconds=dur,inner_seconds=times,outer_seconds=outer_seconds,selection=dict(site_supervision=aware_of(k),calibration=cal.tolist(),inner_splits=[dict(train=x.tr.tolist(),eval=x.va.tolist()) for x in inn],inner_diagnostics=di,outer_diagnostics=diag)))
                    count+=1;runtime.setdefault(k,[]).append(dur);status(root,contract,plan,start,count,current,'DONE');report(root,contract,plan);pack(root,path)
                    if c['max_models'] and count>=c['max_models']:return
                # Context caches can be large; keep only anchors, W3 and spectral normalization. No raw targets are fitted.
                for inner,outer in contexts.values():
                    for ctx in [*inner,outer]:
                        for key in list(ctx.cache):
                            if key=='phase' or (isinstance(key,tuple) and key[0]=='base'):ctx.cache.pop(key,None)
        except BaseException:
            (r/'last_error.txt').write_text(traceback.format_exc());status(root,contract,plan,start,count,current,'ERROR');pack(root,path);raise
        finally:
            status(root,contract,plan,start,count,stage='TRAINING_EXIT');report(root,contract,plan);pack(root,path)

def finalize(c):
    root=rootof(c);cp,pp=contract_paths(root)
    if not cp.exists() or not pp.exists() or not (root/'validated_session.json').exists() or read(root/'validated_session.json')['session_start']!=c['session_start']:return
    contract=read(cp);plan=read(pp);r=root/'reports';prior=read(r/'STATUS.json') if (r/'STATUS.json').exists() else {};status(root,contract,plan,c['session_start'],prior.get('session_completed',0),stage='FINALIZING');report(root,contract,plan);pack(root,c['zip_path']);t=time.monotonic()
    with threadpool_limits(limits=c['threads']):report(root,contract,plan,bootstrap=c['bootstrap'])
    stage_log(root,'final_bootstrap',time.monotonic()-t);status(root,contract,plan,c['session_start'],prior.get('session_completed',0),stage='COMPLETE_OR_PARTIAL');pack(root,c['zip_path'])

def kill(proc):
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=5)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=5)

def supervise(c):
    # The timer begins in the notebook before extraction/imports. Linux/Kaggle child process group is killable.
    assert 0<c['max_hours']<=5;root=rootof(c);root.mkdir(parents=True,exist_ok=True);(root/'validated_session.json').unlink(missing_ok=True);p=root/'run_config.json';old.jw(p,c);env=dict(os.environ,OMP_NUM_THREADS=str(c['threads']),MKL_NUM_THREADS=str(c['threads']),OPENBLAS_NUM_THREADS=str(c['threads']),PYTHONUNBUFFERED='1');planned=len(c['targets'])*len(c['models']);start=c['session_start'];hard=start+c['max_hours']*3600;train_end=hard-20*60 if c['max_hours']>=1 else start+c['max_hours']*3600*.75;final_end=hard-5*60 if c['max_hours']>=1 else start+c['max_hours']*3600*.95
    def launch(mode,end):
        if time.time()>=end:return None,'budget_exhausted'
        proc=subprocess.Popen([sys.executable,'-u',__file__,mode,str(p)],env=env,start_new_session=True);reason='normal';last=0
        try:
            while proc.poll() is None:
                now=time.time();
                if now>=end:reason='deadline';kill(proc);break
                if now-last>=60:
                    sp=root/'reports'/'STATUS.json';st=read(sp) if sp.exists() else {};print(f'[Heartbeat {mode}] Completed={st.get("completed",0)}/{planned} | Pending={st.get("pending_count",planned)} | Current={st.get("current")} | elapsed={(now-start)/60:.1f}min | remaining={(hard-now)/60:.1f}min',flush=True);last=now
                time.sleep(min(2,max(.05,end-now)))
        finally:kill(proc)
        return proc.returncode,reason
    code,reason=launch('worker',train_end);print('[Watchdog] training exit',code,reason,flush=True);fcode,freason=launch('finalize',final_end);print('[Watchdog] finalize exit',fcode,freason,flush=True);print('Archive:',c['zip_path'],flush=True)
    if code not in (0,None) and reason!='deadline':raise RuntimeError('Training failed; inspect last_error.txt and archive')
    if fcode not in (0,None) and freason!='deadline':raise RuntimeError('Finalization failed; last valid archive preserved')

if __name__=='__main__':
    mode=sys.argv[1];c=read(sys.argv[2]);{'worker':worker,'finalize':finalize}[mode](c)
