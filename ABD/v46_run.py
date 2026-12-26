"""Full22 confirmation + separate original LOSO8 mechanisms + strict training. Atomic ZIP checkpoints."""
import os,sys,json,time,hashlib,shutil,traceback
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
import v41_runner as old
from v42_runner import pack
from v45_run import completed, stage_log, read
from v45_models import init_data,skew
from v42_models import Context,spectral_bank
from v40_features import shrink_corr,spectral,vec
from v36_features import fc_pearson
from v41_geometry import prepare_matrices
from v40_models import calibrate,apply_cal
from v46_models import GROUPS,PAIRS,aware,fit,strict_splits
from v46_solver import install
install()

def rootof(c):return Path(c['output_root']).resolve()
def plan_for(c,s,dev,full):
    plan=[]
    for group in c['groups']:
        pool=dev if group=='F10' else full
        targets=[k for k in (old.DEV if group=='F10' else old.FULL) if k in c['targets']]
        for i,g in enumerate(targets):
            tr=pool[s[pool]!=g];va=pool[s[pool]==g];assert len(va)>0 and not set(tr)&set(va) and not set(s[tr])&set(s[va]);plan.append(dict(tag=f'{group}_{g}_seed42',scope=group,seed=42,site=g,fold=i,train=tr.tolist(),eval=va.tolist(),models=GROUPS[group]))
    return plan

def tasks(plan):
    # Primary endpoints first, interleave full/strict main baselines by model, mechanism thereafter.
    for group,k in [('FULL','F10_ABDDiseaseGraph'),('FULL','F00_GenericMatched'),('STRICT','F10_Strict'),('STRICT','F00_Strict'),('FULL','F02_RawAnti'),('STRICT','F02_Strict'),('FULL','F06_ABConcat'),('STRICT','F06_Strict')]:
        for j in plan:
            if j['scope']==group:yield j,k
    done={'FULL':set(GROUPS['FULL'][:4]),'STRICT':set(GROUPS['STRICT']),'F10':set()}
    for group in ['FULL','F10']:
        for k in GROUPS[group]:
            if k in done[group]:continue
            for j in plan:
                if j['scope']==group:yield j,k

def status(root,plan,c,count,stage,current=None):
    pending=[dict(job=j['tag'],model=k) for j,k in tasks(plan) if not completed(root,j,k)];total=sum(len(j['models']) for j in plan);r=root/'reports';r.mkdir(exist_ok=True)
    st=dict(complete=not pending,fixture=c['fixture'],expected=total,completed=total-len(pending),pending_count=len(pending),pending=pending,session_completed=count,stage=stage,current=current,elapsed_seconds=round(time.time()-c['session_start'],1),external_validated=False,novelty_confirmed=False)
    st['groups']={g:{'expected':sum(len(j['models']) for j in plan if j['scope']==g),'pending':sum(x['job'].startswith(g+'_') for x in pending)} for g in c['groups']};old.jw(r/'STATUS.json',st);p=r/'progress.csv';pd.DataFrame([{k:st[k] for k in ('expected','completed','pending_count','session_completed','stage','current','elapsed_seconds')}]).to_csv(p,index=False,mode='a',header=not p.exists());print(f'[Progress] {st["completed"]}/{total} | Pending={len(pending)} | {current} | {stage} | {st["elapsed_seconds"]:.0f}s',flush=True)
    return st

def report(root,plan,c,bootstrap=0):
    r=root/'reports';frames=[];runs=[];sel=[];manifest=pd.read_csv(root/'contracts'/'manifest.csv')
    for j,k in tasks(plan):
        if not completed(root,j,k):continue
        folder=root/'jobs'/j['tag']/k;g=pd.read_csv(folder/'predictions.csv');q=read(folder/'DONE.json');ix=g.subject_index.to_numpy();assert ix.tolist()==j['eval'] and g.model.eq(k).all() and g.job.eq(j['tag']).all();assert g.subject_id.tolist()==manifest.iloc[ix].subject_id.tolist() and g.label.tolist()==manifest.iloc[ix].label.tolist();assert np.isfinite(g.prob).all() and g.prob.between(0,1).all();frames.append(g);runs.append(dict(scope=j['scope'],job=j['tag'],model=k,seconds=q['seconds']));sel.append(dict(scope=j['scope'],job=j['tag'],model=k,**q['selection']))
    if not frames:return
    d=pd.concat(frames,ignore_index=True);assert not d.duplicated(['job','model','subject_id']).any();d.to_csv(r/'all_predictions.csv',index=False);pd.DataFrame(runs).to_csv(r/'runtime_by_model.csv',index=False);old.jw(r/'selections.json',sel)
    f=pd.DataFrame([dict(scope=a,job=b,model=k,site=g.site.iloc[0],n=len(g),site_supervision=bool(g.site_supervision.iloc[0]),**old.metrics(g)) for (a,b,k),g in d.groupby(['scope','job','model'])]);f['subset']=np.where(f.site.isin(old.DEV),'development8','expanded14');f.to_csv(r/'fold_metrics.csv',index=False)
    rows=[];pairs=[];summ=[]
    for group in c['groups']:
        js=[j for j in plan if j['scope']==group]; expected={j['tag'] for j in js};g0=f[f.scope==group];dd=d[d.scope==group]
        for subset in ['all','development8','expanded14']:
            q=g0 if subset=='all' else g0[g0.subset==subset]; exp=expected if subset=='all' else {j['tag'] for j in js if (j['site'] in old.DEV)==(subset=='development8')}
            if not exp:continue
            for k,g in q.groupby('model'):
                rows.append(dict(scope=group,subset=subset,model=k,complete=set(g.job)==exp,completed_jobs=len(g),expected_jobs=len(exp),site_supervision=bool(g.site_supervision.iloc[0]),**{'mean_'+m:g[m].mean() for m in ['auc','nll','brier','auprc']}))
        for k,ref in PAIRS[group]:
            a=dd[dd.model==k].merge(dd[dd.model==ref],on=['job','site','subject_id','label'],suffixes=('_a','_b'));bs={};ds={}
            for j,g in a.groupby('job'):
                y=g.label.to_numpy();p=g.prob_a.to_numpy();q=g.prob_b.to_numpy();site=g.site.iloc[0];delta=roc_auc_score(y,p)-roc_auc_score(y,q);ds[j]=(site,delta);pairs.append(dict(scope=group,model=k,reference=ref,job=j,site=site,delta_auc=delta))
                if bootstrap:
                    rng=np.random.default_rng(int(hashlib.sha256(f'{group}/{k}/{ref}/{j}'.encode()).hexdigest()[:8],16));pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);wp=rng.multinomial(len(pos),np.full(len(pos),1/len(pos)),size=bootstrap);wn=rng.multinomial(len(neg),np.full(len(neg),1/len(neg)),size=bootstrap)
                    def cmp(x):return (x[pos,None]>x[None,neg]).astype(float)+.5*(x[pos,None]==x[None,neg])
                    bs[j]=((wp@(cmp(p)-cmp(q)))*wn).sum(1)/(len(pos)*len(neg))
            for subset in ['all','development8','expanded14']:
                exp=expected if subset=='all' else {j['tag'] for j in js if (j['site'] in old.DEV)==(subset=='development8')}; keys=sorted(exp&set(ds));v=np.array([ds[j][1] for j in keys]);
                if not len(v):continue
                row=dict(scope=group,subset=subset,model=k,reference=ref,complete_both=set(keys)==exp,n_units=len(v),mean_delta_auc=v.mean(),wins=int((v>0).sum()))
                if bootstrap:
                    b=np.mean([bs[j] for j in keys],axis=0);rng=np.random.default_rng(4626);sb=v[rng.integers(0,len(v),(bootstrap,len(v)))].mean(1);row.update(ci_lo=np.quantile(b,.025),ci_hi=np.quantile(b,.975),site_boot_lo=np.quantile(sb,.025),site_boot_hi=np.quantile(sb,.975),note='fixed predictions, paired within-site bootstrap; site bootstrap separately; no retraining uncertainty')
                summ.append(row)
    cross=[]
    for a,b in [('F10_ABDDiseaseGraph','F10_Strict'),('F00_GenericMatched','F00_Strict'),('F02_RawAnti','F02_Strict'),('F06_ABConcat','F06_Strict')]:
        u=d[(d.scope=='FULL')&(d.model==a)].merge(d[(d.scope=='STRICT')&(d.model==b)],on=['site','subject_id','label'],suffixes=('_site','_strict'))
        for site,g in u.groupby('site'):
            cross.append(dict(site=site,site_model=a,strict_model=b,n=len(g),auc_site=roc_auc_score(g.label,g.prob_site),auc_strict=roc_auc_score(g.label,g.prob_strict),delta_strict_minus_site=roc_auc_score(g.label,g.prob_strict)-roc_auc_score(g.label,g.prob_site)))
    pd.DataFrame(cross,columns=['site','site_model','strict_model','n','auc_site','auc_strict','delta_strict_minus_site']).to_csv(r/'strict_vs_site.csv',index=False)
    rank=pd.DataFrame(rows).sort_values(['scope','subset','complete','mean_auc'],ascending=[True,True,False,False]);rank.to_csv(r/'ranking.csv',index=False);rank[rank.complete].to_csv(r/'ranking_complete.csv',index=False);pd.DataFrame(pairs).to_csv(r/'paired_by_unit.csv',index=False);pd.DataFrame(summ).to_csv(r/'paired_summary.csv',index=False)
    if bootstrap:
        pd.DataFrame(summ).to_csv(r/'paired_bootstrap.csv',index=False)
        gates=[]
        for group,k,ref in [('FULL','F10_ABDDiseaseGraph','F00_GenericMatched'),('STRICT','F10_Strict','F00_Strict')]:
            for subset in ['all','expanded14']:
                z=next((v for v in summ if v['scope']==group and v['subset']==subset and v['model']==k and v['reference']==ref),None)
                if z is None:continue
                gates.append(dict(scope=group,subset=subset,complete=z['complete_both'],delta=float(z['mean_delta_auc']),target_delta=.01,positive_site_majority=bool(z['wins']>z['n_units']/2),ci_positive=bool(z['ci_lo']>0),site_ci_positive=bool(z['site_boot_lo']>0)))
        old.jw(r/'decision_gates.json',dict(primary=gates,external_validation_required=True,mechanism_controls_required=True,not_sota_claim=True))

def worker(c):
    root=rootof(c);root.mkdir(parents=True,exist_ok=True);r=root/'reports';r.mkdir(exist_ok=True);path=Path(c['zip_path']);count=0;cp=root/'contracts'/'v46_contract.json';pp=root/'contracts'/'plan.json'
    if c['resume_zip']:old.restore(root,c['resume_zip'])
    src=Path(__file__).parent;mods=sorted(src.glob('*.py'));hashes={p.name:old.sha(p) for p in mods}
    assert hashes['v45_models.py']==c['frozen_v45_sha'],'F10 source hash differs'
    if cp.exists():assert read(cp)['sources']==hashes
    for p in mods:
        dest=root/'source_code'/p.name;dest.parent.mkdir(exist_ok=True);shutil.copyfile(p,dest)
    with threadpool_limits(limits=c['threads']):
        t=time.monotonic();oc=old.Config(input_root=c['input_root'],output_root=str(root),run_full22=bool(set(c['groups'])&{'FULL','STRICT'}),fixture=c['fixture'],threads=c['threads']);X,y,M,s,dev,full=old.load(oc,root);stage_log(root,'load_qc',time.monotonic()-t)
        plan=plan_for(c,s,dev,full);assert plan
        contract=dict(version='v46',fixture=c['fixture'],groups=c['groups'],targets=c['targets'],seed=42,inner_sites=c['inner_sites'],threads=c['threads'],sources=hashes,x_hash=old.arrsha(X),y_hash=old.arrsha(y),ids=M.subject_id.tolist(),plan_sha=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest(),frozen_f10_source=c['frozen_v45_sha'],full_eligible=full.tolist(),dev_eligible=dev.tolist(),primary='FULL F10 vs F00; STRICT F10 vs F00',strict='site only outer split/QC/evaluation; fit receives dummy site array; subject-stratified calibration',roi_mapping='historical first 90 columns; anatomy unverified',selection='no outer tuning; A04 fixed modal dev configuration, fixed ridge/log C',solver='matrix-free L-BFGS-B, same v45 L2/BCE/ranking objective and pair RNG, numerical solver differs',inference='individual BOLD only; no target adaptation')
        if cp.exists():assert read(cp)==contract,'Resume contract mismatch; do not mix scientific configurations'
        old.jw(cp,contract);old.jw(pp,plan);M.to_csv(root/'contracts'/'manifest.csv',index=False);old.jw(root/'validated_session.json',{'session_start':c['session_start']});(r/'last_error.txt').unlink(missing_ok=True);(r/'paired_bootstrap.csv').unlink(missing_ok=True);status(root,plan,c,count,'FEATURES');pack(root,path)
        t=time.monotonic();fc=fc_pearson(X);corr=shrink_corr(fc);m=prepare_matrices(dict(fc=fc,corr=corr,log=vec(spectral(corr,'log'))));init_data(m,X)
        if 'FULL' in c['groups']:
            ev,u=np.linalg.eigh(corr);ev=ev.clip(1e-5);m['spectra']={a:((u*(np.log(ev) if a==0 else (ev**a-1)/a)[:,None,:])@u.swapaxes(-1,-2)).astype('float32') for a in (.25,1.,0.)};del ev,u
        for unused in ('power','oas_log','oas_shrinkage','shuffle'):
            # frozen_fit logs OAS quantiles only for F01, which is not scheduled.
            if unused in m:del m[unused]
        if 'F10' in c['groups']:
            ev,u=np.linalg.eigh(corr);w=(u*(ev.clip(1e-5)**(-.25))[:,None,:])@u.swapaxes(-1,-2);m['partial_omega']=skew(w@m['anti']@w).astype('float32');del w,ev,u
        old.jw(r/'parity_audit.json',m['audit']);stage_log(root,'features',time.monotonic()-t);pack(root,path)
        # Never retain fold design caches across outer jobs: bounded memory.
        dummy=np.full(len(y),'POOLED');current=None;runtime={}
        try:
            for j,k in tasks(plan):
                if completed(root,j,k):continue
                estimate=np.median(runtime.get(k,[60]));elapsed=time.time()-c['session_start']
                if elapsed+max(60,1.5*estimate)>c['stop_launch_seconds']:status(root,plan,c,count,'STOP_LAUNCH');break
                current=f'{j["scope"]}/{j["site"]}/{k}';status(root,plan,c,count,'START',current);t=time.monotonic();tr=np.array(j['train']);va=np.array(j['eval']);strict=j['scope']=='STRICT';ss=dummy if strict else s
                spl=strict_splits(tr,y,42,c['inner_sites']) if strict else old.splits(y,s,tr,'LOSO22',42,c['inner_sites']);zz=[];yy=[];di=[]
                for ii,(a,b) in enumerate(spl):
                    assert set(a)|set(b)==set(tr) and not set(a)&set(b) and not set(b)&set(va)
                    if not strict:assert not set(s[a])&set(s[b])
                    print(f'  [Inner {ii+1}/{len(spl)}] {current}',flush=True);z,q=fit(Context(X,m,y,ss,a,b,42,'cpu'),k);zz.append(z);yy.append(y[b]);di.append(q)
                cal=calibrate(np.concatenate(zz),np.concatenate(yy));z,diag=fit(Context(X,m,y,ss,tr,va,42,'cpu'),k);prob=apply_cal(z,cal);assert np.isfinite(prob).all();d=root/'jobs'/j['tag']/k;d.mkdir(parents=True,exist_ok=True);p=d/'predictions.csv';tmp=p.with_suffix('.tmp');pd.DataFrame(dict(scope=j['scope'],job=j['tag'],seed=42,fold=j['fold'],model=k,site=s[va],subject_id=M.iloc[va].subject_id.to_numpy(),subject_index=va,label=y[va],score=z,prob=prob,site_supervision=not strict)).to_csv(tmp,index=False);tmp.replace(p);dur=time.monotonic()-t;old.jw(d/'DONE.json',dict(prediction_sha=old.sha(p),seconds=dur,selection=dict(site_supervision=not strict,calibration=cal.tolist(),inner_splits=[dict(train=a.tolist(),eval=b.tolist()) for a,b in spl],inner_diagnostics=di,outer_diagnostics=diag)));count+=1;runtime.setdefault(k,[]).append(dur);status(root,plan,c,count,'DONE',current);pack(root,path)
                if c['max_models'] and count>=c['max_models']:break
        except BaseException:
            (r/'last_error.txt').write_text(traceback.format_exc());status(root,plan,c,count,'ERROR',current);pack(root,path);raise
        finally:
            status(root,plan,c,count,'TRAINING_EXIT');report(root,plan,c);pack(root,path)

def finalize(c):
    root=rootof(c);cp=root/'contracts'/'v46_contract.json';pp=root/'contracts'/'plan.json';v=root/'validated_session.json'
    if not cp.exists() or not pp.exists() or not v.exists() or read(v)['session_start']!=c['session_start']:return
    plan=read(pp);prior=read(root/'reports'/'STATUS.json');count=prior['session_completed'];status(root,plan,c,count,'FINALIZING');report(root,plan,c);pack(root,c['zip_path']);t=time.monotonic()
    with threadpool_limits(limits=c['threads']):report(root,plan,c,c['bootstrap'])
    stage_log(root,'bootstrap',time.monotonic()-t);status(root,plan,c,count,'COMPLETE_OR_PARTIAL');pack(root,c['zip_path'])

def supervise(c):
    # Reuse exact v45 watchdog with changed worker entry and correct planned task count.
    import subprocess
    from v45_run import kill
    assert 0<c['max_hours']<=5;root=rootof(c);root.mkdir(parents=True,exist_ok=True);(root/'validated_session.json').unlink(missing_ok=True);p=root/'run_config.json';old.jw(p,c);env=dict(os.environ,OMP_NUM_THREADS=str(c['threads']),MKL_NUM_THREADS=str(c['threads']),OPENBLAS_NUM_THREADS=str(c['threads']),PYTHONUNBUFFERED='1');start=c['session_start'];hard=start+c['max_hours']*3600;train_end=hard-20*60 if c['max_hours']>=1 else start+c['max_hours']*3600*.75;final_end=hard-5*60 if c['max_hours']>=1 else start+c['max_hours']*3600*.95
    planned=sum(len(GROUPS[g])*len(set(c['targets'])&set(old.DEV if g=='F10' else old.FULL)) for g in c['groups'])
    def launch(mode,end):
        if time.time()>=end:return None,'budget_exhausted'
        proc=subprocess.Popen([sys.executable,'-u',__file__,mode,str(p)],env=env,start_new_session=True);reason='normal';last=0
        try:
            while proc.poll() is None:
                now=time.time()
                if now>=end:reason='deadline';kill(proc);break
                if now-last>=60:
                    sp=root/'reports'/'STATUS.json';st=read(sp) if sp.exists() else {};print(f'[Heartbeat {mode}] Completed={st.get("completed",0)}/{planned} | Pending={st.get("pending_count",planned)} | Current={st.get("current")} | elapsed={(now-start)/60:.1f}min | remaining={(hard-now)/60:.1f}min',flush=True);last=now
                time.sleep(min(2,max(.05,end-now)))
        finally:kill(proc)
        return proc.returncode,reason
    code,reason=launch('worker',train_end);print('[Watchdog] worker',code,reason,flush=True);fcode,freason=launch('finalize',final_end);print('[Watchdog] finalize',fcode,freason,flush=True)
    if code not in (0,None) and reason!='deadline':raise RuntimeError('Training failed; inspect last_error.txt and archive')
    if fcode not in (0,None) and freason!='deadline':raise RuntimeError('Finalization failed; last valid archive retained')
if __name__=='__main__':{'worker':worker,'finalize':finalize}[sys.argv[1]](read(sys.argv[2]))
