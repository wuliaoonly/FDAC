"""Load one verified REST-meta-MDD site, using the historical AAL90 BOLD preprocessing.

This is a single-site *development* cohort. All source MAT files remain outside outputs;
site metadata is used for file selection and split/audit, not fed into models.
"""
from __future__ import annotations
import os,re,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.io import loadmat
from v7_core import preprocess_atlas

# Historical original raw group counts for the 22 permitted REST sites (HC,MDD).
EXPECTED_COUNTS={'S1':(74,74),'S2':(30,30),'S3':(37,27),'S6':(15,15),
 'S7':(49,38),'S9':(50,50),'S10':(33,50),'S11':(29,32),'S12':(6,32),
 'S13':(17,25),'S14':(32,64),'S15':(50,50),'S16':(31,31),'S17':(44,47),
 'S18':(20,21),'S19':(36,51),'S20':(251,282),'S21':(70,86),'S22':(20,30),
 'S23':(30,32),'S24':(31,32),'S25':(63,89)}

def hash_bytes(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def load_single_site(site='S20',input_root='/kaggle/input',strict_counts=True,output=None):
    if site not in EXPECTED_COUNTS:raise ValueError('Unknown site, expected one of historical 22 sites')
    root=Path(input_root)
    if not root.exists():raise FileNotFoundError(f'Mount the original REST MAT inputs: {root}')
    pattern=re.compile(r'ROISignals_S0*(\d+)-(1|2)-(\d+)\.mat$',re.I)
    records=[]
    for p in root.rglob('ROISignals_*.mat'):
        m=pattern.fullmatch(p.name)
        if not m:raise RuntimeError(f'Noncanonical REST MAT filename: {p.name}')
        if f'S{int(m.group(1))}'!=site:continue
        group=int(m.group(2));sid=m.group(3);label=1 if group==1 else 0
        records.append(dict(subject_id=f'{site}-{group}-{sid}',site=site,label=label,path=str(p.resolve())))
    if not records:raise RuntimeError(f'No {site} ROISignals files: attach the original REST-meta-MDD dataset')
    df=pd.DataFrame(records).sort_values(['subject_id','path']).reset_index(drop=True)
    if df.subject_id.duplicated().any() or df.path.duplicated().any():
        raise RuntimeError('Duplicate subject source; reconcile file inventory before fitting')
    counts=(int((df.label==0).sum()),int((df.label==1).sum()))
    if strict_counts and counts!=EXPECTED_COUNTS[site]:
        raise RuntimeError(f'Pre-QC {site} count mismatch, actual HC/MDD={counts}, expected={EXPECTED_COUNTS[site]}')
    X=[];audit=[];valid=[]
    for r in df.itertuples():
        row=dict(subject_id=r.subject_id,site=site,label=int(r.label),subject_key_sha256=hashlib.sha256(r.subject_id.encode()).hexdigest())
        try:
            raw=loadmat(r.path)['ROISignals']
            x,q=preprocess_atlas(raw,'AAL90',max_mask_frac=1.0,return_qc=True)
            exclude=q['frac_masked']>.05+1e-12
            row.update(qc_status='EXCESS_FLAT' if exclude else 'PASS',masked_roi_count=q['n_masked'])
            X.append(x)
            valid.append(not exclude)
        except Exception as e:
            row.update(qc_status='HARD_ERROR',issue=repr(e)[:350]);valid.append(False)
            X.append(None)
        audit.append(row)
    aud=pd.DataFrame(audit)
    if output is not None:
        p=Path(output);p.mkdir(parents=True,exist_ok=True)
        aud.to_csv(p/'single_site_scan_qc.csv',index=False)
    if (aud.qc_status=='HARD_ERROR').any():raise RuntimeError('Unreadable/nonfinite MAT records; see QC CSV')
    # Same-scan BOLD near-duplicates (threshold historical 0.999) must not cross train/val/test.
    full=np.stack(X)
    valid=np.asarray(valid,bool)
    f=full.reshape(len(full),-1).astype(np.float64)
    f/=np.linalg.norm(f,axis=1,keepdims=True).clip(min=1e-12)
    linked=[]
    for start in range(0,len(f),64):
        sims=f[start:start+64]@f.T
        for local,i in enumerate(range(start,min(start+64,len(f)))):
            for j in np.flatnonzero(sims[local,i+1:]>=.999)+i+1:
                linked.append((i,int(j)))
    parent=list(range(len(f)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,j in linked:
        a,b=find(i),find(j)
        if a!=b:parent[max(a,b)]=min(a,b)
    groups={}
    for i in range(len(f)):groups.setdefault(find(i),[]).append(i)
    conflicts=[]
    for ids in groups.values():
        if len(ids)>1 and len(set(df.iloc[ids].label))>1:
            conflicts.extend(ids)
    if output is not None:
        aud.loc[conflicts, 'qc_status']='CONFLICT_COMPONENT_EXCLUDED'
        aud.to_csv(Path(output)/'single_site_scan_qc.csv',index=False)
    keep=[]
    for ids in groups.values():
        good=[i for i in ids if valid[i] and i not in conflicts]
        if good:keep.append(min(good))
    keep=sorted(keep)
    y=df.label.to_numpy(dtype=np.int64)[keep];x=np.asarray(full[keep],dtype=np.float32)
    m=df.iloc[keep].drop(columns=['path']).reset_index(drop=True)
    if min(np.bincount(y,minlength=2))<2:raise RuntimeError('Not enough two-class subjects after QC')
    content_sha=hash_bytes(x)
    meta=dict(site=site,n_raw=len(full),n_keep=len(x),raw_counts_hc_mdd=counts,
       post_counts_hc_mdd=(int((y==0).sum()),int((y==1).sum())),
       excluded_conflict_ids=df.iloc[conflicts].subject_id.tolist(),excluded_flat=int((~valid).sum()),removed_duplicate_count=int(valid.sum()-len(x)),
       hash_x=content_sha,hash_y=hash_bytes(y),
       manifest_sha=hashlib.sha256('\n'.join(m.subject_id).encode()).hexdigest(),
       source='ROISignals_S#-group-ID.mat; group1=MDD,group2=HC',
       preprocessing='historical v7_core.preprocess_atlas AAL90, first 140 TR, detrend, ROI z-score',
       note='Single-site QC only. Cross-site duplicates audited again before LOSO.')
    if output is not None:(Path(output)/'single_site_cohort.json').write_text(json.dumps(meta,indent=2))
    return x,y,m,meta
