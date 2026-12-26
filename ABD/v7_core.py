"""FDSyn / FC / ROI / Edge experiments. Forward inputs are *individual BOLD only*.
The training controller handles subject IDs and site metadata strictly outside models.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.signal import detrend
from joint_fdsyn_core import raw_pearson

ATLAS_COLUMNS = {'AAL90':(0,90),'AAL116':(0,116),'Craddock200':(228,428)}

def preprocess_atlas(raw, atlas='AAL90', t=140, *, max_mask_frac=0.05, return_qc=False):
    """Deterministic, *single-scan* BOLD preprocessing, with auditable sparse ROI masking.

    - ROI positions are official atlas columns, never inferred from the current cohort.
    - Non-finite values are a hard scan-level error (do not impute unknown BOLD).
    - A small number of flat ROI traces are masked to exact zeros and reported,
      NOT replaced using other participants or site-dependent statistics.
    - An excessive flat-ROI fraction is a hard error, never silently accepted.
    - float64 detrending avoids float32 cancellation of nearly constant raw signals.
    - The same routine applies to deployment-time single-subject inference.
    """
    a=np.asarray(raw)
    if atlas not in ATLAS_COLUMNS:
        raise ValueError(f'Unknown atlas: {atlas}')
    begin,end=ATLAS_COLUMNS[atlas]
    if a.ndim != 2 or a.shape[0] < t or a.shape[1] < end:
        raise ValueError(f'Expected [TR>={t}, concatenated atlas columns>={end}]; got {a.shape}')
    r=np.asarray(a[:t,begin:end],dtype=np.float64).T
    nr=r.shape[0]
    finite=np.isfinite(r)
    invalid=np.flatnonzero(~finite.all(axis=1))
    if len(invalid):
        raise ValueError(f'nonfinite BOLD: atlas={atlas}, ROI indices={invalid[:20].tolist()}, count={len(invalid)}')
    x=detrend(r,axis=-1,type='linear')
    mean=x.mean(axis=-1,keepdims=True)
    centered=x-mean
    raw_sd=r.std(axis=-1)
    sd=centered.std(axis=-1)
    positive=sd[np.isfinite(sd)&(sd>0)]
    median_sd=float(np.median(positive)) if len(positive) else 0.0
    # Relative floor with tiny absolute floor; avoids amplifying numerical
    # residuals of truly flat channels while preserving weak-but-valid ROIs.
    flat_floor=max(1e-10,1e-7*median_sd)
    flat=~np.isfinite(sd)|(sd<=flat_floor)|(raw_sd<=flat_floor)
    flat_idx=np.flatnonzero(flat)
    qc=dict(atlas=atlas,n_roi=int(nr),n_masked=int(len(flat_idx)),
            frac_masked=float(len(flat_idx)/nr),masked_indices=flat_idx.astype(int).tolist(),
            near_constant_threshold=float(flat_floor),median_detrended_sd=float(median_sd),
            raw_shape=list(a.shape),timepoints=int(t),
            policy='mask_sparse_near_constant_roi_only')
    if qc['frac_masked'] > float(max_mask_frac)+1e-12:
        raise ValueError(f'excessive flat BOLD ROIs: atlas={atlas}, {len(flat_idx)}/{nr} '
                         f'({qc["frac_masked"]:.2%}) > {max_mask_frac:.1%}; indices={flat_idx[:30].tolist()}')
    good=~flat
    z=np.zeros((nr,t),dtype=np.float64)
    z[good]=centered[good]/sd[good,None]
    if not np.isfinite(z).all():
        raise ValueError('nonfinite standardized BOLD after preprocessing')
    # Masked ROI is exactly zero. This is a missingness convention, not a claim
    # that those regions have a true zero neural signal.
    result=np.ascontiguousarray(z,dtype=np.float32)
    return (result,qc) if return_qc else result

def fisher_upper(x):
    """Differentiable exact Fisher-z FC, [B,N,T] -> [B,N*(N-1)//2]."""
    z=x-x.mean(-1,keepdim=True)
    z=z/(z.square().mean(-1,keepdim=True)+1e-8).sqrt()
    c=(z@z.transpose(1,2))/x.shape[-1]
    rr,cc=torch.triu_indices(x.shape[1],x.shape[1],offset=1,device=x.device)
    return torch.atanh(c[:,rr,cc].clamp(-1+1e-5,1-1e-5))

class FrozenFC(nn.Module):
    """All inference comes from the supplied BOLD; no cached subject indices."""
    def __init__(self, sklearn_pipeline):
        super().__init__()
        sc=sklearn_pipeline.named_steps['scaler'];lr=sklearn_pipeline.named_steps['est']
        self.register_buffer('fc_mean',torch.as_tensor(sc.mean_,dtype=torch.float32))
        self.register_buffer('fc_scale',torch.as_tensor(sc.scale_,dtype=torch.float32))
        self.register_buffer('fc_coef',torch.as_tensor(lr.coef_[0],dtype=torch.float32))
        self.register_buffer('fc_bias',torch.tensor(float(lr.intercept_[0]),dtype=torch.float32))
    def forward(self,x):
        f=fisher_upper(x)
        return (((f-self.fc_mean)/self.fc_scale)*self.fc_coef).sum(-1)+self.fc_bias

class AnchoredF3(nn.Module):
    """FC logits from each sample, no ID requirement. FIT-OOF is optional training-only supervision.

    At eval/test forward(x) ALWAYS recomputes the full-FIT FC prediction from x itself.
    """
    def __init__(self, f3, anchor, penalty=0.01):
        super().__init__();self.f3=f3;self.anchor=anchor;self.penalty=float(penalty)
        self.fusion=nn.Sequential(nn.LayerNorm(3),nn.Linear(3,24),nn.GELU(),nn.Linear(24,1))
        nn.init.normal_(self.fusion[-1].weight,std=.015);nn.init.zeros_(self.fusion[-1].bias)
        self.scale=nn.Parameter(torch.tensor(-2.0))
        self.cached_delta=None
    def forward(self,x,train_oof=None):
        full=self.anchor(x)
        z=full if train_oof is None else train_oof.to(x.device)
        out=self.f3(x)
        g=out[:,1]-out[:,0]
        inp=torch.stack([g,g-z,z.tanh()],dim=-1)
        delta=.35*torch.sigmoid(self.scale)*self.fusion(inp).squeeze(-1)
        self.cached_delta=self.penalty*delta.square().mean() if self.training else None
        logit=z+delta
        return torch.stack((torch.zeros_like(logit),logit),-1)
    def regularization(self,x):
        try: r=self.f3.regularization(x)
        except AttributeError: r=x.new_zeros(())
        d=self.cached_delta;self.cached_delta=None
        return r+(d if d is not None else r.new_zeros(()))

class SharedROITCN(nn.Module):
    """Same convolution weights for all ROIs; low cost O(B*N*T*d)."""
    def __init__(self,n,hidden=48,dropout=.12,use_fc=True):
        super().__init__();self.n=n;self.hidden=hidden
        self.time=nn.Sequential(nn.Conv1d(1,16,7,padding=3),nn.GELU(),
                                nn.Conv1d(16,hidden,5,padding=2),nn.GELU(),
                                nn.AdaptiveAvgPool1d(1))
        self.fcproj=nn.Sequential(nn.Linear(n,hidden),nn.LayerNorm(hidden)) if use_fc else None
        self.identity=nn.Embedding(n,hidden)
        nn.init.normal_(self.identity.weight,std=.025)
        self.norm=nn.LayerNorm(hidden);self.dropout=nn.Dropout(dropout)
    def forward(self,x,c):
        b,n,t=x.shape
        if n!=self.n:raise ValueError('atlas ROI count mismatch')
        h=self.time(x.reshape(b*n,1,t)).squeeze(-1).reshape(b,n,-1)
        if self.fcproj is not None:h=h+self.fcproj(c)
        h=h+self.identity(torch.arange(n,device=x.device))[None]
        return self.dropout(self.norm(h))

class ROIGraphReadout(nn.Module):
    def __init__(self,n,hidden=48,topk=16):
        super().__init__();self.n=n;self.topk=topk
        self.msg=nn.Linear(hidden,hidden,bias=False)
        self.mix=nn.Linear(hidden*2,hidden)
        self.norm=nn.LayerNorm(hidden)
        self.roi_bias=nn.Embedding(n,1)
        self.score=nn.Linear(hidden,1)
        self.head=nn.Sequential(nn.Linear(hidden*2,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,h,c,graph=True):
        b,n,d=h.shape
        if graph:
            s=c.abs().clone()
            eye=torch.eye(n,device=c.device,dtype=torch.bool)[None]
            s=s.masked_fill(eye,-1)
            inds=s.topk(min(self.topk,n-1),dim=-1).indices
            mask=torch.zeros_like(s,dtype=torch.bool).scatter_(-1,inds,True)
            mask=mask|mask.transpose(1,2)
            weights=(c.abs()+1e-4)*mask.to(c.dtype)
            weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-6)
            m=weights@self.msg(h)
            h=self.norm(h+F.gelu(self.mix(torch.cat([h,m],-1))))
        attn=self.score(h).squeeze(-1)+self.roi_bias(torch.arange(n,device=h.device)).squeeze(-1)[None]
        pool=(h*attn.softmax(-1)[:,:,None]).sum(1)
        avg=h.mean(1)
        return self.head(torch.cat([pool,avg],-1)).squeeze(-1),pool

class EdgeIdentityNet(nn.Module):
    """Full edge identity is retained in a regularized low-rank readout. No edge-token NxN attention."""
    def __init__(self,n,rank=48,dropout=.2):
        super().__init__();e=n*(n-1)//2
        self.scorer=nn.Sequential(nn.LayerNorm(e),nn.Linear(e,rank),nn.GELU(),
                                  nn.Dropout(dropout),nn.Linear(rank,1))
    def forward(self,x):return self.scorer(fisher_upper(x)).squeeze(-1)

class DualGranularityNet(nn.Module):
    """A=light Craddock200 graph; B=ROI TCN; C=EdgeNet; D=AAL90+Craddock200.

    Edge evidence uses edge identity, with optional ROI-graph representation;
    feature extraction is per-person and never references training-site metadata.
    """
    def __init__(self,variant,n=200,hidden=48,topk=16):
        super().__init__();self.variant=variant;self.n=n
        if variant=='C_Edge':
            self.edge=EdgeIdentityNet(n)
        elif variant in ('A_LiteGNN','B_ROITCN','C_EdgeROI'):
            self.encoder=SharedROITCN(n,hidden,use_fc=True)
            self.readout=ROIGraphReadout(n,hidden,topk)
            self.edge=EdgeIdentityNet(n,rank=32) if variant=='C_EdgeROI' else None
            self.fusion=nn.Parameter(torch.tensor(-2.0)) if variant=='C_EdgeROI' else None
        elif variant=='D_DualAtlas':
            self.enc90=SharedROITCN(90,hidden)
            self.enc200=SharedROITCN(200,hidden)
            self.r90=ROIGraphReadout(90,hidden,topk)
            self.r200=ROIGraphReadout(200,hidden,topk)
            self.edge90=EdgeIdentityNet(90,rank=32)
            self.edge200=EdgeIdentityNet(200,rank=32)
            self.fuser=nn.Sequential(nn.LayerNorm(4),nn.Linear(4,12),nn.GELU(),nn.Linear(12,1))
        else:raise ValueError(variant)
    def forward(self,x):
        if self.variant=='D_DualAtlas':
            x90,x200=x
            c90=raw_pearson(x90);c200=raw_pearson(x200)
            h90=self.enc90(x90,c90);h200=self.enc200(x200,c200)
            z90,_=self.r90(h90,c90,graph=True)
            z200,_=self.r200(h200,c200,graph=True)
            fe90=self.edge90(x90);fe200=self.edge200(x200)
            z=self.fuser(torch.stack((z90,z200,fe90,fe200),dim=-1)).squeeze(-1)
        elif self.variant=='C_Edge':
            z=self.edge(x)
        else:
            c=raw_pearson(x)
            h=self.encoder(x,c)
            z,_=self.readout(h,c,graph=(self.variant!='B_ROITCN'))
            if self.variant=='C_EdgeROI':
                z=z+(.25*torch.sigmoid(self.fusion))*self.edge(x)
        return torch.stack((torch.zeros_like(z),z),dim=-1)
