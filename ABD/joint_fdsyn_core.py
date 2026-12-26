"""FDSyn architecture-preserving graph/readout variants.

Official baseline F0 is delegated to the exact upstream FDSyn_GNN class; no substitute.
Variants retain its GRUEncoder, FC node features, LayerGIN q/k/v/MLP and SERO.
Previous M1-M3 = fixed-support graph edge learning and ROI low-rank R5 readout;
F1/F3 = differentiable SOFT candidate topology (not hard graph rewiring).
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F


def raw_pearson(x: torch.Tensor) -> torch.Tensor:
    z=x-x.mean(-1,keepdim=True)
    z=z/(z.square().mean(-1,keepdim=True)+1e-8).sqrt()
    a=z@z.transpose(-1,-2)/x.shape[-1]
    a=(a+a.transpose(-1,-2))*.5
    eye=torch.eye(a.shape[-1],device=a.device,dtype=a.dtype).unsqueeze(0)
    return (a.clamp(-1,1)*(1-eye))+eye


def topk_symmetric(a:torch.Tensor,k:int)->torch.Tensor:
    n=a.shape[-1]
    mag=a.abs().clone();eye=torch.eye(n,device=a.device,dtype=torch.bool).unsqueeze(0)
    mag=mag.masked_fill(eye,-1e9)
    idx=mag.topk(min(k,n-1),dim=-1).indices
    mask=torch.zeros_like(a,dtype=torch.bool).scatter_(-1,idx,True)
    return (mask|mask.transpose(-1,-2))|eye


class DifferentiableGraphGate(nn.Module):
    """BOLD-conditioned node features -> symmetric edge gates.

    edge: reweight only original symmetric TopK support; no claimed rewiring.
    soft: soft non-TopK gates possible, including newly weighted edges (dense relaxation).
    """
    def __init__(self,hidden=48,rank=16,k=20,mode='edge'):
        super().__init__()
        assert mode in {'edge','soft'}
        self.mode,self.k=mode,k
        self.q=nn.Linear(hidden,rank,bias=False)
        self.key=nn.Linear(hidden,rank,bias=False)
        self.edge_gain=nn.Parameter(torch.tensor(.2))

    def forward(self,h,a):
        b,n,_=h.shape
        prior=topk_symmetric(a,self.k)
        q=self.q(h);k=self.key(h)
        p=(q@k.transpose(-1,-2)+k@q.transpose(-1,-2))/(2*math.sqrt(q.shape[-1]))
        p=torch.tanh(p) * (1.0+0.1*torch.tanh(self.edge_gain))
        if self.mode=='edge':
            # Prior support fixed; learned strengths on prior edges, identity loops kept.
            gate=torch.sigmoid(2.0+p)*prior.to(p.dtype)
        else:
            # Off-prior gates initialize weak but can change continuously, no hard topology.
            init=torch.where(prior,torch.full_like(p,2.),torch.full_like(p,-4.))
            gate=torch.sigmoid(init+2*p)
        gate=.5*(gate+gate.transpose(-1,-2))
        eye=torch.eye(n,device=h.device,dtype=h.dtype)[None]
        gate=gate*(1-eye)+eye
        return gate,prior


def weighted_layer_forward(layer,h,gate,adj_mask=None):
    """Reuses official LayerGIN learnable q/k/v/out/epsilon/mlp, replaces binary mask
    by differentiable log(gate) additive attention bias; no across-subject edges."""
    b,n,d=h.shape
    heads=layer.num_heads;hd=layer.head_dim
    q=layer.q_proj(h).reshape(b,n,heads,hd).permute(0,2,1,3)
    k=layer.k_proj(h).reshape(b,n,heads,hd).permute(0,2,1,3)
    v=layer.v_proj(h).reshape(b,n,heads,hd).permute(0,2,1,3)
    scores=q@k.transpose(-1,-2)/math.sqrt(hd)
    scores=scores+gate.clamp_min(1e-8).log()[:,None,:,:]
    if adj_mask is not None:
        scores=scores.masked_fill(~adj_mask[:,None,:,:],-1e8)
    attn=F.softmax(scores,dim=-1)
    out=(attn@v).permute(0,2,1,3).reshape(b,n,heads*hd)
    out=layer.out_proj(out)
    out=out+layer.epsilon*h
    return layer.mlp(out.reshape(b*n,d)).reshape(b,n,-1)


class R5IdentityReadout(nn.Module):
    """ROI-specific low-rank query; preserves ROI slot identity in attention pooling."""
    def __init__(self,n=90,d=48,rank=16):
        super().__init__()
        self.key=nn.Linear(d,rank,bias=False)
        self.identity=nn.Parameter(torch.randn(n,rank)*.03)
        self.head=nn.Linear(d,2)
        self.raw_scale=nn.Parameter(torch.tensor(-2.))

    def forward(self,h):
        score=torch.einsum('bnr,nr->bn',torch.tanh(self.key(h)),self.identity)/math.sqrt(self.identity.shape[-1])
        attn=torch.softmax(score,dim=1)
        pooled=(h*attn.unsqueeze(-1)).sum(dim=1)
        return (.35*torch.sigmoid(self.raw_scale))*self.head(pooled),attn


VARIANTS={
 'F0_official':('original','sero'),
 'F0_Official_R5':('original','r5'),
 'M0_FixedTopK_SERO':('topk','sero'),
 'M1_FixedTopK_R5':('topk','r5'),
 'M2_Edge_SERO':('edge','sero'),
 'M3_Edge_R5':('edge','r5'),
 'F1_SoftTopology_SERO':('soft','sero'),
 'F3_SoftTopology_R5':('soft','r5'),
 'N0_NoMP_R5':('nomp','r5'),
}


class FDSynVariant(nn.Module):
    def __init__(self,author_cls,kind='F0_official',n=90,hidden=128,layers=4,heads=2,sparsity=30,
                 top_k=20,dropout=.1):
        super().__init__()
        if kind not in VARIANTS:raise ValueError(kind)
        self.kind=kind;self.n=n
        self.graph_type,self.readout_type=VARIANTS[kind]
        self.top_k=top_k
        self.net=author_cls(input_dim=n,hidden_dim=hidden,num_classes=2,
                            num_heads=heads,num_layers=layers,sparsity=sparsity,
                            dropout=dropout,cls_token='sum',readout='sero')
        self.refiner=DifferentiableGraphGate(hidden,rank=min(16,hidden),k=top_k,
                          mode=self.graph_type) if self.graph_type in {'edge','soft'} else None
        self.r5=nn.ModuleList([R5IdentityReadout(n,hidden,rank=min(16,hidden)) for _ in range(layers)]) \
                  if self.readout_type=='r5' else None
        self.last_diagnostics={}

    def forward(self,bold,return_diagnostics=False,override_gate=None):
        b,n,t=bold.shape
        if n!=self.n:raise ValueError('wrong node count')
        a=raw_pearson(bold)
        ts=bold.transpose(1,2).contiguous()
        if self.kind=='F0_official':
            eye=torch.eye(n,device=bold.device,dtype=bold.dtype)[None].expand(b,-1,-1)
            z=self.net(eye,a,ts)[0]
            if return_diagnostics:return z,{'official_original_path':True}
            return z
        temporal=self.net.time_series_encoder(ts)   # exact official BiGRU
        nodes=torch.cat([a,temporal],dim=-1)
        h=self.net.initial_linear(nodes)            # original FC node features
        gate=None;prior=None
        if self.refiner is not None:
            gate,prior=self.refiner(h,a)
            if override_gate is not None:
                if override_gate.shape!=gate.shape:raise ValueError('graph override shape differs')
                gate=override_gate
        elif self.graph_type=='original':
            # EXACT fixed adjacency provided by original author's implementation.
            adj=self.net._collate_adjacency(a,self.net.sparsity)
        elif self.graph_type=='topk':
            # Strong 2x2 matched TopK support for M0-M3; no learned edge parameters here.
            prior=topk_symmetric(a,self.top_k)
            gate=prior.to(h.dtype)
        logits=0.
        representations=[];roi_attention=[]
        for i,(layer,sero,clf) in enumerate(zip(self.net.gnn_layers,
                         self.net.readout_modules,self.net.linear_layers)):
            if self.graph_type=='original':
                h=layer(h.reshape(b*n,-1),adj).reshape(b,n,-1)
            elif self.graph_type=='topk':
                h=weighted_layer_forward(layer,h,gate,adj_mask=prior)
            elif self.graph_type=='nomp':
                # Message passing removed; same base nodes/SERO/R5. q/k/v unused by construction.
                h=layer.mlp((1+layer.epsilon)*h.reshape(b*n,-1)).reshape(b,n,-1)
            else:
                h=weighted_layer_forward(layer,h,gate,adj_mask=prior if self.graph_type=='edge' else None)
            readout,node_att=sero(h,node_axis=1)
            logits=logits+self.net.dropout(clf(readout))
            if self.r5 is not None:
                rz,rw=self.r5[i](h);logits=logits+rz;roi_attention.append(rw)
            representations.append(h)
        if return_diagnostics:
            return logits,{'gate':gate,'prior':prior,'representations':representations,
                           'roi_weights':roi_attention,'temporal':temporal}
        return logits


class AnchoredDualFDSyn(nn.Module):
    """Prior FullFCBranch/FC+Graph experiment: train-only FC OOF residual,
    inference uses an anchored logistic fitted ONLY on FIT data.
    """
    def __init__(self,graph_net,fc_anchor_module,scale_init=-1.):
        super().__init__()
        self.graph_net=graph_net
        self.anchor=fc_anchor_module
        self.raw_scale=nn.Parameter(torch.tensor(float(scale_init)))

    def forward(self,bold,fit_oof_logit=None,return_diagnostics=False):
        from ggfc_v3_core import fc_vec,fisher_fc
        orig=self.graph_net(bold,return_diagnostics=return_diagnostics)
        details=None
        if return_diagnostics:orig,details=orig
        if fit_oof_logit is None:
            offset=self.anchor(fc_vec(fisher_fc(bold))).detach()
        else:
            offset=fit_oof_logit.detach().to(bold.device)
        d=orig[:,1]-orig[:,0]
        scale=.4*torch.sigmoid(self.raw_scale)
        final=offset+scale*d
        logits=torch.stack([torch.zeros_like(final),final],dim=-1)
        return (logits,{'base_logit':offset,'graph_logit':d,'scale':scale,'graph_details':details,'graph_logits_2class':orig}) if return_diagnostics else logits
