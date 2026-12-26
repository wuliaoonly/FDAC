"""Pinned GraphCorr + GraphSAGE adapted to the frozen AAL90 STRICT22 protocol."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


UPSTREAM_REVISION = "6b272564c564f4e4a37aa17bf6389ede50dab5b9"
UPSTREAM_FILES = {
    "LICENSE": "427a73187c749f4497420ded7756a6019af9a09fb2c3f5d5e6e24d8821e2e3d5",
    "option.py": "496ab2c1c1dd610e3b26f853a455fb0df68fed611eef5a45d5dc15fa0aa43c71",
    "Model/graphCorr.py": "6a791e716e5f8253b041fe0ccd32b110045a84c42e3a17f82ab386f85ef029c5",
    "Model/graph.py": "a4dc3b29a66d64359beac2e9b8425e48177a5e0aae1661274b126bc425e9673d",
    "Model/model.py": "9893d4228384d29de946e1dbb3fda053a125414b01a3685f872729786af04f9c",
    "Model/windower.py": "0107486e33bf06f0668336b850ece83b7290cec8d299b5f98c86fdb8e8ffe102",
    "ExperimentSettings/S_HCP_SAGE/activations.py": "1d8ec635f749c6c17f02eff8e068beb487b0131dd7a9cad582f53e52285a782e",
}
EPOCHS = 20
LEARNING_RATES = (.003, .001)
BATCH_SIZE = 12
WEIGHT_DECAY = 3e-5
CORR_SPARSITY = 2
GRAPH_SPARSITY = 2
MAX_EDGES = 90 * (int(90 * CORR_SPARSITY / 100) + 1)
MODEL_CONFIG = {
    "useGraphCorr": True, "useTransformer": True, "useLSTM": False, "graphLayer": "sage",
    "nOfClasses": 2, "dropout": .5, "nOfRois": 90, "graphDim": 250, "nOfLayers": 2,
    "poolingMethod": "gap", "dynamicLength": 140, "windowSize": 50, "stride": 30,
    "learnedEmbedDim": 50, "k": 3, "maxLag": 5,
}
PROTOCOL = {
    "upstream_commit": UPSTREAM_REVISION,
    "model": MODEL_CONFIG,
    "official_preset": "S_HCP_SAGE, adapted to 90 ROIs, 140 frames and MDD targets",
    "scan_features": "population z-score, zero retained for flat ROI, four window FC matrices",
    "graphs": ("official functional path, full-scan FC pruned by per-row absolute rank for lag aggregation, "
               "then positive percentile on the same pruned matrix for GraphSAGE; both remove self-loops"),
    "optimizer": "Adam with one-cycle schedule, batch 12/nominal 32 scaling",
    "weight_decay": WEIGHT_DECAY,
    "epochs": EPOCHS,
    "learning_rates": LEARNING_RATES,
    "batch_size": BATCH_SIZE,
    "classification_loss": "cross entropy with upstream 0.1 label smoothing",
    "architecture_adaptation": "algebraic dense/sparse GraphSAGE and cached scan-local lag products",
    "site_or_demographic_inputs": False,
    "uses_distance_atlas_or_external_weights": False,
}


def tensor(array):
    a = np.ascontiguousarray(array)
    return torch.frombuffer(a, dtype={np.dtype("float32"):torch.float32,
                                     np.dtype("int64"):torch.int64}[a.dtype]).reshape(a.shape)


class _MessagePassing(nn.Module):
    """Only the additive source-to-target PyG operation used by the pinned module."""

    def __init__(self, aggr):
        super().__init__()
        if aggr!="add":
            raise ValueError("Unexpected GraphCorr aggregation")

    def propagate(self, *, edge_index, x, **kwargs):
        source, target = edge_index
        m = self.message(x[target],x[source],edge_index=edge_index,**kwargs)
        return m.new_zeros((len(x),m.shape[1])).index_add_(0,target,m)


class _SAGEConv(nn.Module):
    """PyG's default mean SAGE aggregation, with separately learned root transform."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.lin_l = nn.Linear(input_dim,output_dim)
        self.lin_r = nn.Linear(input_dim,output_dim,bias=False)
        self.lin_l.reset_parameters()
        self.lin_r.reset_parameters()

    def forward(self, x, edge_index):
        source,target = edge_index
        neighbor = torch.zeros_like(x).index_add_(0,target,x[source])
        count = x.new_zeros(len(x)).index_add_(0,target,x.new_ones(len(target)))
        return self.lin_l(neighbor/count.clamp_min(1)[:,None])+self.lin_r(x)

    def dense(self, x, adjacency):
        return self.lin_l(adjacency@x)+self.lin_r(x)


def _mean_pool(x, batch):
    counts = torch.bincount(batch)
    return x.new_zeros((len(counts),x.shape[-1])).index_add_(0,batch,x)/counts[:,None]


def load_upstream(root):
    root = Path(root)
    if (root/"GraphCorr").is_dir():
        root /= "GraphCorr"
    sources = {}
    for path,pin in UPSTREAM_FILES.items():
        data = (root/path).read_bytes().replace(b"\r\n",b"\n")
        if sha256(data).hexdigest()!=pin:
            raise ValueError(f"GraphCorr source differs from {UPSTREAM_REVISION}: {path}")
        sources[path] = data.decode("utf-8")

    def extract(path, injected, skip):
        # Only the PyG/runtime imports are swapped. Official class bodies remain intact.
        code = "\n".join(line for line in sources[path].splitlines()
                         if not any(line.startswith(x) for x in skip))
        exec(compile(code,str(root/path),"exec"),injected)
        return injected

    windower = extract("Model/windower.py",{},("from nilearn","import torch_geometric","from torch_geometric"))
    corr = extract("Model/graphCorr.py",{
        "MessagePassing":_MessagePassing,"glorot":nn.init.xavier_uniform_,
        "windowNodeSignal":windower["windowNodeSignal"],
    },("from torch_geometric","from .windower"))
    graph = extract("Model/graph.py",{
        "SAGEConv":_SAGEConv,"TAGConv":None,"GCNConv":None,"gap":_mean_pool,"gmp":None,
        "GraphCorr":corr["GraphCorr"],
    },("from torch_geometric","from .graphCorr","from Model.","from .parcelGraph"))
    return graph["GraphNN"],windower


def normalize_bold(raw):
    x = np.asarray(raw,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(90,140) or not np.isfinite(x).all():
        raise ValueError("GraphCorr expects finite [participant,90,140] data")
    centered = x-x.mean(axis=-1,keepdims=True)
    scale = x.std(axis=-1,keepdims=True)
    return np.divide(centered,scale,out=np.zeros_like(centered),where=scale>0)


def _scan_graphs(static_fc):
    # The author's connection_thresholded branch mutates its shared static FC array.
    fc = static_fc.copy()
    count = int(len(fc)*CORR_SPARSITY/100)+1
    dead = np.argsort(np.abs(fc),axis=-1)[:,:-count]
    np.put_along_axis(fc,dead,0,axis=1)
    graph = fc>np.percentile(fc,100-GRAPH_SPARSITY)
    np.fill_diagonal(graph,False)
    np.fill_diagonal(fc,0)
    source,target = np.nonzero(fc)
    return source,target,graph


def precompute(raw, windower):
    bold = normalize_bold(raw)
    w = (140-50)//30+1
    prior = torch.empty((len(bold),w,90,90),dtype=torch.float32)
    # Preserve the authors' covariance operations for regular scans. Their division
    # gives NaN for flat ROIs, which are kept as zero by the frozen QC protocol.
    lags = np.zeros((len(bold),w,MAX_EDGES,11),dtype=np.float32)
    targets = np.zeros((len(bold),MAX_EDGES),dtype=np.int64)
    adjacency = np.zeros((len(bold),90,90),dtype=np.float32)
    for start in range(0,len(bold),48):
        chunk = tensor(bold[start:start+48])
        windows,_ = windower["windowBoldSignal"](chunk,140,50,30)
        prior[start:start+len(chunk)] = _safe_fc(windower,windows)
        static = np.from_dlpack(_safe_fc(windower,chunk[:,None])[:,0])
        for off,(fc,win) in enumerate(zip(static,np.from_dlpack(windows),strict=True)):
            k = start+off
            source,target,graph = _scan_graphs(fc)
            if len(target)>MAX_EDGES:
                raise ValueError("GraphCorr edge count exceeds upstream pruning bound")
            targets[k,:len(target)] = target
            inbound = graph.T.astype(np.float32)
            adjacency[k] = inbound/np.maximum(inbound.sum(1,keepdims=True),1)
            xj,xi = win[:,source,:],win[:,target,:]
            # conv1d(x_j, x_i, padding=5) is a cross-correlation, not a flipped convolution.
            for offset in range(-5,6):
                left, right = max(0,offset),min(50,50+offset)
                lags[k,:,:len(target),offset+5] = np.sum(
                    xj[:,:,left:right]*xi[:,:,left-offset:right-offset],axis=-1)
    return bold,prior,tensor(lags),tensor(targets),tensor(adjacency)


def _safe_fc(windower, windows):
    return torch.nan_to_num(windower["calWindowedFcMatrixes"](windows),nan=0.,posinf=0.,neginf=0.)


def _forward(model, prior, lag_products, targets, adjacency):
    batch, windows, rois, _ = prior.shape
    corr = model.graphCorr
    embeddings = corr.embedder(prior.flatten(0,1)).reshape(batch,windows,rois,-1)
    filtered = F.gelu(lag_products@corr.Wc.T)
    end_points = F.one_hot(targets,num_classes=rois).transpose(1,2).to(filtered.dtype)
    gains = end_points[:,None]@filtered
    features = (embeddings[...,None]*gains[...,None,:]).mean(1).flatten(2)
    features = torch.cat((corr.nodeNorm(features),embeddings.mean(1)),dim=-1)
    for layer in model.graphLayers:
        features = model.dropout(F.relu(layer.dense(features,adjacency)))
    return model.classifier(model.dropout(F.relu(features.mean(1))))


def verify_cache(raw, device, upstream_root):
    """Compare cached forward and gradients with the official grouped-convolution path."""
    model_type,windower = load_upstream(upstream_root)
    bold,prior,lag,targets,adj = precompute(raw,windower)
    torch.manual_seed(271)
    model = model_type(SimpleNamespace(**MODEL_CONFIG)).to(device).eval()
    n = len(bold)
    lag_edges,graph_edges = [],[]
    static = np.from_dlpack(_safe_fc(windower,tensor(bold)[:,None])[:,0])
    for k,fc in enumerate(static):
        src,dst,graph = _scan_graphs(fc)
        lag_edges.append(np.stack([src,dst])+90*k)
        graph_edges.append(np.stack(np.nonzero(graph))+90*k)
    lag_index = tensor(np.concatenate(lag_edges,axis=1)).to(device)
    graph_index = tensor(np.concatenate(graph_edges,axis=1)).to(device)
    batch_indices = torch.arange(n,device=device).repeat_interleave(90)
    expected,_ = model(None,graph_index,batch_indices,None,None,tensor(bold.reshape(-1,140)).to(device),
                       lag_index,prior.flatten(0,1).to(device))
    expected.square().sum().backward()
    gradients = {k:p.grad.detach().clone() for k,p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    actual = _forward(model,*(v.to(device) for v in (prior,lag,targets,adj)))
    actual.square().sum().backward()
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
    max_gradient = 0.
    for k,p in model.named_parameters():
        if k in gradients:
            torch.testing.assert_close(p.grad,gradients[k],atol=5e-5,rtol=4e-4)
            max_gradient = max(max_gradient,float((p.grad-gradients[k]).abs().max()))
    return {"reference_forward_max_abs":float((expected-actual).detach().abs().max()),
            "reference_gradient_max_abs":max_gradient,"reference_scans":n}


@dataclass
class Fitted:
    model: nn.Module
    fit_ids: np.ndarray
    audit: dict


class Study:
    def __init__(self, raw, device, upstream_root):
        self.device = torch.device(device)
        self.model_type,windower = load_upstream(upstream_root)
        _,*cache = precompute(raw,windower)
        self.cache = tuple(x.to(self.device) for x in cache)

    def indices(self, values):
        ids = np.asarray(values)
        if (ids.ndim!=1 or not len(ids) or not np.issubdtype(ids.dtype,np.integer)
                or ids.min()<0 or ids.max()>=len(self.cache[0]) or len(np.unique(ids))!=len(ids)):
            raise ValueError("Invalid GraphCorr participant indices")
        return ids.astype(np.int64,copy=False)

    def fit(self, fit_ids, y_fit, lr, seed, epochs, name):
        ids = self.indices(fit_ids)
        labels = np.asarray(y_fit)
        if labels.shape!=ids.shape or set(labels)!={0,1} or not np.isfinite(lr) or lr<=0 or epochs<1:
            raise ValueError("Invalid GraphCorr source training inputs")
        torch.manual_seed(seed)
        model = self.model_type(SimpleNamespace(**MODEL_CONFIG)).to(self.device)
        loader = DataLoader(TensorDataset(tensor(ids),tensor(labels.astype(np.int64))),
                            batch_size=BATCH_SIZE,shuffle=False)
        rate = lr*BATCH_SIZE/32
        optimizer = torch.optim.Adam(model.parameters(),lr=rate,weight_decay=WEIGHT_DECAY)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer,rate*4/3,total_steps=epochs*len(loader),
                                                       div_factor=4/3,final_div_factor=1.5)
        start = monotonic()
        for epoch in range(1,epochs+1):
            model.train()
            for batch,y in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                z = _forward(model,*(x[batch] for x in self.cache))
                loss = F.cross_entropy(z,y.to(self.device),label_smoothing=.1)
                loss.backward()
                optimizer.step()
                schedule.step()
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite GraphCorr loss in {name}")
            if epoch in (1,epochs) or epoch%5==0:
                print(f"[GraphCorr_EPOCH] {name} {epoch}/{epochs} {epoch*len(loader)} updates "
                      f"{monotonic()-start:.1f}s",flush=True)
        return Fitted(model,ids.copy(),{"source_fit_n":len(ids),"learning_rate":lr,"epochs":epochs,
                                       "effective_peak_learning_rate":rate*4/3,
                                       "optimizer_updates":epochs*len(loader)})

    @torch.inference_mode()
    def scores(self, fitted, evaluate):
        ids = self.indices(evaluate)
        if np.intersect1d(fitted.fit_ids,ids).size:
            raise ValueError("GraphCorr scoring target overlaps its fit indices")
        fitted.model.eval()
        estimates = []
        for a in range(0,len(ids),BATCH_SIZE):
            ix = tensor(ids[a:a+BATCH_SIZE]).to(self.device)
            scores = _forward(fitted.model,*(x[ix] for x in self.cache))
            estimates.extend((scores[:,1]-scores[:,0]).cpu().tolist())
        values = np.asarray(estimates,dtype=np.float64)
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite GraphCorr target logits")
        return values
