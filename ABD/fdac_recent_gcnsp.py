"""Official GCNSP layers adapted to source-only AAL90 STRICT22 folds."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import monotonic
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


UPSTREAM_REVISION = "f6af292388ec83a9851a2254f38e8d90adfe4e6c"
UPSTREAM_FILES = {
    "encoders.py": "0d43ce67e5e4dc130d5ef64e2ee108b3e01e10d1c7ff3b06e6bafb81a14bbc70",
    "graph.py": "da0ee7ba28fb92bad4150ce39342ebf8ce7b987d64af69f44c1637f5777e6f30",
}
EPOCHS = 100
LEARNING_RATES = (0.0001, 0.0003)
BATCH_SIZE = 32
WEIGHT_DECAY = 0.0001
GRADIENT_CLIP = 2.0
NEIGHBORS = 10
LR_MILESTONES = (20, 40)
LR_GAMMA = 0.1
MODEL_CONFIG = {
    "input_dim": 90,
    "hidden_dim": 64,
    "embedding_dim": 64,
    "label_dim": 2,
    "num_layers": 2,
    "concat": False,
    "bn": True,
    "dropout": 0.5,
}
PROTOCOL = {
    "upstream_commit": UPSTREAM_REVISION,
    "source_sha256": UPSTREAM_FILES,
    "model": MODEL_CONFIG,
    "n_frames": 140,
    "connectome": "individual Fisher-z Pearson ROI correlation, diagonal zero",
    "graph": "fit-only mean Fisher FC; official ball-tree nearest-neighbor code (implicit Euclidean)",
    "neighbors": NEIGHBORS,
    "normalized_adjacency": "official Gaussian weights, symmetric max, self-loops, D^(-1/2)AD^(-1/2)",
    "pooling": "official flattened node maps with L1-penalized prediction layers",
    "l1_penalty": 0.0001,
    "epochs": EPOCHS,
    "learning_rates": LEARNING_RATES,
    "optimizer": "Adam",
    "batch_size": BATCH_SIZE,
    "weight_decay": WEIGHT_DECAY,
    "gradient_clip": GRADIENT_CLIP,
    "lr_milestones": LR_MILESTONES,
    "lr_factor": LR_GAMMA,
    "score": "class MDD minus class HC logit before source-only calibration",
    "uses_external_pretraining_or_target_adaptation": False,
}


def load_upstream(root, dense=True):
    """Apply limited device and sparse-matmul portability shims to pinned files."""
    root = Path(root)
    if (root / "GCNSP").is_dir():
        root /= "GCNSP"
    modules = {}
    for relative, expected in UPSTREAM_FILES.items():
        path = root / relative
        payload = path.read_bytes().replace(b"\r\n", b"\n")
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f"GCNSP upstream source differs from {UPSTREAM_REVISION}: {relative}")
        code = payload.decode("utf-8")
        if relative == "encoders.py":
            code = code.replace("loss_l1 = torch.tensor(0.).cuda()", "loss_l1 = pred.new_zeros(())")
            code = code.replace(".cuda()", "").replace("size_average=True", 'reduction="mean"')
            code = code.replace("init.xavier_uniform(", "init.xavier_uniform_(")
            code = code.replace("init.constant(", "init.constant_(")
            if dense:
                code = code.replace("torch.sparse.mm(adj,y)", "torch.matmul(adj,y)")
        else:
            code = code.replace("assert metric is 'cosine'", "assert metric == 'cosine'")
            code = code.replace("scipy.sparse.csr.csr_matrix", "scipy.sparse.csr_matrix")
        module = ModuleType(f"fdac_gcnsp_upstream_{path.stem}")
        exec(compile(code, str(path), "exec"), module.__dict__)
        modules[path.stem] = module
    return modules["encoders"], modules["graph"]


def tensor(values):
    """Import a contiguous numeric array without depending on the torch NumPy ABI."""
    values = np.ascontiguousarray(values)
    dtype = {np.dtype("float32"): torch.float32, np.dtype("int64"): torch.int64}[values.dtype]
    return torch.frombuffer(values, dtype=dtype).reshape(values.shape)


def fisher_connectomes(raw):
    raw = np.asarray(raw)
    if (raw.ndim != 3 or raw.shape[1:] != (90, 140) or not len(raw)
            or not np.isfinite(raw).all()):
        raise ValueError("GCNSP requires finite frozen BOLD in [subject,90 ROI,140 frame] order")
    fc = np.empty((len(raw), 90, 90), dtype=np.float32)
    diagonal = np.arange(90)
    for start in range(0, len(raw), 64):
        x = np.asarray(raw[start:start + 64], dtype=np.float64)
        centered = x - x.mean(axis=2, keepdims=True)
        norm = np.linalg.norm(centered, axis=2, keepdims=True)
        z = np.divide(centered, norm, out=np.zeros_like(centered), where=norm > 0)
        corr = z @ z.transpose(0, 2, 1)
        fisher = np.arctanh(np.clip(corr, -0.999999, 0.999999))
        fisher[:, diagonal, diagonal] = 0.0
        fc[start:start + len(x)] = fisher
    return fc


@dataclass
class Fitted:
    model: nn.Module
    adjacency: torch.Tensor
    fit_ids: np.ndarray
    audit: dict


class Study:
    def __init__(self, raw, device, upstream_root):
        self.device = torch.device(device)
        self.encoder, self.graph = load_upstream(upstream_root)
        self.fc = fisher_connectomes(raw)
        self.connectomes = tensor(self.fc).to(self.device)

    def indices(self, values):
        ids = np.asarray(values)
        if (ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype, np.integer)
                or ids.min() < 0 or ids.max() >= len(self.fc) or len(np.unique(ids)) != len(ids)):
            raise ValueError("GCNSP participant indices must be unique and within the input cohort")
        return ids.astype(np.int64, copy=False)

    def fit_adjacency(self, ids):
        average_fc = self.fc[ids].mean(axis=0, dtype=np.float64)
        dist, neighbors = self.graph.distance_lshforest(average_fc, k=NEIGHBORS)
        adjacency = self.graph.adjacency(dist, neighbors).astype(np.float32)
        adjacency = self.graph.rescale_adj(adjacency).toarray()
        if not np.isfinite(adjacency).all():
            raise FloatingPointError("Nonfinite GCNSP adjacency")
        return adjacency

    def fit(self, fit_ids, y_fit, lr, seed, epochs, name):
        ids = self.indices(fit_ids)
        labels = np.asarray(y_fit)
        if labels.shape != ids.shape or set(labels) != {0, 1}:
            raise ValueError("GCNSP must receive both classes from fit indices only")
        if epochs < 1 or not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("GCNSP requires positive epochs and learning rate")
        adj_array = self.fit_adjacency(ids)
        adjacency = tensor(adj_array).to(self.device)
        torch.manual_seed(seed)
        model = self.encoder.GCNSPnet(**MODEL_CONFIG, args=SimpleNamespace(bias=True)).to(self.device)
        loader = DataLoader(TensorDataset(tensor(ids), tensor(labels.astype(np.int64))),
                            batch_size=BATCH_SIZE, shuffle=True,
                            drop_last=len(ids) % BATCH_SIZE == 1,
                            generator=torch.Generator().manual_seed(seed))
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
        started = monotonic()
        for epoch in range(1, epochs + 1):
            model.train()
            rate = lr * LR_GAMMA ** sum(epoch >= milestone for milestone in LR_MILESTONES)
            for group in optimizer.param_groups:
                group["lr"] = rate
            for batch, target in loader:
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(self.connectomes[batch.to(self.device)], adjacency)
                loss = model.loss(logits, target.to(self.device))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
                optimizer.step()
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite GCNSP loss in {name}")
            if epoch in (1, epochs) or epoch % 10 == 0:
                print(f"[GCNSP_EPOCH] {name} {epoch}/{epochs} {len(loader)*epoch} updates "
                      f"{monotonic()-started:.1f}s", flush=True)
        audit = {"source_fit_n": len(ids), "adjacency_sha256": sha256(adj_array.tobytes()).hexdigest(),
                 "adjacency_nonzeros": int(np.count_nonzero(adj_array)), "neighbors": NEIGHBORS,
                 "learning_rate": lr, "epochs": epochs, "optimizer_updates": len(loader)*epochs}
        return Fitted(model, adjacency, ids.copy(), audit)

    @torch.inference_mode()
    def scores(self, fitted, evaluate):
        ids = self.indices(evaluate)
        if np.intersect1d(fitted.fit_ids, ids).size:
            raise ValueError("GCNSP scoring target overlaps model training source")
        fitted.model.eval()
        scores = []
        for start in range(0, len(ids), BATCH_SIZE):
            batch = tensor(ids[start:start + BATCH_SIZE]).to(self.device)
            logits, _ = fitted.model(self.connectomes[batch], fitted.adjacency)
            scores.extend((logits[:, 1] - logits[:, 0]).cpu().tolist())
        output = np.asarray(scores, dtype=np.float64)
        if not np.isfinite(output).all():
            raise FloatingPointError("GCNSP produced nonfinite holdout scores")
        return output
