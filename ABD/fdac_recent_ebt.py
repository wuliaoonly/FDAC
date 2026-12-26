"""Pinned Edge-centric Brain Transformer with frozen STRICT22 source-only fits."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


UPSTREAM_REVISION = "ac7e492e2cbaa44847d55a513c7007f94ccb1f8a"
UPSTREAM_FILES = {
    "src/edge_brain_transformer/model.py": "8c528df7547a3ac57134397ea86120837640df6c46aa89c21ea617d9274d169d",
    "src/edge_brain_transformer/selection.py": "7b9197df5ed6f9f0f26926c4627f458a3c030d238ef614d93d207132e798e1c6",
}
EPOCHS = 20
LEARNING_RATES = (0.0002, 0.0003)
EDGE_RATIO = 0.2
MICRO_BATCH_SIZE = 4
EFFECTIVE_BATCH_SIZE = 32
ORTHOGONAL_WEIGHT = 0.001
WEIGHT_DECAY = 0.001
GRADIENT_CLIP = 1.0
MODEL_CONFIG = {
    "n_rois": 90,
    "n_classes": 2,
    "d_model": 32,
    "n_heads": 4,
    "layers": ("masked", "global"),
    "dropout": 0.2,
    "readout": "orthogonal_clustering",
    "n_clusters": 16,
    "assignment_temperature": 1.0,
}
PROTOCOL = {
    "upstream_commit": UPSTREAM_REVISION,
    "source_sha256": UPSTREAM_FILES,
    "model": MODEL_CONFIG,
    "n_frames": 140,
    "edge_selection": "fit-only ANOVA with a fixed 20% retained",
    "selected_edge_count": 801,
    "normalization": "sample z-score within each scan, retain frozen masked ROI as zero",
    "epochs": EPOCHS,
    "epoch_selection": "fixed rather than original early stopping",
    "learning_rates": LEARNING_RATES,
    "optimizer": "AdamW",
    "weight_decay": WEIGHT_DECAY,
    "micro_batch_size": MICRO_BATCH_SIZE,
    "effective_batch_size": EFFECTIVE_BATCH_SIZE,
    "orthogonal_loss_weight": ORTHOGONAL_WEIGHT,
    "gradient_clip": GRADIENT_CLIP,
    "loss": "unweighted cross-entropy with upstream Edge-OCRead regularizer",
    "mixed_precision": "float16 autocast and gradient scaling on CUDA-compatible device",
    "score": "class MDD minus class HC logit before source-only calibration",
}


def load_upstream(root):
    """Load the two pinned modules without installing their enclosing project."""
    root = Path(root)
    if (root / "EBT").is_dir():
        root /= "EBT"
    modules = {}
    for relative, expected in UPSTREAM_FILES.items():
        path = root / relative
        payload = path.read_bytes().replace(b"\r\n", b"\n")
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f"EBT upstream source differs from {UPSTREAM_REVISION}: {relative}")
        spec = spec_from_file_location(f"fdac_ebt_upstream_{path.stem}", path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[path.stem] = module
    return modules["model"], modules["selection"]


def sample_zscore(bold):
    """Match the authors' per-scan ddof=1 convention while preserving STRICT QC."""
    raw = np.asarray(bold)
    if raw.ndim != 3 or raw.shape[1:] != (90, 140) or not len(raw):
        raise ValueError("EBT requires frozen BOLD in [subject, 90 ROI, 140 frame] order")
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite input to EBT")
    values = np.asarray(raw.transpose(0, 2, 1), dtype=np.float64)
    scale = values.std(axis=1, ddof=1, keepdims=True)
    centered = values - values.mean(axis=1, keepdims=True)
    zscore = np.divide(centered, scale, out=np.zeros_like(centered), where=scale >= 1e-12)
    return np.ascontiguousarray(zscore, dtype=np.float32)


def tensor(values):
    """Import a contiguous numeric array without relying on the torch NumPy ABI."""
    array = np.ascontiguousarray(values)
    dtype = {np.dtype("float32"): torch.float32, np.dtype("int64"): torch.int64}[array.dtype]
    return torch.frombuffer(array, dtype=dtype).reshape(array.shape)


@dataclass
class Fitted:
    model: nn.Module
    fit_ids: np.ndarray
    audit: dict


class Study:
    def __init__(self, raw, device, upstream_root):
        self.device = torch.device(device)
        self.model_module, self.selection = load_upstream(upstream_root)
        timeseries = sample_zscore(raw)
        self.fisher = self.selection.fisher_connectivity(timeseries)
        if not np.isfinite(self.fisher).all():
            raise FloatingPointError("EBT Fisher features contain nonfinite values")
        self.pairs = self.selection.upper_triangle_edges(90)
        self.bold = tensor(timeseries).to(self.device)

    def indices(self, ids):
        ids = np.asarray(ids)
        if (ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype, np.integer)
                or ids.min() < 0 or ids.max() >= len(self.bold) or len(set(ids)) != len(ids)):
            raise ValueError("EBT participant indices must be unique and within the input cohort")
        return ids.astype(np.int64, copy=False)

    def fit(self, fit_ids, y_fit, lr, seed, epochs, name):
        fit_ids = self.indices(fit_ids)
        labels = np.asarray(y_fit)
        if labels.shape != fit_ids.shape or set(labels) != {0, 1}:
            raise ValueError("EBT must receive the two classes from the fit indices only")
        if epochs < 1 or not np.isfinite(lr) or lr <= 0.0:
            raise ValueError("EBT requires positive epochs and learning rate")
        labels = labels.astype(np.int64, copy=False)
        selected, _ = self.selection.select_discriminative_edges(
            self.fisher[fit_ids], labels, np.arange(len(fit_ids)), ratio=EDGE_RATIO, test="anova",
        )
        torch.manual_seed(seed)
        model = self.model_module.EdgeBrainTransformer(
            selected_edge_pairs=tensor(self.pairs[selected]),
            selected_edge_ids=tensor(selected),
            total_edges=len(self.pairs),
            **MODEL_CONFIG,
        ).to(self.device)
        loader = DataLoader(
            TensorDataset(tensor(fit_ids), tensor(labels)),
            batch_size=MICRO_BATCH_SIZE,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
        criterion = nn.CrossEntropyLoss()
        amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        accumulation = EFFECTIVE_BATCH_SIZE // MICRO_BATCH_SIZE
        batches = len(loader)
        updates = 0
        started = monotonic()
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for step, (ids, targets) in enumerate(loader):
                with torch.amp.autocast(device_type=self.device.type, enabled=amp):
                    logits, aux = model(self.bold[ids.to(self.device)])
                    loss = criterion(logits, targets.to(self.device)) + ORTHOGONAL_WEIGHT * aux["orthogonal_loss"]
                # Same microbatch averaging and final short-window rule as upstream.
                window = min(accumulation, batches - step // accumulation * accumulation)
                scaler.scale(loss / window).backward()
                if (step + 1) % accumulation == 0 or step + 1 == batches:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    updates += 1
                losses.append(loss.detach())
            if not torch.isfinite(torch.stack(losses)).all().item():
                raise FloatingPointError(f"Nonfinite EBT training loss in {name}")
            if epoch in (1, epochs) or epoch % 5 == 0:
                print(f"[EBT_EPOCH] {name} {epoch}/{epochs} {updates} updates {monotonic()-started:.1f}s",
                      flush=True)
        audit = {
            "selected_edges": selected.tolist(),
            "source_fit_n": len(fit_ids),
            "epochs": epochs,
            "learning_rate": lr,
            "optimizer_updates_attempted": updates,
            "amp_enabled": amp,
        }
        return Fitted(model, fit_ids.copy(), audit)

    @torch.inference_mode()
    def scores(self, fitted, evaluate):
        target = self.indices(evaluate)
        if np.intersect1d(fitted.fit_ids, target).size:
            raise ValueError("EBT scoring target overlaps model training source")
        fitted.model.eval()
        scores = []
        for start in range(0, len(target), MICRO_BATCH_SIZE):
            ids = tensor(target[start:start+MICRO_BATCH_SIZE]).to(self.device)
            logits, _ = fitted.model(self.bold[ids])
            scores.extend((logits[:, 1] - logits[:, 0]).cpu().tolist())
        output = np.asarray(scores, dtype=np.float64)
        if not np.isfinite(output).all():
            raise FloatingPointError("EBT produced nonfinite holdout scores")
        return output
