"""Pinned DeCI model on the frozen REST-meta-MDD BOLD protocol.

The author's ABIDE-120 preset supplies the one-block, 64-feature model,
0.2 dropout, per-scan normalization and 16-subject batches. Its trainer uses
sigmoid-MSE and constant-rate Adam. The benchmark runner supplies the 90×140
input, source-only epoch budget, learning-rate grid and calibration splits.
This adapter matches each binary target to its own sigmoid output and resets
gradients each update to implement per-minibatch Adam.
"""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


UPSTREAM_REPO = "https://github.com/Levi-Ackman/DeCI.git"
REVISION = "0f70ecc3918d6b1eca6d719e10ee82b5141b91b1"
UPSTREAM_FILES = {
    "models/DeCI.py": "22dcf7de2145366245067892f130de55b15291151733b39ec02b7114e6c7e1b3",
    "layers/DeCI_Layer.py": "f5fbc3948d073867361a841312c9aa6cc86883be81c5008eb3814fc8aa78866f",
}
DEFAULT_ROOT = Path(__file__).resolve().parent / "runs/fdac-matched-baselines/upstream/DeCI"
BATCH_SIZE = 16
MODEL_CONFIG = {
    "channel": 90,
    "seq_len": 140,
    "classes": 2,
    "d_model": 64,
    "layer": 1,
    "dropout": 0.2,
    "use_norm": True,
}
FIT_CONFIG = {
    "optimizer": "Adam",
    "objective": "mean squared error of sigmoid outputs and individual binary targets",
    "learning_rate_schedule": "constant",
    "train_batch_size": BATCH_SIZE,
    "checkpoint": "last epoch of the common source-only fit",
    "clear_gradients_each_update": True,
    "site_supervision": False,
}


def verify_upstream(root):
    root = Path(root)
    for relative, digest in UPSTREAM_FILES.items():
        candidate = root / relative
        content = candidate.read_bytes().replace(b"\r\n", b"\n")
        if sha256(content).hexdigest() != digest:
            raise ValueError(f"DeCI source differs from {REVISION}: {relative}")


def _load_module(path, name):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_model(root=DEFAULT_ROOT):
    """Load the exact upstream model with its single absolute import isolated."""
    root = Path(root)
    verify_upstream(root)
    dependency = "layers.DeCI_Layer"
    previous = sys.modules.get(dependency)
    layer = _load_module(root / "layers/DeCI_Layer.py", "fdac_upstream_deci_layer")
    sys.modules[dependency] = layer
    try:
        return _load_module(root / "models/DeCI.py", "fdac_upstream_deci_model").Model
    finally:
        if previous is None:
            del sys.modules[dependency]
        else:
            sys.modules[dependency] = previous


class Study:
    """Train on supplied source indices and score the supplied evaluation indices."""

    def __init__(self, raw, device, upstream_root=DEFAULT_ROOT):
        if raw.ndim != 3 or raw.shape[1:] != (MODEL_CONFIG["channel"], MODEL_CONFIG["seq_len"]):
            raise ValueError("DeCI requires the frozen [subject, 90 ROI, 140 time points] input")
        self.model_type = load_model(upstream_root)
        self.device = torch.device(device)
        bold = np.ascontiguousarray(raw.transpose(0, 2, 1), dtype=np.float32)
        self.bold = torch.frombuffer(bold, dtype=torch.float32).reshape(bold.shape).to(self.device)

    def fit(self, fit_ids, y_fit, lr, seed, epochs, name):
        fit_ids = np.asarray(fit_ids, dtype=np.int64)
        y_fit = np.asarray(y_fit)
        if fit_ids.ndim != 1 or fit_ids.shape != y_fit.shape or set(y_fit) != {0, 1}:
            raise ValueError("DeCI fit requires uniquely identified source subjects and their two classes")
        if len(np.unique(fit_ids)) != len(fit_ids) or fit_ids.min() < 0 or fit_ids.max() >= len(self.bold):
            raise ValueError("Invalid DeCI source indices")
        if epochs < 1 or not np.isfinite(lr) or lr <= 0:
            raise ValueError("DeCI fit requires a positive epoch budget and learning rate")

        torch.manual_seed(seed)
        order_generator = torch.Generator().manual_seed(seed)
        model = self.model_type(SimpleNamespace(**MODEL_CONFIG)).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        indices = torch.tensor(fit_ids.tolist(), dtype=torch.long, device=self.device)
        targets = torch.tensor(y_fit.tolist(), dtype=torch.float32, device=self.device).view(-1, 1)
        start = monotonic()
        model.train()
        for epoch in range(1, epochs + 1):
            order = torch.randperm(len(indices), generator=order_generator).to(self.device)
            epoch_loss = torch.zeros((), device=self.device)
            for batch in order.split(BATCH_SIZE):
                optimizer.zero_grad(set_to_none=True)
                predictions = model(self.bold[indices[batch]])
                loss = criterion(predictions, targets[batch])
                loss.backward()
                optimizer.step()
                epoch_loss += loss.detach() * len(batch)
            value = epoch_loss.item() / len(indices)
            if not np.isfinite(value):
                raise FloatingPointError(f"Nonfinite DeCI loss in {name}")
            if epoch in (1, epochs) or epoch % 10 == 0:
                print(f"[DeCI_EPOCH] {name} {epoch}/{epochs} loss={value:.6f} {monotonic()-start:.1f}s",
                      flush=True)
        return model

    @torch.inference_mode()
    def scores(self, fitted, evaluate):
        fitted.eval()
        indices = torch.tensor(np.asarray(evaluate, dtype=np.int64).tolist(), device=self.device)
        if indices.ndim != 1 or not len(indices) or (indices < 0).any() or (indices >= len(self.bold)).any():
            raise ValueError("Invalid DeCI evaluation indices")
        probabilities = torch.cat([fitted(self.bold[batch]).flatten() for batch in indices.split(BATCH_SIZE)])
        # The upstream binary head returns sigmoid probabilities. The shared
        # calibration expects signed scores on the logit scale.
        logits = torch.logit(probabilities.double(), eps=np.finfo(np.float64).eps)
        result = np.asarray(logits.cpu().tolist(), dtype=np.float64)
        if result.shape != (len(indices),) or not np.isfinite(result).all():
            raise FloatingPointError("Invalid DeCI evaluation scores")
        return result
