"""Pinned BrainNetMLP spatial and spectral classifier for STRICT22.

The author ABIDE recipe supplies both 32-dimensional branches, the unscaled
low-pass RFFT, batch size 64, 200 epochs, summed cross-entropy and Adam.
ROI dimensions, source-only selection, shuffled source minibatches and
calibration are specified by the matched REST-meta-MDD protocol.
"""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn


UPSTREAM_REPO = "https://github.com/JayceonHo/BrainNetMLP.git"
UPSTREAM_REVISION = "90c5f1a381f153b9ad5417d9aef02efbb3c0e7f9"
UPSTREAM_FILES = {
    "model/brainnetmlp.py": "0461c2c25ede5802c25e740215127d40397a1281887072a1ca169123b4800248",
    "config/config.json": "b0046a0eba3c407f235109219db5c4aefa0a09f30dc5b6f74305b6a6585375e3",
    "utilis.py": "200c5ee59c3db74ba9408d1d13bc98e0ad8c8b619ee3b802fcb7e42448cec6e4",
    "train.py": "9222168941926fc63242179d8fcadda86ae1a5d67cdb2b1fe97867f27caef512",
    "LICENSE.txt": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986",
}
DEFAULT_ROOT = Path(__file__).resolve().parent / "runs/fdac-matched-baselines/upstream/BrainNetMLP"
N_ROIS = 90
N_FRAMES = 140
BATCH_SIZE = 64
EPOCHS = 200
LEARNING_RATES = (.0001, .0003)
LOSS_RATIO = 10
MODEL_CONFIG = {
    "dim": (N_ROIS, 2),
    "hidden_dim": (32, 32),
    "drop_rate": (0, 0),
    "norm": 0,
    "k": 40,
}
PROTOCOL = {
    "upstream_commit": UPSTREAM_REVISION,
    "source_sha256": UPSTREAM_FILES,
    "model": MODEL_CONFIG,
    "n_frames": N_FRAMES,
    "spatial_representation": "per-scan Pearson FC, inclusive upper triangle; zero FC for masked flat ROIs",
    "spectral_representation": "per-ROI population z-score, unscaled RFFT magnitudes in bins 1–39",
    "frequency_cache": "average before affine projection, equivalent for the author's zero dropout",
    "optimizer": "Adam at constant learning rate",
    "loss": "10 × summed cross-entropy",
    "epochs": EPOCHS,
    "learning_rates": LEARNING_RATES,
    "batch_size": BATCH_SIZE,
    "source_order": "seeded shuffle per epoch",
    "epoch_selection": "fixed author epoch budget",
    "score": "class MDD minus class HC logit before source-only calibration",
}


def load_model(root=DEFAULT_ROOT):
    root = Path(root)
    for name, digest in UPSTREAM_FILES.items():
        content = (root / name).read_bytes().replace(b"\r\n", b"\n")
        if sha256(content).hexdigest() != digest:
            raise ValueError(f"BrainNetMLP source differs from {UPSTREAM_REVISION}: {name}")
    spec = spec_from_file_location("fdac_upstream_brainnetmlp", root / "model/brainnetmlp.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BrainNetMLP


def scan_inputs(raw):
    """Convert individual locked BOLD scans to the upstream model's inputs."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 3 or raw.shape[1:] != (N_ROIS, N_FRAMES) or not len(raw):
        raise ValueError("BrainNetMLP requires [subject, 90 ROI, 140 time points] input")
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite input to BrainNetMLP")
    centered = raw.astype(np.float64)
    centered -= centered.mean(axis=2, keepdims=True)
    lengths = np.linalg.norm(centered, axis=2, keepdims=True)
    normed = np.divide(centered, lengths, out=np.zeros_like(centered), where=lengths > 0)
    correlation = np.clip(normed @ normed.transpose(0, 2, 1), -1, 1).astype(np.float32)
    diagonal = np.arange(N_ROIS)
    correlation[:, diagonal, diagonal] = lengths[..., 0] > 0

    # The author's utilis.normalize divides each ROI by its population SD.
    std = raw.std(axis=2, keepdims=True)
    ts = (raw - raw.mean(axis=2, keepdims=True)) / np.where(std > 0, std, np.float32(1e-5))
    return correlation, np.ascontiguousarray(ts.transpose(0, 2, 1))


def _tensor(array, device):
    array = np.ascontiguousarray(array, dtype=np.float32)
    return torch.frombuffer(array, dtype=torch.float32).reshape(array.shape).to(device)


def _features(model, fc, ts):
    signed_connectivity = fc[:, model.rows, model.cols]
    amplitude = torch.abs(torch.fft.rfft(ts, dim=1))
    return signed_connectivity, amplitude[:, 1:model.k, :].mean(dim=1)


def _cached_logits(model, spatial, spectral):
    # Affine projection and mean commute with the author's zero dropout.
    spatial = model.spatial_proj(spatial)
    spectral = model.freq_proj(spectral)
    return model.decoder(model.norm(torch.cat((spatial, spectral), dim=1)))


def verify_cache(raw, device, upstream_root=DEFAULT_ROOT):
    """Compare floating-point scores and gradients to the exact author forward."""
    model_type = load_model(upstream_root)
    torch.manual_seed(173)
    original = model_type(**MODEL_CONFIG).to(device)
    cached = model_type(**MODEL_CONFIG).to(device)
    cached.load_state_dict(original.state_dict())
    fc, ts = (_tensor(a, device) for a in scan_inputs(raw))
    direct = original(fc, ts)
    reduced = _cached_logits(cached, *_features(cached, fc, ts))
    torch.testing.assert_close(direct, reduced, atol=3e-6, rtol=3e-6)
    direct.square().mean().backward()
    reduced.square().mean().backward()
    delta = []
    for source, pooled in zip(original.parameters(), cached.parameters(), strict=True):
        torch.testing.assert_close(source.grad, pooled.grad, atol=1e-5, rtol=1e-5)
        delta.append((source.grad - pooled.grad).abs().max().item())
    return {
        "absolute_max_logit_difference": (direct - reduced).abs().max().item(),
        "absolute_max_gradient_difference": max(delta),
    }


class Study:
    """Fit on supplied source indices and score an independent evaluation set."""

    def __init__(self, raw, device, upstream_root=DEFAULT_ROOT):
        self.device = torch.device(device)
        self.model_type = load_model(upstream_root)
        feature_spec = self.model_type(**MODEL_CONFIG)
        spatial, spectral = [], []
        with torch.no_grad():
            for start in range(0, len(raw), BATCH_SIZE):
                fc, ts = (_tensor(a, self.device) for a in scan_inputs(raw[start:start + BATCH_SIZE]))
                a, b = _features(feature_spec, fc, ts)
                spatial.append(a)
                spectral.append(b)
        if not spatial:
            raise ValueError("No BOLD scans to fit BrainNetMLP")
        self.spatial = torch.cat(spatial)
        self.spectral = torch.cat(spectral)

    def _indices(self, values):
        ids = np.asarray(values, dtype=np.int64)
        if ids.ndim != 1 or not len(ids) or ids.min() < 0 or ids.max() >= len(self.spatial):
            raise ValueError("Invalid BrainNetMLP subject indices")
        return torch.tensor(ids.tolist(), dtype=torch.long, device=self.device)

    def fit(self, fit_ids, y_fit, lr, seed, epochs, name):
        indices = self._indices(fit_ids)
        y_fit = np.asarray(y_fit)
        if y_fit.shape != (len(indices),) or set(y_fit) != {0, 1} or len(set(fit_ids)) != len(indices):
            raise ValueError("BrainNetMLP fit requires uniquely identified source subjects and both classes")
        if epochs < 1 or not np.isfinite(lr) or lr <= 0:
            raise ValueError("BrainNetMLP fit requires a positive epoch budget and learning rate")

        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        model = self.model_type(**MODEL_CONFIG).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss(reduction="sum")
        targets = torch.tensor(y_fit.tolist(), dtype=torch.long, device=self.device)
        start = monotonic()
        model.train()
        for epoch in range(1, epochs + 1):
            order = torch.randperm(len(indices), generator=generator).to(self.device)
            total = torch.zeros((), device=self.device)
            for batch in order.split(BATCH_SIZE):
                ids = indices[batch]
                optimizer.zero_grad(set_to_none=True)
                logits = _cached_logits(model, self.spatial[ids], self.spectral[ids])
                loss = LOSS_RATIO * criterion(logits, targets[batch])
                loss.backward()
                optimizer.step()
                total += loss.detach()
            value = total.item() / (LOSS_RATIO * len(indices))
            if not np.isfinite(value):
                raise FloatingPointError(f"Nonfinite BrainNetMLP loss in {name}")
            if epoch in (1, epochs) or epoch % 50 == 0:
                print(f"[BrainNetMLP_EPOCH] {name} {epoch}/{epochs} loss={value:.6f} {monotonic()-start:.1f}s",
                      flush=True)
        return model

    @torch.inference_mode()
    def scores(self, fitted, evaluate):
        fitted.eval()
        logits = []
        for ids in self._indices(evaluate).split(BATCH_SIZE):
            batch = _cached_logits(fitted, self.spatial[ids], self.spectral[ids])
            logits.extend((batch[:, 1] - batch[:, 0]).cpu().tolist())
        result = np.asarray(logits, dtype=np.float64)
        if result.shape != (len(evaluate),) or not np.isfinite(result).all():
            raise FloatingPointError("Invalid BrainNetMLP evaluation scores")
        return result
