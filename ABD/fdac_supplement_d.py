"""D2, D3, D4 and D6 on the frozen STRICT22 information contract."""
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from fdac_v50 import RECIPES, SourceFit, prepare_features
from train_fdsyn import REVISION, UPSTREAM_FILES
from v40_features import vec
from v40_models import apply_cal, calibrate
from v41_geometry import learned_basis, order_blocks
from v42_models import ANCHOR_AUX, Context
from v45_models import sym, upper
from v46_models import strict_splits


ROOT = Path(__file__).resolve().parent
V06 = RECIPES["V06"][0]
FCE = replace(V06, layout="static")
D4_SEEDS = (42, 43, 44)
D4_FRACTIONS = (25, 50, 75, 100)
D4_FAMILIES = ("FDAC", "FCE")
D4_NEW = tuple(
    f"D4_{family}_{percent:03d}_S{seed}"
    for percent in D4_FRACTIONS[:-1] for seed in D4_SEEDS for family in D4_FAMILIES
)
D4_REUSED = {"D4_FDAC_100_S42": "A00", "D4_FCE_100_S42": "A01"}
D4_IDS = (*D4_NEW, *D4_REUSED)
NEURAL_IDS = ("D2", "D3", "D3FCE")
NEURAL_LRS = (.0003, .001)
NEURAL_BATCH = 96
NEURAL_EPOCHS = 30
WIDTH = 180
FCE_DIM = 8244
D6_LOGIT_TOLERANCE = 3e-5


def protocol_d(group):
    if group == "D4":
        return {"variants": D4_NEW, "aliases": D4_REUSED, "sampling_seeds": D4_SEEDS,
                "training_percent": D4_FRACTIONS, "recipe_fdac": asdict(V06),
                "recipe_fce": asdict(FCE), "membership": "intersect frozen two inner folds"}
    if group == "D6":
        return {"variants": ["D6"], "recipe": asdict(V06), "replay": "true target scan reversal",
                "logit_tolerance": D6_LOGIT_TOLERANCE}
    if group == "D5":
        return {"variants": ["D5_A00"], "recipe": asdict(V06), "backend": "cpu"}
    if group == "NEURAL":
        return {"variants": NEURAL_IDS, "epochs": NEURAL_EPOCHS, "batch": NEURAL_BATCH,
                "lr_grid": NEURAL_LRS, "BGTE_commit": REVISION,
                "encoder_sha256": UPSTREAM_FILES["model/FDSyn_GNN.py"], "dynamic_width": WIDTH,
                "objective": "source class-weighted BCE with Adam OneCycleLR",
                "calibration": "two frozen source inner folds"}
    raise ValueError(f"Unknown supplement group: {group}")


def fold_indices(job, labels):
    train, target = (np.asarray(job[key], dtype=int) for key in ("train", "eval"))
    if np.intersect1d(train, target).size:
        raise ValueError("Source and target subjects overlap")
    return train, target, strict_splits(train, labels, job["seed"], 2)


def split_records(folds):
    return [{"train": tr.tolist(), "eval": ev.tolist()} for tr, ev in folds]


def nested_subsets(train, labels, seed):
    """Independent seeded class orders, each tested size a nested prefix."""
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(train[labels[train] == code]) for code in (0, 1)]
    result = {}
    for percent in D4_FRACTIONS:
        parts = [a[:len(a) * percent // 100] for a in groups]
        if min(map(len, parts)) == 0:
            raise ValueError("The proposed subset has no member of a source class")
        result[percent] = train[np.isin(train, np.concatenate(parts))]
    return result


def sample_efficiency(bold, features, labels, job, ids):
    train, target, frozen_splits = fold_indices(job, labels)
    identification = {}
    for name in ids:
        _, family, percent, seed = name.split("_")
        identification.setdefault((int(percent), int(seed[1:])), {})[family] = name
    subsets = {seed: nested_subsets(train, labels, seed) for _, seed in identification}
    results = {}
    for (percent, seed), models in identification.items():
        source = subsets[seed][percent]
        folds = [(a[np.isin(a, source)], b[np.isin(b, source)]) for a, b in frozen_splits]
        if any(len(np.unique(labels[a])) != 2 or len(np.unique(labels[b])) != 2 for a, b in folds):
            raise ValueError("A nested inner subset lacks both classes")
        keys = {"FDAC": V06, "FCE": FCE}
        inner_scores = []
        for a, b in folds:
            fit = SourceFit(bold, features, labels, a, b, job["seed"], "inner")
            inner_scores.append({family: fit.score(keys[family])[0] for family in models})
            del fit
        fit = SourceFit(bold, features, labels, source, target, job["seed"], "outer")
        inner_y = np.concatenate([labels[b] for _, b in folds])
        selected_folds = split_records(folds)
        for family, name in models.items():
            scores = np.concatenate([s[family] for s in inner_scores])
            calibration = calibrate(scores, inner_y)
            score, outer = fit.score(keys[family])
            results[name] = score, apply_cal(score, calibration), {
                "site_supervision": False, "recipe": asdict(keys[family]),
                "sampling_seed": seed, "requested_percent": percent, "n_source_full": len(train),
                "outer_train": source.tolist(), "source_class_counts": np.bincount(labels[source], minlength=2).tolist(),
                "actual_percent": 100. * len(source) / len(train),
                "calibration": calibration.tolist(), "inner_splits": selected_folds, "outer": outer,
            }
        del fit
    return results


def fit_v06_with_coefficients(fit, labels):
    """Replay the strict v46 loss and numerical settings, retaining its minimizer."""
    started = perf_counter()
    blocks = fit.dynamic(True, "triple")
    design = np.concatenate([fit.static, *(w * a for _, a, w in blocks)], axis=1)
    n = fit.ctx.n
    y = labels[fit.ctx.tr].astype(float)
    a = np.asarray(design[:n], dtype=np.float64, order="C")
    c = V06.c(n, fit.stage)
    weights = np.ones(n)

    def objective(t):
        z = a @ t[:-1] + 10 * t[-1]
        loss = np.dot(weights, np.logaddexp(0, z) - y * z)
        d = expit(z) - y
        return .5 * np.dot(t, t) + c * loss, t + c * np.r_[a.T @ d, 10 * d.sum()]

    t = perf_counter()
    dynamic_design_seconds = t - started
    with RssSample() as rss:
        opt = minimize(objective, np.zeros(design.shape[1] + 1), jac=True, method="L-BFGS-B",
                       options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-7, "maxcor": 10})
        training_seconds = perf_counter() - t
    if not opt.success:
        raise RuntimeError(f"V06 coefficient replay failed: {opt.message}")
    t = perf_counter()
    score = design[n:] @ opt.x[:-1] + 10 * opt.x[-1]
    return score, opt.x, {"iterations": int(opt.nit), "gradient_inf": float(np.max(np.abs(opt.jac))),
                          "objective": float(opt.fun), "dynamic_design_seconds": dynamic_design_seconds,
                          "cpu_peak_sampled_rss_bytes": rss.peak, "training_seconds": training_seconds,
                          "inference_seconds": perf_counter() - t}


def timed_reference(bold, features, labels, job):
    train, target, folds = fold_indices(job, labels)
    inner, inner_profiles = [], []
    for a, b in folds:
        t = perf_counter()
        fit = SourceFit(bold, features, labels, a, b, job["seed"], "inner")
        feature_seconds = perf_counter() - t
        score, _, profile = fit_v06_with_coefficients(fit, labels)
        profile["feature_preparation_seconds"] = feature_seconds
        inner.append(score)
        inner_profiles.append(profile)
        del fit
    t = perf_counter()
    cal = calibrate(np.concatenate(inner), np.concatenate([labels[b] for _, b in folds]))
    calibration_seconds = perf_counter() - t
    t = perf_counter()
    fit = SourceFit(bold, features, labels, train, target, job["seed"], "outer")
    feature_seconds = perf_counter() - t
    score, beta, profile = fit_v06_with_coefficients(fit, labels)
    profile.update({"feature_preparation_seconds": feature_seconds, "trainable_parameters": len(beta),
                    "cpu_process_peak_rss_bytes": cpu_peak_rss(), "gpu_peak_allocated_bytes": None})
    return score, apply_cal(score, cal), {
        "site_supervision": False, "recipe": asdict(V06), "calibration": cal.tolist(),
        "inner_splits": split_records(folds), "graph_sha": fit.graph_sha,
        "calibration_seconds": calibration_seconds, "inner_profiles": inner_profiles,
        "device": "cpu", "outer_profile": profile,
    }


def static_components(features, ids, basis):
    corr, log, fisher = (features[k][ids] for k in ("corr", "Lmat", "Fmat"))
    a, b, *_ = order_blocks(corr, log, basis)
    return (features["fc"][ids], features["log"][ids], vec(basis.T @ fisher @ basis),
            vec(a), vec(b), vec(np.tanh(b) ** 2))


def reverse_static(fit, rev_features):
    """Transform reversed data using the original source-only basis and scaling."""
    ctx = fit.ctx
    tr = ctx.tr
    basis = learned_basis(ctx.m["Fmat"][tr], ctx.y[tr], ctx.s[tr], fit.spec, ctx.seed)
    source = static_components(ctx.m, tr, basis)
    reverse = static_components(rev_features, np.arange(len(ctx.va)), basis)
    out = []
    for k, (f, r) in enumerate(zip(source, reverse)):
        scaled = StandardScaler().fit(f).transform(r).astype(np.float32)
        if k < 2:
            out.append(scaled / np.sqrt(2.))
        else:
            out.append(scaled * ANCHOR_AUX * np.sqrt(4005 / scaled.shape[1]) / 2)
    return np.concatenate(out, axis=1).astype(np.float32)


def dynamic_edges(fit, features, ids):
    raw, omega = (features[key][ids] for key in ("multi_raw", "multi_omega"))
    g = fit.graph
    return upper(raw), upper(omega), upper(sym(g @ omega - omega @ g))


def max_abs(x):
    return float(np.max(np.abs(x)))


def true_reversal(bold, features, labels, job):
    train, target, folds = fold_indices(job, labels)
    started = perf_counter()
    calibration_start = perf_counter()
    inner = []
    for a, b in folds:
        fit = SourceFit(bold, features, labels, a, b, job["seed"], "inner")
        inner.append(fit.score(V06)[0])
        del fit
    calibration = calibrate(np.concatenate(inner), np.concatenate([labels[b] for _, b in folds]))
    profile = {"inner_fits_and_calibration_seconds": perf_counter() - calibration_start}
    started_fit = perf_counter()
    fit = SourceFit(bold, features, labels, train, target, job["seed"], "outer")
    original, beta, solver = fit_v06_with_coefficients(fit, labels)
    profile["outer_fit_and_original_inference_seconds"] = perf_counter() - started_fit

    t = perf_counter()
    reversed_features = prepare_features(np.ascontiguousarray(bold[target, :, ::-1]))
    reverse_features_elapsed = perf_counter() - t
    t = perf_counter()
    static_forward = fit.static[fit.ctx.n:] @ beta[:FCE_DIM]
    x_reverse_static = reverse_static(fit, reversed_features)
    static_reverse = x_reverse_static @ beta[:FCE_DIM]
    even = static_forward + 10 * beta[-1]
    reverse = static_reverse + 10 * beta[-1]
    odd = np.zeros(len(target))
    parts = {"static_logit": static_forward.tolist(), "reverse_static_logit": static_reverse.tolist()}
    odd_errors, edge_errors = {}, {}
    src = dynamic_edges(fit, features, train)
    orig = dynamic_edges(fit, features, target)
    rev = dynamic_edges(fit, reversed_features, np.arange(len(target)))
    for k, (name, a, b, br, (_, _, w)) in enumerate(zip(
        ("raw", "norm", "dgdi"), src, orig, rev, fit.dynamic(True, "triple")
    )):
        offset = FCE_DIM + k * b.shape[1]
        coefficient = beta[offset:offset + b.shape[1]]
        sc = StandardScaler().fit(a)
        center = (-sc.mean_ / sc.scale_ * w) @ coefficient
        f = (b / sc.scale_ * w) @ coefficient
        r = (br / sc.scale_ * w) @ coefficient
        exact_forward = (sc.transform(b).astype(np.float32) * np.sqrt(4005 / b.shape[1]) * w) @ coefficient
        exact_reverse = (sc.transform(br).astype(np.float32) * np.sqrt(4005 / b.shape[1]) * w) @ coefficient
        even += center
        odd += f
        reverse += exact_reverse
        parts[f"{name}_odd_logit"] = f.tolist()
        parts[f"{name}_reverse_odd_logit"] = r.tolist()
        parts[f"{name}_logit"] = exact_forward.tolist()
        parts[f"{name}_reverse_logit"] = exact_reverse.tolist()
        parts[f"{name}_centering_logit"] = [float(center)] * len(target)
        odd_errors[name] = max_abs(f + r)
        edge_errors[name] = max_abs(b + br)
    prob, reverse_prob = apply_cal(original, calibration), apply_cal(reverse, calibration)
    parts.update({"subject_index": target.tolist(), "logit_even": even.tolist(), "logit_odd": odd.tolist(),
                  "forward_logit": original.tolist(), "reverse_logit": reverse.tolist(),
                  "forward_probability": prob.tolist(), "reverse_probability": reverse_prob.tolist()})
    profile.update({"reverse_feature_preprocessing_seconds": reverse_features_elapsed,
                    "reverse_encoding_and_inference_seconds": perf_counter() - t,
                    "total_seconds": perf_counter() - started, "cpu_process_peak_rss_bytes": cpu_peak_rss()})
    parity = {
        "static_logit_max_error": max_abs(static_forward - static_reverse),
        "forward_logit_reconstruction_max_error": max_abs(original - (even + odd)),
        "reverse_logit_reconstruction_max_error": max_abs(reverse - (even - odd)),
    }
    return original, prob, {
        "site_supervision": False, "recipe": asdict(V06), "calibration": calibration.tolist(),
        "inner_splits": split_records(folds), "graph_sha": fit.graph_sha, "solver": solver,
        **parity, "checked_logit_tolerance": D6_LOGIT_TOLERANCE,
        "passed_numerical_reversal_check": max(*parity.values(), *odd_errors.values()) <= D6_LOGIT_TOLERANCE,
        "static_feature_max_error": max_abs(fit.static[fit.ctx.n:] - x_reverse_static),
        "dynamic_feature_parity_max_errors": edge_errors,
        "dynamic_logit_parity_max_errors": odd_errors,
        "profile": profile, "components": parts,
    }


@lru_cache(maxsize=4)
def load_bgte(upstream=None):
    path = Path(upstream) if upstream is not None else ROOT / "upstream-fdsyn"
    if path.is_dir():
        path = path / "model" / "FDSyn_GNN.py"
    elif upstream is None:
        path = ROOT / "fdac_b08_upstream_FDSyn_GNN.py"
    checksum = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if checksum != UPSTREAM_FILES["model/FDSyn_GNN.py"]:
        raise ValueError(f"BGTE encoder differs from upstream pin {REVISION}")
    spec = spec_from_file_location("fdsyn_upstream_supplement_d", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GRUEncoder


class FrameMeanEncoder(nn.Module):
    """Shared frame MLP matching the earlier MeanMLP topology."""
    def __init__(self, output):
        super().__init__()
        self.frame = nn.Sequential(nn.Linear(90, 64), nn.LayerNorm(64), nn.ReLU(),
                                   nn.Dropout(.1), nn.Linear(64, output))

    def forward(self, scans):
        return self.frame(scans).mean(dim=1)


class TemporalComparison(nn.Module):
    def __init__(self, name, upstream):
        super().__init__()
        self.static = None if name == "D3" else nn.Linear(FCE_DIM, 1, bias=False)
        if name == "D2":
            self.encoder = load_bgte(upstream)(90, hidden_dim=128)
        else:
            self.encoder = FrameMeanEncoder(1 if name == "D3" else WIDTH)
        self.readout = nn.Identity() if name == "D3" else nn.Linear(WIDTH, 1)

    def forward(self, scans, fce):
        features = self.encoder(scans).flatten(start_dim=1)
        logits = self.readout(features)
        if self.static is not None:
            logits = logits + self.static(fce)
        return logits.squeeze(1)


def proc_rss(field):
    proc = Path("/proc/self/status")
    if proc.is_file():
        for line in proc.read_text().splitlines():
            if line.startswith(field):
                return 1024 * int(line.split()[1])
    return None


def cpu_peak_rss():
    """Process-lifetime peak RSS, recorded separately from CUDA allocation."""
    return proc_rss("VmHWM:")


class RssSample:
    """Linux process RSS sampled at 50 ms, with initial and final samples."""
    def __enter__(self):
        self.peak = proc_rss("VmRSS:")
        self.stop = Event()
        self.thread = None
        if self.peak is not None:
            self.thread = Thread(target=self.poll, daemon=True)
            self.thread.start()
        return self

    def poll(self):
        while not self.stop.wait(.05):
            self.peak = max(self.peak, proc_rss("VmRSS:"))

    def __exit__(self, *exc):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
            self.peak = max(self.peak, proc_rss("VmRSS:"))


def buffer_tensor(array):
    """Use the buffer protocol where vendor Torch lacks the NumPy 2 bridge."""
    value = np.ascontiguousarray(array)
    dtypes = {np.dtype("float32"): torch.float32, np.dtype("int64"): torch.int64}
    return torch.frombuffer(memoryview(value), dtype=dtypes[value.dtype]).reshape(value.shape)


def neural_source(bold, features, labels, train, target, seed, stage, needs_fce, device):
    start = perf_counter()
    ids = np.r_[train, target]
    scans = buffer_tensor(bold[ids].swapaxes(-1, -2)).to(device)
    if needs_fce:
        allowed = np.full(len(labels), -1, dtype=int)
        allowed[train] = labels[train]
        ctx = Context(bold, features, allowed, np.full(len(labels), "POOLED"), train, target, seed, "cpu")
        fce = buffer_tensor(ctx.base(False)[2]).to(device)
    else:
        fce = None
    y = buffer_tensor(labels[train].astype(np.float32)).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return scans, fce, y, {"stage": stage, "n_fit": len(train), "n_eval": len(target),
                           "feature_preparation_seconds": perf_counter() - start}


def neural_fit(name, prepared, seed, lr, upstream, device, verify_order=False):
    with RssSample() as rss:
        z, profile = fit_temporal_model(name, prepared, seed, lr, upstream, device, verify_order)
    profile["cpu_peak_sampled_rss_bytes"] = rss.peak
    return z, profile


def fit_temporal_model(name, prepared, seed, lr, upstream, device, verify_order):
    scans, fce, y, base_profile = prepared
    if name == "D3":
        fce = None
    profile = dict(base_profile)
    n = len(y)
    n_pos = int(y.sum().item())
    if not 0 < n_pos < n:
        raise ValueError("A neural fit lacks both source classes")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    model = TemporalComparison(name, upstream).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((n - n_pos) / n_pos, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr / 10.)
    steps = (n + NEURAL_BATCH - 1) // NEURAL_BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=NEURAL_EPOCHS, steps_per_epoch=steps, pct_start=.2,
        div_factor=10., final_div_factor=1000.,
    )
    rng = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(NEURAL_EPOCHS):
        for ix in torch.randperm(n, generator=rng).split(NEURAL_BATCH):
            ids = ix.to(device)
            optimizer.zero_grad(set_to_none=True)
            logit = model(scans[ids], fce[ids] if fce is not None else None)
            loss = criterion(logit, y[ids])
            loss.backward()
            optimizer.step()
            schedule.step()
    if not torch.isfinite(loss).item():
        raise RuntimeError(f"Nonfinite {name} loss")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    profile["training_seconds"] = perf_counter() - started
    started = perf_counter()
    model.eval()
    with torch.inference_mode():
        def infer(frame_order=None):
            rows = []
            for start in range(n, len(scans), NEURAL_BATCH):
                sl = slice(start, start + NEURAL_BATCH)
                seq = scans[sl] if frame_order is None else scans[sl][:, frame_order]
                rows.extend(model(seq, fce[sl] if fce is not None else None).cpu().tolist())
            return np.asarray(rows, dtype=np.float64)

        z = infer()
        profile["inference_seconds"] = perf_counter() - started
        if verify_order and name in ("D3", "D3FCE"):
            permutation = np.random.default_rng(seed + 89).permutation(scans.shape[1]).astype(np.int64)
            order = buffer_tensor(permutation).to(device)
            error = max_abs(infer(order) - z)
            if error > 1e-5:
                raise ValueError(f"Frame-order invariance failed for {name}: {error:.4g}")
            profile["frame_permutation_max_logit_error"] = error
    if not np.isfinite(z).all():
        raise FloatingPointError(f"Nonfinite scores for {name}")
    profile.update({"trainable_parameters": param_count, "cpu_process_peak_rss_bytes": cpu_peak_rss(),
                    "gpu_peak_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                                 if device.type == "cuda" else None)})
    return z, profile


def neural_job(bold, features, labels, job, ids, upstream, device):
    train, target, folds = fold_indices(job, labels)
    seed = job["seed"]
    device = torch.device(device)
    needs_fce = any(name != "D3" for name in ids)
    results, validation = {}, []
    for a, b in folds:
        data = neural_source(bold, features, labels, a, b, seed, "inner", needs_fce, device)
        full = {name: [neural_fit(name, data, seed, lr, upstream, device) for lr in NEURAL_LRS] for name in ids}
        validation.append(full)
        del data
    data = neural_source(bold, features, labels, train, target, seed, "outer", needs_fce, device)
    y_valid = np.concatenate([labels[b] for _, b in folds])
    for name in ids:
        by_lr = [[roc_auc_score(labels[b], val[name][k][0]) for (_, b), val in zip(folds, validation)]
                 for k in range(len(NEURAL_LRS))]
        k = int(np.argmax(np.mean(by_lr, axis=1)))
        t = perf_counter()
        cal = calibrate(np.concatenate([v[name][k][0] for v in validation]), y_valid)
        calibration_seconds = perf_counter() - t
        z, profile = neural_fit(name, data, seed, NEURAL_LRS[k], upstream, device, verify_order=True)
        results[name] = z, apply_cal(z, cal), {
            "site_supervision": False, "architecture": name, "calibration": cal.tolist(),
            "inner_splits": split_records(folds), "epochs": NEURAL_EPOCHS, "batch_size": NEURAL_BATCH,
            "lr_grid": list(NEURAL_LRS), "source_auroc_by_lr": by_lr, "chosen_max_lr": NEURAL_LRS[k],
            "fce_feature_dim": 0 if name == "D3" else FCE_DIM,
            "temporal_encoding_dim": 1 if name == "D3" else WIDTH,
            "upstream_commit": REVISION if name == "D2" else None,
            "calibration_seconds": calibration_seconds,
            "device": str(device), "outer_profile": profile,
            "inner_profiles": [[diag for _, diag in fold[name]] for fold in validation],
        }
    return results


def supplement_d_job(bold, features, labels, job, group, *, ids=None, upstream=None, device="cpu"):
    """Return per-subject original scores, calibrated probabilities, and fit auditable metadata."""
    available = {"D4": D4_IDS, "D5": ("D5_A00",), "D6": ("D6",), "NEURAL": NEURAL_IDS}
    if group not in available:
        raise ValueError(f"Unknown supplement group: {group}")
    selected = tuple(ids) if ids is not None else (D4_NEW if group == "D4" else available[group])
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(available[group]):
        raise ValueError(f"Invalid model selection for {group}: {selected}")
    if group == "D4":
        return sample_efficiency(bold, features, labels, job, selected)
    if group == "D5":
        return {"D5_A00": timed_reference(bold, features, labels, job)}
    if group == "D6":
        return {"D6": true_reversal(bold, features, labels, job)}
    return neural_job(bold, features, labels, job, selected, upstream, device)
