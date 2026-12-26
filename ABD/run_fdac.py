"""Run the frozen FULL22/STRICT22 experiments and matched baselines."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import version
from itertools import zip_longest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch

import v41_runner as original
from v36_features import fc_pearson
from v40_features import shrink_corr, spectral, vec
from v40_models import calibrate, apply_cal
from v41_geometry import prepare_matrices
from v42_models import Context
from v42_runner import pack
from v45_models import init_data, skew
from v45_run import completed
from v46_models import fit, strict_splits
from v46_run import plan_for

from fdac_baselines import CLASSICAL, MODELS, NEURAL, NEURAL_LRS, matched_baseline
from prepare_fdac_upload import ARCHIVE, RAW_ARCHIVE, extract
from train_fdsyn import REVISION, fetch_upstream, upstream_modules

HERE = Path(__file__).resolve().parent
SCOPES = ("FULL", "STRICT", "F10")
PRIMARY = {
    "FULL": ("F10_ABDDiseaseGraph", "F00_GenericMatched"),
    "STRICT": ("F10_Strict", "F00_Strict"),
}
RESULTS = "fdac_full22_strict22_results.zip"
EXTRA_SOURCES = ("fdac_baselines.py", "prepare_fdac_upload.py", "run_fdac.py", "train_fdsyn.py")


def load_protocol():
    settings = json.loads((HERE / "frozen_protocol.json").read_text())
    hashes = json.loads((HERE / "source_sha256.json").read_text())
    if len(hashes) != 21 or hashes.get("v45_models.py") != settings["frozen_v45_model_sha256"]:
        raise ValueError("Invalid frozen source manifest")
    for name, checksum in hashes.items():
        if original.sha(HERE / name) != checksum:
            raise ValueError(f"Frozen source hash mismatch: {name}")
    if tuple(settings["full_sites"]) != original.FULL or tuple(settings["dev_sites"]) != original.DEV:
        raise ValueError("Frozen site definitions differ")
    hashes.update({name: original.sha(HERE / name) for name in EXTRA_SOURCES})
    hashes["frozen_protocol.json"] = original.sha(HERE / "frozen_protocol.json")
    return settings, hashes


def tasks(plan):
    by_scope = {scope: [job for job in plan if job["scope"] == scope] for scope in SCOPES}
    names = [by_scope[scope][0]["models"] for scope in SCOPES]
    for pair in zip_longest(*names):
        for scope, name in zip(SCOPES, pair):
            if name is not None:
                yield from ((job, name) for job in by_scope[scope])


def make_features(bold):
    fc = fc_pearson(bold)
    corr = shrink_corr(fc)
    m = prepare_matrices(dict(fc=fc, corr=corr, log=vec(spectral(corr, "log"))))
    init_data(m, bold)
    eigen, basis = np.linalg.eigh(corr)
    eigen = eigen.clip(1e-5)
    m["spectra"] = {
        a: ((basis * (np.log(eigen) if a == 0 else (eigen**a - 1) / a)[:, None, :])
            @ basis.swapaxes(-1, -2)).astype("float32")
        for a in (0.25, 1.0, 0.0)
    }
    white = (basis * eigen[:, None, :] ** -0.25) @ basis.swapaxes(-1, -2)
    m["partial_omega"] = skew(white @ m["anti"] @ white).astype("float32")
    for name in ("power", "oas_log", "oas_shrinkage", "shuffle"):
        m.pop(name, None)
    return m


def predict(job, name, bold, m, y, sites, args, upstream):
    tr, va = np.asarray(job["train"]), np.asarray(job["eval"])
    seed = job["seed"]
    strict = job["scope"] == "STRICT"
    inner = strict_splits(tr, y, seed, 2) if strict else original.splits(y, sites, tr, "LOSO22", seed, 2)
    outer_y = np.full_like(y, -1)
    outer_y[tr] = y[tr]
    for a, b in inner:
        assert set(a).isdisjoint(b) and set(a) | set(b) == set(tr)
        if not strict:
            assert not set(sites[a]) & set(sites[b])

    if name in MODELS:
        z, probability, audit = matched_baseline(
            name, m, bold, outer_y, tr, va, inner,
            device=args.device, epochs=args.neural_epochs, seed=seed, upstream=upstream,
        )
    else:
        def frozen(a, b):
            # The frozen estimator sees source-fit labels and permitted source-fit sites.
            fit_labels = np.full_like(y, -1)
            fit_labels[a] = y[a]
            fit_sites = np.full(len(y), "POOLED" if strict else "UNUSED", dtype="U8")
            if not strict:
                fit_sites[a] = sites[a]
            return fit(Context(bold, m, fit_labels, fit_sites, a, b, seed, "cpu"), name)

        crossfit = [frozen(a, b) for a, b in inner]
        cal = calibrate(np.concatenate([z for z, _ in crossfit]), np.concatenate([y[b] for _, b in inner]))
        z, audit = frozen(tr, va)
        probability = apply_cal(z, cal)
        audit = {
            "calibration": cal.tolist(),
            "inner_diagnostics": [d for _, d in crossfit],
            "outer_diagnostics": audit,
        }
    if not np.isfinite(z).all() or not np.isfinite(probability).all():
        raise FloatingPointError("Nonfinite scores or probabilities")
    audit.update(inner_splits=[{"train": a.tolist(), "eval": b.tolist()} for a, b in inner])
    return z, probability, audit


def write_job(root, job, model, manifest, labels, sites, z, p, seconds, audit):
    ids = job["eval"]
    folder = root / "jobs" / job["tag"] / model
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "predictions.csv"
    temp = file.with_suffix(".tmp")
    pd.DataFrame({
        "scope": job["scope"], "job": job["tag"], "seed": job["seed"], "fold": job["fold"],
        "model": model, "site": sites[ids], "subject_id": manifest.iloc[ids].subject_id.to_numpy(),
        "subject_index": ids, "label": labels[ids], "score": z, "prob": p,
        "site_supervision": job["scope"] == "FULL",
    }).to_csv(temp, index=False)
    temp.replace(file)
    original.jw(folder / "DONE.json", {
        "prediction_sha": original.sha(file), "seconds": seconds, "selection": audit,
    })


def extra_metrics(root, plan):
    reports = root / "reports"
    all_predictions = reports / "all_predictions.csv"
    ranking_file = reports / "ranking.csv"
    if not all_predictions.exists():
        return
    data = pd.read_csv(all_predictions)
    ranking = pd.read_csv(ranking_file)
    entries = []
    for row in ranking.itertuples(index=False):
        d = data[(data.scope == row.scope) & (data.model == row.model)]
        if row.subset != "all":
            d = d[d.site.isin(original.DEV) == (row.subset == "development8")]
        local = [(len(g), roc_auc_score(g.label, g.prob)) for _, g in d.groupby("site")]
        entries.append({
            "scope": row.scope, "subset": row.subset, "model": row.model, "complete": row.complete,
            "pooled_auroc": roc_auc_score(d.label, d.prob),
            "n_weighted_auroc": np.average([a for _, a in local], weights=[n for n, _ in local]),
        })
    pd.DataFrame(entries).to_csv(reports / "pooled_and_weighted.csv", index=False)
    try:
        contrasts = pd.read_csv(reports / "paired_by_unit.csv")
    except pd.errors.EmptyDataError:
        return
    family = []
    for scope, (model, reference) in PRIMARY.items():
        matched = contrasts[(contrasts.scope == scope) & (contrasts.model == model)
                            & (contrasts.reference == reference)]
        expected = {j["tag"] for j in plan if j["scope"] == scope}
        if set(matched.job) != expected:
            return
        effects = matched.delta_auc.to_numpy()
        rng = np.random.default_rng(42)
        simulated = rng.choice((-1, 1), (100_000, len(effects))) @ effects
        p = (1 + int(np.sum(abs(simulated) >= abs(effects.sum()) - 1e-12))) / (1 + len(simulated))
        family.append({"scope": scope, "model": model, "reference": reference, "p_sign_flip": p})
    ordered = sorted(family, key=lambda entry: entry["p_sign_flip"])
    ordered[0]["p_holm"] = min(1.0, 2 * ordered[0]["p_sign_flip"])
    ordered[1]["p_holm"] = max(ordered[0]["p_holm"], ordered[1]["p_sign_flip"])
    original.jw(reports / "primary_holm.json", {
        "method": "two-sided Monte Carlo sign-flip of paired site AUROC differences; Holm across two primary comparisons",
        "comparisons": family,
    })


def report(root, plan, settings, done):
    # Reuse the frozen report implementation and metric/paired bootstrap conventions.
    import v46_run

    pairs = {
        scope: settings["pairs"][scope]
        + ([[PRIMARY[scope][0], name] for name in MODELS] if scope in PRIMARY else [])
        for scope in SCOPES
    }
    old_tasks, old_pairs = v46_run.tasks, v46_run.PAIRS
    try:
        v46_run.tasks, v46_run.PAIRS = tasks, pairs
        v46_run.report(root, plan, {"groups": SCOPES}, bootstrap=settings["bootstrap"])
    finally:
        v46_run.tasks, v46_run.PAIRS = old_tasks, old_pairs
    if done:
        extra_metrics(root, plan)


def run(args, raw, root, archive):
    settings, hashes = load_protocol()
    settings["bootstrap"] = args.bootstrap
    root.mkdir(parents=True, exist_ok=True)
    if args.resume:
        original.restore(root, args.resume)
    version_info = {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "torch", "pandas")}
    with threadpool_limits(limits=4), ExitStack() as stack:
        torch.set_num_threads(4)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        bold, y, manifest, sites, dev, full = original.load(
            original.Config(input_root=str(raw), threads=4), root,
        )
        plan = plan_for({"groups": SCOPES, "targets": original.FULL}, sites, dev, full)
        for job in plan:
            scope = job["scope"]
            job["models"] = [*settings["groups"][scope], *(MODELS if scope in PRIMARY else ())]
        contract = {
            "fixture": False, "protocol": "frozen-v46-plus-matched-baselines-2",
            "sources": hashes, "versions": version_info, "upstream_commit": REVISION,
            "cohort_bold": original.arrsha(bold), "cohort_labels": original.arrsha(y),
            "manifest": sha256(manifest.to_csv(index=False).encode()).hexdigest(),
            "plan": sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
            "neural_epochs": args.neural_epochs, "neural_device": args.device,
            "neural_max_lr": list(NEURAL_LRS),
            "classical_grid": {k: [a, b, list(grid)] for k, (a, b, grid) in CLASSICAL.items()},
            "bootstrap": args.bootstrap,
        }
        path = root / "contracts" / "run_contract.json"
        if path.exists() and json.loads(path.read_text()) != contract:
            raise ValueError("Resume contract differs in source, data, environment or scientific settings")
        original.jw(path, contract)
        original.jw(root / "contracts" / "plan.json", plan)
        manifest.to_csv(root / "contracts" / "manifest.csv", index=False)
        stored = root / "source_code"
        stored.mkdir(exist_ok=True)
        for name in hashes:
            (stored / name).write_bytes((HERE / name).read_bytes())
        (root / "reports").mkdir(exist_ok=True)

        expected = list(tasks(plan))
        done = {(j["tag"], k) for j, k in expected if completed(root, j, k)}
        frozen = {(j["tag"], k) for j, k in expected if k not in MODELS}
        selected = [
            (j, k) for j, k in expected if j["site"] in args.sites
            and j["scope"] in args.groups and (not args.models or k in args.models)
            and (args.workload == "all" or (args.workload == "baselines") == (k in MODELS))
            and (j["tag"], k) not in done
        ]
        groups = {scope: sum(j["scope"] == scope for j, _ in expected) for scope in SCOPES}

        def status(stage):
            counts = {scope: sum(j["scope"] == scope and (j["tag"], k) in done for j, k in expected)
                      for scope in SCOPES}
            payload = {"stage": stage, "complete": len(done) == len(expected),
                       "fixture": False, "n_subjects": len(full), "n_sites": len(original.FULL),
                       "completed": len(done), "expected": len(expected),
                       "frozen": {"completed": len(frozen & done), "expected": len(frozen),
                                  "complete": frozen <= done},
                       "groups": {s: {"completed": counts[s], "expected": groups[s]} for s in SCOPES}}
            original.jw(root / "reports" / "STATUS.json", payload)
            print(f"[{stage}] {len(done)}/{len(expected)} tasks | frozen {len(frozen & done)}/{len(frozen)}"
                  f" | {len(full)} subjects | {counts}", flush=True)

        status("COHORT_VERIFIED")
        pack(root, archive)
        start = time.monotonic()
        history = defaultdict(list)
        upstream = None
        if any(k == "FDSyn_GNN" for _, k in selected):
            source = args.upstream or HERE / "upstream-fdsyn"
            if not source.is_dir():
                source = Path(stack.enter_context(TemporaryDirectory(prefix="upstream-", dir=root)))
                fetch_upstream(source)
            upstream = upstream_modules(source)
        try:
            m = make_features(bold) if selected else None
            for i, (job, model) in enumerate(selected):
                if args.max_tasks and i >= args.max_tasks:
                    break
                if time.monotonic() - start + 1.5 * np.median(history[model] or [60]) > args.max_hours * 3600:
                    break
                print(f"[fit] {job['tag']} {model}", flush=True)
                t = time.monotonic()
                z, probability, audit = predict(job, model, bold, m, y, sites, args, upstream)
                seconds = time.monotonic() - t
                write_job(root, job, model, manifest, y, sites, z, probability, seconds, audit)
                history[model].append(seconds)
                done.add((job["tag"], model))
                status("FOLD_SAVED")
                pack(root, archive)
        finally:
            status("COMPLETE" if len(done) == len(expected) else "PARTIAL")
            report(root, plan, settings, done)
            pack(root, archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--raw-dir", type=Path, help="Local original or cropped ROI MAT directory")
    mode.add_argument("--openi-dataset", help="Private dataset directory mounted by C2Net")
    parser.add_argument("--out", type=Path, help="Local work and result directory")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workload", choices=("all", "frozen", "baselines"), default="all")
    parser.add_argument("--sites", nargs="+", choices=original.FULL, default=original.FULL)
    parser.add_argument("--groups", nargs="+", choices=SCOPES, default=SCOPES)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--max-hours", type=float, default=4.4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--neural-epochs", type=int, default=30)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args, unknown = parser.parse_known_args()
    settings, _ = load_protocol()
    known = {model for scope in SCOPES for model in settings["groups"][scope]} | set(MODELS)
    if args.models and set(args.models) - known:
        parser.error("Unknown model name")
    if args.max_tasks < 0 or args.neural_epochs < 1 or not 0 < args.max_hours <= 5 or args.bootstrap < 1:
        parser.error("Invalid workload, time budget, epoch or bootstrap count")
    baseline_cuda = args.workload != "frozen" and (not args.models or set(args.models) & set(NEURAL))
    if args.device == "cuda" and baseline_cuda and not torch.cuda.is_available():
        parser.error("Neural baselines require a CUDA-enabled PyTorch image for --device cuda")
    if args.raw_dir:
        if unknown or not args.out:
            parser.error("Local mode requires --out and accepts only the documented arguments")
        run(args, args.raw_dir.resolve(), args.out, args.out / RESULTS)
        return
    if args.out or Path(args.openi_dataset).name != args.openi_dataset or args.openi_dataset in (".", ".."):
        parser.error("Provide a dataset name without directories and use the platform output path")
    from c2net.context import prepare, upload_output

    context = prepare()
    dataset_root = Path(context.dataset_path)
    mount = dataset_root / args.openi_dataset
    if not mount.is_dir() and dataset_root.name == args.openi_dataset:
        mount = dataset_root
    print(f"[openi] dataset root: {dataset_root}; selected mount: {mount}", flush=True)
    output = Path(context.output_path)
    with TemporaryDirectory(prefix="fdac-") as temp:
        root = Path(temp)
        if next(mount.rglob("ROISignals_*.mat"), None) is None:
            archives = list(mount.rglob(RAW_ARCHIVE)) or list(mount.rglob(ARCHIVE))
            if len(archives) != 1:
                raise FileNotFoundError(f"Expected one raw or cropped FDAC archive or a MAT directory under {mount}")
            raw = root / "raw"
            raw.mkdir()
            extract(archives[0], raw)
        else:
            raw = mount
        if args.resume and not args.resume.is_absolute():
            args.resume = Path(context.dataset_path) / args.resume
        try:
            run(args, raw, root / "work", output / RESULTS)
        finally:
            if (output / RESULTS).exists():
                upload_output()


if __name__ == "__main__":
    main()
