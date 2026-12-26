"""Checkpoint and export D2/D3 and optional matched D5 reference on OpenI."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter

from start_fdac_mg_recovery import (
    BOLD_SHA, DATASET, LABEL_SHA, MANIFEST_SHA, PLAN_SHA, ensure_dependencies, ensure_torch,
)

ROOT = Path(__file__).resolve().parent
RESULT = "fdac_supplement_neural_strict22.zip"
REFERENCE_ID = "D5_A00"
METRIC_COLUMNS = ("job", "site", "model", "n", "subset", "auc", "nll", "brier", "auprc")


def prepare_views(bold, models):
    """Share the exact FCE geometry; time V06 dynamic construction independently."""
    import numpy as np
    from fdac_mg import multilag_anti
    from v36_features import fc_pearson
    from v40_features import shrink_corr, spectral, vec
    from v41_geometry import prepare_matrices
    from v45_models import skew

    m, elapsed = {}, {}
    if any(name != "D3" for name in models):
        t = perf_counter()
        fc = fc_pearson(bold)
        corr = shrink_corr(fc)
        m = prepare_matrices({"fc": fc, "corr": corr, "log": vec(spectral(corr, "log"))})
        m.pop("power")
        elapsed["shared_static_geometry_seconds"] = perf_counter() - t
    if REFERENCE_ID in models:
        t = perf_counter()
        raw = multilag_anti(bold)
        lam, basis = np.linalg.eigh(m["corr"])
        white = (basis * (lam.clip(1e-5) ** -0.5)[:, None, :]) @ basis.swapaxes(-1, -2)
        m.update(multi_raw=raw, multi_omega=skew(white @ raw @ white).astype(np.float32))
        elapsed["reference_dynamic_features_seconds"] = perf_counter() - t
    return m, elapsed


def hardware(torch, device, threads):
    return {"os": platform.system(), "architecture": platform.machine(), "logical_cpus": os.cpu_count(),
            "torch_threads": threads, "neural_device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_cuda": torch.version.cuda, "torch_hip": torch.version.hip}


def resolve_architecture(path, train_fdsyn):
    path = path or ROOT / "upstream-fdsyn"
    if path.is_dir():
        return path / "model" / "FDSyn_GNN.py"
    if path.is_file():
        return path
    bundled = ROOT / "fdac_b08_upstream_FDSyn_GNN.py"
    if bundled.is_file():
        return bundled
    raise FileNotFoundError(f"Bundle the pinned {train_fdsyn.REVISION} FDSyn_GNN.py as {bundled.name}")


def run(args, raw, root, archive, deadline):
    import pandas as pd
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    from threadpoolctl import threadpool_limits
    import torch

    from fdac_supplement_d import NEURAL_IDS, load_bgte, protocol_d, supplement_d_job
    from run_fdac import load_protocol, write_job
    import train_fdsyn
    from v41_runner import Config, DEV, FULL, arrsha, jw, load, restore
    from v42_runner import pack
    from v45_run import completed
    from v46_run import plan_for

    models = tuple(args.models.split(","))
    if not models or len(set(models)) != len(models) or not set(models) <= {*NEURAL_IDS, REFERENCE_ID}:
        raise ValueError(f"Expected a unique comma-separated list from {(*NEURAL_IDS, REFERENCE_ID)}")
    sites_subset = args.sites.split(",") if args.sites else None
    if sites_subset and not set(sites_subset) <= set(FULL):
        raise ValueError("An unknown site was requested")
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("This platform image has no CUDA/ROCm device")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if args.resume:
        restore(root, args.resume)

    with threadpool_limits(args.threads):
        t = perf_counter()
        _, original_sources = load_protocol()
        x, y, manifest, sites, dev, full = load(Config(input_root=str(raw), threads=args.threads), root)
        cohort_seconds = perf_counter() - t
        csv = manifest.to_csv(index=False, lineterminator="\n").encode()
        if (arrsha(x), arrsha(y), sha256(csv).hexdigest()) != (BOLD_SHA, LABEL_SHA, MANIFEST_SHA):
            raise ValueError("Cohort differs from frozen STRICT22")
        config = {"groups": ["STRICT"], "targets": FULL}
        plan = [{k: v for k, v in job.items() if k != "models"}
                for job in plan_for(config, sites, dev, full)]
        if sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() != PLAN_SHA:
            raise ValueError("Outer plan differs from frozen STRICT22")
        (root / "contracts" / "manifest.csv").write_bytes(csv)
        jw(root / "contracts" / "plan.json", plan)
        source_code = root / "source_code"
        source_code.mkdir(exist_ok=True)
        new_sources = {}
        for name in ("fdac_supplement_d.py", Path(__file__).name):
            data = (ROOT / name).read_bytes()
            new_sources[name] = sha256(data).hexdigest()
            (source_code / name).write_bytes(data)
        upstream = None
        if "D2" in models:
            path = resolve_architecture(args.upstream, train_fdsyn)
            upstream = source_code / "fdac_b08_upstream_FDSyn_GNN.py"
            data = path.read_bytes().replace(b"\r\n", b"\n")
            new_sources[upstream.name] = sha256(data).hexdigest()
            upstream.write_bytes(data)
            load_bgte(upstream)

        profile = hardware(torch, device, args.threads)
        path = root / "contracts" / "supplement_neural_contract.json"
        contract = json.loads(json.dumps({
            "mode": "STRICT22", "fixture": False, "subjects": len(full),
            "cohort_bold": BOLD_SHA, "cohort_labels": LABEL_SHA, "manifest": MANIFEST_SHA, "plan": PLAN_SHA,
            "models": models, "sources": original_sources, "new_sources": new_sources,
            "neural": protocol_d("NEURAL"), "reference": protocol_d("D5") if REFERENCE_ID in models else None,
            "hardware": profile, "versions": {k: version(k) for k in ("numpy", "scipy", "scikit-learn", "pandas", "torch", "einops")},
        }))
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != contract:
            raise ValueError("Resume provenance differs")
        jw(path, contract)
        done = {(job["tag"], name) for job in plan for name in models if completed(root, job, name)}
        selected = [job for job in plan if sites_subset is None or job["site"] in sites_subset]
        expected = len(plan) * len(models)
        reports = root / "reports"
        reports.mkdir(exist_ok=True)
        metrics = reports / "fold_metrics.csv"
        rows = pd.read_csv(metrics).to_dict("records") if metrics.is_file() and metrics.stat().st_size > 1 else []
        rows = [row for row in rows if (row["job"], row["model"]) in done]
        if len(rows) != len(done):
            raise ValueError("A checkpoint is missing fold metrics")

        def save():
            pd.DataFrame(rows, columns=METRIC_COLUMNS).to_csv(metrics, index=False)
            jw(reports / "STATUS.json", {"fixture": False, "complete": len(done) == expected,
                                        "completed": len(done), "expected": expected, "subjects": len(full),
                                        "sites": len(plan), "selected_sites": len(selected)})
            pack(root, archive)

        save()
        features, prep_times = prepare_views(x, models)
        prep_times["cohort_load_and_qc_seconds"] = cohort_seconds
        durations = []
        for job in selected:
            missing = tuple(name for name in models if (job["tag"], name) not in done)
            if not missing:
                continue
            estimate = 1.2 * max(durations[-3:], default=240.)
            if deadline and monotonic() + estimate > deadline:
                print(f"[SUPPLEMENT_NEURAL_BUDGET] checkpoint retained before {job['site']}", flush=True)
                break
            fold_started = monotonic()
            groups = {"D5": tuple(name for name in missing if name == REFERENCE_ID),
                      "NEURAL": tuple(name for name in missing if name != REFERENCE_ID)}
            for group, names in groups.items():
                if not names:
                    continue
                t = monotonic()
                outcomes = supplement_d_job(x, features, y, job, group, ids=names, upstream=upstream, device=device)
                wall = monotonic() - t
                for name, (z, p, audit) in outcomes.items():
                    audit["shared_precompute_profile"] = dict(prep_times)
                    if name == "D3":
                        audit["shared_precompute_profile"].pop("shared_static_geometry_seconds", None)
                    if name != REFERENCE_ID:
                        audit["shared_precompute_profile"].pop("reference_dynamic_features_seconds", None)
                    write_job(root, job, name, manifest, y, sites, z, p, wall, audit)
                    y_test = y[job["eval"]]
                    rows.append({"job": job["tag"], "site": job["site"], "model": name, "n": len(y_test),
                                 "subset": "DEV8" if job["site"] in DEV else "Expanded14",
                                 "auc": roc_auc_score(y_test, p), "nll": log_loss(y_test, p, labels=[0, 1]),
                                 "brier": brier_score_loss(y_test, p), "auprc": average_precision_score(y_test, p)})
                    done.add((job["tag"], name))
                save()
                print(f"[SUPPLEMENT_NEURAL_SAVED] {len(done)}/{expected} {job['site']} {group} seconds={wall:.1f}",
                      flush=True)
            durations.append(monotonic() - fold_started)


def main():
    started = monotonic()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("openi", "local"), default="openi")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--models", default="D2,D3,D3FCE", help="Comma-separated IDs, optionally D5_A00")
    parser.add_argument("--sites", help="Optional comma-separated sites for an incomplete checkpoint")
    parser.add_argument("--raw", type=Path, default=ROOT / "private_data" / "fdac_rest_mdd_roi90.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "fdac-supplement" / "neural")
    parser.add_argument("--upstream", type=Path, help="Pinned upstream root or FDSyn_GNN.py")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-minutes", type=float, default=75.)
    args = parser.parse_args()
    if args.threads < 1 or not 0 <= args.max_minutes < float("inf"):
        parser.error("Threads must be positive and max-minutes finite and nonnegative")
    if args.platform == "openi":
        ensure_dependencies()
    with TemporaryDirectory(prefix="fdac-sup-neural-",
                            dir=ROOT / "runs" if args.platform == "local" else None) as work:
        scratch = Path(work)
        if args.platform == "openi":
            ensure_torch(scratch / "cpu_torch")
        from prepare_fdac_upload import ARCHIVE, RAW_ARCHIVE, extract

        if args.platform == "openi":
            from c2net.context import prepare, upload_output

            context = prepare()
            dataset = Path(context.dataset_path).resolve()
            mount = dataset if dataset.name == DATASET else dataset / DATASET
            candidates = list(mount.rglob(RAW_ARCHIVE)) or list(mount.rglob(ARCHIVE))
            args.raw = candidates[0] if len(candidates) == 1 else mount
            args.output = Path(context.output_path)
            if args.resume:
                args.resume = (dataset / args.resume).resolve()
                if not args.resume.is_relative_to(dataset) or not args.resume.is_file():
                    raise ValueError("Specify a checkpoint on the mounted dataset")
        elif not args.output.resolve().is_relative_to((ROOT / "runs").resolve()):
            parser.error("Local outputs must be under ABD/runs")
        args.output.mkdir(parents=True, exist_ok=True)
        archive = args.output / RESULT
        if archive.exists() and not args.resume:
            parser.error("Specify an explicit resume or a new output directory")
        raw = args.raw
        if raw.is_file():
            raw = scratch / "bold"
            raw.mkdir()
            extract(args.raw, raw)
        try:
            deadline = started + args.max_minutes * 60 if args.max_minutes else None
            run(args, raw, scratch / "result", archive, deadline)
        finally:
            if args.platform == "openi" and archive.is_file():
                upload_output()


if __name__ == "__main__":
    if os.environ.get("FDAC_SUPPLEMENT_NEURAL_WORKER") == "1":
        main()
    else:
        env = dict(os.environ, FDAC_SUPPLEMENT_NEURAL_WORKER="1", OPENBLAS_CORETYPE="Haswell",
                   OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        child = subprocess.run([sys.executable, "-u", __file__, *sys.argv[1:]], env=env, check=False)
        raise SystemExit(128 - child.returncode if child.returncode < 0 else child.returncode)
