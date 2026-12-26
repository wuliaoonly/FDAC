"""Run the new v5.0 STRICT22 models on the existing OpenI ROI90 dataset."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from start_fdac_mg_recovery import (
    BOLD_SHA, DATASET, LABEL_SHA, MANIFEST_SHA, PLAN_SHA, REFERENCE_N, ensure_dependencies, ensure_torch,
)

HERE = Path(__file__).resolve().parent
RESULT = "fdac_v50_strict22_results.zip"


def run(raw, root, archive, max_minutes, resume):
    import pandas as pd
    from threadpoolctl import threadpool_limits

    from fdac_v50 import REUSED, TRAINED, predict_job, prepare_features, recipe_contract
    from run_fdac import load_protocol, write_job
    from v41_runner import Config, DEV, FULL, arrsha, jw, load, restore
    from v42_runner import pack
    from v45_run import completed
    from v46_run import plan_for

    deadline = monotonic() + max_minutes*60
    with threadpool_limits(limits=4):
        if resume:
            restore(root, resume)
        _, original_sources = load_protocol()
        bold, y, manifest, sites, dev, full = load(Config(input_root=str(raw), threads=4), root)
        data = manifest.to_csv(index=False, lineterminator="\n").encode()
        if (arrsha(bold), arrsha(y), sha256(data).hexdigest()) != (BOLD_SHA, LABEL_SHA, MANIFEST_SHA):
            raise ValueError("The cohort differs from frozen STRICT22")
        plan = [{k: v for k, v in j.items() if k != "models"}
                for j in plan_for({"groups": ["STRICT"], "targets": FULL}, sites, dev, full)]
        if sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() != PLAN_SHA:
            raise ValueError("The outer plan differs from frozen STRICT22")
        sources = {}
        for name in ("fdac_mg.py", "start_fdac_mg_recovery.py", "fdac_v50.py", Path(__file__).name):
            payload = (HERE / name).read_bytes()
            sources[name] = sha256(payload).hexdigest()
            destination = root / "source_code" / name
            destination.parent.mkdir(exist_ok=True)
            destination.write_bytes(payload)
        (root / "contracts" / "manifest.csv").write_bytes(data)
        jw(root / "contracts" / "plan.json", plan)
        path = root / "contracts" / "v50_contract.json"
        contract = json.loads(json.dumps({
            "mode": "STRICT22", "fixture": False, "model": "FDAC_v5.0", "subjects": len(manifest),
            "cohort_bold": BOLD_SHA, "cohort_labels": LABEL_SHA, "manifest": MANIFEST_SHA, "plan": PLAN_SHA,
            "recipes": recipe_contract(), "reference_sizes": REFERENCE_N, "seed": 42, "inner_folds": 2,
            "new_variants": TRAINED, "reuse_variants": REUSED, "new_sources": sources, "device": "cpu",
            "sources": original_sources,
            "versions": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "pandas", "torch")},
        }))
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != contract:
            raise ValueError("Prior v5.0 checkpoint contract differs")
        jw(path, contract)
        done = {(j["tag"], v) for j in plan for v in TRAINED if completed(root, j, v)}
        expected = len(plan)*len(TRAINED)
        report = root / "reports"
        report.mkdir(exist_ok=True)
        rows = []
        metrics_file = report / "fold_metrics.csv"
        if metrics_file.exists():
            rows = pd.read_csv(metrics_file).to_dict("records")
        rows = [r for r in rows if (r["job"], r["model"]) in done]
        features = prepare_features(bold)
        fit_times = []

        def save():
            pd.DataFrame(rows).to_csv(metrics_file, index=False)
            jw(report / "STATUS.json", {"fixture": False, "complete": len(done) == expected, "completed": len(done),
                                        "expected": expected, "n_subjects": len(manifest), "n_sites": len(FULL)})
            pack(root, archive)

        from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
        for job in plan:
            missing = tuple(v for v in TRAINED if (job["tag"], v) not in done)
            if not missing:
                continue
            elapsed = max(fit_times[-3:], default=120)
            if monotonic() + 1.3*elapsed > deadline:
                break
            t = monotonic()
            predictions = predict_job(bold, features, y, job, missing)
            wall = monotonic() - t
            fit_times.append(wall)
            for v, (z, p, audit) in predictions.items():
                write_job(root, job, v, manifest, y, sites, z, p, wall, audit)
                y_test = y[job["eval"]]
                rows.append({"job": job["tag"], "site": job["site"], "n": len(y_test), "model": v,
                             "subset": "DEV8" if job["site"] in DEV else "Expanded14",
                             "auc": roc_auc_score(y_test, p), "nll": log_loss(y_test, p, labels=[0, 1]),
                             "brier": brier_score_loss(y_test, p), "auprc": average_precision_score(y_test, p)})
                done.add((job["tag"], v))
            save()
            print(f"[V50_SAVED] {len(done)}/{expected} {job['site']} site seconds {wall:.1f}", flush=True)
        save()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--max-minutes", type=float, default=75)
    p.add_argument("--resume")
    args = p.parse_args()
    if not 2 <= args.max_minutes <= 90:
        p.error("Use a budget between 2 and 90 minutes")
    ensure_dependencies()
    with TemporaryDirectory(prefix="fdac-v50-torch-") as cpu_torch:
        ensure_torch(Path(cpu_torch))
        from c2net.context import prepare, upload_output
        from prepare_fdac_upload import ARCHIVE, RAW_ARCHIVE, extract

        ctx = prepare()
        dataset = Path(ctx.dataset_path)
        mount = dataset if dataset.name == DATASET else dataset / DATASET
        archive = Path(ctx.output_path) / RESULT
        with TemporaryDirectory(prefix="fdac-v50-") as scratch:
            root = Path(scratch)
            raw = mount
            if next(mount.rglob("ROISignals_*.mat"), None) is None:
                inputs = list(mount.rglob(RAW_ARCHIVE)) or list(mount.rglob(ARCHIVE))
                if len(inputs) != 1:
                    raise FileNotFoundError(f"Expected one raw or ROI90 archive in {mount}")
                raw = root / "raw"
                raw.mkdir()
                extract(inputs[0], raw)
            resume = None
            if args.resume:
                resume = (dataset / args.resume).resolve()
                if not resume.is_relative_to(dataset.resolve()) or not resume.is_file():
                    raise ValueError("Expected a mounted FDAC v5.0 result ZIP")
            try:
                run(raw, root / "work", archive, args.max_minutes, resume)
            finally:
                if archive.exists():
                    upload_output()


if __name__ == "__main__":
    if os.environ.get("FDAC_V50_CPU_WORKER") == "1":
        main()
    else:
        env = dict(os.environ, FDAC_V50_CPU_WORKER="1", OPENBLAS_CORETYPE="Haswell",
                   OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONFAULTHANDLER="1")
        process = subprocess.run([sys.executable, "-u", __file__, *sys.argv[1:]], env=env, check=False)
        print(f"FDAC v5.0 CPU worker exit code {process.returncode}", flush=True)
        raise SystemExit(128 - process.returncode if process.returncode < 0 else process.returncode)
