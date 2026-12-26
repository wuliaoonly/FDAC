"""OpenI STRICT22 replay of FDAC-MG with source-size-normalized regularization."""
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

HERE = Path(__file__).resolve().parent
RESULT = "fdac_mg_cnorm_strict22.zip"
DATASET = "fdac-rest-mdd-roi90"
MODEL = "FDAC_MG_CNormalized"
REFERENCE_N = {"outer": 1026.5, "inner": 821.0}
BOLD_SHA = "48b70bad48c25153c7a734c7e5be9cb258e514514f4f4b99a8d9cbd6058d7e84"
LABEL_SHA = "9b7810ec11c2defda476b131362d63bfb4c4a200622e51209f684308357e4c0b"
MANIFEST_SHA = "4e8b5ef7a68a3823bbf6ef92efe9e8124062d119c0b2b7b65fa9e0edf6fde9df"
PLAN_SHA = "2032c9cef4f0095dd2185bcfd4fd0b0a53b607f617ea45c1ed9af587dd31de64"


def ensure_dependencies():
    req = HERE / "requirements-fdac.txt"
    for line in req.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        package, wanted = line.split("==", 1)
        try:
            present = version(package)
        except PackageNotFoundError:
            present = None
        if present == wanted:
            continue
        command = [sys.executable, "-m", "pip", "install", "--timeout", "55", "--retries", "3", "-r", str(req)]
        if subprocess.run(command, check=False).returncode:
            subprocess.run([*command, "--index-url", "https://pypi.org/simple"], check=True)
        break


def ensure_torch(target):
    # FDAC uses Torch imports for its historical modules, and fits entirely on CPU.
    if subprocess.run([sys.executable, "-c", "import torch"], check=False).returncode == 0:
        return
    subprocess.run([
        sys.executable, "-m", "pip", "install", "--no-deps", "--timeout", "55", "--retries", "3",
        "--index-url", "https://download.pytorch.org/whl/cpu",
        "--target", str(target), "torch==2.10.0+cpu",
    ], check=True)
    sys.path.insert(0, str(target))
    import torch
    print(f"Using CPU-only torch {torch.__version__}", flush=True)


def predict_adjusted(bold, features, y, job):
    import numpy as np

    from fdac_mg import C_REG, _fit_subset
    from v40_models import apply_cal, calibrate
    from v46_models import strict_splits

    train, target = (np.asarray(job[k], dtype=int) for k in ("train", "eval"))
    if np.intersect1d(train, target).size:
        raise ValueError("Source and target subjects overlap")
    seed = job["seed"]
    inner = strict_splits(train, y, seed, 2)

    def fit(a, b, stage):
        return _fit_subset(bold, features, y, a, b, seed, c_reg=C_REG * REFERENCE_N[stage] / len(a))

    fitted = [fit(a, b, "inner") for a, b in inner]
    cal = calibrate(np.concatenate([z for z, _ in fitted]), np.concatenate([y[b] for _, b in inner]))
    z, outer = fit(train, target, "outer")
    p = apply_cal(z, cal)
    if not np.isfinite(p).all():
        raise FloatingPointError("Invalid candidate probabilities")
    return z, p, {
        "model": MODEL, "site_supervision": False, "calibration": cal.tolist(),
        "inner_splits": [{"train": a.tolist(), "eval": b.tolist()} for a, b in inner],
        "inner_diagnostics": [u for _, u in fitted], "outer_diagnostics": outer,
    }


def run(raw, root, archive):
    import pandas as pd
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    from threadpoolctl import threadpool_limits

    from fdac_mg import C_REG, prepare_features
    from run_fdac import load_protocol, write_job
    from v41_runner import Config, DEV, FULL, arrsha, jw, load
    from v42_runner import pack
    from v46_run import plan_for

    with threadpool_limits(limits=4):
        _, original_sources = load_protocol()
        x, y, manifest, sites, dev, full = load(Config(input_root=str(raw), threads=4), root)
        manifest_bytes = manifest.to_csv(index=False, lineterminator="\n").encode()
        if (arrsha(x), arrsha(y), sha256(manifest_bytes).hexdigest()) != (BOLD_SHA, LABEL_SHA, MANIFEST_SHA):
            raise ValueError("BOLD, labels, or manifest differs from frozen cohort")
        plan = plan_for({"groups": ["STRICT"], "targets": FULL}, sites, dev, full)
        plan = [{k: v for k, v in j.items() if k != "models"} for j in plan]
        if sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() != PLAN_SHA:
            raise ValueError("STRICT22 evaluation plan differs")
        (root / "contracts" / "manifest.csv").write_bytes(manifest_bytes)
        jw(root / "contracts" / "plan.json", plan)
        stored = root / "source_code"
        stored.mkdir(parents=True, exist_ok=True)
        new_hashes = {}
        for name in ("fdac_mg.py", Path(__file__).name):
            payload = (HERE / name).read_bytes()
            new_hashes[name] = sha256(payload).hexdigest()
            (stored / name).write_bytes(payload)
        jw(root / "contracts" / "recovery_contract.json", {
            "model": MODEL, "fixture": False, "mode": "STRICT22", "n_subjects": len(manifest),
            "reference_sizes": REFERENCE_N, "base_C": C_REG, "fit_C": "base_C * reference_sizes[stage] / n_fit",
            "cohort_bold": BOLD_SHA, "cohort_labels": LABEL_SHA, "manifest": MANIFEST_SHA, "plan": PLAN_SHA,
            "original_sources": original_sources, "new_sources": new_hashes,
            "versions": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "pandas", "torch")},
            "device": "cpu", "threads": 4,
        })
        features = prepare_features(x)
        rows = []
        for j in plan:
            t = monotonic()
            z, p, audit = predict_adjusted(x, features, y, j)
            write_job(root, j, MODEL, manifest, y, sites, z, p, monotonic() - t, audit)
            labels = y[j["eval"]]
            rows.append({
                "site": j["site"], "n": len(labels), "subset": "development8" if j["site"] in DEV else "expanded14",
                "auc": roc_auc_score(labels, p), "nll": log_loss(labels, p, labels=[0, 1]),
                "brier": brier_score_loss(labels, p), "auprc": average_precision_score(labels, p),
                "C": audit["outer_diagnostics"]["config"]["C"],
            })
            report_dir = root / "reports"
            report_dir.mkdir(exist_ok=True)
            pd.DataFrame(rows).to_csv(report_dir / "fold_metrics.csv", index=False)
            complete = len(rows) == len(plan)
            jw(report_dir / "STATUS.json", {
                "complete": complete, "model": MODEL, "fixture": False, "completed": len(rows),
                "expected": len(plan), "n_subjects": len(manifest), "n_sites": len(FULL),
            })
            if complete:
                frame = pd.DataFrame(rows)
                summaries = [
                    dict(subset=subset, sites=len(part), subjects=int(part.n.sum()),
                         **part[["auc", "nll", "brier", "auprc"]].mean().to_dict())
                    for subset, part in [("all", frame), *frame.groupby("subset", sort=False)]
                ]
                pd.DataFrame(summaries).to_csv(report_dir / "summary.csv", index=False)
            pack(root, archive)
            print(f"[RECOVERY_SAVED] {len(rows)}/{len(plan)} {j['site']} AUC {rows[-1]['auc']:.6f}", flush=True)


def run_on_openi():
    from c2net.context import prepare, upload_output
    from prepare_fdac_upload import ARCHIVE, RAW_ARCHIVE, extract

    ctx = prepare()
    dataset = Path(ctx.dataset_path)
    mount = dataset if dataset.name == DATASET else dataset / DATASET
    archive = Path(ctx.output_path) / RESULT
    with TemporaryDirectory(prefix="fdac-recovery-") as temp:
        root = Path(temp)
        raw = mount
        if next(mount.rglob("ROISignals_*.mat"), None) is None:
            inputs = list(mount.rglob(RAW_ARCHIVE)) or list(mount.rglob(ARCHIVE))
            if len(inputs) != 1:
                raise FileNotFoundError(f"Expected a single FDAC dataset archive in {mount}")
            raw = root / "raw"
            raw.mkdir()
            extract(inputs[0], raw)
        try:
            run(raw, root / "work", archive)
        finally:
            if archive.exists():
                upload_output()


def main():
    ensure_dependencies()
    with TemporaryDirectory(prefix="fdac-cpu-torch-") as cpu_torch:
        ensure_torch(Path(cpu_torch))
        run_on_openi()


if __name__ == "__main__":
    main()
