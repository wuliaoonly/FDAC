"""Run the FDAC supplementary matrix on the mounted OpenI STRICT22 cohort."""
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


def run(raw, root, archive, group, max_minutes, resume=None):
    from threadpoolctl import threadpool_limits

    from fdac_supplement import GROUPS, contract, predict_job, prepare
    from run_fdac import load_protocol, write_job
    from v41_runner import Config, FULL, arrsha, jw, load, restore
    from v42_runner import pack
    from v45_run import completed
    from v46_run import plan_for

    sources = ["fdac_supplement.py", Path(__file__).name, "fdac_v50.py", "fdac_mg.py",
               "start_fdac_mg_recovery.py"]
    if group in ("D4", "D6"):
        from fdac_supplement_d import D4_NEW, supplement_d_job
        names = D4_NEW if group == "D4" else ("D6",)
        sources.append("fdac_supplement_d.py")
    else:
        names = tuple(v for g in group for v in GROUPS[g])
        if "C" in group:
            sources.append("fdac_supplement_c.py")
    deadline = monotonic() + max_minutes * 60
    with threadpool_limits(limits=4):
        if resume:
            restore(root, resume)
        _, frozen_sources = load_protocol()
        x, y, manifest, sites, dev, full = load(Config(input_root=str(raw), threads=4), root)
        payload = manifest.to_csv(index=False, lineterminator="\n").encode()
        if (arrsha(x), arrsha(y), sha256(payload).hexdigest()) != (BOLD_SHA, LABEL_SHA, MANIFEST_SHA):
            raise ValueError("Cohort differs from frozen STRICT22")
        jobs = [{k: v for k, v in j.items() if k != "models"}
                for j in plan_for({"groups": ["STRICT"], "targets": FULL}, sites, dev, full)]
        if sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest() != PLAN_SHA:
            raise ValueError("Outer plan differs from frozen STRICT22")
        (root / "contracts" / "manifest.csv").write_bytes(payload)
        jw(root / "contracts" / "plan.json", jobs)
        hashes = {}
        source_path = root / "source_code"
        source_path.mkdir(exist_ok=True)
        for name in sources:
            payload = (HERE / name).read_bytes()
            hashes[name] = sha256(payload).hexdigest()
            (source_path / name).write_bytes(payload)
        path = root / "contracts" / "supplement_contract.json"
        configured = json.loads(json.dumps({
            "fixture": False, "scope": "STRICT22", "group": group, "models": list(names), "device": "cpu",
            "cohort_bold": BOLD_SHA, "cohort_labels": LABEL_SHA, "manifest": MANIFEST_SHA, "plan": PLAN_SHA,
            "reference_sizes": REFERENCE_N, "recipes": contract(), "sources": frozen_sources,
            "new_sources": hashes,
            "versions": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "pandas", "torch")},
        }))
        if path.is_file() and json.loads(path.read_text(encoding="utf-8")) != configured:
            raise ValueError("Supplement checkpoint contract differs")
        jw(path, configured)
        report = root / "reports"
        report.mkdir(exist_ok=True)
        spectra_dir = report / "spectra"
        if "C" in group:
            spectra_dir.mkdir(exist_ok=True)
        expected = len(jobs) * len(names)
        done = {(job["tag"], name) for job in jobs for name in names if completed(root, job, name)}
        durations = []

        def save():
            jw(report / "STATUS.json", {"fixture": False, "complete": len(done) == expected, "group": group,
                                        "completed": len(done), "expected": expected, "n_subjects": len(y),
                                        "n_sites": len(jobs)})
            pack(root, archive)

        print(f"[SUPPLEMENT_READY] group {group}, {len(y)} subjects, {expected} outer fold evaluations", flush=True)
        features = prepare(x, group)
        for job in jobs:
            missing = tuple(v for v in names if (job["tag"], v) not in done)
            if not missing:
                continue
            elapsed = max(durations[-3:], default=60)
            if monotonic() + 1.3 * elapsed > deadline:
                print("[SUPPLEMENT_BUDGET] Saving completed sites before time limit", flush=True)
                break
            start = monotonic()
            graph_report = None
            if group in ("D4", "D6"):
                predictions = supplement_d_job(x, features, y, job, group, ids=missing)
            else:
                predictions, graph_report = predict_job(x, features, y, job, missing)
            wall = monotonic() - start
            durations.append(wall)
            if set(predictions) != set(missing):
                raise ValueError("Unexpected supplemental model IDs")
            if graph_report is not None:
                member = spectra_dir / f"{job['site']}.json"
                jw(member, graph_report)
                graph_sha = sha256(member.read_bytes()).hexdigest()
            for v, (z, p, audit) in predictions.items():
                if graph_report is not None and v.startswith("C"):
                    audit["spectra_sha256"] = graph_sha
                write_job(root, job, v, manifest, y, sites, z, p, wall, audit)
                done.add((job["tag"], v))
            save()
            print(f"[SUPPLEMENT_SAVED] {len(done)}/{expected} {group} {job['site']} {wall:.1f}s", flush=True)
        save()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("A", "BC", "D4", "D6"), default="A")
    parser.add_argument("--max-minutes", type=float, default=70.)
    parser.add_argument("--resume")
    args = parser.parse_args()
    if not 3 <= args.max_minutes <= 90:
        parser.error("Specify a budget between 3 and 90 minutes")
    ensure_dependencies()
    with TemporaryDirectory(prefix="fdac-supplement-torch-") as cpu_torch:
        ensure_torch(Path(cpu_torch))
        from c2net.context import prepare, upload_output
        from prepare_fdac_upload import ARCHIVE, RAW_ARCHIVE, extract

        context = prepare()
        dataset = Path(context.dataset_path).resolve()
        mount = dataset if dataset.name == DATASET else dataset / DATASET
        archive = Path(context.output_path) / f"fdac_supplement_{args.group}_results.zip"
        with TemporaryDirectory(prefix="fdac-supplement-") as work:
            root = Path(work)
            raw = mount
            if next(mount.rglob("ROISignals_*.mat"), None) is None:
                inputs = list(mount.rglob(RAW_ARCHIVE)) or list(mount.rglob(ARCHIVE))
                if len(inputs) != 1:
                    raise ValueError("Expected one mounted raw or ROI90 archive")
                raw = root / "raw"
                raw.mkdir()
                extract(inputs[0], raw)
            checkpoint = None
            if args.resume:
                checkpoint = (dataset / args.resume).resolve()
                if not checkpoint.is_relative_to(dataset) or not checkpoint.is_file():
                    raise ValueError("Expected a mounted checkpoint")
            try:
                run(raw, root / "work", archive, args.group, args.max_minutes, checkpoint)
            finally:
                if archive.exists():
                    upload_output()


if __name__ == "__main__":
    if os.environ.get("FDAC_SUPP_CPU_WORKER") == "1":
        main()
    else:
        env = dict(os.environ, FDAC_SUPP_CPU_WORKER="1", OPENBLAS_CORETYPE="Haswell",
                   OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONFAULTHANDLER="1")
        worker = subprocess.run([sys.executable, "-u", __file__, *sys.argv[1:]], env=env, check=False)
        print(f"FDAC supplement CPU worker exit code {worker.returncode}", flush=True)
        raise SystemExit(128 - worker.returncode if worker.returncode < 0 else worker.returncode)
