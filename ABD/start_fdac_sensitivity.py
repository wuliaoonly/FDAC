"""OpenI runner for the complete registered FDAC STRICT22 sensitivity grid."""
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
RESULT = "fdac_sensitivity_strict22_results.zip"


def run(raw, root, output, minutes, resume):
    from threadpoolctl import threadpool_limits

    from fdac_sensitivity import ALIASES, CORE, EXTRA, FLOOR, RECIPES_S, predict, prepare
    from run_fdac import load_protocol, write_job
    from v41_runner import Config, FULL, arrsha, jw, load, restore
    from v42_runner import pack
    from v45_run import completed
    from v46_run import plan_for

    end = monotonic() + minutes * 60
    with threadpool_limits(4):
        if resume:
            restore(root, resume)
        _, locked = load_protocol()
        x, y, manifest, sites, dev, full = load(Config(input_root=str(raw), threads=4), root)
        csv = manifest.to_csv(index=False, lineterminator="\n").encode()
        if (arrsha(x), arrsha(y), sha256(csv).hexdigest()) != (BOLD_SHA, LABEL_SHA, MANIFEST_SHA):
            raise ValueError("Input differs from frozen STRICT22")
        plan = [{k: v for k, v in j.items() if k != "models"}
                for j in plan_for({"groups": ["STRICT"], "targets": FULL}, sites, dev, full)]
        if sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() != PLAN_SHA:
            raise ValueError("Outer fold plan differs from frozen STRICT22")
        (root / "contracts" / "manifest.csv").write_bytes(csv)
        jw(root / "contracts" / "plan.json", plan)
        code = root / "source_code"
        code.mkdir(exist_ok=True)
        hashes = {}
        for name in ("fdac_sensitivity.py", "fdac_supplement_c.py", "fdac_v50.py", "fdac_mg.py", Path(__file__).name):
            blob = (HERE / name).read_bytes()
            hashes[name] = sha256(blob).hexdigest()
            (code / name).write_bytes(blob)
        spec = json.loads(json.dumps({
            "scope": "STRICT22", "fixture": False, "cohort_bold": BOLD_SHA, "cohort_labels": LABEL_SHA,
            "manifest": MANIFEST_SHA, "plan": PLAN_SHA, "source_cohort": len(y), "sources": locked,
            "new_sources": hashes, "reference_sizes": REFERENCE_N, "floor": FLOOR, "core": CORE, "extra": EXTRA,
            "recipes": RECIPES_S, "aliases": ALIASES, "versions": {
                n: version(n) for n in ("scipy", "numpy", "pandas", "scikit-learn", "torch")
            },
        }))
        path = root / "contracts" / "sensitivity_contract.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != spec:
            raise ValueError("Sensitivity resume contract differs")
        jw(path, spec)
        report = root / "reports"
        spectra = report / "spectra"
        spectra.mkdir(parents=True, exist_ok=True)
        known = {(j["tag"], a) for j in plan for a in CORE+EXTRA if completed(root, j, a)}
        n_expected = len(plan) * len(RECIPES_S)
        elapsed = []

        def save():
            jw(report / "STATUS.json", {"fixture": False, "complete": len(known) == n_expected,
                                        "completed": len(known), "n_subjects": len(y), "expected": n_expected,
                                        "core_complete": sum(v in CORE for _, v in known),
                                        "core_expected": len(CORE)*len(plan)})
            pack(root, output)

        save()
        banks, diagnostics = prepare(x)
        print(f"[S_READY] {len(y)} subjects, {n_expected} planned evaluations", flush=True)
        for label, models in (("P0", CORE), ("P1", EXTRA)):
            for job in plan:
                todo = tuple(v for v in models if (job["tag"], v) not in known)
                if not todo:
                    continue
                if monotonic() + 1.4*max(elapsed[-3:], default=60) > end:
                    print("[S_BUDGET] Saved valid checkpoint", flush=True)
                    save()
                    return
                start = monotonic()
                predictions, graph = predict(x, banks, diagnostics, y, job, todo, spectra=label == "P0")
                dur = monotonic() - start
                elapsed.append(dur)
                if graph:
                    p = spectra / (job["site"]+".json")
                    jw(p, graph)
                    digest = sha256(p.read_bytes()).hexdigest()
                for model, (z, prob, audit) in predictions.items():
                    if model in graph:
                        audit["spectra_sha256"] = digest
                    write_job(root, job, model, manifest, y, sites, z, prob, dur, audit)
                    known.add((job["tag"], model))
                save()
                print(f"[S_SAVED] {len(known)}/{n_expected} {label} {job['site']} {dur:.1f}s", flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--max-minutes", type=float, default=80.)
    p.add_argument("--resume")
    args = p.parse_args()
    if args.max_minutes <= 3.:
        p.error("Allow enough time for the full sensitivity job")
    ensure_dependencies()
    with TemporaryDirectory(prefix="fdac-S-") as directory:
        work = Path(directory)
        ensure_torch(work / "torch")
        from c2net.context import prepare, upload_output
        from prepare_fdac_upload import ARCHIVE, RAW_ARCHIVE, extract

        context = prepare()
        root = Path(context.dataset_path).resolve()
        mount = root if root.name == DATASET else root / DATASET
        archive = Path(context.output_path) / RESULT
        inputs = list(mount.rglob(RAW_ARCHIVE)) or list(mount.rglob(ARCHIVE))
        raw = mount
        if inputs:
            if len(inputs) != 1:
                raise ValueError("Expected one mounted ROI90 archive")
            raw = work / "raw"
            raw.mkdir()
            extract(inputs[0], raw)
        checkpoint = None
        if args.resume:
            checkpoint = (root / args.resume).resolve()
            if not checkpoint.is_relative_to(root) or not checkpoint.is_file():
                raise ValueError("Use a mounted sensitivity checkpoint")
        try:
            run(raw, work / "work", archive, args.max_minutes, checkpoint)
        finally:
            if archive.is_file():
                upload_output()


if __name__ == "__main__":
    if os.environ.get("FDAC_S_CPU") == "1":
        main()
    else:
        env = dict(os.environ, FDAC_S_CPU="1", OPENBLAS_CORETYPE="Haswell",
                   OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONFAULTHANDLER="1")
        r = subprocess.run([sys.executable, "-u", __file__, *sys.argv[1:]], env=env, check=False)
        raise SystemExit(128-r.returncode if r.returncode < 0 else r.returncode)
