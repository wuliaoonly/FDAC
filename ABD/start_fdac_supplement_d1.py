"""Resume the official FDSyn-GNN STRICT22 benchmark without intervention passes."""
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
    BOLD_SHA, DATASET, LABEL_SHA, MANIFEST_SHA, PLAN_SHA, ensure_dependencies, ensure_torch,
)

HERE = Path(__file__).resolve().parent
RESULT = "fdac_supplement_D1_results.zip"


class TimeBudget(Exception):
    pass


def fitted_scores(study, labels, job, folder, before_fit, saved):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    from fdac_ti_b08 import EPOCHS, NEURAL_LRS
    from v40_models import apply_cal, calibrate
    from v46_models import strict_splits

    train, target = (np.asarray(job[k], dtype=int) for k in ("train", "eval"))
    seed = job["seed"]
    inner = strict_splits(train, labels, seed, 2)
    validation, measured = [], []
    folder.mkdir(parents=True, exist_ok=True)
    for f, (a, b) in enumerate(inner):
        scores = []
        key = sha256(json.dumps({"train": a.tolist(), "eval": b.tolist()}, sort_keys=True).encode()).hexdigest()
        for lr in NEURAL_LRS:
            path = folder / f"inner-{f + 1}-lr-{lr}.json"
            name = f"{job['site']} inner {f + 1} lr {lr}"
            if path.exists():
                marker = json.loads(path.read_text(encoding="utf-8"))
                if marker["split_sha"] != key:
                    raise ValueError("D1 interruption checkpoint split differs")
                z = np.asarray(marker["score"], dtype=np.float64)
            else:
                before_fit()
                start = monotonic()
                fitted = study.fit(a, labels[a], lr, seed, EPOCHS, name)
                z = study.scores(fitted, b)
                elapsed = monotonic() - start
                marker = {"split_sha": key, "score": z.tolist(), "seconds": elapsed}
                scratch = path.with_suffix(".tmp")
                scratch.write_text(json.dumps(marker, allow_nan=False), encoding="utf-8")
                scratch.replace(path)
                saved(name, elapsed)
                del fitted
            if z.shape != b.shape or not np.isfinite(z).all():
                raise ValueError("Invalid D1 source predictions")
            scores.append(z)
            measured.append(marker["seconds"])
        validation.append(scores)
    auc = [[roc_auc_score(labels[b], row[k]) for (_, b), row in zip(inner, validation)]
           for k in range(len(NEURAL_LRS))]
    best = int(np.argmax(np.mean(auc, axis=1)))
    lr = NEURAL_LRS[best]
    cal = calibrate(np.concatenate([s[best] for s in validation]), np.concatenate([labels[b] for _, b in inner]))
    before_fit()
    start = monotonic()
    fitted = study.fit(train, labels[train], lr, seed, EPOCHS, f"{job['site']} outer lr {lr}")
    z = study.scores(fitted, target)
    seconds = monotonic() - start
    return z, apply_cal(z, cal), {
        "chosen": lr, "grid": list(NEURAL_LRS), "inner_auroc": auc, "calibration": cal.tolist(),
        "inner_splits": [{"train": a.tolist(), "eval": b.tolist()} for a, b in inner],
        "site_supervision": False, "inner_fit_seconds": measured, "outer_fit_seconds": seconds,
    }, seconds


def run(args, raw, root, archive, resume):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits

    from fdac_ti_b08 import BATCH_SIZE, EPOCHS, NEURAL_LRS, Study, verify_batched_kernel
    from run_fdac import load_protocol, write_job
    from start_fdac_ti_b08 import bundled_name
    from train_fdsyn import REVISION, UPSTREAM_FILES, upstream_modules
    from v41_runner import Config, FULL, arrsha, jw, load, restore
    from v42_runner import pack
    from v45_run import completed
    from v46_run import plan_for

    if not torch.cuda.is_available():
        raise RuntimeError("The official D1 benchmark needs a visible CUDA device")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    end = args.deadline
    with threadpool_limits(4):
        if resume:
            restore(root, resume)
        upstream_dir = root / "upstream"
        for relative in UPSTREAM_FILES:
            dest = upstream_dir / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((HERE / bundled_name(relative)).read_bytes())
        upstream = upstream_modules(upstream_dir)
        _, sources = load_protocol()
        x, y, manifest, sites, dev, full = load(Config(input_root=str(raw), threads=4), root)
        payload = manifest.to_csv(index=False, lineterminator="\n").encode()
        if (arrsha(x), arrsha(y), sha256(payload).hexdigest()) != (BOLD_SHA, LABEL_SHA, MANIFEST_SHA):
            raise ValueError("D1 frozen cohort differs")
        plan = [{k: v for k, v in j.items() if k != "models"}
                for j in plan_for({"groups": ["STRICT"], "targets": FULL}, sites, dev, full)]
        if sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() != PLAN_SHA:
            raise ValueError("D1 frozen plan differs")
        # S1 has a verified original-only official prediction in the matched baseline archive.
        selected = [j for j in plan if j["site"] != "S1"]
        if args.targets:
            targets = args.targets.split(",")
            mapping = {j["site"]:j for j in selected}
            if len(targets)!=len(set(targets)) or not set(targets)<=set(mapping):
                raise ValueError("D1 targets must be unique frozen sites besides archived S1")
            selected = [mapping[site] for site in targets]
        if args.stop_after and not any(j["site"]==args.stop_after for j in selected):
            raise ValueError("Stop site must belong to the requested D1 sites")
        (root / "contracts" / "manifest.csv").write_bytes(payload)
        jw(root / "contracts" / "plan.json", plan)
        hashes = {}
        dest = root / "source_code"
        dest.mkdir(exist_ok=True)
        launcher = Path(__file__).name
        old_launcher = (dest/launcher).read_bytes() if (dest/launcher).is_file() else None
        training_sources = [launcher, "fdac_ti_b08.py", "start_fdac_ti_b08.py",
                            *map(bundled_name, UPSTREAM_FILES)]
        if args.kernel=="capture":
            training_sources.append("fdac_fdsyn_accelerated.py")
        for name in training_sources:
            content = (HERE / name).read_bytes()
            hashes[name] = sha256(content).hexdigest()
            (dest / name).write_bytes(content)
        spec = {
            "scope": "STRICT22", "fixture": False, "cohort_bold": BOLD_SHA, "cohort_labels": LABEL_SHA,
            "manifest": MANIFEST_SHA, "plan": PLAN_SHA, "sources": sources, "new_sources": hashes,
            "reused_sites": ["S1"], "pending_targets": [j["site"] for j in selected],
            "upstream_commit": REVISION, "upstream_files": UPSTREAM_FILES, "epochs": EPOCHS,
            "batch_size": BATCH_SIZE, "learning_rates": list(NEURAL_LRS), "kernel": args.kernel,
            "device": torch.cuda.get_device_name(0),
            "versions": {m: version(m) for m in ("torch", "numpy", "scipy", "scikit-learn", "pandas")},
        }
        path = root / "contracts" / "d1_contract.json"
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            old_hashes = previous.pop("new_sources")
            body = {key:value for key,value in spec.items() if key!="new_sources"}
            model_hashes = {key:value for key,value in old_hashes.items()
                            if key!=launcher and not key.startswith("launcher_")}
            if previous!=body or model_hashes!={key:value for key,value in hashes.items() if key!=launcher}:
                raise ValueError("D1 checkpoint protocol or model sources differ")
            for name,digest in old_hashes.items():
                if name.startswith("launcher_"):
                    if sha256((dest/name).read_bytes()).hexdigest()!=digest:
                        raise ValueError("Archived D1 launcher differs")
                    hashes[name]=digest
            if old_hashes[launcher]!=hashes[launcher]:
                digest=sha256(old_launcher or b"").hexdigest()
                if digest!=old_hashes[launcher]:
                    raise ValueError("Previous D1 launcher differs")
                name=f"launcher_{digest}.py"
                (dest/name).write_bytes(old_launcher)
                hashes[name]=digest
        jw(path, spec)
        report = root / "reports"
        report.mkdir(exist_ok=True)
        if args.kernel=="capture":
            from fdac_fdsyn_accelerated import GraphedFDSyn, verify_capture
            study = GraphedFDSyn(x, upstream, "cuda")
        else:
            study = Study(x, upstream, "cuda", "batched")
        source = torch.as_tensor(plan[0]["train"][:BATCH_SIZE], device="cuda")
        validation = verify_batched_kernel(upstream, "cuda", study.bold[source])
        if args.kernel=="capture":
            ids = np.asarray(plan[0]["train"][:64], dtype=int)
            validation["capture"] = verify_capture(study, ids, y[ids])
        jw(report / "kernel_validation.json", validation)
        print("[D1_KERNEL] " + json.dumps(validation), flush=True)
        done = {j["tag"] for j in selected if completed(root, j, "D1")}
        fit_time = []

        def save():
            jw(report / "STATUS.json", {"fixture": False, "complete": len(done) == len(selected),
                                        "expected": len(selected), "completed": len(done), "reused": 1})
            pack(root, archive)

        def before():
            limit = max(fit_time[-5:], default=420.)
            if monotonic() + 1.35*limit > end:
                raise TimeBudget

        def saved(label, seconds):
            fit_time.append(seconds)
            save()
            print(f"[D1_INNER_SAVED] {label} {seconds:.1f}s", flush=True)

        save()
        print(f"[D1_READY] {len(y)} subjects, {len(selected)} new targets", flush=True)
        try:
            for j in selected:
                if j["tag"] in done:
                    if j["site"]==args.stop_after:
                        break
                    continue
                folder = root / "jobs" / j["tag"] / "D1"
                z, p, audit, seconds = fitted_scores(study, y, j, folder, before, saved)
                fit_time.append(seconds)
                write_job(root, j, "D1", manifest, y, sites, z, p, seconds, audit)
                done.add(j["tag"])
                save()
                print(f"[D1_SAVED] {len(done)}/{len(selected)} {j['site']}", flush=True)
                if j["site"]==args.stop_after:
                    break
        except TimeBudget:
            print("[D1_BUDGET] Preserved completed outer and source fits", flush=True)
        save()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--max-minutes", type=float, default=60.)
    p.add_argument("--resume", type=Path)
    p.add_argument("--kernel", choices=("batched", "capture"), default="batched")
    p.add_argument("--targets", help="Comma-delimited subset of pending frozen target sites")
    p.add_argument("--stop-after", help="Checkpoint and return after this site")
    p.add_argument("--raw", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.max_minutes < 10:
        p.error("Allow at least ten minutes for D1 initialization and a source fit")
    args.deadline = monotonic() + args.max_minutes * 60
    if args.raw is not None:
        if args.output is None or not args.output.resolve().is_relative_to(HERE/"runs"):
            p.error("Use a local output directory under ABD/runs")
        args.output.mkdir(parents=True,exist_ok=True)
        archive = args.output/RESULT
        if archive.is_file() and args.resume is None:
            p.error("Supply --resume to continue an existing archive")
        with TemporaryDirectory(prefix="fdac-d1-local-",dir=args.output) as scratch:
            run(args,args.raw,Path(scratch)/"work",archive,args.resume)
        return
    ensure_dependencies()
    with TemporaryDirectory(prefix="fdac-d1-") as scratch:
        root = Path(scratch)
        ensure_torch(root / "torch")
        from c2net.context import prepare, upload_output
        from prepare_fdac_upload import ARCHIVE, RAW_ARCHIVE, extract

        c = prepare()
        data = Path(c.dataset_path).resolve()
        mount = data if data.name == DATASET else data / DATASET
        archive = Path(c.output_path) / RESULT
        inputs = list(mount.rglob(RAW_ARCHIVE)) or list(mount.rglob(ARCHIVE))
        raw = mount
        if inputs:
            if len(inputs) != 1:
                raise ValueError("Expected only one mounted ROI90 archive")
            raw = root / "raw"
            raw.mkdir()
            extract(inputs[0], raw)
        resume = None
        if args.resume:
            resume = (data / args.resume).resolve()
            if not resume.is_relative_to(data) or not resume.is_file():
                raise ValueError("Specify a mounted D1 checkpoint")
        try:
            run(args, raw, root / "work", archive, resume)
        finally:
            if archive.exists():
                upload_output()


if __name__ == "__main__":
    if os.environ.get("FDAC_SUPP_D1_WORKER") == "1":
        main()
    else:
        env = dict(os.environ, FDAC_SUPP_D1_WORKER="1", OPENBLAS_CORETYPE="Haswell",
                   OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONFAULTHANDLER="1")
        result = subprocess.run([sys.executable, "-u", __file__, *sys.argv[1:]], env=env, check=False)
        raise SystemExit(128-result.returncode if result.returncode < 0 else result.returncode)
