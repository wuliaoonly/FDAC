"""Rerun official model implementations on the frozen STRICT22 cohort."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from start_fdac_mg_recovery import BOLD_SHA, DATASET, LABEL_SHA, MANIFEST_SHA, PLAN_SHA


HERE = Path(__file__).resolve().parent
VENDOR = HERE / "runs/fdac-matched-baselines/upstream"
OUTPUT_NAME = "fdac_matched_baselines.zip"
MODEL_NAMES = ("FDSyn", "DeCI", "EBT", "BrainNetMLP", "GCNSP", "GraphCorr")
AUTHOR_REPOS = {
    "DeCI":"Levi-Ackman/DeCI","EBT":"Zdy12/Edge-centric-Brain-Transformer",
    "BrainNetMLP":"JayceonHo/BrainNetMLP","GCNSP":"Qin-J/Multi-site-transfer-classification-of-major-depressive-disorder",
    "GraphCorr":"icon-lab/GraphCorr",
}


class TimeBudget(Exception):
    pass


def fit_fold(study, y, job, scratch, lrs, epochs, before_fit, checkpoint):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    from v40_models import apply_cal, calibrate
    from v46_models import strict_splits

    train, target = (np.asarray(job[k], dtype=int) for k in ("train", "eval"))
    seed = job["seed"]
    if np.intersect1d(train, target).size:
        raise ValueError("Source and target overlap")
    inner = strict_splits(train, y, seed, 2)
    scores, seconds, selected, validation_audits = [], [], [], []
    scratch.mkdir(parents=True, exist_ok=True)
    for i, (fit, test) in enumerate(inner):
        split = {"train": fit.tolist(), "eval": test.tolist()}
        selected.append(split)
        digest = sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
        row = []
        for lr in lrs:
            path = scratch / f"inner-{i + 1}-lr-{lr}.json"
            title = f"{job['site']} inner {i + 1} lr {lr}"
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if data["split_sha"] != digest:
                    raise ValueError(f"Saved split differs at {title}")
            else:
                before_fit()
                start = monotonic()
                fitted = study.fit(fit, y[fit].copy(), lr, seed, epochs, title)
                values = np.asarray(study.scores(fitted, test), dtype=np.float64)
                elapsed = monotonic() - start
                fit_audit = getattr(fitted,"audit",None)
                del fitted
                if values.shape != test.shape or not np.isfinite(values).all():
                    raise ValueError(f"Invalid source validation logits at {title}")
                data = {"split_sha": digest, "score": values.tolist(), "seconds": elapsed, "fit_audit":fit_audit}
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
                temp.replace(path)
                checkpoint(title, elapsed)
            values = np.asarray(data["score"], dtype=np.float64)
            if values.shape != test.shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid checkpoint logits at {title}")
            row.append(values)
            seconds.append(data["seconds"])
            validation_audits.append(data.get("fit_audit"))
        scores.append(row)
    auc = [[roc_auc_score(y[test], row[k]) for (_, test), row in zip(inner, scores)]
           for k in range(len(lrs))]
    best = int(np.argmax(np.mean(auc, axis=1)))
    cal = calibrate(np.concatenate([row[best] for row in scores]),
                    np.concatenate([y[test] for _, test in inner]))
    before_fit()
    start = monotonic()
    fitted = study.fit(train, y[train].copy(), lrs[best], seed, epochs,
                       f"{job['site']} outer lr {lrs[best]}")
    z = np.asarray(study.scores(fitted, target), dtype=np.float64)
    elapsed = monotonic() - start
    if z.shape != target.shape or not np.isfinite(z).all():
        raise ValueError("Invalid outer logits")
    return z, apply_cal(z, cal), {
        "chosen": lrs[best], "grid": list(lrs), "inner_auroc": auc, "calibration": cal.tolist(),
        "inner_splits": selected, "site_supervision": False, "demographic_inputs": False,
        "inner_fit_seconds": seconds, "outer_fit_seconds": elapsed,
        "inner_model_audits": validation_audits, "outer_model_audit": getattr(fitted,"audit",None),
    }, elapsed


def select_models(model_names, raw, device, vendor, code_dir, root):
    registry, descriptors, hashes = {}, {}, {}

    def capture(name, blob):
        (code_dir / name).write_bytes(blob)
        hashes[name] = sha256(blob).hexdigest()

    capture(Path(__file__).name, Path(__file__).read_bytes())
    for name in model_names:
        if name == "FDSyn":
            from fdac_ti_b08 import BATCH_SIZE, EPOCHS, NEURAL_LRS, Study, verify_batched_kernel
            from start_fdac_ti_b08 import bundled_name
            from train_fdsyn import REVISION, UPSTREAM_FILES, upstream_modules

            upstream = root / "fdsyn_author"
            for file in UPSTREAM_FILES:
                flat = bundled_name(file)
                blob = (HERE / flat).read_bytes()
                dest = upstream / file
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(blob)
                capture(flat, blob)
            for file in ("fdac_ti_b08.py", "train_fdsyn.py"):
                capture(file, (HERE / file).read_bytes())
            modules = upstream_modules(upstream)
            study = Study(raw, modules, device, "batched")
            check = verify_batched_kernel(modules, device, study.bold[:BATCH_SIZE])
            registry[name] = study, EPOCHS, NEURAL_LRS
            descriptors[name] = {
                "revision": REVISION, "upstream_hashes": UPSTREAM_FILES, "kernel_check": check,
                "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rates": list(NEURAL_LRS),
                "fit": "D1 upstream weights and optimizer, frozen first 140 frames",
            }
            continue
        if name == "DeCI":
            import fdac_recent_deci as adapter

            epochs, lrs = 30, (.0003, .001)
            revision, hashes_upstream = adapter.REVISION, adapter.UPSTREAM_FILES
            recipe = {"model": adapter.MODEL_CONFIG, "fit": adapter.FIT_CONFIG, "batch_size": adapter.BATCH_SIZE}
        elif name in ("EBT","BrainNetMLP","GCNSP","GraphCorr"):
            from importlib import import_module

            module = {"EBT":"fdac_recent_ebt","BrainNetMLP":"fdac_recent_brainnetmlp","GCNSP":"fdac_recent_gcnsp",
                      "GraphCorr":"fdac_recent_graphcorr"}[name]
            adapter = import_module(module)
            epochs, lrs = adapter.EPOCHS, adapter.LEARNING_RATES
            revision, hashes_upstream = adapter.UPSTREAM_REVISION, adapter.UPSTREAM_FILES
            recipe = adapter.PROTOCOL
        else:
            raise ValueError(f"Unsupported model {name}")
        author = vendor / name
        if not author.is_dir():
            from urllib.request import urlopen

            author = root/"author_sources"/name
            origin = f"https://raw.githubusercontent.com/{AUTHOR_REPOS[name]}/{revision}/"
            for path, checksum in hashes_upstream.items():
                slot = author/path
                slot.parent.mkdir(parents=True,exist_ok=True)
                with urlopen(origin+path,timeout=45) as reply:
                    blob = reply.read(4_000_001).replace(b"\r\n",b"\n")
                if len(blob)>4_000_000 or sha256(blob).hexdigest()!=checksum:
                    raise ValueError(f"Pinned source download differs: {name}/{path}")
                slot.write_bytes(blob)
        for f, expected in hashes_upstream.items():
            blob = (author / f).read_bytes().replace(b"\r\n", b"\n")
            if sha256(blob).hexdigest() != expected:
                raise ValueError(f"Author SHA differs: {name}/{f}")
            archived_name = name + "_" + f.replace("/", "_")
            capture(archived_name if Path(f).suffix else archived_name + ".txt",blob)
        capture(Path(adapter.__file__).name, Path(adapter.__file__).read_bytes())
        registry[name] = adapter.Study(raw, device, author), epochs, lrs
        descriptors[name] = {"revision": revision, "upstream_hashes": hashes_upstream,
                             "epochs": epochs, "learning_rates": list(lrs), "recipe": recipe}
    return registry, descriptors, hashes


def run(args, raw, root, output, vendor, resume):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits

    from run_fdac import load_protocol, write_job
    from v41_runner import Config, FULL, arrsha, jw, load, restore
    from v42_runner import pack
    from v45_run import completed
    from v46_run import plan_for

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    paths = tuple(args.models.split(","))
    requested = None if args.sites is None else tuple(args.sites.split(","))
    with threadpool_limits(args.threads):
        if resume:
            restore(root, resume)
        _, frozen_sources = load_protocol()
        raw_bold, labels, manifest, sites, dev, full = load(Config(input_root=str(raw), threads=args.threads), root)
        csv = manifest.to_csv(index=False, lineterminator="\n").encode()
        if (arrsha(raw_bold), arrsha(labels), sha256(csv).hexdigest()) != (BOLD_SHA, LABEL_SHA, MANIFEST_SHA):
            raise ValueError("Baseline files differ from frozen STRICT22")
        plan = [{k: v for k, v in j.items() if k!="models"}
                for j in plan_for({"groups":["STRICT"], "targets":FULL}, sites, dev, full)]
        if sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() != PLAN_SHA:
            raise ValueError("Baseline outer plan differs from frozen STRICT22")
        by_site = {j["site"]:j for j in plan}
        order = tuple(by_site) if requested is None else requested
        if len(set(order)) != len(order) or not set(order) <= set(by_site):
            raise ValueError("Invalid requested sites")
        pairs = [(name, by_site[s]) for name in paths for s in order if (name,s)!=("FDSyn","S1")]
        code = root / "source_code"
        code.mkdir(exist_ok=True)
        launcher = Path(__file__).name
        previous_launcher = (code / launcher).read_bytes() if (code / launcher).is_file() else None
        studies, descriptors, digest = select_models(paths, raw_bold, device, vendor, code, root)
        (root / "contracts" / "manifest.csv").write_bytes(csv)
        jw(root / "contracts" / "plan.json", plan)
        spec = {
            "scope":"STRICT22", "fixture":False, "cohort_bold":BOLD_SHA, "cohort_labels":LABEL_SHA,
            "manifest":MANIFEST_SHA, "plan":PLAN_SHA, "sources":frozen_sources,
            "models":descriptors, "source_hashes":digest, "model_order":list(paths), "site_order":list(order),
            "threads":args.threads, "device":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
            "versions":{m:version(m) for m in ("torch","numpy","scipy","scikit-learn","pandas")},
        }
        p = root / "contracts" / "matched_contract.json"
        spec = json.loads(json.dumps(spec, default=str))
        if p.exists():
            try:
                prior = json.loads(p.read_bytes())
            except UnicodeDecodeError:
                prior = json.loads(p.read_text(encoding="gb18030"))
            for name, recipe in prior["models"].items():
                if "kernel_check" in recipe:
                    recipe["kernel_check"] = spec["models"][name]["kernel_check"]
            old_hashes = prior.pop("source_hashes")
            new_hashes = spec.pop("source_hashes")
            old_recipe_code = {k:v for k,v in old_hashes.items() if k!=launcher and not k.startswith("launcher_")}
            new_recipe_code = {k:v for k,v in new_hashes.items() if k!=launcher}
            if prior != spec or old_recipe_code!=new_recipe_code:
                raise ValueError("Resumed benchmark protocol differs")
            for name, checksum in old_hashes.items():
                if name.startswith("launcher_"):
                    if sha256((code/name).read_bytes()).hexdigest()!=checksum:
                        raise ValueError("Archived continuation code differs")
                    new_hashes[name] = checksum
            if old_hashes[launcher]!=new_hashes[launcher]:
                checksum = sha256(previous_launcher or b"").hexdigest()
                if checksum!=old_hashes[launcher]:
                    raise ValueError("Previous launcher checksum differs")
                name = f"launcher_{checksum}.py"
                (code/name).write_bytes(previous_launcher)
                new_hashes[name] = checksum
            spec["source_hashes"] = new_hashes
        p.write_text(json.dumps(spec,ensure_ascii=True,indent=2),encoding="utf-8")
        report = root / "reports"
        report.mkdir(exist_ok=True)
        archive = output / OUTPUT_NAME
        done = {(name,j["tag"]) for name,j in pairs if completed(root,j,name)}
        elapsed = []

        def save():
            jw(report / "STATUS.json", {"expected":len(pairs),"completed":len(done),
                                        "complete":len(done)==len(pairs),"fixture":False})
            pack(root, archive)

        def before():
            if monotonic()+1.25*max(elapsed[-5:], default=60) >= args.deadline:
                raise TimeBudget

        def checkpoint(title, seconds):
            elapsed.append(seconds)
            save()
            print(f"[MATCHED_INNER] {title} {seconds:.1f}s", flush=True)

        save()
        print(f"[MATCHED_READY] {len(labels)} scans, {len(pairs)} requested fits on {spec['device']}",flush=True)
        try:
            for name, job in pairs:
                key = name, job["tag"]
                if key in done:
                    continue
                study, epochs, lrs = studies[name]
                folder = root / "jobs" / job["tag"] / name
                score, probability, audit, duration = fit_fold(study, labels, job, folder, lrs, epochs,
                                                                before, checkpoint)
                write_job(root,job,name,manifest,labels,sites,score,probability,duration,audit)
                elapsed.append(duration)
                done.add(key)
                save()
                print(f"[MATCHED_SAVED] {len(done)}/{len(pairs)} {name} {job['site']} {duration:.1f}s",flush=True)
        except TimeBudget:
            print("[MATCHED_BUDGET] Valid assessments and source fits saved",flush=True)
        save()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--models", default="DeCI,EBT")
    p.add_argument("--sites", help="Comma-delimited subset of the frozen site plan")
    p.add_argument("--max-minutes", type=float, default=180.)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    p.add_argument("--raw", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--vendor", type=Path, default=VENDOR)
    args = p.parse_args()
    if args.max_minutes <= 1 or args.threads < 1 or not set(args.models.split(",")) <= set(MODEL_NAMES):
        p.error("Invalid duration, model or CPU thread configuration")
    args.deadline = monotonic() + args.max_minutes*60
    local = args.raw is not None
    if local:
        if args.output is None or not args.output.resolve().is_relative_to(HERE / "runs"):
            p.error("Use a local --output under ABD/runs")
        args.output.mkdir(parents=True, exist_ok=True)
        if (args.output / OUTPUT_NAME).exists() and args.resume is None:
            p.error("Supply --resume when continuing in an existing output directory")
    with TemporaryDirectory(prefix="fdac-matched-",dir=args.output if local else None) as work:
        root = Path(work)
        if local:
            run(args,args.raw,root/"work",args.output,args.vendor,args.resume)
            return
        from start_fdac_mg_recovery import ensure_dependencies, ensure_torch

        ensure_dependencies()
        ensure_torch(root/"torch")
        from c2net.context import prepare, upload_output
        from prepare_fdac_upload import ARCHIVE, RAW_ARCHIVE, extract

        context = prepare()
        data = Path(context.dataset_path).resolve()
        mount = data if data.name==DATASET else data/DATASET
        possible = list(mount.rglob(RAW_ARCHIVE)) or list(mount.rglob(ARCHIVE))
        raw = mount
        if possible:
            if len(possible)!=1:
                raise ValueError("Expected one mounted ROI90 archive")
            raw = root/"raw"
            raw.mkdir()
            extract(possible[0],raw)
        output = Path(context.output_path)
        resume = None
        if args.resume:
            resume = (data / args.resume).resolve()
            if not resume.is_relative_to(data) or not resume.is_file():
                p.error("Use a mounted continuation archive")
        try:
            run(args,raw,root/"work",output,args.vendor,resume)
        finally:
            if (output/OUTPUT_NAME).exists():
                upload_output()


if __name__=="__main__":
    os.environ.setdefault("OPENBLAS_CORETYPE","Haswell")
    main()
