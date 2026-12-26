"""Run exploratory D7 transfer using linearly interpolated ds002748 ROI sequences."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from start_fdac_mg_recovery import (
    BOLD_SHA, DATASET, LABEL_SHA, MANIFEST_SHA, ensure_dependencies, ensure_torch,
)

HERE = Path(__file__).resolve().parent
TARGET_DATASET = "fdac-d7-ds002748-aal90"
ROI_ARCHIVE = "ds002748_aal90_linear140.npz"
PROVENANCE = "ds002748_provenance.json"
RESULT = "fdac_supplement_D7_results.zip"


def target_package(path):
    import numpy as np
    from v7_core import preprocess_atlas

    with np.load(path, allow_pickle=False) as store:
        if set(store.files) != {"bold", "labels", "subject_ids"}:
            raise ValueError("Expected BOLD, labels and public subject IDs")
        bold, labels, ids = (store[key] for key in ("bold", "labels", "subject_ids"))
    if (bold.shape != (len(ids), 90, 140) or ids.ndim != 1 or ids.dtype.kind != "U" or
            labels.shape != ids.shape or labels.dtype.kind not in "iu" or
            set(labels.tolist()) != {0, 1} or len(set(ids)) != len(ids) or not np.isfinite(bold).all()):
        raise ValueError("Invalid external AAL90 packet")
    if np.bincount(labels.astype(int)).min() < 15:
        raise ValueError("External QC passed fewer than 15 people in one class")
    return np.stack([preprocess_atlas(scan.T, "AAL90") for scan in bold]), labels, ids


def paired_auc_interval(y, p):
    import numpy as np

    pos, neg = p[y == 1], p[y == 0]
    pair = (pos[:, None] > neg).astype(float) + .5 * (pos[:, None] == neg)
    rng = np.random.default_rng(2748)
    weights = [rng.multinomial(len(v), np.full(len(v), 1/len(v)), size=2000) for v in (pos, neg)]
    values = ((weights[0] @ pair) * weights[1]).sum(1) / pair.size
    return np.quantile(values, [.025, .975]).tolist()


def run(source, target, provenance, root, archive):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    from threadpoolctl import threadpool_limits

    from fdac_v50 import predict_job, prepare_features
    from run_fdac import load_protocol
    from start_fdac_mg_recovery import REFERENCE_N
    from v41_runner import Config, arrsha, jw, load
    from v42_runner import pack

    with threadpool_limits(4):
        _, hashes = load_protocol()
        x, y, manifest, _, _, _ = load(Config(input_root=str(source), threads=4), root)
        manifest_sha = sha256(manifest.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
        if (arrsha(x), arrsha(y), manifest_sha) != (BOLD_SHA, LABEL_SHA, MANIFEST_SHA):
            raise ValueError("D7 source cohort differs from frozen STRICT22")
        data = json.loads(provenance.read_text(encoding="utf-8-sig"))
        xe, ye, ids = target_package(target)
        if set(ids) & set(manifest.subject_id):
            raise ValueError("Public target IDs overlap the frozen source IDs")
        full = np.concatenate([x, xe])
        masked = np.concatenate([y, np.full(len(ye), -1, dtype=y.dtype)])
        job = {"seed": 42, "train": list(range(len(y))), "eval": list(range(len(y), len(full)))}
        print(f"[D7_READY] frozen source {len(y)}; external QC {len(ye)}", flush=True)
        z, p, audit = predict_job(full, prepare_features(full), masked, job, ("V06",))["V06"]
        stat = {"auc": roc_auc_score(ye, p), "nll": log_loss(ye, p, labels=[0, 1]),
                "brier": brier_score_loss(ye, p), "auprc": average_precision_score(ye, p),
                "auc_ci95": paired_auc_interval(ye, p),
                "n": len(ye), "cases": int(np.count_nonzero(ye == 1)), "controls": int(np.count_nonzero(ye == 0))}
        folder = root / "reports"
        folder.mkdir(exist_ok=True)
        pd.DataFrame({"subject_id": ids, "label": ye, "score": z, "prob": p}).to_csv(
            folder / "predictions.csv", index=False)
        jw(folder / "metrics.json", stat)
        jw(folder / "fit_audit.json", audit)
        jw(folder / "STATUS.json", {"fixture": False, "complete": True, "target_subjects": len(ye)})
        files = (HERE / "fdac_v50.py", HERE / "fdac_mg.py", Path(__file__))
        source_code = root / "source_code"
        source_code.mkdir(exist_ok=True)
        for pth in files:
            (source_code / pth.name).write_bytes(pth.read_bytes())
        jw(root / "contracts" / "d7_contract.json", {
            "target": "OpenNeuro ds002748 v1.0.5", "candidate": "V06",
            "scope": "zero adaptation; exploratory linear 140-frame interpolation",
            "target_source": data, "target_archive_sha256": sha256(target.read_bytes()).hexdigest(),
            "target_provenance_sha256": sha256(provenance.read_bytes()).hexdigest(),
            "source_bold": BOLD_SHA, "source_labels": LABEL_SHA, "source_manifest": MANIFEST_SHA,
            "target_model_label_access": False, "reference_sizes": REFERENCE_N, "sources": hashes,
            "new_sources": {f.name: sha256(f.read_bytes()).hexdigest() for f in files},
        })
        pack(root, archive)
        print("[D7_SAVED] " + json.dumps(stat), flush=True)


def one_under(mount, name):
    files = list(mount.rglob(name))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one mounted {name}")
    return files[0]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--target-dataset", default=TARGET_DATASET)
    parser.add_argument("--local-source", type=Path)
    parser.add_argument("--local-target", type=Path)
    parser.add_argument("--local-output", type=Path)
    args = parser.parse_args()
    local = args.local_source is not None
    if local:
        if not args.local_target or not args.local_output or not args.local_output.resolve().is_relative_to(HERE/"runs"):
            parser.error("Local mode needs source, target and output under ABD/runs")
        if (args.local_output / RESULT).exists():
            parser.error("Use a new D7 output directory")
        args.local_output.mkdir(parents=True, exist_ok=True)
    else:
        ensure_dependencies()
    with TemporaryDirectory(prefix="fdac-d7-", dir=args.local_output if local else None) as scratch:
        root = Path(scratch)
        if not local:
            ensure_torch(root / "torch")
        from prepare_fdac_upload import ARCHIVE, RAW_ARCHIVE, extract

        if local:
            src = args.local_source
            ext = args.local_target
            provenance = ext.with_name(PROVENANCE)
            output = args.local_output
        else:
            from c2net.context import prepare, upload_output

            context = prepare()
            dataset_root = Path(context.dataset_path)
            mount = dataset_root / DATASET
            target_mount = dataset_root / args.target_dataset
            if not target_mount.is_dir():
                target_mount = dataset_root
            ext = one_under(target_mount, ROI_ARCHIVE)
            provenance = one_under(target_mount, PROVENANCE)
            output = Path(context.output_path)
            candidates = list(mount.rglob(RAW_ARCHIVE)) or list(mount.rglob(ARCHIVE))
            src = candidates[0] if len(candidates) == 1 else mount
        if src.is_file():
            unpacked = root / "raw"
            unpacked.mkdir()
            extract(src, unpacked)
            src = unpacked
        result = output / RESULT
        try:
            run(src, ext, provenance, root / "work", result)
        finally:
            if not local and result.exists():
                upload_output()


if __name__ == "__main__":
    if os.environ.get("FDAC_SUPP_D7_WORKER") == "1":
        main()
    else:
        env = dict(os.environ, FDAC_SUPP_D7_WORKER="1", OPENBLAS_CORETYPE="Haswell",
                   OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        result = subprocess.run([sys.executable, "-u", __file__, *sys.argv[1:]], env=env, check=False)
        raise SystemExit(128-result.returncode if result.returncode < 0 else result.returncode)
