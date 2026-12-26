"""Run FDAC V06 and its matched static backbone on the frozen local cohort."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from fdac_supplement import predict_job as predict_ablation
from fdac_v50 import predict_job, prepare_features
from prepare_fdac_upload import extract
from run_fdac import load_protocol
from start_fdac_mg_recovery import BOLD_SHA, LABEL_SHA, MANIFEST_SHA, PLAN_SHA
from v41_runner import Config, FULL, arrsha, load
from v46_run import plan_for

METRICS = ["auroc", "auprc", "nll", "brier"]


def run(raw, output, requested_sites, models, threads):
    load_protocol()
    rows = []
    with TemporaryDirectory(prefix="fdac-v06-") as scratch, threadpool_limits(limits=threads):
        work = Path(scratch)
        if raw.is_file():
            unpacked = work / "raw"
            unpacked.mkdir()
            extract(raw, unpacked)
            raw = unpacked

        bold, labels, manifest, sites, dev, full = load(
            Config(input_root=str(raw), threads=threads), work
        )
        manifest_sha = sha256(manifest.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
        if (arrsha(bold), arrsha(labels), manifest_sha) != (BOLD_SHA, LABEL_SHA, MANIFEST_SHA):
            raise ValueError("Input does not match the frozen STRICT22 cohort")
        plan = [
            {key: value for key, value in job.items() if key != "models"}
            for job in plan_for({"groups": ["STRICT"], "targets": FULL}, sites, dev, full)
        ]
        plan_sha = sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        if plan_sha != PLAN_SHA:
            raise ValueError("The leave-one-site-out plan does not match the frozen STRICT22 plan")

        features = prepare_features(bold)
        for job in plan:
            site = job["site"]
            if site not in requested_sites:
                continue
            reference = labels[job["eval"]]
            predictions = {}
            if "V06" in models:
                predictions.update(predict_job(bold, features, labels, job, ("V06",)))
            if "A01" in models:
                static_predictions, _ = predict_ablation(bold, features, labels, job, ("A01",))
                predictions.update(static_predictions)
            for model, (_, prob, _) in predictions.items():
                rows.append({
                    "site": site, "model": model, "n": len(reference),
                    "auroc": roc_auc_score(reference, prob),
                    "auprc": average_precision_score(reference, prob),
                    "nll": log_loss(reference, prob, labels=[0, 1]),
                    "brier": brier_score_loss(reference, prob),
                })
            print(f"[FDAC] {site}: {len(reference)} held-out scans, {', '.join(models)}", flush=True)

    folds = pd.DataFrame(rows)
    summary = folds.groupby("model").agg(
        sites=("site", "size"), subjects=("n", "sum"),
        **{metric: (metric, "mean") for metric in METRICS},
    )
    summary["complete_strict22"] = summary["sites"] == len(FULL)
    output.mkdir(parents=True, exist_ok=False)
    folds.to_csv(output / "fold_metrics.csv", index=False)
    summary.to_csv(output / "site_macro.csv")
    print(summary.to_string(), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True,
                        help="ROI MAT directory, raw.zip, or fdac_rest_mdd_roi90.zip")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--sites", nargs="+", choices=FULL, default=FULL)
    parser.add_argument("--models", nargs="+", choices=("V06", "A01"), default=("V06",))
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()
    if not args.raw.exists() or args.output.exists() or args.threads < 1:
        parser.error("Provide an existing input, a new output directory and a positive thread count.")
    run(args.raw, args.output, set(args.sites), tuple(dict.fromkeys(args.models)), args.threads)


if __name__ == "__main__":
    main()
