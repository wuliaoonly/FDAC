"""Test the archived v4.8 M07 candidate against frozen F10 on the same STRICT22 folds."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from prepare_fdac_upload import extract
from run_fdac import write_job
from v36_features import fc_pearson
from v40_features import shrink_corr, spectral, vec
from v40_models import apply_cal, calibrate
from v41_geometry import prepare_matrices
from v41_runner import Config, DEV, FULL, arrsha, jw, load
from v42_models import Context
from v45_models import init_data
from v45_run import completed
from v46_models import strict_splits
from v46_solver import install

HERE = Path(__file__).resolve().parent
CANDIDATE = "M07_FDAC_MG_High"
REFERENCE = "F10_Strict"


def digest(data):
    return sha256(data).hexdigest()


def json_member(archive, name):
    return json.loads(archive.read(name))


def read_predictions(archive, job, model, expected):
    prefix = f"jobs/{job['tag']}/{model}/"
    marker = json_member(archive, prefix + "DONE.json")
    content = archive.read(prefix + "predictions.csv")
    if digest(content) != marker["prediction_sha"]:
        raise ValueError(f"Invalid prediction checksum for {job['tag']} {model}")
    frame = pd.read_csv(BytesIO(content))
    if (frame.subject_index.tolist() != job["eval"] or not frame.model.eq(model).all() or
            not frame.job.eq(job["tag"]).all() or not frame.scope.eq(job["scope"]).all() or
            not frame[["subject_id", "site", "label"]].equals(expected) or not frame.prob.between(0, 1).all()):
        raise ValueError(f"Invalid prediction alignment for {job['tag']} {model}")
    return frame, marker


def archived_model(archive, root):
    spec = json_member(archive, "contracts/v48_contract.json")
    if spec["fixture"] or (spec["version"], spec["seed"], spec["inner_sites"], spec["threads"]) != ("v48", 42, 2, 4):
        raise ValueError("Expected the real archived v4.8 protocol")
    package = root / "source"
    package.mkdir(exist_ok=True)
    new_modules = {"v47_models.py", "v48_models.py"}
    for name, checksum in spec["sources"].items():
        if Path(name).name != name or not name.endswith(".py"):
            raise ValueError("Unexpected source archive entry")
        content = archive.read(f"source_code/{name}")
        if digest(content) != checksum:
            raise ValueError(f"v4.8 archive digest differs: {name}")
        if name in new_modules:
            (package / name).write_bytes(content)
        elif (HERE / name).exists() and digest((HERE / name).read_bytes().replace(b"\r\n", b"\n")) != checksum:
            raise ValueError(f"Local v4.8 dependency differs: {name}")
    sys.path.insert(0, str(package.resolve()))
    from v48_models import CONFIG, fit, prepare
    if CONFIG[CANDIDATE] != {"readout": "graph", "multilag": True, "C": .001}:
        raise ValueError("Unexpected M07 recipe")
    return prepare, fit, spec["sources"]


def predict(x, m, y, job, estimator):
    tr, va, seed = np.asarray(job["train"]), np.asarray(job["eval"]), job["seed"]
    dummy = np.full(len(y), "POOLED")
    splits = strict_splits(tr, y, seed, 2)

    def fit(a, b):
        allowed = np.full_like(y, -1)
        allowed[a] = y[a]
        score, audit = estimator(Context(x, m, allowed, dummy, a, b, seed, "cpu"), CANDIDATE)
        if audit["site_supervision"] or audit["feature_dim"] != 12249 or audit["dynamic_block_dims"] != [4005]:
            raise ValueError("M07 information contract or feature dimensions changed")
        return score, audit

    inners = [fit(a, b) for a, b in splits]
    cal = calibrate(np.concatenate([z for z, _ in inners]), np.concatenate([y[b] for _, b in splits]))
    score, diagnostics = fit(tr, va)
    return score, apply_cal(score, cal), {
        "site_supervision": False, "calibration": cal.tolist(),
        "inner_splits": [{"train": a.tolist(), "eval": b.tolist()} for a, b in splits],
        "inner_diagnostics": [audit for _, audit in inners], "outer_diagnostics": diagnostics,
    }


def verify_dev_replay(archive, x, m, y, manifest, estimator):
    job = next(j for j in json_member(archive, "contracts/plan.json") if j["site"] == "S1")
    dev = pd.read_csv(BytesIO(archive.read("contracts/manifest.csv")))
    if not manifest.iloc[:len(dev)].reset_index(drop=True).equals(dev):
        raise ValueError("The historical dev replay manifest is misaligned")
    old, marker = read_predictions(archive, job, CANDIDATE, dev.iloc[job["eval"]].reset_index(drop=True))
    start = monotonic()
    score, prob, audit = predict(x, m, y, job, estimator)
    score_diff = float(np.max(abs(old.score - score)))
    prob_diff = float(np.max(abs(old.prob - prob)))
    auc_diff = float(roc_auc_score(old.label, prob) - roc_auc_score(old.label, old.prob))
    if marker["selection"]["inner_splits"] != audit["inner_splits"] or prob_diff > 0.0005 or abs(auc_diff) > .0005:
        raise ValueError("M07 S1 DEV8 replay differs from archived predictions")
    return {"historical_scope": "STRICT_DEV8", "site": "S1", "max_abs_score_diff": score_diff,
            "max_abs_prob_diff": prob_diff, "auc_diff": auc_diff, "seconds": monotonic() - start}


def scores(y, p):
    return {"auc": roc_auc_score(y, p), "nll": log_loss(y, p, labels=[0, 1]),
            "brier": brier_score_loss(y, p), "auprc": average_precision_score(y, p)}


def paired_inputs(y, candidate, reference):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    def pairs(p):
        a, b = p[pos, None], p[None, neg]
        return (a > b).astype(float) + .5 * (a == b)
    return pairs(candidate) - pairs(reference)


def report(rows, draws, root):
    folds = pd.DataFrame(rows)
    folds.to_csv(root / "comparison_by_site.csv", index=False)
    if len(folds) != len(FULL):
        return
    table = []
    for subset, chosen in (("all", folds), ("development8", folds[folds.site.isin(DEV)]),
                           ("expanded14", folds[~folds.site.isin(DEV)])):
        delta = chosen.delta_auc.to_numpy()
        rng = np.random.default_rng(4626)
        site_effect = delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(1)
        within_effect = np.mean([draws[s] for s in sorted(chosen.site)], axis=0)
        fixed_ci = np.quantile(within_effect, [.025, .975])
        site_ci = np.quantile(site_effect, [.025, .975])
        p = (1 + np.count_nonzero(abs((rng.choice([-1, 1], (100000, len(delta))) * delta).mean(1)) >= abs(delta.mean()) - 1e-12)) / 100001
        row = {"subset": subset, "sites": len(chosen), "subjects": int(chosen.n.sum()),
               **{k: chosen[k].mean() for k in chosen if k.startswith(("M07_", "F10_", "delta_"))},
               "wins": int(np.sum(delta > 1e-12)), "ties": int(np.sum(abs(delta) <= 1e-12)),
               "fixed_ci_low": fixed_ci[0], "fixed_ci_high": fixed_ci[1],
               "site_ci_low": site_ci[0], "site_ci_high": site_ci[1], "p_site_sign_flip": p}
        table.append(row)
    pd.DataFrame(table).to_csv(root / "comparison_summary.csv", index=False)


def run(args, reference, development):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    prepare, estimator, source_hashes = archived_model(development, root)
    full_plan = json_member(reference, "contracts/plan.json")
    plan = [j for j in full_plan if j["scope"] == "STRICT"]
    cohort = json_member(reference, "contracts/run_contract.json")
    original_manifest = reference.read("contracts/manifest.csv")
    if (cohort["fixture"] or set(j["site"] for j in plan) != set(FULL) or len(plan) != len(FULL) or
            any(j["seed"] != 42 for j in plan) or digest(original_manifest) != cohort["manifest"] or
            digest(json.dumps(full_plan, sort_keys=True).encode()) != cohort["plan"]):
        raise ValueError("Unexpected real frozen STRICT22 contract")
    execution = {"candidate": CANDIDATE, "reference": REFERENCE, "mode": "STRICT22", "sources": source_hashes,
                 "runner_sha256": digest(Path(__file__).read_bytes()), "frozen_cohort": cohort, "plan": plan,
                 "threads": 4, "development_verification_site": "S1"}
    path = root / "comparison_contract.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != execution:
        raise ValueError("Checkpoint comparison contract differs")
    jw(path, execution)
    with TemporaryDirectory(dir=root) as files:
        extract(args.bold, Path(files))
        x, y, manifest, sites, _, _ = load(Config(input_root=files, threads=4), root)
    expected_manifest = pd.read_csv(BytesIO(original_manifest))
    if not manifest.equals(expected_manifest) or (arrsha(x), arrsha(y)) != (cohort["cohort_bold"], cohort["cohort_labels"]):
        raise ValueError("Preprocessed BOLD, cohort labels or manifest differs from frozen STRICT22")
    install()
    fc = fc_pearson(x)
    corr = shrink_corr(fc)
    m = prepare_matrices(dict(fc=fc, corr=corr, log=vec(spectral(corr, "log"))))
    init_data(m, x)
    prepare(m, x)
    for unused in ("power", "oas_log", "oas_shrinkage", "shuffle", "comm", "anticomm", "generic"):
        m.pop(unused, None)
    jw(root / "parity_audit.json", m["audit"])
    replay = verify_dev_replay(development, x, m, y, manifest, estimator)
    jw(root / "dev8_replay.json", replay)
    print(f"DEV8 S1 replay checked, maximum probability difference {replay['max_abs_prob_diff']:.3g}", flush=True)

    by_site, draws = [], {}
    for j in plan:
        expected = manifest.iloc[j["eval"]].reset_index(drop=True)
        if manifest.iloc[j["train"]].site.eq(j["site"]).any() or not expected.site.eq(j["site"]).all():
            raise ValueError("Site leakage in frozen outer plan")
        old, old_marker = read_predictions(reference, j, REFERENCE, expected)
        if completed(root, j, CANDIDATE):
            folder = root / "jobs" / j["tag"] / CANDIDATE
            p = pd.read_csv(folder / "predictions.csv").prob.to_numpy()
            audit = json.loads((folder / "DONE.json").read_text())["selection"]
        else:
            start = monotonic()
            z, p, audit = predict(x, m, y, j, estimator)
            if not np.isfinite(p).all():
                raise ValueError("Invalid candidate probabilities")
            write_job(root, j, CANDIDATE, manifest, y, sites, z, p, monotonic() - start, audit)
        if audit["inner_splits"] != old_marker["selection"]["inner_splits"]:
            raise ValueError("Candidate and frozen F10 use different calibration folds")
        yc, pr = expected.label.to_numpy(), old.prob.to_numpy()
        left, right = scores(yc, p), scores(yc, pr)
        row = dict(site=j["site"], n=len(yc), subset="development8" if j["site"] in DEV else "expanded14",
                   **{f"M07_{k}": v for k, v in left.items()}, **{f"F10_{k}": v for k, v in right.items()},
                   **{f"delta_{k}": left[k] - right[k] for k in left})
        by_site.append(row)
        pair = paired_inputs(yc, p, pr)
        rng = np.random.default_rng(int(digest(f"M07/{j['tag']}".encode())[:8], 16))
        w1, w0 = (rng.multinomial(n, np.full(n, 1 / n), size=2000) for n in pair.shape)
        draws[j["site"]] = ((w1 @ pair) * w0).sum(1) / pair.size
        report(by_site, draws, root)
        print(f"[{len(by_site)}/22] {j['site']} M07 {left['auc']:.6f} F10 {right['auc']:.6f}", flush=True)
    jw(root / "STATUS.json", {"complete": True, "candidate": CANDIDATE, "comparison": REFERENCE,
                              "completed": len(by_site), "n_subjects": len(manifest), "mode": "STRICT22"})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=HERE / "runs/exp/fdac_full22_strict22_results.zip")
    parser.add_argument("--development", type=Path, default=HERE / "runs/exp/fdsyn48_UNIFIED_CORE_RESULTS.zip")
    parser.add_argument("--bold", type=Path, default=HERE / "private_data/fdac_rest_mdd_roi90.zip")
    parser.add_argument("--output", type=Path, default=HERE / "runs/fdac-mg-strict22")
    args = parser.parse_args()
    with threadpool_limits(limits=4), ZipFile(args.baseline) as reference, ZipFile(args.development) as development:
        run(args, reference, development)


if __name__ == "__main__":
    main()
