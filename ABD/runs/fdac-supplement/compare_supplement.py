"""Verify OpenI supplement archives and compare matched STRICT22 held-out scores."""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ABD = OUT.parents[1]
sys.path[:0] = [str(ABD), str(OUT.parent / "fdac-v50")]

from compare_v50 import CN, FROZEN, check_audit, valid_contract
from fdac_supplement import A, B, C, STATIC_SIZES, STATIC_BUDGETS, contract
from run_fdac_mg_strict22 import json_member, paired_inputs, read_predictions, scores
from start_fdac_mg_recovery import REFERENCE_N
from v40_models import apply_cal
from v41_runner import DEV

V50 = OUT.parent / "fdac-v50/openi-947454/fdac_v50_strict22_results.zip"
HISTORICAL = {"A00": "V06", "A05": "V03", "A06": "V04"}
ALIASES = {"B04": "A01", "C00": "A00"}
METRICS = ("auc", "nll", "brier")
DYNAMIC = {
    "A01": [0, 0, 0], "A02-D": [0, .045, .09], "A02-M": [0, .06, .12],
    "A03-D": [.045, 0, .09], "A03-M": [.06, 0, .12], "A04-D": [.045, .045, 0],
    "A04-M": [.09, .09, 0], "A07": [.045, .045, .09],
}


def verify_archive(z, plan, prior, expected, group):
    if z.testzip() is not None:
        raise ValueError("Corrupt platform ZIP")
    spec = json_member(z, "contracts/supplement_contract.json")
    status = json_member(z, "reports/STATUS.json")
    if (spec["fixture"] or status["fixture"] or not status["complete"] or status["group"] != group or
            status["completed"] != len(plan)*len(expected) or spec["group"] != group or
            spec["models"] != list(expected) or spec["reference_sizes"] != REFERENCE_N or
            spec["recipes"] != json.loads(json.dumps(contract())) or json_member(z, "contracts/plan.json") != plan or
            z.read("contracts/manifest.csv") != prior.read("contracts/manifest.csv")):
        raise ValueError(f"Invalid or incomplete {group} package")
    p = json_member(prior, "contracts/v50_contract.json")
    if any(spec[k] != p[k] for k in ("cohort_bold", "cohort_labels", "manifest", "plan", "sources")):
        raise ValueError("Frozen data or source contract differs")
    for name, digest in spec["new_sources"].items():
        payload = z.read("source_code/" + name)
        if digest != sha256(payload).hexdigest() or digest != sha256((ABD/name).read_bytes()).hexdigest():
            raise ValueError(f"Platform source differs: {name}")


def verify_fit(job, model, y, table, marker, inner):
    audit = marker["selection"]
    if (audit["site_supervision"] or table.site_supervision.any() or audit["inner_splits"] != inner or
            not np.allclose(apply_cal(table.score.to_numpy(), audit["calibration"]), table.prob, rtol=0, atol=1e-12)):
        raise ValueError(f"Calibration or information contract differs: {job['site']} {model}")
    sizes = [len(x["train"]) for x in inner] + [len(job["train"])]
    for f, n, stage in zip([*audit["inner_audit"], audit["outer"]], sizes, ("inner", "inner", "outer"), strict=True):
        if f["n_fit"] != n or f["stage"] != stage or not np.isclose(
                f["C_fit"], .0003 * REFERENCE_N[stage] / n, atol=1e-18, rtol=0):
            raise ValueError(f"Regularization mismatch: {model}")
        if model in DYNAMIC:
            budget = DYNAMIC[model]
            dim = 8244 + 4005 * np.count_nonzero(budget)
            if not np.allclose(f["dynamic_squared_budget"], budget, rtol=0, atol=1e-14) or f["feature_dim"] != dim:
                raise ValueError(f"Incorrect dynamic budget: {model}")
        if model in B:
            b = f["static_budget"]
            if (not np.isclose(sum(b), STATIC_BUDGETS.sum(), rtol=0, atol=1e-14) or
                    f["feature_dim"] != sum(d for d, v in zip(STATIC_SIZES, b, strict=True) if v > 0)):
                raise ValueError(f"Incorrect static budget: {model}")
        if model in C and f["feature_dim"] != 20259:
            raise ValueError(f"Incorrect graph-control dimension: {model}")


def draw_weights(labels, site, n_draws=2000):
    pos, neg = (np.flatnonzero(labels == i) for i in (1, 0))
    rng = np.random.default_rng(68400 + int(site[1:]))
    return pos, neg, *(rng.multinomial(len(x), np.full(len(x), 1 / len(x)), n_draws).astype(np.float64)
                        for x in (pos, neg))


def resample(y, x, ref, weights):
    pos, neg, wp, wn = weights
    pair = paired_inputs(y, x, ref)
    auc = ((wp @ pair) * wn).sum(axis=1) / pair.size
    # Use the same sampled case and control counts for all three metrics.
    nll = -np.log(np.where(y == 1, x, 1-x).clip(1e-15)) + np.log(np.where(y == 1, ref, 1-ref).clip(1e-15))
    brier = (x-y)**2 - (ref-y)**2
    other = np.stack([nll, brier], axis=1)
    return np.column_stack([auc, (wp @ other[pos] + wn @ other[neg]) / len(y)])


def compare_models(folds, pred, weights, pairs):
    rows = []
    sites = folds.drop_duplicates("site").set_index("site").subset.to_dict()
    subsets = {"all": list(sites), "DEV8": [s for s in sites if s in DEV],
               "Expanded14": [s for s in sites if s not in DEV]}
    index = folds.set_index(["site", "model"])
    for group, a, names, ref in pairs:
        delta, boot = {}, {}
        for site in sites:
            y, x = pred[site, a]
            delta[site] = index.loc[(site, a), list(METRICS)].to_numpy(dtype=float) - np.mean(
                [index.loc[(site, name), list(METRICS)].to_numpy(dtype=float) for name in names], axis=0)
            boot[site] = np.mean([resample(y, x, pred[site, name][1], weights[site]) for name in names], axis=0)
        for subset, included in subsets.items():
            if not included:
                continue
            d = np.stack([delta[s] for s in included])
            rng = np.random.default_rng(68442)
            indices = rng.integers(0, len(d), size=(10000, len(d)))
            fixed_ci = np.quantile(np.mean([boot[s] for s in included], axis=0), [.025, .975], axis=0)
            site_ci = np.quantile(d[indices].mean(axis=1), [.025, .975], axis=0)
            null = (rng.choice([-1, 1], size=(30000, len(d))) * d[:, 0]).mean(axis=1)
            p = (1 + np.count_nonzero(abs(null) >= abs(d[:, 0].mean()) - 1e-12)) / (len(null)+1)
            row = dict(group=group, subset=subset, model=a, reference=ref, sites=len(d),
                       auc_wins=np.count_nonzero(d[:, 0] > 1e-12),
                       auc_ties=np.count_nonzero(abs(d[:, 0]) <= 1e-12), site_sign_flip_auc_p=p)
            for i, m in enumerate(METRICS):
                row.update({f"delta_{m}": d[:, i].mean(), f"{m}_fixed_lo": fixed_ci[0, i], f"{m}_fixed_hi": fixed_ci[1, i],
                            f"{m}_site_lo": site_ci[0, i], f"{m}_site_hi": site_ci[1, i]})
            rows.append(row)
    table = pd.DataFrame(rows)
    for _, g in table.groupby(["group", "subset"]):
        p = g.site_sign_flip_auc_p.sort_values()
        table.loc[p.index, "auc_holm_p"] = np.maximum.accumulate(p * np.arange(len(p), 0, -1)).clip(0, 1)
    return table


def run(a_path, bc_path, output):
    output.mkdir(parents=True, exist_ok=True)
    folds, pred, weights, spectra_rows = [], {}, {}, []
    with ExitStack() as stack:
        old, prior, mg, a = [stack.enter_context(ZipFile(p)) for p in (FROZEN, V50, CN, a_path)]
        flow, plan = valid_contract(prior, old, mg)
        verify_archive(a, plan, prior, A, "A")
        specs = {m: (a, m) for m in A}
        specs.update({m: (prior, v) for m, v in HISTORICAL.items()})
        specs["F10"] = old, "F10_Strict"
        if bc_path:
            bc = stack.enter_context(ZipFile(bc_path))
            verify_archive(bc, plan, prior, B+C, "BC")
            specs.update({m: (bc, m) for m in B+C})
        cohort = pd.read_csv(BytesIO(a.read("contracts/manifest.csv")))
        for job in plan:
            site = job["site"]
            meta = cohort.iloc[job["eval"]].reset_index(drop=True)
            y = meta.label.to_numpy()
            weights[site] = draw_weights(y, site)
            _, base = read_predictions(old, job, "F10_Strict", meta)
            inner = base["selection"]["inner_splits"]
            if bc_path:
                blob = bc.read(f"reports/spectra/{site}.json")
                spectrum_sha = sha256(blob).hexdigest()
                spectrum = json.loads(blob)
                if set(spectrum) != {"C00", *C}:
                    raise ValueError(f"Missing graph spectra at {site}")
                path = output / "spectra"
                path.mkdir(exist_ok=True)
                (path / (site + ".json")).write_bytes(blob)
            for m, (archive, original) in specs.items():
                p, marker = read_predictions(archive, job, original, meta)
                audit = marker["selection"]
                if m in HISTORICAL:
                    check_audit(original, audit, flow["recipes"][original], job["train"], inner)
                if m in A+B+C:
                    verify_fit(job, m, y, p, marker, inner)
                if m in C and audit["spectra_sha256"] != spectrum_sha:
                    raise ValueError(f"Spectra digest differs at {site}/{m}")
                pred[site, m] = y, p.prob.to_numpy()
                folds.append(dict(site=site, model=m, subset="DEV8" if site in DEV else "Expanded14", n=len(y),
                                  **scores(y, p.prob.to_numpy())))
            if bc_path:
                for name, source in ALIASES.items():
                    pred[site, name] = pred[site, source]
                    folds.append(dict(site=site, model=name, subset="DEV8" if site in DEV else "Expanded14", n=len(y),
                                      **scores(y, pred[site, name][1])))
    table = pd.DataFrame(folds)
    table.to_csv(output / "fold_metrics.csv", index=False)
    summary = pd.concat([table, table.assign(subset="all")]).groupby(["subset", "model"], as_index=False).agg(
        sites=("site", "size"), subjects=("n", "sum"),
        **{m: (m, "mean") for m in ("auc", "nll", "brier", "auprc")})
    summary.sort_values(["subset", "auc"], ascending=[True, False]).to_csv(output / "ranking.csv", index=False)
    pairs = [("A", "A00", [ref], ref) for ref in ("A01", *A[1:], "A05", "A06", "F10")]
    pairs.append(("A_exploratory", "A03-M", ["F10"], "F10"))
    if bc_path:
        pairs += [("B", "B04", [ref], ref) for ref in B]
        pairs += [("C", "C00", [ref], ref) for ref in C]
        pairs.append(("C", "C00", ["C04", "C05", "C06"], "C04–C06 mean"))
    compare_models(table, pred, weights, pairs).to_csv(output / "paired.csv", index=False)
    validation = {"cohort": 2101, "sites": len(plan), "new_A": len(plan)*len(A), "reused_A": 66,
                  "new_BC": len(plan)*len(B+C) if bc_path else 0, "result_rows": len(table)}
    (output / "validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(json.dumps(validation))
    print(summary[summary.subset.eq("all")].sort_values("auc", ascending=False).to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("a_zip", type=Path)
    parser.add_argument("--bc-zip", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    with threadpool_limits(4):
        run(args.a_zip, args.bc_zip, args.output)
