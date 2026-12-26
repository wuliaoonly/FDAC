"""Validate all 264 v5.0 fits and report paired STRICT22 performance."""
from argparse import ArgumentParser
from collections import Counter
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
sys.path.insert(0, str(ABD))

from fdac_v50 import MODEL_IDS, REUSED, TRAINED, recipe_contract
from run_fdac_mg_strict22 import json_member, paired_inputs, read_predictions, scores
from v41_runner import DEV

FROZEN = ABD / "runs/exp/fdac_full22_strict22_results.zip"
CN = ABD / "runs/fdac-mg-recovery/openi-947418/fdac_mg_cnorm_strict22.zip"


def valid_contract(platform, frozen, cn):
    flow = json_member(platform, "contracts/v50_contract.json")
    m07 = json_member(cn, "contracts/recovery_contract.json")
    baseline = json_member(frozen, "contracts/run_contract.json")
    expected_plan = [
        {k: v for k, v in j.items() if k != "models"}
        for j in json_member(frozen, "contracts/plan.json") if j["scope"] == "STRICT"
    ]
    plans = [json_member(z, "contracts/plan.json") for z in (platform, cn)]
    if any(plan != expected_plan for plan in plans):
        raise ValueError("The archives do not share a frozen STRICT22 outer plan")
    for key in ("cohort_bold", "cohort_labels", "manifest"):
        if not flow[key] == baseline[key] == m07[key]:
            raise ValueError(f"Frozen cohort mismatch in {key}")
    if any(z.read("contracts/manifest.csv") != frozen.read("contracts/manifest.csv") for z in (platform, cn)):
        raise ValueError("The archive participant ordering differs")
    if flow["fixture"] or m07["fixture"] or baseline["fixture"] or flow["device"] != "cpu" or m07["device"] != "cpu":
        raise ValueError("Expected real frozen cohort CPU experiments")
    if flow["sources"] != m07["original_sources"] or flow["sources"] != baseline["sources"]:
        raise ValueError("Frozen dependencies differ")
    if (flow["plan"] != m07["plan"] or flow["reference_sizes"] != m07["reference_sizes"] or m07["base_C"] != .001
            or flow["new_sources"]["fdac_mg.py"] != m07["new_sources"]["fdac_mg.py"]
            or m07["model"] != "FDAC_MG_CNormalized" or flow["recipes"] != json.loads(json.dumps(recipe_contract()))):
        raise ValueError("The candidate contract differs")
    for name, digest in flow["new_sources"].items():
        content = platform.read("source_code/" + name)
        if sha256(content).hexdigest() != digest or digest != sha256((ABD / name).read_bytes()).hexdigest():
            raise ValueError("Cloud source snapshot differs")
    status = json_member(platform, "reports/STATUS.json")
    if not status["complete"] or status["completed"] != len(expected_plan)*len(TRAINED) or status["fixture"]:
        raise ValueError("Wait for all new v5.0 folds before ranking")
    return flow, expected_plan


def check_audit(name, chosen, configured, train, old_inner):
    if chosen["site_supervision"] or chosen["inner_splits"] != old_inner:
        raise ValueError("A model used a different source fold or site setting")
    grid = chosen["selection"]
    if [r["recipe"] for r in grid] != configured or any(len(r["source_auroc"]) != 2 for r in grid):
        raise ValueError("The source selection budget or options differ")
    best = max(grid, key=lambda x: np.mean(x["source_auroc"]))["recipe"]
    if best != chosen["recipe"]:
        raise ValueError("The chosen configuration does not match the source validation scores")
    stages = {"static": 0, "graph": 1, "norm_graph": 2, "triple": 3}
    audit = chosen["outer"]
    if audit["n_fit"] != len(train) or audit["feature_dim"] != 8244 + 4005*stages[best["layout"]]:
        raise ValueError("The model was fitted with an unexpected input shape")
    n_ref = 1026.5
    c = best["c_ref"] * n_ref / len(train) if best["normalize"] else best["c_ref"]
    if not np.isclose(audit["C"], c, rtol=0, atol=1e-18):
        raise ValueError(f"Regularization mismatch in {name}")


def check_reused(audits, job, reference_sizes):
    old_inner = audits["V00"]["inner_splits"]
    for name in REUSED:
        if audits[name]["inner_splits"] != old_inner:
            raise ValueError("Reused calibration splits differ")
    for name, dims in (("V00", [4005]*3), ("V01", [])):
        selection = audits[name]
        for fit in [*selection["inner_diagnostics"], selection["outer_diagnostics"]]:
            if fit["C"] != .0003 or fit["block_dims"] != dims or fit["site_supervision"]:
                raise ValueError(f"Original recipe mismatch in {name}")
    normalized = audits["V08"]
    for stage, sizes, fits in (
        ("inner", [len(split["train"]) for split in old_inner], normalized["inner_diagnostics"]),
        ("outer", [len(job["train"])], [normalized["outer_diagnostics"]]),
    ):
        for n, fit in zip(sizes, fits, strict=True):
            expected = {"readout": "graph", "multilag": True, "C": .001 * reference_sizes[stage] / n}
            if fit["config"] != expected or fit["dynamic_block_dims"] != [4005] or fit["site_supervision"]:
                raise ValueError("The prior V08 fit did not use the locked normalized recipe")


def pair_boot(y, a, b, seed):
    pair = paired_inputs(y, a, b)
    rng = np.random.default_rng(seed)
    w1, w0 = (rng.multinomial(n, np.full(n, 1/n), size=2000) for n in pair.shape)
    return ((w1 @ pair) * w0).sum(axis=1) / pair.size


def compare(cloud):
    folds, boot, choices = [], {}, []
    with ZipFile(cloud) as new, ZipFile(FROZEN) as frozen, ZipFile(CN) as cn:
        contract, plan = valid_contract(new, frozen, cn)
        meta = pd.read_csv(BytesIO(new.read("contracts/manifest.csv")))
        reference = {"V00": (frozen, "F10_Strict"), "V01": (frozen, "F00_Strict"),
                     "V08": (cn, "FDAC_MG_CNormalized")}
        for job in plan:
            expected = meta.iloc[job["eval"]].reset_index(drop=True)
            ys = expected.label.to_numpy()
            pred, audits = {}, {}
            for name in MODEL_IDS:
                archive, actual = reference.get(name, (new, name))
                frame, marker = read_predictions(archive, job, actual, expected)
                if frame.site_supervision.any():
                    raise ValueError("An archived prediction used site supervision")
                pred[name], audits[name] = frame.prob.to_numpy(), marker["selection"]
            old_inner = audits["V00"]["inner_splits"]
            check_reused(audits, job, contract["reference_sizes"])
            for name in TRAINED:
                check_audit(name, audits[name], contract["recipes"][name], job["train"], old_inner)
                recipe = audits[name]["recipe"]
                ordinal = contract["recipes"][name].index(recipe)
                choices.append(dict(site=job["site"], model=name, option=ordinal + 1, **recipe))
            for name in MODEL_IDS:
                site = job["site"]
                fold = dict(model=name, site=site, n=len(ys), subset="DEV8" if site in DEV else "Expanded14",
                            reused=name in REUSED, **scores(ys, pred[name]))
                folds.append(fold)
                for base in ("V00", "V02"):
                    if name != base:
                        seed = int(sha256(f"{name}/{base}/{site}".encode()).hexdigest()[:8], 16)
                        boot[name, base, site] = pair_boot(ys, pred[name], pred[base], seed)
    if len(folds) != 264 or Counter(x["model"] for x in folds) != Counter(dict.fromkeys(MODEL_IDS, 22)):
        raise ValueError("Expected 264 validated predictions")
    data = pd.DataFrame(folds)
    data.to_csv(OUT / "fold_metrics.csv", index=False)
    pd.DataFrame(choices).to_csv(OUT / "source_choices.csv", index=False)
    tab, paired = [], []
    for scope, part in [("all", data), *data.groupby("subset", sort=False)]:
        for name, group in part.groupby("model"):
            tab.append(dict(subset=scope, model=name, sites=len(group), subjects=int(group.n.sum()), reused=name in REUSED,
                            **group[["auc", "nll", "brier", "auprc"]].mean().to_dict()))
        table = part.pivot(index="site", columns="model", values="auc")
        for name in MODEL_IDS:
            for base in ("V00", "V02"):
                if name == base:
                    continue
                d = (table[name] - table[base]).to_numpy()
                rng = np.random.default_rng(4626)
                fixed = np.mean([boot[name, base, site] for site in table.index], axis=0)
                site_draw = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
                fixed_ci, site_ci = np.quantile(fixed, [.025, .975]), np.quantile(site_draw, [.025, .975])
                p = ""
                if scope == "all" and (name, base) == ("V03", "V00"):
                    null = (rng.choice([-1, 1], size=(100000, len(d))) * d).mean(axis=1)
                    p = (1 + np.count_nonzero(abs(null) >= abs(d.mean()) - 1e-12)) / 100001
                paired.append(dict(subset=scope, model=name, reference=base, n_sites=len(d), delta_auc=d.mean(),
                                   wins=int((d > 1e-12).sum()), ties=int((abs(d) <= 1e-12).sum()),
                                   fixed_ci_low=fixed_ci[0], fixed_ci_high=fixed_ci[1],
                                   site_ci_low=site_ci[0], site_ci_high=site_ci[1], primary_p=p))
    rank = pd.DataFrame(tab).sort_values(["subset", "auc"], ascending=[True, False])
    rank.to_csv(OUT / "ranking.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "paired.csv", index=False)
    print("Verified 198 platform fits, 66 exact reused fits, 264 total.")
    print(rank[rank.subset.eq("all")].to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cloud_zip", type=Path)
    with threadpool_limits(limits=4):
        compare(parser.parse_args().cloud_zip)
