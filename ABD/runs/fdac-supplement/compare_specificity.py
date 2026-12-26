"""Contrast V06 with trace-matched isotropic and exactly isospectral priors."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_supplement import V50,compare_models,draw_weights
from fdac_prior_specificity import DIM,NAMES,SEEDS,REFERENCE
from run_fdac_mg_strict22 import json_member,read_predictions,scores
from v40_models import apply_cal
from v41_runner import DEV


def collect_extras(z, plan, manifest, base_predictions):
    from fdac_weight_sensitivity import DEFAULT,GRID

    names = {f"jobs/{j['tag']}/{name}/DONE.json" for j in plan for name in GRID}
    available = names.intersection(z.namelist())
    if not available:
        return [],{},None
    status = json_member(z,"reports/WEIGHT_STATUS.json")
    if len(available)!=status["completed"] or status["expected"]!=len(names):
        raise ValueError("Incomplete weight sensitivity checkpoint differs from its index")
    rows, pred = [],{}
    for j in plan:
        site = j["site"]
        expected, inner, reference = base_predictions[site]
        y = expected.label.to_numpy()
        if any(f"jobs/{j['tag']}/{name}/DONE.json" in available for name in GRID):
            rows.append({"site":site,"model":"P00","subset":"DEV8" if site in DEV else "Expanded14",
                         "n":len(y),**scores(y,reference)})
            pred[site,"P00"] = y,reference
        for name,recipe in GRID.items():
            if f"jobs/{j['tag']}/{name}/DONE.json" not in available:
                continue
            table, marker = read_predictions(z,j,name,expected)
            a = marker["selection"]
            budget = DEFAULT*np.asarray(recipe.multipliers[1:])
            if (a["site_supervision"] or table.site_supervision.any() or a["inner_splits"]!=inner or
                    a["reference_c"]!=recipe.c_ref or a["outer"]["C"]!=recipe.c(len(j["train"]),"outer") or
                    not np.allclose(a["squared_budgets"],budget,rtol=1e-14,atol=0) or
                    not np.allclose(apply_cal(table.score.to_numpy(),a["calibration"]),table.prob,rtol=0,atol=1e-12)):
                raise ValueError(f"Invalid weight sensitivity checkpoint at {site}/{name}")
            pred[site,name] = y,table.prob.to_numpy()
            rows.append({"site":site,"model":name,"subset":"DEV8" if site in DEV else "Expanded14",
                         "n":len(y),**scores(y,table.prob.to_numpy())})
    probe = None
    if "reports/probes.json" in z.namelist():
        data = json_member(z,"reports/probes.json")
        fixed = next(j for j in plan if j["site"]=="S20")
        if not data["site_used_only_by_probe"] or len(data["splits"])!=2:
            raise ValueError("Invalid probe protocol")
        for record in data["splits"]:
            fit, val, unseen = (record[k] for k in ("fit","seen_site_holdout","unseen_site_holdout"))
            if set(fit)&set(val) or sorted(fit+val)!=sorted(fixed["train"]) or unseen!=fixed["eval"]:
                raise ValueError("Site or diagnosis probe splits differ")
            if set(manifest.iloc[fit].site)!=set(manifest.iloc[val].site):
                raise ValueError("Site probe held out a previously unseen site class")
        probe = pd.DataFrame(data["metrics"])
    return rows,pred,probe


def main(archive,output):
    rows,projection,spectra = [],[],[]
    pairs,weights,base_predictions = {},{},{}
    with ZipFile(archive) as z, ZipFile(V50) as ref:
        plan = json_member(ref,"contracts/plan.json")
        c = json_member(z,"contracts/prior_contract.json")
        b = json_member(ref,"contracts/v50_contract.json")
        status = json_member(z,"reports/STATUS.json")
        if (z.testzip() is not None or c["fixture"] or not status["complete"] or status["completed"]!=110 or
                c["model_ids"]!=list(NAMES) or c["random_seeds"]!=SEEDS or c["site_inputs"] or c["demographics"] or
                any(c[k]!=b[k] for k in ("cohort_bold","cohort_labels","manifest","plan","sources")) or
                json_member(z,"contracts/plan.json")!=plan or
                z.read("contracts/manifest.csv")!=ref.read("contracts/manifest.csv")):
            raise ValueError("Specificity package does not match the complete STRICT22 contract")
        for name,digest in c["source_hashes"].items():
            if sha256(z.read("source_code/"+name)).hexdigest()!=digest:
                raise ValueError(f"Specificity source differs: {name}")
        manifest = pd.read_csv(BytesIO(z.read("contracts/manifest.csv")))
        for j in plan:
            site = j["site"]
            meta = manifest.iloc[j["eval"]].reset_index(drop=True)
            y = meta.label.to_numpy()
            old,marker = read_predictions(ref,j,"V06",meta)
            base = marker["selection"]
            weights[site] = draw_weights(y,site)
            trace = None
            effective_reference = None
            for name in NAMES:
                p,mark = read_predictions(z,j,name,meta)
                a = mark["selection"]
                outer = a["outer"]
                if (a["site_supervision"] or p.site_supervision.any() or a["inner_splits"]!=base["inner_splits"] or
                        not np.allclose(apply_cal(p.score.to_numpy(),a["calibration"]),p.prob,atol=1e-12,rtol=0) or
                        outer["graph_sha"]!=base["outer"]["graph_sha"] or outer["random_seed"]!=SEEDS.get(name)):
                    raise ValueError(f"Specificity split, graph or calibrated prediction differs at {site}/{name}")
                if trace is None:
                    trace=outer["trace_covariance"]
                    if np.max(abs(old.score.to_numpy()-p.score.to_numpy()))>2e-6:
                        raise ValueError(f"Recomputed true prior no longer matches V06 at {site}")
                    base_predictions[site] = meta,a["inner_splits"],p.prob.to_numpy()
                for fold,ids,stage in zip([outer,*a["inner_audit"]],
                                          [j["train"],*(s["train"] for s in a["inner_splits"])],
                                          ["outer","inner","inner"],strict=True):
                    if (fold["source_fit_n"]!=len(ids) or fold["C_fit"]!=REFERENCE.c(len(ids),stage) or
                            fold["random_seed"]!=SEEDS.get(name)):
                        raise ValueError("Specificity fit size or ridge budget differs")
                if not np.isclose(trace,outer["trace_covariance"],rtol=1e-13,atol=0):
                    raise ValueError("The prior trace diverged between arms")
                pairs[site,name] = y,p.prob.to_numpy()
                rows.append({"site":site,"model":name,"subset":"DEV8" if site in DEV else "Expanded14",
                             "n":len(y),**scores(y,p.prob.to_numpy())})
                effective = np.asarray(outer["effective_coefficients"],dtype=float)
                length = np.linalg.norm(effective)
                if effective.shape!=(DIM,) or not np.isfinite(length) or length<=0:
                    raise ValueError(f"Invalid effective direction at {site}/{name}")
                spectrum = outer["spectrum"]
                if name=="P00":
                    effective_reference = effective/length
                    spectrum_reference = spectrum
                    spectra.append({"site":site,**{
                        f"{key}_{quantile}":value
                        for key in ("operator_sv","true_and_random_prior_covariance",
                                    "true_and_random_regularization_precision")
                        for quantile,value in spectrum[key].items()
                    },"isotropic_prior_covariance":spectrum["isotropic_prior_covariance"],
                        "isotropic_regularization_precision":1/spectrum["isotropic_prior_covariance"]})
                if spectrum!=spectrum_reference or not np.isclose(spectrum["isotropic_prior_covariance"]*DIM,trace):
                    raise ValueError(f"Shared spectrum contract differs at {site}/{name}")
                d={"site":site,"model":name,"trace_covariance":trace,
                   "contrast_cosine":outer["contrast_cosine"],"effective_norm":length,
                   "effective_cosine_to_P00":float(effective_reference@(effective/length))}
                for k in ("beta_in_true_disease_axes","contrast_in_true_disease_axes",
                          "beta_in_own_prior_axes","contrast_in_own_prior_axes"):
                    for field in ("gain_ratio","high_gain_projection_fraction"):
                        d[f"{k}_{field}"]=outer.get(k,{}).get(field)
                projection.append(d)
        extra_rows,extra_predictions,probe = collect_extras(z,plan,manifest,base_predictions)
    output.mkdir(parents=True,exist_ok=True)
    fold=pd.DataFrame(rows)
    fold.to_csv(output/"fold_metrics.csv",index=False)
    ranking=fold.groupby("model",as_index=False)[["auc","auprc","nll","brier"]].mean()
    ranking.to_csv(output/"means.csv",index=False)
    pd.DataFrame(projection).to_csv(output/"coefficient_directions.csv",index=False)
    pd.DataFrame(spectra).to_csv(output/"prior_spectral_quantiles.csv",index=False)
    table=compare_models(fold,pairs,weights,[
        ("prior","P00",["P01"],"trace-matched isotropic"),
        ("prior","P00",list(SEEDS),"three spectrum-matched randomized priors"),
    ])
    table.to_csv(output/"paired.csv",index=False)
    if extra_rows:
        supplemental = pd.DataFrame(extra_rows)
        supplemental.to_csv(output/"weight_fold_metrics.csv",index=False)
        if supplemental.model.value_counts().eq(22).all():
            groups = tuple((name,ax) for name,ax in (
                ("W01","allocation"),("W02","allocation"),("W03","allocation"),("W04","allocation"),
                ("W05","total_dynamic"),("W06","total_dynamic"),
                ("W07","ridge"),("W08","ridge"),("W09","ridge"),("W10","ridge")))
            compare_models(supplemental,extra_predictions,weights,[
                (axis,name,["P00"],"P00") for name,axis in groups
            ]).to_csv(output/"weight_paired.csv",index=False)
        if probe is not None:
            probe.to_csv(output/"fixed_source_probes.csv",index=False)
    print(ranking.to_string(index=False))
    print(table.query("subset=='all'")[["reference","delta_auc","auc_site_lo","auc_site_hi","auc_holm_p"]].to_string(index=False))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"prior-specificity")
    a=p.parse_args()
    with threadpool_limits(4):
        main(a.archive,a.output)
