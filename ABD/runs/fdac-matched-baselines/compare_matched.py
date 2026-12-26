"""Pair official upstream baselines with FDAC only on verified common STRICT22 sites."""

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

HERE = Path(__file__).resolve().parent
ABD = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "fdac-supplement"), str(ABD)]

from compare_d1 import MATCHED
from compare_supplement import CN, FROZEN, V50, compare_models, draw_weights, valid_contract
from run_fdac_mg_strict22 import json_member, read_predictions, scores
from train_fdsyn import REVISION, UPSTREAM_FILES
from v40_models import apply_cal
from v41_runner import DEV


MODELS = ("FDSyn","DeCI","EBT","BrainNetMLP","GCNSP","GraphCorr")
GRID_FDSYN = [.0003,.001]
PEER_REVISIONS = {
    "DeCI":"0f70ecc3918d6b1eca6d719e10ee82b5141b91b1",
    "EBT":"ac7e492e2cbaa44847d55a513c7007f94ccb1f8a",
    "BrainNetMLP":"90c5f1a381f153b9ad5417d9aef02efbb3c0e7f9",
    "GCNSP":"f6af292388ec83a9851a2254f38e8d90adfe4e6c",
    "GraphCorr":"6b272564c564f4e4a37aa17bf6389ede50dab5b9",
}


def checked_package(archive, ref, plan):
    if archive.testzip() is not None:
        raise ValueError("Corrupt result archive")
    d1 = "contracts/d1_contract.json" in archive.namelist()
    path = "contracts/d1_contract.json" if d1 else "contracts/matched_contract.json"
    raw_contract = archive.read(path)
    try:
        c = json.loads(raw_contract)
    except UnicodeDecodeError:
        # The historical Windows launcher wrote with the local GB code page.
        c = json.loads(raw_contract.decode("gb18030"))
    b = json_member(ref,"contracts/v50_contract.json")
    if (c["scope"]!="STRICT22" or c["fixture"] or
            any(c[k]!=b[k] for k in ("cohort_bold","cohort_labels","manifest","plan","sources")) or
            json_member(archive,"contracts/plan.json")!=plan or
            archive.read("contracts/manifest.csv")!=ref.read("contracts/manifest.csv")):
        raise ValueError(f"Archive does not match frozen evaluation: {archive.filename}")
    for name, digest in c["new_sources" if d1 else "source_hashes"].items():
        if sha256(archive.read("source_code/"+name)).hexdigest()!=digest:
            raise ValueError(f"Source checksum failed: {name}")
    models = c["models"] if not d1 else {
        "FDSyn":{"revision":c["upstream_commit"],"epochs":c["epochs"],"learning_rates":c["learning_rates"],
                 "batch_size":c["batch_size"],"upstream_hashes":c["upstream_files"]}}
    for name, descriptor in models.items():
        if name=="FDSyn":
            if (descriptor["revision"]!=REVISION or descriptor["epochs"]!=30 or
                    descriptor["learning_rates"]!=GRID_FDSYN or descriptor["batch_size"]!=4 or
                    descriptor["upstream_hashes"]!=UPSTREAM_FILES):
                raise ValueError("Invalid official FDSyn contract")
        elif name not in PEER_REVISIONS or descriptor["revision"]!=PEER_REVISIONS[name]:
            raise ValueError(f"Invalid pinned peer model: {name}")
    status = json_member(archive,"reports/STATUS.json")
    prediction_models = {name:("D1" if d1 else name) for name in models}
    outstanding = sum(n.startswith("jobs/") and n.endswith("/DONE.json") for n in archive.namelist())
    if status["completed"] != outstanding or status["complete"] != (outstanding==status["expected"]):
        raise ValueError("Expected checkpoint completion does not match prediction files")
    return models, prediction_models, c["device"]


def paired_summary(folds, prediction, weights):
    frames = []
    for name in MODELS:
        site = folds.loc[folds.model.eq(name), "site"]
        if site.empty:
            continue
        f = folds[folds.site.isin(site)&folds.model.isin((name,"V06"))]
        if len(site)==1:
            y, p = prediction[site.iloc[0],name]
            y0, base = prediction[site.iloc[0],"V06"]
            if not np.array_equal(y,y0):
                raise ValueError("Target differs")
            from compare_supplement import resample
            ds = resample(y,p,base,weights[site.iloc[0]])
            ci = np.quantile(ds,[.025,.975],axis=0)
            diffs = scores(y,p)
            orig = scores(y,base)
            row = {"model":name,"subset":"all","sites":1,"status":"single site"}
            for i,k in enumerate(("auc","nll","brier")):
                row.update({"delta_"+k:diffs[k]-orig[k],k+"_fixed_lo":ci[0,i],k+"_fixed_hi":ci[1,i]})
            frames.append(pd.DataFrame([row]))
            continue
        comparison = compare_models(f,prediction,weights,[("matched",name,["V06"],"V06")])
        comparison = comparison.drop(columns="auc_holm_p")
        comparison["status"] = "STRICT22 complete" if len(site)==22 else "partial sites"
        frames.append(comparison[comparison.sites>=2])
    result = pd.concat(frames,ignore_index=True)
    if "site_sign_flip_auc_p" in result:
        # Only common complete comparisons belong to the full STRICT22 family.
        valid = result[(result.status=="STRICT22 complete")&(result.subset=="all")]
        p = valid.site_sign_flip_auc_p.sort_values()
        result.loc[p.index,"auc_holm_p_complete"] = np.maximum.accumulate(p*np.arange(len(p),0,-1)).clip(0,1)
    return result


def run(paths, output):
    output.mkdir(exist_ok=True,parents=True)
    registry, fold, pred, weights = {}, [], {}, {}
    with ExitStack() as stack:
        v50, frozen, cn, old = (stack.enter_context(ZipFile(p)) for p in (V50,FROZEN,CN,MATCHED))
        _, plan = valid_contract(v50,frozen,cn)
        manifest = pd.read_csv(BytesIO(v50.read("contracts/manifest.csv")))
        for path in paths:
            archive = stack.enter_context(ZipFile(path))
            desc, names, device = checked_package(archive,v50,plan)
            members = set(archive.namelist())
            for model,name in names.items():
                for job in plan:
                    marker = f"jobs/{job['tag']}/{name}/DONE.json"
                    if marker not in members:
                        continue
                    key = model, job["site"]
                    if key in registry:
                        raise ValueError(f"Duplicate evaluation requires explicit archive selection: {key}")
                    registry[key] = archive,name,desc[model]["learning_rates"],device
        registry["FDSyn","S1"] = old,"FDSyn_GNN",GRID_FDSYN,"A100 archived"
        descriptions = []
        for job in plan:
            site = job["site"]
            meta = manifest.iloc[job["eval"]].reset_index(drop=True)
            y = meta.label.to_numpy()
            ref, reference = read_predictions(v50,job,"V06",meta)
            weights[site] = draw_weights(y,site)
            for model in ("V06",*MODELS):
                if model=="V06":
                    p = ref
                    device = "archived FDAC"
                    archive = v50
                else:
                    entry = registry.get((model,site))
                    if entry is None:
                        continue
                    archive, name, grid, device = entry
                    p, marker = read_predictions(archive,job,name,meta)
                    audit = marker["selection"]
                    legacy_s1 = model=="FDSyn" and site=="S1" and archive is old
                    calibrated_tolerance = 2e-8 if legacy_s1 else 1e-12
                    uses_site = (audit.get("model_input_uses_site",True) if legacy_s1 else
                                 audit.get("site_supervision",True))
                    if (p.site_supervision.any() or audit.get("demographic_inputs",False) or uses_site or
                            audit["grid"]!=grid or audit["chosen"] not in grid or
                            audit["inner_splits"]!=reference["selection"]["inner_splits"] or
                            not np.allclose(apply_cal(p.score.to_numpy(),audit["calibration"]),p.prob.to_numpy(),
                                            rtol=0,atol=calibrated_tolerance)):
                        raise ValueError(f"Source-only protocol differs at {site}/{model}")
                pred[site,model] = y,p.prob.to_numpy()
                fold.append({"site":site,"model":model,"n":len(y),"subset":"DEV8" if site in DEV else "Expanded14",
                             **scores(y,p.prob.to_numpy())})
                descriptions.append({"site":site,"model":model,"device":device,"archive":Path(archive.filename).name})
    f = pd.DataFrame(fold)
    f.to_csv(output/"fold_metrics.csv",index=False)
    pd.DataFrame(descriptions).to_csv(output/"source_by_fold.csv",index=False)
    comparisons = paired_summary(f,pred,weights)
    comparisons.to_csv(output/"paired.csv",index=False)
    metrics = ("auc","auprc","nll","brier")
    summary = []
    for name in MODELS:
        a = f[f.model.eq(name)]
        if a.empty:
            continue
        reference = f[f.model.eq("V06")&f.site.isin(a.site)]
        summary.append({"model":name,"sites":len(a),"subjects":int(a.n.sum()),"scope":"STRICT22" if len(a)==22 else "partial",
                        **{m:a[m].mean() for m in metrics},**{"v06_"+m:reference[m].mean() for m in metrics}})
    table=pd.DataFrame(summary)
    table.to_csv(output/"same_site_summary.csv",index=False)
    with (output/"同协议对比结果.md").open("w",encoding="utf-8") as stream:
        stream.write("# FDAC V06 与近期官方模型的 STRICT22 配对对比\n\n"
                    "固定的 22 站点外折、2,101 例和每折两个源内划分。所有模型使用 90 ROI × 140 帧 BOLD，"
                    "仅用源内标签选择超参数和校准。每行 FDAC 参考使用完全相同的留出站点，均值按站点等权。\n\n"
                    "| 模型 | 留出站点 | 受试者 | 模型 AUROC | 同站点 V06 AUROC | 差 |\n"
                    "| --- | ---: | ---: | ---: | ---: | ---: |\n")
        for row in table.itertuples():
            stream.write(f"| {row.model} | {row.sites}/22 | {row.subjects} | {row.auc:.5f} | {row.v06_auc:.5f} | "
                         f"{row.auc-row.v06_auc:+.5f} |\n")
        stream.write("\n逐折 AUROC、AUPRC、NLL 和 Brier 见 fold_metrics.csv。配对的固定站点区间、"
                    "站点区间和覆盖状态见 paired.csv。单站点区间只反映该站点内受试者不确定性。\n")
    print(table.to_string(index=False))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("archives",nargs="*",type=Path)
    p.add_argument("--output",type=Path,default=HERE/"comparison")
    a=p.parse_args()
    with threadpool_limits(4):
        run(a.archives,a.output)
