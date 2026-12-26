"""Validate quantitative mechanism artifacts and report cross-site ROI-index results."""

from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
from itertools import combinations
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ABD = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "fdac-supplement"), str(ABD)]

from compare_supplement import CN, FROZEN, V50, valid_contract
from run_fdac_mg_strict22 import json_member, read_predictions, scores as prediction_metrics
from v40_models import apply_cal
from v41_runner import DEV

BC = HERE.parent / "fdac-supplement/BC/openi-948100/fdac_supplement_BC_results.zip"
PHENOTYPE = ABD.parent / "data/REST-meta-MDD-PhenotypicData_WithHAMDSubItem_V4.xlsx"
MOTION = HERE / "N1/strict22_motion_first140.csv"
SITE_TR = HERE / "N1/strict22_site_published_tr.csv"
EDGE = np.triu_indices(90, 1)
TOP = (.05, .10, .20)
CONTROLS = ("C03", "C04", "C05", "C06")
MAPS = ("static", "total", "raw", "norm", "graph", "lag1", "lag2", "lag3")


def cos(a, b):
    return float(np.dot(a, b) / max(np.linalg.norm(a)*np.linalg.norm(b), np.finfo(float).tiny))


def top_mask(value, frac):
    size = round(len(value)*frac)
    ids = np.argsort(-np.abs(value), kind="stable")[:size]
    mask = np.zeros(len(value), dtype=bool)
    mask[ids] = True
    return mask


def similarity(a, b):
    r = {"cosine": cos(a, b), "spearman": float(spearmanr(a, b).statistic)}
    for p in TOP:
        x, z = top_mask(a, p), top_mask(b, p)
        r[f"jaccard_{p:.2f}"] = float((x&z).sum()/(x|z).sum())
    return r


def dz(d, key):
    a = np.asarray(d[key])
    if (a.ndim != 2 or a.shape[-1] != 4005 or not np.isfinite(a).all()):
        raise ValueError(f"Malformed edge contribution {key}")
    return a


def holm(p):
    ordered = p.sort_values()
    return pd.Series(np.maximum.accumulate(ordered.to_numpy()*np.arange(len(p), 0, -1)).clip(0,1),
                     index=ordered.index)


def bootstrap(values, seed=230366):
    d = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    resamples = d[rng.integers(len(d), size=(10000, len(d)))].mean(axis=1)
    lo, hi = np.quantile(resamples, [.025, .975])
    null = (d[None, :]*rng.choice([-1,1], size=(30000,len(d)))).mean(axis=1)
    p = (1+int(np.count_nonzero(np.abs(null)>=abs(d.mean())-1e-12)))/(len(null)+1)
    return {"estimate": float(d.mean()), "lo": float(lo), "hi": float(hi), "p": p}


def hamd(scores, workbook):
    clinical = pd.read_excel(workbook, sheet_name="MDD")
    cols = [f"*HAMD{i}" for i in range(1,18)]
    limits = np.array([4,4,4,2,2,2,4,4,4,4,4,2,2,2,4,2,2])
    numeric = clinical[cols].apply(pd.to_numeric, errors="coerce")
    valid = (numeric.ge(0) & numeric.le(limits)).all(axis=1) & numeric.mod(1).eq(0).all(axis=1)
    clinical["hamd17"] = numeric.where(valid).sum(axis=1, min_count=17)
    clinical["hamd_total"] = pd.to_numeric(clinical["HAMD"], errors="coerce").where(lambda a:a.between(0,100))
    clinical["age"] = pd.to_numeric(clinical["Age"], errors="coerce").where(lambda a:a.between(5,100))
    clinical["sex"] = pd.to_numeric(clinical["Sex"], errors="coerce").where(lambda a:a.isin((1,2)))
    clinical["subject_id"] = clinical["ID"].astype(str).str.strip()
    joined = scores[scores.label.eq(1)].merge(
        clinical[["subject_id", "hamd17", "hamd_total", "age", "sex"]],
        on="subject_id", how="left", validate="one_to_one", indicator=True)
    if MOTION.is_file():
        motion = pd.read_csv(MOTION).rename(columns={"fd_power_first140_mean_mm":"power_fd"})
        if set(motion.subject_id)!=set(scores.subject_id) or not motion.fd_power_n.eq(motion.native_roi_frames).all():
            raise ValueError("Head motion manifest differs from the frozen target cohort")
        joined = joined.merge(motion[["subject_id","site","power_fd"]],on=["subject_id","site"],how="left",
                              validate="one_to_one")
    else:
        joined["power_fd"] = np.nan
    tr = pd.read_csv(SITE_TR) if SITE_TR.is_file() else None
    items = ("logit_forward", "logit_static", "logit_odd", "abs_odd")
    rows = []
    for measure in ("hamd17", "hamd_total"):
        for covariates in ((), ("age", "sex"), ("age", "sex", "power_fd")):
            for site, group in joined.groupby("site"):
                eligible = group.dropna(subset=[measure, *covariates])
                if len(eligible) < 10 or eligible[measure].nunique() < 2:
                    continue
                nuisance = np.column_stack([np.ones(len(eligible)), *(rankdata(eligible[c]) for c in covariates)])
                def residual(v):
                    r = rankdata(v)
                    return r - nuisance @ np.linalg.lstsq(nuisance, r, rcond=None)[0]
                severity = residual(eligible[measure])
                for item in items:
                    r = cos(severity, residual(eligible[item]))
                    rows.append({"measure": measure, "covariates": ",".join(covariates) or "none", "site": site,
                                 "n": len(eligible), "model_output": item, "rank_r": r})
    result = pd.DataFrame(rows)
    summary = []
    scopes = {"all": result}
    if tr is not None:
        scopes["published_nominal_TR_2000ms"] = result[result.site.isin(tr.loc[tr.nominal_tr_ms.eq(2000),"site"])]
    for scope, fit in scopes.items():
        for (m, c, item), group in fit.groupby(["measure","covariates","model_output"]):
            summary.append({"scope":scope,"measure":m,"covariates":c,"model_output":item,"n":int(group.n.sum()),
                            "sites":len(group),**bootstrap(group.rank_r)})
    summary = pd.DataFrame(summary)
    for _, group in summary.groupby(["scope","measure","covariates"]):
        summary.loc[group.index, "p_holm_within_family"] = holm(group.p)
    coverage = joined.assign(matched=joined["_merge"].eq("both")).groupby("site").agg(
        mdd=("subject_id","size"), matched=("matched","sum"), hamd17=("hamd17","count"),
        hamd_total=("hamd_total","count"), power_fd=("power_fd","count"))
    return result, summary, coverage


def save_table(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False)


def rankings(objects, differences, output):
    all_pairwise, by_object, freq, dev, nodes = [], [], [], [], []
    for kind, site_map in objects.items():
        summary = []
        for a, b in combinations(site_map, 2):
            r = similarity(site_map[a], site_map[b])
            summary.append(r)
            all_pairwise.append({"object": kind, "site_a": a, "site_b": b, **r})
        by_object += [{"object": kind, "metric": key, "median": values.median(), "minimum": values.min(),
                       "maximum": values.max()} for key, values in pd.DataFrame(summary).items()]
        dev.append({"object": kind, **similarity(
            np.mean([v for s,v in site_map.items() if s in DEV], axis=0),
            np.mean([v for s,v in site_map.items() if s not in DEV], axis=0))})
        if kind not in differences:
            continue
        population = np.stack(list(site_map.values()))
        signed = np.stack(list(differences[kind].values()))
        bits = {f"top_{p:.2f}": np.mean([top_mask(v,p) for v in population], axis=0) for p in TOP}
        edge_rank = pd.DataFrame({"object": kind, "roi_i": EDGE[0]+1, "roi_j": EDGE[1]+1,
                                  "equal_site_mean_absolute_contribution": population.mean(0), **bits,
                                  "mdd_minus_hc_signed_mean": signed.mean(0),
                                  "mdd_minus_hc_positive_fold_fraction": (signed>0).mean(0)})
        freq.append(edge_rank.sort_values(["top_0.10","equal_site_mean_absolute_contribution"], ascending=False))
        for site, vector in site_map.items():
            incident = sum(np.bincount(position,weights=vector,minlength=90) for position in EDGE) / 89
            nodes.extend({"site":site,"component":kind,"roi_index":i+1,"mean_absolute_incident_contribution":v}
                         for i,v in enumerate(incident))
    save_table(all_pairwise, output/"pairwise_stability.csv")
    save_table(by_object, output/"stability_summary.csv")
    save_table(dev, output/"dev8_expanded14.csv")
    pd.concat(freq).to_csv(output/"connection_frequency.csv", index=False)
    node = pd.DataFrame(nodes).drop(columns="site").groupby(["component","roi_index"],as_index=False).mean()
    node.sort_values(["component","mean_absolute_incident_contribution"],ascending=[True,False]).to_csv(
        output/"neutral_roi_ranking.csv",index=False)
    stability_figure(pd.DataFrame(all_pairwise), list(objects["disease_graph"]), output)
    return pd.DataFrame(by_object)


def stability_figure(pairs, sites, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = {"disease_graph":"Source disease graph","effective":"Effective directional coefficients",
              "static":"Held-out static contribution","total":"Held-out directional contribution"}
    fig, axes = plt.subplots(2,2,figsize=(8.9,8),layout="constrained")
    indices = {s:i for i,s in enumerate(sites)}
    for ax,(name,title) in zip(axes.ravel(),panels.items()):
        panel = np.eye(len(sites))
        for row in pairs[pairs.object.eq(name)].itertuples():
            i,j = indices[row.site_a],indices[row.site_b]
            panel[i,j] = panel[j,i] = row.cosine
        distinct = [k for k,s in enumerate(sites) if s in DEV]
        im = ax.imshow(panel,cmap="viridis",vmin=0,vmax=1,interpolation="none")
        ax.set_title(title,fontsize=10)
        ax.set(xticks=range(len(sites)),xticklabels=sites,yticks=range(len(sites)),yticklabels=sites)
        ax.tick_params(which="both",length=0,labelsize=6)
        ax.tick_params(axis="x",labelrotation=90)
        for k in distinct:
            ax.get_xticklabels()[k].set_color("#A64930")
            ax.get_yticklabels()[k].set_color("#A64930")
    fig.colorbar(im,ax=axes.ravel().tolist(),label="Cosine similarity",shrink=.67)
    fig.savefig(output/"cross_site_stability.pdf")
    fig.savefig(output/"cross_site_stability.png",dpi=180)
    plt.close(fig)


def write_report(output, fold, parity, stat, stability, halves, mask, hamd_summary):
    p = output / "机理分析结果.md"
    with p.open("w", encoding="utf-8") as f:
        f.write("# FDAC 冻结模型机理分析\n\n")
        f.write(f"真实 STRICT22 已核验 {len(fold)} 个留出站点、{fold.n.sum()} 例。"
                f"重算的留出 logit 相对已归档 V06 的最大绝对差为 {fold.replay_error.max():.3g}。"
                "连接使用原始 1–90 列序号。\n")
        failed = int(parity.failed_count.sum())
        f.write(f"\nN08–N12 共 {parity.checked_count.sum():,} 个数值检查，{failed:,} 项超过固定容差。"
                f"128 节点静态积分梯度的非近零相对残差中位数 {stat['median']:.3g}、95% 分位数 {stat['p95']:.3g}。"
                f"64 到 128 节点的最大单连接变化为 {stat['change']:.3g}。"
                "Haufe 模式、分类器系数和留出连接贡献均保存于分折归档。\n")
        f.write("\n## 方向敏感连接遮蔽与时间反转\n\n"
                "每个外折用源训练受试者的平均绝对贡献选前 10% 连接，并与 24 组等连接数随机遮蔽比较。"
                "两种操作均删除固定模型的连接贡献。\n\n")
        for row in mask.itertuples():
            f.write(f"- {row.contrast} 的站点等权差为 {row.estimate:+.5f}，95% CI [{row.lo:+.5f}, {row.hi:+.5f}]，"
                    f"Holm p={row.p_holm:.4f}。\n")
        f.write("\n## 跨折稳定性\n\n| 对象 | LOSO 余弦中位数 | 同一目标站五次独立分半余弦中位数 |\n|-|-:|-:|\n")
        c = stability[stability.metric.eq("cosine")].set_index("object")["median"]
        by_kind = halves.groupby("object").cosine.median()
        for k in ("disease_graph","effective","static","total","graph"):
            f.write(f"| {k} | {c[k]:.4f} | {by_kind[k]:.4f} |\n")
        f.write("\n独立分半使用 S20 的相同留出受试者和五组互斥源训练子集。"
                "LOSO 的训练池重叠，独立分半列提供相同目标扫描下的补充对照。"
                "频率表列出 Top 5%、10%、20% 的出现比例和病例对照贡献的符号一致性。\n")
        f.write(f"\nN39 pooled–within 的站点中位余弦为 {fold.within_cosine.median():.4f}，"
                f"构成项与 pooled 差异的范数比中位数为 {fold.composition_norm_ratio.median():.4f}。\n")
        if not hamd_summary.empty:
            f.write("\n## 留出病例 HAMD 关联\n\n")
            for row in hamd_summary.query("scope=='all' and measure=='hamd17' and covariates=='age,sex'").itertuples():
                f.write(f"- {row.model_output}，{row.n} 例、{row.sites} 站，站点等权偏秩相关 {row.estimate:+.4f}"
                        f" [{row.lo:+.4f}, {row.hi:+.4f}]，Holm p={row.p_holm_within_family:.4f}。\n")
            f.write("\n主分析要求 17 个条目齐全并控制站内年龄和性别。"
                    "原表总分和前 140 帧平均 Power FD 分别用于敏感性检查。"
                    "另限制于官方标称 TR=2 秒的站点进行敏感性检查。"
                    "总分条目版本可能跨站不同，逐一扫描的 TR 对应关系未核验。\n")
        f.write("\n解剖模板对应、有名网络的推断和外部空间一致性以 N1 原始列序核验为前提。\n")


def main(package, output, workbook):
    output.mkdir(parents=True, exist_ok=True)
    objects = {k: {} for k in ("disease_graph", "effective", *MAPS)}
    differences = {k: {} for k in MAPS}
    parity, fold, severity, mask, controls, static_err, static_change, halves, maps, interventions = (
        [] for _ in range(10))
    with ExitStack() as stack:
        z, prior, base, cn, bc = [stack.enter_context(ZipFile(p)) for p in (package,V50,FROZEN,CN,BC)]
        _, plan = valid_contract(prior,base,cn)
        status = json_member(z, "reports/STATUS.json")
        c = json_member(z, "contracts/mechanism_contract.json")
        reference = json_member(prior, "contracts/v50_contract.json")
        if (z.testzip() is not None or not status["complete"] or c["fixture"] or c["scope"]!="STRICT22" or
                c["site_input_to_model"] or c["n_subjects"]!=2101 or
                any(c[k] != reference[k] for k in ("cohort_bold","cohort_labels","manifest","plan","sources")) or
                json_member(z,"contracts/plan.json") != plan or
                z.read("contracts/manifest.csv") != prior.read("contracts/manifest.csv")):
            raise ValueError("Invalid or incomplete N package")
        for name, digest in c["source_files"].items():
            if sha256(z.read(f"source_code/{name}")).hexdigest()!=digest:
                raise ValueError(f"N source checksum mismatch: {name}")
        sites = [j["site"] for j in plan]
        if status["folds"]!=sites:
            raise ValueError("N fold order differs from frozen plan")
        artifacts = {}
        for item in status["arrays"]:
            path = package.parent/item["file"]
            archive = stack.enter_context(ZipFile(path))
            if path.stat().st_size!=item["bytes"] or set(archive.namelist())!=set(item["files"]):
                raise ValueError(f"N file shape differs: {path}")
            for n in item["files"]:
                if n in artifacts:
                    raise ValueError("Duplicate mechanism asset")
                artifacts[n] = archive
        manifest = pd.read_csv(BytesIO(z.read("contracts/manifest.csv")))
        for j in plan:
            site = j["site"]
            audit = json_member(z,f"reports/{site}.json")
            blob = artifacts[f"{site}.npz"].read(f"{site}.npz")
            if sha256(blob).hexdigest()!=audit["sha256"]:
                raise ValueError(f"N array digest differs for {site}")
            cohort = manifest.iloc[j["eval"]].reset_index(drop=True).copy()
            old, marker = read_predictions(prior,j,"V06",cohort)
            hashes = json_member(bc,f"reports/spectra/{site}.json")
            if (audit["dynamic"]["source_graph_sha256"]!=marker["selection"]["outer"]["graph_sha"] or
                    any(audit["C_controls"][v]["graph_sha"]!=hashes[v]["graph_sha"] for v in CONTROLS)):
                raise ValueError(f"N graph hashes differ for {site}")
            with np.load(BytesIO(blob), allow_pickle=False) as a:
                if not np.array_equal(a["subject_index"],j["eval"]):
                    raise ValueError(f"N prediction subject order differs for {site}")
                y = cohort.label.to_numpy()
                score = a["logit_forward"]
                replay = abs(score-old.score.to_numpy()).max()
                if replay>1e-6:
                    raise ValueError(f"N original score replay mismatch for {site}: {replay}")
                for k in ("logit_forward","logit_static","logit_odd","logit_even"):
                    cohort[k] = a[k]
                cohort["abs_odd"] = abs(a["logit_odd"])
                severity.append(cohort)
                dynamic = audit["dynamic"]
                parity.extend({"site":site,"check":k,**v} for k,v in dynamic["parity_checks"].items())
                data = audit["static"]
                static = data["audit"]["128"]
                static_change.extend(static["max_absolute_edge_change"])
                diff = np.asarray(data["expected_difference"])
                err = abs(np.asarray(static["signed_error"]))
                keep = abs(diff)>data["near_zero_threshold"]
                static_err.extend((err[keep]/abs(diff[keep])).tolist())
                fold.append({"site":site,"n":len(y),"replay_error":replay,"static_passed":static["passed"],
                             "static_near_zero_absolute_error":static["near_zero_max_absolute_error"],
                             **{k:v for k,v in audit["N39"].items() if k!="site_counts"}})
                mask.append({"site":site,**dynamic["N15_mask"],
                             "auc_reverse":roc_auc_score(y,a["logit_reverse"]),
                             "auc_even_only":roc_auc_score(y,a["logit_even"])})
                ca = marker["selection"]["calibration"]
                metrics = {k: prediction_metrics(y,apply_cal(a[name],ca)) for k,name in
                           (("forward","logit_forward"),("reverse","logit_reverse"),("even_only","logit_even"),
                            ("top_mask","logit_masked_top"))}
                random_metrics = pd.DataFrame([prediction_metrics(y,apply_cal(v,ca))
                                               for v in a["logit_masked_random"].T]).mean().to_dict()
                interventions.extend({"site":site,"kind":k,**v} for k,v in
                                     (metrics|{"random_mask_repetition_mean":random_metrics}).items())
                objects["disease_graph"][site] = a["disease_graph"]
                objects["effective"][site] = dz(a,"effective_directional_coefficients").mean(0)
                for k in MAPS:
                    e = dz(a,"edges_"+k)
                    objects[k][site] = abs(e).mean(0)
                    differences[k][site] = e[y==1].mean(0)-e[y==0].mean(0)
                    maps.append({"site":site,"component":k,"mean_absolute_mass":float(abs(e).sum(axis=1).mean())})
                for k in CONTROLS:
                    e = dz(a,"control_"+k)
                    controls.append({"site":site,"control":k,
                                     "mean_abs_graph_mass":float(abs(e).sum(axis=1).mean()),
                                     **similarity(objects["graph"][site],abs(e).mean(0))})
        common = next(j for j in plan if j["site"]=="S20")
        for i in range(1,6):
            name = f"half_{i}.npz"
            with np.load(BytesIO(artifacts[name].read(name)),allow_pickle=False) as a:
                train_a, train_b, target = (a[k] for k in ("train_a","train_b","eval"))
                if (np.intersect1d(train_a,train_b).size or set(np.r_[train_a,train_b])!=set(common["train"]) or
                        not np.array_equal(target,common["eval"]) or
                        abs(len(train_a)-len(train_b))>1):
                    raise ValueError("Disjoint half sets do not match the common outer contract")
                for k,key in (("disease_graph","graph"),("effective","effective"),("static","absolute_static"),
                              ("total","absolute_directional"),("graph","absolute_graph")):
                    halves.append({"repeat":i,"object":k,"n_a":len(train_a),"n_b":len(train_b),
                                   **similarity(a[key+"_a"],a[key+"_b"])})
    panels = pd.DataFrame(fold)
    checks = pd.DataFrame(parity)
    masks = pd.DataFrame(mask)
    halves = pd.DataFrame(halves)
    stable = rankings(objects,differences,output)
    panels.to_csv(output/"fold_audit.csv",index=False)
    checks.to_csv(output/"identity_replay.csv",index=False)
    masks.to_csv(output/"mask_by_site.csv",index=False)
    halves.to_csv(output/"independent_halves.csv",index=False)
    save_table(controls,output/"control_graph_patterns.csv")
    patterns = pd.DataFrame(controls).groupby("control")[["cosine","spearman","jaccard_0.10"]].agg(["mean","median"])
    patterns.to_csv(output/"control_graph_summary.csv")
    save_table(maps,output/"component_mass_by_site.csv")
    save_table(interventions,output/"intervention_metrics_by_site.csv")
    i = pd.DataFrame(interventions).set_index(["kind","site"])
    effects = []
    for variant, reference in (("reverse","forward"),("even_only","forward"),("top_mask","forward"),
                               ("top_mask","random_mask_repetition_mean")):
        diff = i.loc[variant] - i.loc[reference]
        effects.extend({"variant":variant,"reference":reference,"metric":metric,**bootstrap(diff[metric])}
                       for metric in ("auc","nll","brier"))
    effects = pd.DataFrame(effects)
    for _,g in effects.groupby("metric"):
        effects.loc[g.index,"p_holm"] = holm(g.p)
    effects.to_csv(output/"intervention_metrics_paired.csv",index=False)
    names = {"auc_delta_top_minus_forward":"前 10% − 原始 AUROC","auc_delta_top_minus_random_mean":"前 10% − 随机 AUROC"}
    masks["reverse_minus_forward"] = masks.auc_reverse-masks.auc_forward
    masks["even_minus_forward"] = masks.auc_even_only-masks.auc_forward
    names.update({"reverse_minus_forward":"真实反转 − 原始 AUROC","even_minus_forward":"仅保留偶分量 − 原始 AUROC"})
    mask_effect = pd.DataFrame([{"contrast":name,**bootstrap(masks[k])} for k,name in names.items()])
    mask_effect["p_holm"] = holm(mask_effect.p)
    mask_effect.to_csv(output/"mask_and_reversal_paired.csv",index=False)
    symptoms = pd.DataFrame()
    if workbook.is_file():
        site, symptoms, coverage = hamd(pd.concat(severity),workbook)
        site.to_csv(output/"hamd_by_site.csv",index=False)
        symptoms.to_csv(output/"hamd_paired.csv",index=False)
        coverage.to_csv(output/"hamd_coverage.csv")
    stats_static = {"median":float(np.median(static_err)),"p95":float(np.quantile(static_err,.95)),
                    "change":float(np.max(static_change))}
    validation = {"subjects":int(panels.n.sum()),"sites":len(panels),"replay_max_absolute":float(panels.replay_error.max()),
                  "dynamic_failed_count":int(checks.failed_count.sum()),"static_passed_sites":int(panels.static_passed.sum()),
                  "independent_source_fits":10,"static_error":stats_static}
    (output/"validation.json").write_text(json.dumps(validation,indent=2),encoding="utf-8")
    write_report(output,panels,checks,stats_static,stable,halves,mask_effect,symptoms)
    print(validation)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("package",type=Path)
    parser.add_argument("--output",type=Path,default=HERE)
    parser.add_argument("--workbook",type=Path,default=PHENOTYPE)
    args = parser.parse_args()
    with threadpool_limits(4):
        main(args.package,args.output,args.workbook)
