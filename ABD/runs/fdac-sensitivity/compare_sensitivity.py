"""Verify frozen STRICT22 sensitivity results and estimate paired parameter effects."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ABD = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "fdac-supplement"), str(ABD)]

from compare_supplement import (CN, FROZEN, V50, compare_models, draw_weights, resample, valid_contract,
                                verify_archive, verify_fit)
from fdac_sensitivity import ALIASES, CORE, EXTRA, RECIPES_S
from fdac_supplement import A
from run_fdac_mg_strict22 import json_member, read_predictions, scores
from start_fdac_mg_recovery import REFERENCE_N
from v40_models import apply_cal
from v41_runner import DEV


METRICS = ("auc", "nll", "brier")
A_RESULTS = HERE.parent / "fdac-supplement/A/openi-948084/fdac_supplement_A_results.zip"
GROUPS = {k: tuple(f"{v}{i:02}" for i in range(n))
          for k, v, n in (("S1", "S", 8), ("S2", "L", 7), ("S4", "R", 5))}
FACTORIAL = {
    .05: ("I05_L01", "S02", "I05_L02"),
    .15: ("L01", "L00", "L02"),
    .30: ("I30_L01", "S05", "I30_L02"),
}


def verify(zip_, prior, plan):
    if zip_.testzip() is not None:
        raise ValueError("Corrupt sensitivity archive")
    spec = json_member(zip_, "contracts/sensitivity_contract.json")
    base = json_member(prior, "contracts/v50_contract.json")
    if any(spec[k] != base[k] for k in ("cohort_bold", "cohort_labels", "manifest", "plan", "sources")):
        raise ValueError("S frozen contract mismatch")
    if (spec["fixture"] or spec["scope"] != "STRICT22" or spec["source_cohort"] != 2101 or
            spec["recipes"] != json.loads(json.dumps(RECIPES_S)) or spec["aliases"] != ALIASES or
            spec["core"] != list(CORE) or spec["extra"] != list(EXTRA) or spec["floor"] != 1e-5 or
            json_member(zip_, "contracts/plan.json") != plan or
            zip_.read("contracts/manifest.csv") != prior.read("contracts/manifest.csv")):
        raise ValueError("Incorrect S cohort, recipes or plan")
    for name, digest in spec["new_sources"].items():
        if sha256(zip_.read("source_code/" + name)).hexdigest() != digest:
            raise ValueError(f"Invalid archived source {name}")
    status = json_member(zip_, "reports/STATUS.json")
    if status["fixture"] or status["expected"] != 418 or status["core_expected"] != 242:
        raise ValueError("Wrong S status")
    return status


def validate_fit(model, table, selection, train, inner, outer_sha, spectrum_sha):
    alpha, lag, rank = RECIPES_S[model]
    dim = 8100 + 4*rank*(rank+1)//2 + 12015
    if (selection["site_supervision"] or table.site_supervision.any() or selection["inner_splits"] != inner or
            not np.allclose(apply_cal(table.score.to_numpy(), selection["calibration"]), table.prob,
                            atol=1e-12, rtol=0)):
        raise ValueError(f"S source calibration does not replay: {model}")
    for part, n, stage in zip([selection, *selection["inner_audit"]],
                              [len(train), *(len(a["train"]) for a in inner)], ["outer", "inner", "inner"], strict=True):
        if (part["alpha"] != alpha or part["lag_weights"] != list(lag) or part["rank"] != rank or
                part["feature_dim"] != dim or part["n_fit"] != n or
                not np.isclose(part["C_fit"], .0003*REFERENCE_N[stage]/n, atol=1e-19, rtol=0)):
            raise ValueError(f"S solver or branch-scale contract differs: {model}")
    if selection["graph_sha"] != outer_sha or (model.startswith("S") and
                                               selection.get("spectra_sha256") != spectrum_sha):
        raise ValueError(f"S graph or spectrum digest differs: {model}")


def matrix_rows(site, model, diagnostic):
    return [{"site": site, "model": model, "split": split, "diagnostic": k, **values}
            for split in ("source", "target") for k, values in diagnostic["matrix_"+split].items()]


def interactions(folds, pred, weights, sites):
    values = folds.set_index(["site", "model"])[list(METRICS)]
    rng = np.random.default_rng(230605)
    out = []
    for alpha in (.05, .30):
        for idx in (0, 2):
            a, b = FACTORIAL[alpha][idx], FACTORIAL[alpha][1]
            c, d = FACTORIAL[.15][idx], FACTORIAL[.15][1]
            if any((s, v) not in pred for s in sites for v in (a, b, c, d)):
                continue
            effect = np.array([values.loc[(s, a)] - values.loc[(s, b)] - values.loc[(s, c)]+values.loc[(s, d)]
                               for s in sites])
            bootstrap = []
            for site in sites:
                y, pa = pred[site, a]
                bootstrap.append(resample(y, pa, pred[site, b][1], weights[site]) -
                                 resample(y, pred[site, c][1], pred[site, d][1], weights[site]))
            fixed = np.quantile(np.mean(bootstrap, axis=0), [.025, .975], axis=0)
            sample = rng.integers(len(sites), size=(10000, len(sites)))
            site_ci = np.quantile(effect[sample].mean(axis=1), [.025, .975], axis=0)
            null = (rng.choice([-1, 1], size=(30000, len(sites))) * effect[:, 0]).mean(axis=1)
            row = {"alpha": alpha, "lag": "lag1-only" if idx == 0 else "uniform", "sites": len(sites),
                   "contrast": f"({a}-{b})-({c}-{d})",
                   "auc_p": (1+np.count_nonzero(abs(null)>=abs(effect[:, 0].mean())-1e-12))/(len(null)+1)}
            for k, metric in enumerate(METRICS):
                row.update({metric: effect[:, k].mean(), metric+"_fixed_lo": fixed[0,k], metric+"_fixed_hi": fixed[1,k],
                            metric+"_site_lo": site_ci[0,k], metric+"_site_hi": site_ci[1,k]})
            out.append(row)
    result = pd.DataFrame(out)
    if len(result):
        p = result.auc_p.sort_values()
        result.loc[p.index,"auc_holm_p"] = np.maximum.accumulate(p*np.arange(len(p),0,-1)).clip(0,1)
    return result


def render(ranking, paired, ix, diagnostics, status, output):
    with (output / "敏感性实验结果.md").open("w", encoding="utf-8") as f:
        f.write("# FDAC 参数敏感性实验\n\n")
        f.write(f"真实 STRICT22 共 22 个留出站点、2,101 例。新增评估完成 {status['completed']}/418 个。"
                "复用 V06、V03 和 A07 的已核验配对预测。表中均值对站点等权，差值为变体减组内参考。"
                "置信区间按站点重采样，固定站点的分层配对区间另见 paired.csv。\n")
        if status["complete"]:
            all_sites = paired[paired.subset.eq("all")].set_index("model")
            f.write("\n## 主要观察\n\n")
            rank4 = all_sites.loc["R01"]
            f.write(f"- 谱基秩 4 的平均 AUROC 为 {ranking.loc['R01','auc']:.5f}，秩 8 为 "
                    f"{ranking.loc['R00','auc']:.5f}。差为 {rank4.delta_auc:+.5f}，"
                    f"站点 95% CI [{rank4.auc_site_lo:+.5f}, {rank4.auc_site_hi:+.5f}]，"
                    f"Holm p={rank4.auc_holm_p:.4f}。NLL 差为 {rank4.delta_nll:+.5f}，"
                    "点估计的排序收益伴随概率误差上升。\n")
            long = all_sites.loc["L04"]
            f.write(f"- 长时滞优先的平均 AUROC 差为 {long.delta_auc:+.5f}，"
                    f"站点 95% CI [{long.auc_site_lo:+.5f}, {long.auc_site_hi:+.5f}]。"
                    "均匀权重和仅使用 Lag 2 也接近默认。\n")
            n = int((all_sites.auc_holm_p < .05).sum() + (ix.auc_holm_p < .05).sum())
            f.write(f"- 组内 Holm 校正后达到 0.05 的 AUROC 主效应或交互对比共 {n} 项。"
                    "站点区间刻画评价站点变化，各外折共享的源受试者可能使跨折结果相关。\n")
        for section, models in GROUPS.items():
            f.write(f"\n## {section}\n\n| 条件 | AUROC | AUPRC | NLL | Brier | ΔAUROC 及站点 95% CI | Holm p |\n"
                    "|-|-:|-:|-:|-:|-:|-:|\n")
            for model in models:
                if model not in ranking.index:
                    continue
                row = ranking.loc[model]
                selection = paired[(paired.group == section) & (paired.model == model) & (paired.subset == "all")]
                delta = p = "—"
                if len(selection):
                    s = selection.iloc[0]
                    delta = f"{s.delta_auc:+.5f} [{s.auc_site_lo:+.5f}, {s.auc_site_hi:+.5f}]"
                    p = f"{s.auc_holm_p:.4f}"
                parameters = RECIPES_S.get(model, ALIASES.get(model))
                f.write(f"| {model} {parameters} | {row.auc:.5f} | {row.auprc:.5f} | {row.nll:.5f} | "
                        f"{row.brier:.5f} | {delta} | {p} |\n")
        f.write("\nOAS 先按单例估计协方差再转相关阵，作为离散条件。无收缩条件仍使用预定谱下限。"
                "谱修复、白化范数和矩阵条件数见 matrix_by_site.csv。\n")
        targets = diagnostics.query("split=='target' and model in ['S00','S01','S07']")
        stats = targets.pivot_table(index="model",columns="diagnostic",values="median",aggfunc="median")
        if len(stats):
            f.write("\n| 条件 | 修复前最小特征值 | 修复后条件数 | 白化算子范数 | 方向矩阵 Frobenius 范数 |\n"
                    "|-|-:|-:|-:|-:|\n")
            for model, d in stats.iterrows():
                f.write(f"| {model} | {d.min_eigen_before:.5g} | {d.condition_after:.5g} | "
                        f"{d.whitening_operator_norm:.5g} | {d.omega_frobenius:.5g} |\n")
            f.write("\n表中为各留出站点内中位数的站点间中位数。\n")
        f.write("\n## S3 收缩与时滞交互\n\n")
        for row in ix.itertuples():
            f.write(f"- α={row.alpha:.2f}、{row.lag} 的配对差值之差为 {row.auc:+.5f}，"
                    f"站点 95% CI [{row.auc_site_lo:+.5f}, {row.auc_site_hi:+.5f}]，Holm p={row.auc_holm_p:.4f}。\n")
        f.write("\n留出分数只用于汇报预先指定的比较。\n")


def sensitivity_figure(paired, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = paired.query("group=='S1' and subset=='all'").set_index("model")
    if len(p)!=7:
        return
    fixed = (.0,.05,.10,.15,.20,.30,.50)
    model = ("S01","S02","S03","S00","S04","S05","S06")
    p.loc["S00",["delta_auc","auc_site_lo","auc_site_hi"]] = 0,0,0
    fig, (left, right) = plt.subplots(1,2,figsize=(9.5,3.2),layout="constrained")
    aligned = p.loc[list(model)]
    for axis, which, xpos in ((left,aligned,fixed),(right,p.loc[["S07"]],[0.])):
        y = which.delta_auc.to_numpy()*100
        axis.errorbar(xpos,y,yerr=np.vstack([y-which.auc_site_lo.to_numpy()*100,
                                             which.auc_site_hi.to_numpy()*100-y]).clip(0),
                      fmt="o-" if axis is left else "o",color="#235986",capsize=3)
        axis.axhline(0,color="#444444",linewidth=.8,linestyle="--")
        axis.spines[["top","right"]].set_visible(False)
    left.set(xlabel="Fixed correlation shrinkage α",ylabel="ΔAUROC vs. α = 0.15 (pp)")
    right.set(xlim=(-.5,.5),xticks=[0],xticklabels=["Scan-local OAS"],ylim=left.get_ylim())
    fig.savefig(output/"shrinkage_sensitivity.pdf")
    fig.savefig(output/"shrinkage_sensitivity.png",dpi=180)
    plt.close(fig)


def main(path, a_path, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "spectra").mkdir(exist_ok=True)
    folds, pred, weights, diagnostics = [], {}, {}, []
    actual, graph_hashes = 0, {}
    with ZipFile(FROZEN) as old, ZipFile(V50) as prior, ZipFile(CN) as cn, ZipFile(a_path) as ab, ZipFile(path) as z:
        _, plan = valid_contract(prior, old, cn)
        verify_archive(ab, plan, prior, A, "A")
        status = verify(z, prior, plan)
        manifest = pd.read_csv(BytesIO(z.read("contracts/manifest.csv")))
        archived = z.namelist()
        for job in plan:
            site = job["site"]
            cohort = manifest.iloc[job["eval"]].reset_index(drop=True)
            y = cohort.label.to_numpy()
            weights[site] = draw_weights(y, site)
            _, base = read_predictions(prior, job, "V06", cohort)
            selection = base["selection"]
            inner, outer_sha = selection["inner_splits"], selection["outer"]["graph_sha"]
            graph_hashes[site] = outer_sha
            spectrum_path = f"reports/spectra/{site}.json"
            spectrum_sha = None
            if spectrum_path in archived:
                blob = z.read(spectrum_path)
                spectrum_sha = sha256(blob).hexdigest()
                spectrum = json.loads(blob)
                if any(row["graph_sha"] != outer_sha or len(row["graph_eigenvalues"]) != 90
                       for row in spectrum.values()):
                    raise ValueError(f"Wrong graph spectrum at {site}")
                diagnostics.extend(matrix_rows(site, "S00", spectrum["S00"]))
                (output / "spectra" / f"{site}.json").write_bytes(blob)
            for model in (*ALIASES, *RECIPES_S):
                if model in ALIASES:
                    previous = ALIASES[model]
                    table, marker = read_predictions(ab if previous == "A07" else prior, job, previous, cohort)
                    if previous == "A07":
                        verify_fit(job, previous, y, table, marker, inner)
                else:
                    if f"jobs/{job['tag']}/{model}/DONE.json" not in archived:
                        continue
                    table, marker = read_predictions(z, job, model, cohort)
                    fit = marker["selection"]
                    validate_fit(model, table, fit, job["train"], inner, outer_sha, spectrum_sha)
                    diagnostics.extend(matrix_rows(site, model, fit))
                    actual += 1
                pred[site, model] = y, table.prob.to_numpy()
                folds.append({"site": site, "model": model, "n": len(cohort),
                              "subset": "DEV8" if site in DEV else "Expanded14", **scores(y, table.prob.to_numpy())})
    if status["completed"] != actual:
        raise ValueError("S completed-fold count differs from valid prediction records")
    table = pd.DataFrame(folds)
    table.to_csv(output / "fold_metrics.csv", index=False)
    ranks = table.groupby("model")[["auc", "nll", "brier", "auprc"]].mean()
    ranks["sites"] = table.groupby("model").site.nunique()
    ranks.sort_values("auc", ascending=False).to_csv(output / "ranking.csv")
    sites = list(graph_hashes)
    pairs = [(g, m, [models[0]], models[0]) for g, models in GROUPS.items() for m in models[1:]
             if ranks.sites.get(m, 0) == len(sites)]
    paired = compare_models(table, pred, weights, pairs)
    paired.to_csv(output / "paired.csv", index=False)
    ix = interactions(table, pred, weights, sites)
    ix.to_csv(output / "interactions.csv", index=False)
    cells = pd.DataFrame([{"alpha":alpha,"lag":lag,"model":model} for alpha,models in FACTORIAL.items()
                          for lag,model in zip(("lag1-only","decreasing","uniform"),models,strict=True)])
    factorial = cells.merge(table,on="model",validate="one_to_many")
    factorial.to_csv(output / "factorial_fold_metrics.csv", index=False)
    factorial.groupby(["alpha","lag","model"],as_index=False).agg(
        sites=("site","size"), auc=("auc","mean"), auprc=("auprc","mean"),
        nll=("nll","mean"), brier=("brier","mean")).to_csv(output / "factorial_cell_means.csv",index=False)
    diagnostics = pd.DataFrame(diagnostics)
    diagnostics.to_csv(output / "matrix_by_site.csv", index=False)
    (output / "validation.json").write_text(json.dumps({**status, "validated": actual, "source_graphs": graph_hashes},
                                                        indent=2), encoding="utf-8")
    render(ranks[ranks.sites == len(sites)], paired, ix, diagnostics, status, output)
    sensitivity_figure(paired, output)
    print(ranks.sort_values("auc", ascending=False).to_string())


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("zip", type=Path)
    cli.add_argument("--a", type=Path, default=A_RESULTS)
    cli.add_argument("--output", type=Path, default=HERE)
    args = cli.parse_args()
    with threadpool_limits(4):
        main(args.zip, args.a, args.output)
