"""Verify the archived ds002748 zero-adaptation evaluation."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))

from start_fdac_mg_recovery import BOLD_SHA, LABEL_SHA, MANIFEST_SHA
from start_fdac_supplement_d7 import paired_auc_interval
from v40_models import apply_cal
from v46_models import strict_splits


def main(archive):
    prior = HERE.parents[1]/"fdac-v50/openi-947454/fdac_v50_strict22_results.zip"
    target = HERE/"ds002748_aal90_linear140.npz"
    source_provenance = HERE/"ds002748_provenance.json"
    with ZipFile(archive) as z, ZipFile(prior) as v, np.load(target,allow_pickle=False) as a:
        if z.testzip() is not None:
            raise ValueError("D7 ZIP validation failed")
        contract = json.loads(z.read("contracts/d7_contract.json"))
        status = json.loads(z.read("reports/STATUS.json"))
        audit = json.loads(z.read("reports/fit_audit.json"))
        stats = json.loads(z.read("reports/metrics.json"))
        p = pd.read_csv(BytesIO(z.read("reports/predictions.csv")))
        source = pd.read_csv(BytesIO(v.read("contracts/manifest.csv")))
        labels = source.label.to_numpy()
        expected = strict_splits(np.arange(len(source)),labels,42,2)
        splits = [{"train":i.tolist(),"eval":j.tolist()} for i,j in expected]
        if (contract["candidate"]!="V06" or not status["complete"] or status["fixture"] or
                (contract["source_bold"],contract["source_labels"],contract["source_manifest"])!=
                (BOLD_SHA,LABEL_SHA,MANIFEST_SHA) or contract["target_model_label_access"] or
                contract["target_archive_sha256"]!=sha256(target.read_bytes()).hexdigest() or
                contract["target_provenance_sha256"]!=sha256(source_provenance.read_bytes()).hexdigest() or
                audit["inner_splits"]!=splits or audit["outer"]["n_fit"]!=len(source) or
                not np.array_equal(p.subject_id,a["subject_ids"]) or not np.array_equal(p.label,a["labels"]) or
                not np.allclose(apply_cal(p.score.to_numpy(),audit["calibration"]),p.prob,atol=1e-12,rtol=0)):
            raise ValueError("D7 cohort, training or inference contract mismatch")
        for path, checksum in contract["new_sources"].items():
            if sha256(z.read("source_code/"+path)).hexdigest()!=checksum:
                raise ValueError(f"D7 source differs at {path}")
        y, q = p.label.to_numpy(), p.prob.to_numpy()
        computed = {"auc":roc_auc_score(y,q),"auprc":average_precision_score(y,q),
                    "nll":log_loss(y,q,labels=[0,1]),"brier":brier_score_loss(y,q),
                    "auc_ci95":paired_auc_interval(y,q)}
        for key,value in computed.items():
            if not np.allclose(value,stats[key],atol=1e-12,rtol=0):
                raise ValueError(f"D7 metric does not replay: {key}")
    result = {**stats,"source_n":len(source),"zero_adaptation_verified":True}
    (HERE/"validation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    (HERE/"外部零适配结果.md").write_text(
        "# D7 独立队列零适配\n\n"
        f"FDAC V06 在 REST-meta-MDD 的 {len(source):,} 例上冻结训练及源内校准。"
        f"ds002748 v1.0.5 的 {stats['n']} 例进入独立评价，其中 {stats['cases']} 例 MDD 和 "
        f"{stats['controls']} 例健康对照。\n\n"
        f"| AUROC | 95% CI | AUPRC | NLL | Brier |\n|---:|---|---:|---:|---:|\n"
        f"| {stats['auc']:.4f} | [{stats['auc_ci95'][0]:.4f}, {stats['auc_ci95'][1]:.4f}] | "
        f"{stats['auprc']:.4f} | {stats['nll']:.4f} | {stats['brier']:.4f} |\n\n"
        "按原始时间位置把质控后的 92–100 帧线性插值到 140 个格点。外部处理包含全局信号回归，"
        "REST-meta-MDD 训练分支采用无全局信号回归的发布时序。"
        "样本量、插帧和预处理差异共同限定了这次迁移结果的解释。\n\n"
        "[启智任务 948601](https://openi.pcl.ac.cn/cloudbrains/detail/948601) · "
        "[数据集](https://doi.org/10.18112/openneuro.ds002748.v1.0.5) · [插帧溯源](ds002748_provenance.json)\n",
        encoding="utf-8")
    print(result)


if __name__=="__main__":
    c=ArgumentParser(description=__doc__)
    c.add_argument("archive",type=Path)
    main(c.parse_args().archive)
