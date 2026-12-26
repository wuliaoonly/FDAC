"""Verify official FDSyn D1 coverage against V06 on the same available folds."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from compare_supplement import OUT, V50
from run_fdac_mg_strict22 import json_member, read_predictions, scores
from train_fdsyn import REVISION, UPSTREAM_FILES
from v40_models import apply_cal

MATCHED = OUT.parent / "openi-merged-947299/fdac_full22_strict22_results.zip"


def run(path, output):
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(V50) as v50, ZipFile(MATCHED) as old, ZipFile(path) as new:
        plan = json_member(v50, "contracts/plan.json")
        d = json_member(new, "contracts/d1_contract.json")
        b = json_member(v50, "contracts/v50_contract.json")
        for k in ("cohort_bold", "cohort_labels", "manifest", "plan", "sources"):
            if d[k] != b[k]:
                raise ValueError(f"D1 differs from the frozen {k}")
        if (d["fixture"] or d["epochs"] != 30 or d["batch_size"] != 4 or d["learning_rates"] != [.0003, .001] or
                d["upstream_commit"] != REVISION or d["upstream_files"] != UPSTREAM_FILES or
                new.testzip() is not None or json_member(new, "contracts/plan.json") != plan):
            raise ValueError("D1 model or cohort contract differs")
        for name, checksum in d["new_sources"].items():
            if sha256(new.read("source_code/" + name)).hexdigest() != checksum:
                raise ValueError("D1 archived source differs")
        expected = pd.read_csv(BytesIO(v50.read("contracts/manifest.csv")))
        status = json_member(new, "reports/STATUS.json")
        members = set(new.namelist())
        rows, new_count, pending_source_fits = [], 0, 0
        for job in plan:
            reused = job["site"] == "S1"
            name = "FDSyn_GNN" if reused else "D1"
            prefix = f"jobs/{job['tag']}/D1/"
            if prefix+"DONE.json" not in members and not reused:
                pending_source_fits += sum(f.startswith(prefix+"inner-") and f.endswith(".json") for f in members)
                continue
            meta = expected.iloc[job["eval"]].reset_index(drop=True)
            y = meta.label.to_numpy()
            p, marker = read_predictions(old if reused else new, job, name, meta)
            ref, v_marker = read_predictions(v50, job, "V06", meta)
            audit = marker["selection"]
            if (p.site_supervision.any() or audit["inner_splits"] != v_marker["selection"]["inner_splits"] or
                    audit["grid"] != d["learning_rates"] or
                    not np.allclose(apply_cal(p.score, audit["calibration"]), p.prob, rtol=0, atol=1e-12)):
                raise ValueError("Official D1 prediction or calibration differs")
            new_count += int(not reused)
            a, r = scores(y, p.prob), scores(y, ref.prob)
            rows.append({"site": job["site"], "n": len(y), "reused": reused,
                         **{"fdsyn_"+m: v for m,v in a.items()}, **{"v06_"+m: v for m,v in r.items()},
                         **{"delta_fdsyn_minus_v06_"+m: a[m]-r[m] for m in a}})
        if new_count != status["completed"] or status["complete"] != (new_count == 21):
            raise ValueError("D1 checkpoint count differs")
    fold = pd.DataFrame(rows)
    fold.to_csv(output / "shared_fold_metrics.csv", index=False)
    result = {"shared_sites": fold.site.tolist(), "covered": len(fold), "expected": 22,
              "complete": len(fold) == 22, "new_sites": new_count, "partial_inner_fits": pending_source_fits,
              "device": d["device"], "same_site_means": fold.drop(columns=["site", "n", "reused"]).mean().to_dict()}
    (output / "coverage.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("zip", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.zip, a.output)
