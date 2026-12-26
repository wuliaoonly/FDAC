"""OpenI numerical mechanism checks using the frozen STRICT22 V06 training contract."""

from argparse import ArgumentParser
from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZIP_STORED, ZipFile

from start_fdac_mg_recovery import (
    BOLD_SHA, DATASET, LABEL_SHA, MANIFEST_SHA, PLAN_SHA, ensure_dependencies, ensure_torch,
)


HERE = Path(__file__).resolve().parent
RESULT = "fdac_mechanism_strict22_results.zip"
CONTROL = ("C03", "C04", "C05", "C06")


def to_json(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path.write_text(json.dumps(value, default=to_json, allow_nan=False, ensure_ascii=False),
                    encoding="utf-8")


def composition_audit(fit, sites):
    import numpy as np

    from scipy.stats import spearmanr

    ctx = fit.ctx
    edge = np.triu_indices(90, 1)
    source = ctx.m["Fmat"][ctx.tr][:, edge[0], edge[1]].astype(np.float64)
    labels = ctx.y[ctx.tr]
    unique = sorted(set(sites[ctx.tr]))
    pooled = source[labels == 1].mean(0) - source[labels == 0].mean(0)
    within, composition = np.zeros_like(pooled), np.zeros_like(pooled)
    rows, contrasts = [], []
    for site in unique:
        selection = sites[ctx.tr] == site
        mdd, hc = source[selection & (labels == 1)], source[selection & (labels == 0)]
        if not (len(mdd) and len(hc)):
            raise ValueError("N39 requires both diagnosis classes per source site")
        pi1, pi0 = len(mdd) / np.count_nonzero(labels == 1), len(hc) / np.count_nonzero(labels == 0)
        d = mdd.mean(0) - hc.mean(0)
        within += pi1 * d
        composition += (pi1 - pi0) * hc.mean(0)
        contrasts.append(d)
        rows.append({"site": site, "n_mdd": len(mdd), "n_hc": len(hc), "pi1_minus_pi0": pi1-pi0})
    equal = np.mean(contrasts, axis=0)
    err = float(np.max(abs(pooled-within-composition)))
    if err > 1e-12:
        raise ArithmeticError("N39 composition decomposition failed")
    norm = np.linalg.norm(pooled)
    measures = {f"{name}_{metric}": (float(np.dot(pooled, v)/norm/np.linalg.norm(v))
                                     if metric == "cosine" else float(spearmanr(pooled, v).statistic))
                for name, v in (("within", within), ("equal_site", equal)) for metric in ("cosine", "spearman")}
    audit = {"max_closure_error": err, "composition_norm_ratio": float(np.linalg.norm(composition)/norm),
             "site_counts": rows, **measures}
    return audit, np.stack([pooled, within, equal, composition])


def half_report(fit, bold, features, y):
    import numpy as np

    from fdac_n_dynamic import dynamic_report
    from fdac_n_static import static_ig
    from fdac_supplement_d import fit_v06_with_coefficients

    z, beta, _ = fit_v06_with_coefficients(fit, y)
    dynamic = dynamic_report(fit, bold, features, y, beta, z)
    st = static_ig(fit, beta, points=(128,))
    edge = np.triu_indices(90, 1)
    a = dynamic["arrays"]
    return {
        "graph": fit.graph[edge],
        "effective": a["effective_directional_coefficients"].mean(0),
        "absolute_static": abs(st["edges"]).mean(0),
        "absolute_directional": abs(a["edges_total"]).mean(0),
        "absolute_graph": abs(a["edges_graph"]).mean(0),
        "graph_sha256": fit.graph_sha,
    }


def controls(fit, features, bold, labels):
    from sklearn.preprocessing import StandardScaler

    from fdac_n_dynamic import FCE_DIM, _actual_lags, _embed, _whitener, UPPER
    from fdac_supplement_c import _graphs
    from fdac_supplement_d import fit_v06_with_coefficients
    from fdac_mg import LAG_WEIGHTS
    from v45_models import sym, upper

    i, j = UPPER
    ctx = fit.ctx
    lag = sum(w*m for w, m in zip(LAG_WEIGHTS, _actual_lags(bold[ctx.va])))
    white = _whitener(features["corr"][ctx.va])
    omega_train = features["multi_omega"][ctx.tr]
    variants, meta = _graphs(fit, CONTROL)
    report, designs = {}, {}
    for name, g in variants.items():
        alternate = copy(fit)
        alternate.graph, alternate.blocks = g, {}
        _, beta, _ = fit_v06_with_coefficients(alternate, labels)
        graph_source_features = upper(sym(g @ omega_train - omega_train @ g))
        scale = StandardScaler().fit(graph_source_features).scale_
        dual = _embed(.3 * beta[FCE_DIM + 2*len(i):-1] / scale, symmetric=True)
        effective = white @ (g @ dual - dual @ g) @ white
        designs[f"control_{name}"] = (2*effective[:, i, j] * lag[:, i, j]).astype("float32")
        report[name] = meta[name]
    return report, designs


def run(raw, root, output):
    import numpy as np
    from sklearn.model_selection import StratifiedShuffleSplit
    from threadpoolctl import threadpool_limits

    from fdac_n_dynamic import dynamic_report
    from fdac_n_static import static_ig
    from fdac_supplement_d import fit_v06_with_coefficients
    from fdac_v50 import SourceFit, prepare_features
    from run_fdac import load_protocol
    from v41_runner import Config, FULL, arrsha, load
    from v42_runner import LIMIT, pack
    from v46_run import plan_for

    with threadpool_limits(4):
        started = monotonic()
        _, locked = load_protocol()
        x, y, manifest, sites, dev, full = load(Config(input_root=str(raw), threads=4), root)
        csv = manifest.to_csv(index=False, lineterminator="\n").encode()
        if (arrsha(x), arrsha(y), sha256(csv).hexdigest()) != (BOLD_SHA, LABEL_SHA, MANIFEST_SHA):
            raise ValueError("Input differs from frozen STRICT22")
        plan = [{k: v for k, v in j.items() if k != "models"}
                for j in plan_for({"groups": ["STRICT"], "targets": FULL}, sites, dev, full)]
        if sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() != PLAN_SHA:
            raise ValueError("Outer plan differs from frozen STRICT22")
        (root / "contracts" / "manifest.csv").write_bytes(csv)
        write_json(root / "contracts" / "plan.json", plan)
        code = root / "source_code"
        code.mkdir()
        hashes = {}
        for name in (Path(__file__).name, "fdac_n_static.py", "fdac_n_dynamic.py", "fdac_supplement_c.py",
                     "fdac_supplement_d.py", "fdac_v50.py"):
            blob = (HERE / name).read_bytes()
            (code / name).write_bytes(blob)
            hashes[name] = sha256(blob).hexdigest()
        write_json(root / "contracts" / "mechanism_contract.json", {
            "fixture": False, "scope": "STRICT22", "cohort_bold": BOLD_SHA, "cohort_labels": LABEL_SHA,
            "manifest": MANIFEST_SHA, "plan": PLAN_SHA, "sources": locked, "source_files": hashes,
            "roi_coordinates": "neutral scan column indices, anatomical mapping audited separately",
            "edge_order": "np.triu_indices(90, 1)", "site_input_to_model": False, "new_fit_model": "V06",
            "n_subjects": len(y), "random_graph_controls": CONTROL,
        })
        reports = root / "reports"
        reports.mkdir(exist_ok=True)
        arrays_root = root / "arrays"
        arrays_root.mkdir()
        archive = output / RESULT
        done, shards = [], []

        def status(independent):
            write_json(reports / "STATUS.json", {"folds": done, "expected_folds": len(plan), "arrays": shards,
                       "independent_halves_complete": independent, "complete": len(done) == len(plan) and independent})
            pack(root, archive)

        def new_shard(folder, name):
            dest = output / f"fdac_N_arrays_{name}.zip"
            temp = dest.with_suffix(".tmp")
            names = [file.name for file in sorted(folder.glob("*.npz"))]
            with ZipFile(temp, "w", ZIP_STORED) as z:
                for f in names:
                    z.write(folder / f, f)
            if temp.stat().st_size > LIMIT:
                temp.unlink()
                raise ValueError(f"N array shard exceeds per-file cap: {name}")
            temp.replace(dest)
            shards.append({"file": dest.name, "bytes": dest.stat().st_size, "files": names})

        features = prepare_features(x)
        print(f"[N_READY] {len(y)} subjects", flush=True)
        edge = np.triu_indices(90, 1)
        for j, job in enumerate(plan):
            site = job["site"]
            start = monotonic()
            train, target = (np.asarray(job[key]) for key in ("train", "eval"))
            fit = SourceFit(x, features, y, train, target, job["seed"], "outer")
            score, beta, profile = fit_v06_with_coefficients(fit, y)
            dynamic = dynamic_report(fit, x, features, y, beta, score)
            static = static_ig(fit, beta)
            n39, contrasts = composition_audit(fit, sites)
            control_report, control_arrays = controls(fit, features, x, y)
            values = {**dynamic["arrays"], **control_arrays, "edges_static": static.pop("edges").astype(np.float32),
                      "disease_graph": fit.graph[edge], "site_contrasts": contrasts, "coefficient_beta": beta}
            path = arrays_root / f"{site}.npz"
            np.savez_compressed(path, **values)
            write_json(reports / f"{site}.json", {"site": site, "n_train": len(train), "n_eval": len(target),
                       "dynamic": dynamic["audit"], "static": static, "optimizer": profile, "N39": n39,
                       "C_controls": control_report, "sha256": sha256(path.read_bytes()).hexdigest()})
            done.append(site)
            if (j + 1) % 3 == 0 or j + 1 == len(plan):
                new_shard(arrays_root, f"{j+1:02d}")
                for f in arrays_root.glob("*.npz"):
                    f.unlink()
                status(False)
            print(f"[N_SAVED] {j+1}/{len(plan)} {site} {monotonic()-start:.1f}s", flush=True)
        common = next(j for j in plan if j["site"] == "S20")
        source, target = (np.asarray(common[k]) for k in ("train", "eval"))
        halves = StratifiedShuffleSplit(n_splits=5, test_size=.5, random_state=230331)
        for i, (a, b) in enumerate(halves.split(source, y[source]), 1):
            train_a, train_b = np.sort(source[a]), np.sort(source[b])
            independent = [half_report(SourceFit(x, features, y, t, target, 42, "outer"), x, features, y)
                           for t in (train_a, train_b)]
            np.savez_compressed(arrays_root / f"half_{i}.npz", train_a=train_a, train_b=train_b, eval=target,
                                **{f"{name}_{k}": v for k, d in zip(("a", "b"), independent) for name, v in d.items()})
            print(f"[N_HALVES] {i}/5 paired source partitions", flush=True)
        new_shard(arrays_root, "halves")
        status(True)
        print(f"[N_DONE] {monotonic()-started:.1f}s", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.parse_args()
    ensure_dependencies()
    with TemporaryDirectory(prefix="fdac-N-") as directory:
        work = Path(directory)
        ensure_torch(work / "torch")
        from c2net.context import prepare, upload_output
        from prepare_fdac_upload import ARCHIVE, RAW_ARCHIVE, extract

        context = prepare()
        root = Path(context.dataset_path).resolve()
        mount = root if root.name == DATASET else root / DATASET
        inputs = list(mount.rglob(RAW_ARCHIVE)) or list(mount.rglob(ARCHIVE))
        raw = mount
        if inputs:
            if len(inputs) != 1:
                raise ValueError("Expected one mounted ROI90 archive")
            raw = work / "raw"
            raw.mkdir()
            extract(inputs[0], raw)
        output = Path(context.output_path)
        output.mkdir(exist_ok=True, parents=True)
        try:
            run(raw, work / "work", output)
        finally:
            if (output / RESULT).is_file():
                upload_output()


if __name__ == "__main__":
    if os.environ.get("FDAC_N_CPU") == "1":
        main()
    else:
        env = dict(os.environ, FDAC_N_CPU="1", OPENBLAS_CORETYPE="Haswell",
                   OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONFAULTHANDLER="1")
        r = subprocess.run([sys.executable, "-u", __file__, *sys.argv[1:]], env=env, check=False)
        raise SystemExit(128-r.returncode if r.returncode < 0 else r.returncode)
