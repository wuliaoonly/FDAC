"""Evaluate trace- and spectrum-matched directional priors on frozen STRICT22."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from start_fdac_mg_recovery import BOLD_SHA, DATASET, LABEL_SHA, MANIFEST_SHA, PLAN_SHA

HERE = Path(__file__).resolve().parent
RESULT = "fdac_prior_specificity_strict22.zip"


def run(raw, work, wanted, extras=False, resume=None):
    from threadpoolctl import threadpool_limits

    from fdac_prior_specificity import NAMES, SEEDS, predict_job
    from fdac_v50 import prepare_features
    from run_fdac import load_protocol, write_job
    from v41_runner import Config,FULL,arrsha,jw,load,restore
    from v42_runner import pack
    from v45_run import completed
    from v46_run import plan_for

    with threadpool_limits(4):
        restore(work,resume)
        _, old = load_protocol()
        x,y,manifest,sites,dev,full = load(Config(input_root=str(raw),threads=4),work)
        csv = manifest.to_csv(index=False,lineterminator="\n").encode()
        if (arrsha(x),arrsha(y),sha256(csv).hexdigest())!=(BOLD_SHA,LABEL_SHA,MANIFEST_SHA):
            raise ValueError("Cohort differs from frozen STRICT22")
        plan = [{k:v for k,v in j.items() if k!="models"}
                for j in plan_for({"groups":["STRICT"],"targets":FULL},sites,dev,full)]
        if sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()!=PLAN_SHA:
            raise ValueError("Outer plan differs from frozen STRICT22")
        (work/"contracts/manifest.csv").write_bytes(csv)
        jw(work/"contracts/plan.json",plan)
        desc = {"scope":"STRICT22","fixture":False,"cohort_bold":BOLD_SHA,"cohort_labels":LABEL_SHA,
                "manifest":MANIFEST_SHA,"plan":PLAN_SHA,"sources":old,"model_ids":NAMES,
                "random_seeds":SEEDS,"coordinate":"source-standardized 4005 Norm lag edges",
                "isotropic":"covariance trace divided by edge count",
                "random":"exact orthogonal signed edge permutations of prior input",
                "site_inputs":False,"demographics":False,"weight_and_probe":extras}
        code = work/"source_code"
        code.mkdir(exist_ok=True)
        hashes = {}
        included = [Path(__file__).name,"fdac_prior_specificity.py","fdac_supplement_c.py","fdac_v50.py"]
        if extras:
            included.extend(("fdac_weight_sensitivity.py","fdac_representation_probe.py"))
        for name in included:
            file = (HERE/name).read_bytes()
            hashes[name] = sha256(file).hexdigest()
        contract = work/"contracts/prior_contract.json"
        expected_contract = json.loads(json.dumps(desc|{"source_hashes":hashes}))
        if resume is not None:
            if json.loads(contract.read_text(encoding="utf-8")) != expected_contract:
                raise ValueError("Prior checkpoint differs from the frozen experiment contract")
            for name,digest in hashes.items():
                if sha256((code/name).read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Prior checkpoint source checksum mismatch: {name}")
        else:
            for name in hashes:
                (code/name).write_bytes((HERE/name).read_bytes())
            jw(contract,expected_contract)
        report = work/"reports"
        report.mkdir(exist_ok=True)
        if extras:
            from fdac_representation_probe import probe_readouts
            from fdac_weight_sensitivity import GRID, predict_weights

        prior_pending = [j for j in plan if not all(completed(work,j,name) for name in NAMES)]
        weight_pending = [j for j in plan if not all(completed(work,j,name) for name in GRID)] if extras else []
        probe_path = report/"probes.json"
        run_probes = extras and not probe_path.is_file()
        if not prior_pending and not weight_pending and not run_probes:
            if resume != wanted:
                pack(work,wanted)
            print("[PRIOR_COMPLETE] All requested outputs already exist",flush=True)
            return
        features = prepare_features(x)
        print(f"[PRIOR_READY] {len(y)} participants",flush=True)
        for n,j in enumerate(prior_pending,len(plan)-len(prior_pending)+1):
            start = monotonic()
            result = predict_job(x,features,y,j)
            duration = monotonic()-start
            for m,(raw_score,p,fit) in result.items():
                write_job(work,j,m,manifest,y,sites,raw_score,p,duration,fit)
            jw(report/"STATUS.json",{"completed":n*len(NAMES),"expected":len(plan)*len(NAMES),
                                    "fixture":False,"complete":n==len(plan)})
            pack(work,wanted)
            print(f"[PRIOR_SAVED] {n}/{len(plan)} {j['site']} {duration:.1f}s",flush=True)
        for n,j in enumerate(weight_pending,len(plan)-len(weight_pending)+1):
            start = monotonic()
            result = predict_weights(x,features,y,j)
            for m,(raw_score,p,fit) in result.items():
                write_job(work,j,m,manifest,y,sites,raw_score,p,monotonic()-start,fit)
            jw(report/"WEIGHT_STATUS.json",{"completed":n*len(result),"expected":len(plan)*len(result)})
            pack(work,wanted)
            print(f"[WEIGHT_SAVED] {n}/{len(plan)} {j['site']}",flush=True)
        if run_probes:
            fixed = next(j for j in plan if j["site"]=="S20")
            probe,split = probe_readouts(x,features,y,sites,fixed)
            jw(probe_path,{"metrics":probe,"splits":split,"site_used_only_by_probe":True})
            pack(work,wanted)
            print("[PROBE_SAVED] fixed S20 split",flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--resume",type=Path)
    p.add_argument("--extras",nargs="?",const="yes",choices=("yes","no"),default="no")
    a=p.parse_args()
    extras=a.extras=="yes"
    if a.raw is not None:
        if a.output is None or not a.output.resolve().is_relative_to(HERE/"runs"):
            p.error("Local output must be under ABD/runs")
        a.output.mkdir(exist_ok=True,parents=True)
        wanted = a.output/RESULT
        resume = a.resume.resolve() if a.resume else None
        if wanted.exists() and wanted.resolve()!=resume:
            p.error("Use --resume with this archive or a separate output directory")
        with TemporaryDirectory(prefix="fdac-prior-",dir=a.output) as temp:
            run(a.raw,Path(temp)/"work",wanted.resolve(),extras,resume)
        return
    if a.resume is not None:
        p.error("--resume requires a local --raw path")
    from start_fdac_mg_recovery import ensure_dependencies,ensure_torch

    ensure_dependencies()
    with TemporaryDirectory(prefix="fdac-prior-") as temp:
        root=Path(temp)
        ensure_torch(root/"torch")
        from c2net.context import prepare,upload_output
        from prepare_fdac_upload import ARCHIVE,RAW_ARCHIVE,extract

        context=prepare()
        mount=Path(context.dataset_path)
        if mount.name!=DATASET:
            mount=mount/DATASET
        archives=list(mount.rglob(RAW_ARCHIVE)) or list(mount.rglob(ARCHIVE))
        raw=mount
        if archives:
            if len(archives)!=1:
                raise ValueError("Unexpected mounted BOLD packets")
            raw=root/"raw"
            raw.mkdir()
            extract(archives[0],raw)
        out=Path(context.output_path)/RESULT
        try:
            run(raw,root/"work",out,extras)
        finally:
            if out.exists():
                upload_output()


if __name__=="__main__":
    os.environ.setdefault("OPENBLAS_CORETYPE","Haswell")
    main()
