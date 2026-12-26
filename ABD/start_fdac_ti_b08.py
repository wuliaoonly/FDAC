"""Run the matched official FDSyn-GNN and Batch B08 interventions on frozen STRICT22."""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

from start_fdac_mg_recovery import BOLD_SHA, DATASET, LABEL_SHA, MANIFEST_SHA, PLAN_SHA, ensure_dependencies

HERE = Path(__file__).resolve().parent
RESULT = "fdac_ti_b08_strict22_results.zip"


class TimeBudgetReached(RuntimeError):
    pass


def bundled_name(relative):
    return f'fdac_b08_upstream_{Path(relative).name}'


def prior_selection(archive, plan, new_contract):
    from train_fdsyn import REVISION

    old = json.loads(archive.read("contracts/run_contract.json"))
    keys = ("cohort_bold", "cohort_labels", "manifest", "neural_epochs", "neural_max_lr", "sources")
    if (old["fixture"] or old["upstream_commit"] != REVISION or
            any(old[key] != new_contract[key] for key in keys)):
        raise ValueError("Prior FDSyn-GNN model uses a different source or cohort contract")
    prior_plan = [{k: v for k, v in job.items() if k != 'models'}
                  for job in json.loads(archive.read("contracts/plan.json")) if job['scope'] == 'STRICT']
    if prior_plan != plan:
        raise ValueError("Prior FDSyn-GNN LOSO plan differs")
    files = set(archive.namelist())
    cached = {}
    for job in plan:
        folder = f"jobs/{job['tag']}/FDSyn_GNN"
        if f"{folder}/DONE.json" in files:
            audit = json.loads(archive.read(f"{folder}/DONE.json"))
            if sha256(archive.read(f"{folder}/predictions.csv")).hexdigest() != audit["prediction_sha"]:
                raise ValueError("Prior FDSyn-GNN prediction checksum differs")
            if audit["selection"]["model_input_uses_site"]:
                raise ValueError("Prior FDSyn-GNN used site information")
            cached[job['tag']] = audit['selection']
    return cached


def run(args, raw, root, archive):
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import roc_auc_score
    from threadpoolctl import threadpool_limits

    from fdac_ti_b08 import (BATCH_SIZE, EPOCHS, MODEL, NEURAL_LRS, PERMUTATIONS, PERMUTATION_SEED,
                             Study, outer_fit, verify_batched_kernel)
    from run_fdac import load_protocol, write_job
    from train_fdsyn import REVISION, UPSTREAM_FILES, fetch_upstream, upstream_modules
    from v41_runner import Config, DEV, FULL, arrsha, jw, load, restore
    from v42_runner import pack
    from v45_run import completed
    from v46_run import plan_for

    torch.set_num_threads(args.threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError("No CUDA/ROCm device is visible to PyTorch")
    root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, threadpool_limits(limits=args.threads):
        if args.resume:
            restore(root, args.resume)
        upstream_dir = args.upstream or HERE / 'upstream-fdsyn'
        if not upstream_dir.is_dir():
            upstream_dir = Path(stack.enter_context(TemporaryDirectory(prefix='upstream-', dir=root)))
            bundled = {relative: HERE / bundled_name(relative) for relative in UPSTREAM_FILES}
            if all(path.is_file() for path in bundled.values()):
                for relative, path in bundled.items():
                    destination = upstream_dir / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(path.read_bytes())
            else:
                fetch_upstream(upstream_dir)
        upstream = upstream_modules(upstream_dir)
        check = {}
        _, original_sources = load_protocol()
        x, y, manifest, site, dev, full = load(Config(input_root=str(raw), threads=args.threads), root)
        csv = manifest.to_csv(index=False, lineterminator='\n').encode()
        if (arrsha(x), arrsha(y), sha256(csv).hexdigest()) != (BOLD_SHA, LABEL_SHA, MANIFEST_SHA):
            raise ValueError('Input differs from frozen STRICT22')
        plan = [{k: v for k, v in job.items() if k != 'models'}
                for job in plan_for({'groups': ['STRICT'], 'targets': FULL}, site, dev, full)]
        if sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() != PLAN_SHA:
            raise ValueError('Outer plan differs from frozen STRICT22')
        study = Study(x, upstream, args.device, args.kernel)
        if args.kernel == 'batched':
            ids = torch.as_tensor(plan[0]['train'][:BATCH_SIZE], device=args.device)
            check = {'synthetic': verify_batched_kernel(upstream, args.device),
                     'frozen_source': verify_batched_kernel(upstream, args.device, study.bold[ids])}
        print('[B08_KERNEL]', json.dumps(check), flush=True)
        if args.benchmark:
            ids = np.asarray(plan[0]['train'])
            study.fit(ids, y[ids], NEURAL_LRS[-1], plan[0]['seed'], EPOCHS, 'benchmark', args.benchmark)
            return

        source_dir = root / 'source_code'
        source_dir.mkdir(exist_ok=True)
        sources = {}
        for name in ('fdac_ti_b08.py', Path(__file__).name):
            data = (HERE / name).read_bytes()
            sources[name] = sha256(data).hexdigest()
            (source_dir / name).write_bytes(data)
        for relative in UPSTREAM_FILES:
            name = bundled_name(relative)
            data = (upstream_dir / relative).read_bytes().replace(b'\r\n', b'\n')
            sources[name] = sha256(data).hexdigest()
            (source_dir / name).write_bytes(data)
        prior_id = None
        if args.prior:
            with args.prior.open('rb') as f:
                prior_id = file_digest(f, 'sha256').hexdigest()
        contract = {
            'mode': 'STRICT22', 'fixture': False, 'model': MODEL, 'subjects': len(full), 'seed': 42,
            'cohort_bold': BOLD_SHA, 'cohort_labels': LABEL_SHA, 'manifest': MANIFEST_SHA, 'plan': PLAN_SHA,
            'device': args.device, 'gpu': torch.cuda.get_device_name(0) if args.device == 'cuda' else None,
            'torch': str(torch.__version__), 'kernel': args.kernel, 'classes': ['HC', 'MDD'],
            'versions': {p: version(p) for p in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'einops')},
            'sources': original_sources, 'new_sources': sources, 'upstream_commit': REVISION,
            'upstream_files': UPSTREAM_FILES, 'neural_epochs': EPOCHS, 'neural_max_lr': list(NEURAL_LRS),
            'batch_size': BATCH_SIZE, 'inner_folds': 2, 'site_supervision': False,
            'posthoc': {'permutation_seed': PERMUTATION_SEED, 'draws': PERMUTATIONS,
                        'scores_per_draw': 2, 'paired_frame_indices': 'i and T-1-i', 'fixed_subject_fc': True},
            'reused_source_calibration_zip_sha': prior_id,
        }
        path = root / 'contracts' / 'b08_contract.json'
        if path.exists() and json.loads(path.read_text(encoding='utf-8')) != contract:
            raise ValueError('B08 resume contract differs')
        priors = (prior_selection(stack.enter_context(ZipFile(args.prior)), plan, contract) if args.prior else {})
        (root / 'contracts' / 'manifest.csv').write_bytes(csv)
        jw(root / 'contracts' / 'plan.json', plan)
        jw(path, contract)
        report = root / 'reports'
        report.mkdir(exist_ok=True)
        jw(report / 'kernel_validation.json', check)

        def save():
            rows = []
            for job in plan:
                if not completed(root, job, MODEL):
                    continue
                folder = root / 'jobs' / job['tag'] / MODEL
                audit = json.loads((folder / 'DONE.json').read_text(encoding='utf-8'))
                data = (folder / 'interventions.csv').read_bytes()
                if sha256(data).hexdigest() != audit['selection']['components_sha256']:
                    raise ValueError('B08 intervention checksum differs')
                components = pd.read_csv(folder / 'interventions.csv')
                if components.subject_index.tolist() != job['eval']:
                    raise ValueError('B08 result subject indices differ')
                rows.append({'site': job['site'], 'subset': 'DEV8' if job['site'] in DEV else 'Expanded14',
                             'n': len(components), 'seconds': audit['seconds'],
                             **{f'auc_{key}': roc_auc_score(y[job['eval']], components[key])
                                for key in ('original', 'reverse', 'unordered', 'even', 'odd')},
                             'mean_abs_even': components.even.abs().mean(),
                             'mean_abs_odd': components.odd.abs().mean(),
                             'mean_unordered_mc_se': components.unordered_mc_se.mean()})
            pd.DataFrame(rows).to_csv(report / 'fold_metrics.csv', index=False)
            jw(report / 'STATUS.json', {'fixture': False, 'complete': len(rows) == len(plan),
                                       'completed': len(rows), 'expected': len(plan),
                                       'sites': [row['site'] for row in rows], 'n_subjects': len(full)})
            pack(root, archive)
            return len(rows)

        durations = []
        stage_start = None

        def before_fit(name):
            nonlocal stage_start
            stage_start = monotonic()
            estimate = 1.3 * float(np.median(durations)) if durations else 8 * 60
            if args.deadline and stage_start + estimate > args.deadline:
                raise TimeBudgetReached(name)

        def save_inner(name):
            durations.append(monotonic() - stage_start)
            count = save()
            print(f"[B08_INNER_SAVED] {count}/{len(plan)} outer folds; {name}", flush=True)

        save()
        selected = [job for job in plan if args.sites is None or job['site'] in args.sites]
        selected.sort(key=lambda job: (job['site'] not in DEV, job['fold']))
        for job in selected:
            if not completed(root, job, MODEL):
                start = monotonic()
                folder = root / 'jobs' / job['tag'] / MODEL
                try:
                    z, p, parts, audit = outer_fit(study, y, job, folder, prior=priors.get(job['tag']),
                                                   checkpoint_saved=save_inner, before_fit=before_fit)
                except TimeBudgetReached as exc:
                    print(f"[B08_TIME_BUDGET] checkpoint current; next fit {exc}", flush=True)
                    break
                durations.append(monotonic() - stage_start)
                folder.mkdir(parents=True, exist_ok=True)
                data = folder / 'interventions.csv'
                pd.DataFrame({'subject_index': job['eval'], **parts}).to_csv(data, index=False)
                audit['components_sha256'] = sha256(data.read_bytes()).hexdigest()
                write_job(root, job, MODEL, manifest, y, site, z, p, monotonic()-start, audit)
                print(f"[B08_SAVED] {save()}/{len(plan)} {job['site']}", flush=True)


def main():
    started = monotonic()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--openi', action='store_true')
    parser.add_argument('--platform', choices=('local', 'openi'), default='local')
    parser.add_argument('--raw', type=Path, default=HERE / 'private_data' / 'fdac_rest_mdd_roi90.zip')
    parser.add_argument('--output', type=Path, default=HERE / 'runs' / 'fdac-ti-b' / 'b08' / 'strict22')
    parser.add_argument('--upstream', type=Path)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--kernel', choices=('upstream', 'batched'), default='upstream')
    parser.add_argument('--sites', nargs='+')
    parser.add_argument('--prior', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--threads', default=4, type=int)
    parser.add_argument('--benchmark', type=int, default=0)
    parser.add_argument('--max-minutes', type=float, default=0.,
                        help='Export after the last fit estimated to finish within this time; zero disables.')
    args = parser.parse_args()
    if args.threads < 1 or args.benchmark < 0 or not 0 <= args.max_minutes < float('inf'):
        parser.error('threads must be positive and benchmark and max-minutes must be nonnegative')
    args.deadline = started + 60 * args.max_minutes if args.max_minutes else None
    args.openi = args.openi or args.platform == 'openi'
    if args.sites:
        args.sites = [site for group in args.sites for site in group.split(',')]
    if args.openi:
        ensure_dependencies()
    from prepare_fdac_upload import ARCHIVE, RAW_ARCHIVE, extract
    from v41_runner import FULL

    if args.sites and not set(args.sites) <= set(FULL):
        parser.error('unknown STRICT22 target')
    if args.openi:
        from c2net.context import prepare, upload_output
        context = prepare()
        dataset = Path(context.dataset_path)
        mount = dataset if dataset.name == DATASET else dataset / DATASET
        candidates = list(mount.rglob(RAW_ARCHIVE)) or list(mount.rglob(ARCHIVE))
        args.raw = candidates[0] if len(candidates) == 1 else mount
        args.output = Path(context.output_path)
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / RESULT
    with TemporaryDirectory(prefix='input-', dir=args.output) as temp_dir:
        raw = args.raw
        if raw.is_file():
            raw = Path(temp_dir) / 'bold'
            raw.mkdir()
            extract(args.raw, raw)
        try:
            run(args, raw, args.output / 'work', archive)
        finally:
            if args.openi and archive.exists():
                upload_output()


if __name__ == '__main__':
    if os.environ.get('FDAC_B08_WORKER') == '1':
        main()
    else:
        env = dict(os.environ, FDAC_B08_WORKER='1', OPENBLAS_CORETYPE='Haswell',
                   OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONFAULTHANDLER='1')
        child = subprocess.run([sys.executable, '-u', __file__, *sys.argv[1:]], env=env, check=False)
        raise SystemExit(128-child.returncode if child.returncode < 0 else child.returncode)
