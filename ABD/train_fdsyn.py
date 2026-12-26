"""Train the upstream FDSyn-GNN backbone on REST-meta-MDD BOLD only."""

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
REVISION = "0e037a69fd478cc25b368fea17d0ec7fb89207a0"
UPSTREAM_REPO = "https://github.com/ZHChen-294/FDSyn-GNN.git"
UPSTREAM_FILES = {
    "model/FDSyn_GNN.py": "bb783167e7ac9db2eba55840a469c9b52862f1389652dfb70927148d9413cdbd",
    "util/bold.py": "3142bce33d808a0a3350456bb525b4579212a2aa8792f48935ceeb9edd387578",
}
PACK_NAME = "restmdd_aal116.npz"
ROI_COUNT = 116
WINDOW = 140


def fetch_upstream(source):
    subprocess.run(["git", "init", "--quiet", str(source)], check=True)
    subprocess.run(
        ["git", "-C", str(source), "fetch", "--depth=1", UPSTREAM_REPO, REVISION],
        check=True, timeout=90,
    )
    subprocess.run(
        ["git", "-C", str(source), "checkout", "--quiet", "--detach", "FETCH_HEAD"],
        check=True,
    )


def upstream_modules(source):
    modules = []
    for relative, expected in UPSTREAM_FILES.items():
        path = source / relative
        contents = path.read_bytes()
        if sha256(contents.replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Upstream file differs from {REVISION}: {relative}")
        spec = spec_from_file_location(f"fdsyn_upstream_{path.stem}", path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    model, bold = modules
    return model.FDSyn_GNN, bold.process_fc


def load_data(path):
    with np.load(path, allow_pickle=False) as pack:
        if set(pack.files) != {"bold", "offsets", "labels"}:
            raise ValueError("Expected a package containing only bold, offsets and labels")
        bold, offsets, labels = (pack[key] for key in ("bold", "offsets", "labels"))
    if bold.dtype != np.float32 or bold.ndim != 2 or bold.shape[1] != ROI_COUNT:
        raise ValueError("Expected float32 AAL116 BOLD with shape [total TR, 116]")
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or set(labels) != {0, 1}:
        raise ValueError("Expected binary integer diagnosis targets (HC=0, MDD=1)")
    if (offsets.shape != (len(labels) + 1,) or offsets.dtype != np.int64
            or offsets[0] != 0 or offsets[-1] != len(bold) or np.any(np.diff(offsets) < WINDOW)):
        raise ValueError("Invalid BOLD offsets or a series shorter than 140 TR")
    if not np.isfinite(bold).all():
        raise ValueError("BOLD must contain only finite values")
    return torch.from_numpy(bold), offsets, labels.astype(np.int64, copy=False)


class Windows(Dataset):
    def __init__(self, bold, offsets, labels, indices, *, training):
        self.bold, self.offsets, self.labels = bold, offsets, labels
        self.indices = indices
        self.training = training

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        start, stop = self.offsets[index:index + 2]
        slack = stop - start - WINDOW
        shift = torch.randint(slack + 1, ()).item() if self.training else slack // 2
        start += shift
        return self.bold[start:start + WINDOW], int(self.labels[index])


def logits(model, process_fc, bold):
    fc = process_fc(bold)
    # Keep self-loops for flat ROI windows where Pearson's diagonal is zero.
    fc.diagonal(dim1=1, dim2=2).fill_(1.0)
    return model(None, fc, bold)[0]


def metrics(labels, probabilities):
    predicted = probabilities >= 0.5
    return {
        "n": len(labels),
        "auroc": roc_auc_score(labels, probabilities),
        "accuracy": accuracy_score(labels, predicted),
        "balanced_accuracy": balanced_accuracy_score(labels, predicted),
        "f1_mdd": f1_score(labels, predicted, zero_division=0),
    }


def train_fold(model_class, process_fc, data, train_ids, test_ids, device, args, fold):
    torch.manual_seed(args.seed + fold)
    train = Windows(*data, train_ids, training=True)
    test = Windows(*data, test_ids, training=False)
    train_loader = DataLoader(
        train, batch_size=args.batch_size, shuffle=True,
        drop_last=len(train) % args.batch_size == 1,
    )
    test_loader = DataLoader(test, batch_size=args.batch_size)
    model = model_class(
        input_dim=ROI_COUNT, hidden_dim=128, num_classes=2,
        num_heads=2, num_layers=4, sparsity=30, dropout=0.1,
    ).to(device)
    counts = np.bincount(data[2][train_ids], minlength=2)
    weights = torch.as_tensor(1.0 / counts, dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights / weights.mean())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, epochs=args.epochs, steps_per_epoch=len(train_loader),
        pct_start=0.2, div_factor=10, final_div_factor=1000,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_train = 0
        for bold, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(logits(model, process_fc, bold.to(device)), labels.to(device))
            loss_value = loss.item()
            if not np.isfinite(loss_value):
                raise FloatingPointError(f"Nonfinite loss in fold {fold}, epoch {epoch}")
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss_value * len(labels)
            n_train += len(labels)
        print(f"Fold {fold}/5 | epoch {epoch}/{args.epochs} | loss {total_loss / n_train:.5f}", flush=True)

    model.eval()
    probabilities = []
    with torch.inference_mode():
        for bold, _ in test_loader:
            probability = logits(model, process_fc, bold.to(device)).softmax(dim=1)[:, 1]
            probabilities.append(probability.cpu().numpy())
    return model, np.concatenate(probabilities)


def run(args, data_path, output, model_class, process_fc):
    if args.smoke:
        args.epochs = 1
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The selected PyTorch environment has no usable NVIDIA CUDA device")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    data = load_data(data_path)
    labels = data[2]
    selected = np.arange(len(labels))
    if args.smoke and len(labels) > 40:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=40, random_state=args.seed)
        _, selected = next(splitter.split(selected, labels))
    targets = labels[selected]
    if np.bincount(targets, minlength=2).min() < 5:
        raise ValueError("Five-fold stratification requires at least five samples per class")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    output.mkdir(parents=True, exist_ok=False)
    print(f"Using {device} | {len(selected)} subjects | smoke={args.smoke}", flush=True)

    oof = np.full(len(selected), np.nan)
    results = []
    for fold, (train, test) in enumerate(folds.split(selected, targets), start=1):
        model, predictions = train_fold(
            model_class, process_fc, data, selected[train], selected[test], device, args, fold,
        )
        oof[test] = predictions
        fold_result = {"fold": fold, **metrics(targets[test], predictions)}
        print(json.dumps(fold_result), flush=True)
        results.append(fold_result)
        torch.save(model.state_dict(), output / f"fold_{fold}.pt")

    report = {
        "upstream_commit": REVISION,
        "task": "MDD vs HC",
        "model_inputs": ["AAL116 BOLD", "within-subject Pearson FC"],
        "protocol": "stratified subject-level five-fold OOF",
        "smoke": args.smoke,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "folds": results,
        "fold_mean_auroc": float(np.mean([row["auroc"] for row in results])),
        "pooled_oof": metrics(targets, oof),
    }
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--data", type=Path, help="Local path to the prepared NPZ")
    mode.add_argument("--openi-dataset", help="Dataset name selected in the OpenI task")
    parser.add_argument("--dataset-file", default=PACK_NAME, help="Relative path within the OpenI dataset")
    parser.add_argument("--output-dir", type=Path, help="Local run directory (must be new)")
    parser.add_argument("--upstream", type=Path, help="Directory holding the pinned upstream source")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Up to 40 subjects and one epoch per fold")
    args, unknown = parser.parse_known_args()
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("Use positive epochs and batch size >= 2")
    if args.data is not None:
        if unknown or args.output_dir is None:
            parser.error("Local mode requires --output-dir and accepts only documented arguments")
        upstream = upstream_modules(args.upstream or HERE / "upstream-fdsyn")
        run(args, args.data, args.output_dir, *upstream)
        return

    dataset_name = Path(args.openi_dataset)
    dataset_file = Path(args.dataset_file)
    if (args.output_dir is not None or len(dataset_name.parts) != 1
            or dataset_name.is_absolute() or ".." in dataset_name.parts
            or dataset_file.is_absolute() or ".." in dataset_file.parts):
        parser.error("OpenI mode requires a dataset name and a relative file path, with managed output")
    from c2net.context import prepare, upload_output

    context = prepare()
    data_path = Path(context.dataset_path) / dataset_name / dataset_file
    if not data_path.is_file():
        raise FileNotFoundError(f"Mounted dataset file not found: {data_path}")
    output = Path(context.output_path) / ("fdsyn_smoke" if args.smoke else "fdsyn_aal116")
    if args.upstream is not None:
        run(args, data_path, output, *upstream_modules(args.upstream))
    else:
        with TemporaryDirectory(prefix="fdsyn-upstream-") as temp_dir:
            source = Path(temp_dir)
            fetch_upstream(source)
            run(args, data_path, output, *upstream_modules(source))
    upload_output()


if __name__ == "__main__":
    main()
