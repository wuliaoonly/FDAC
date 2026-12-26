"""Matched LOSO classical and neural baselines for the frozen ROI90 cohort."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_fdsyn import logits as fdsyn_logits
from v40_features import spectral, vec
from v40_models import apply_cal, calibrate
from v45_models import lag

CLASSICAL = {
    "DenseFC_LR_Tuned": ("fc", "lr", (0.0003, 0.003, 0.03)),
    "DenseFC_Ridge_Tuned": ("fc", "ridge", (0.0003, 0.003, 0.03)),
    "DenseFC_LinearSVM": ("fc", "linear_svm", (0.0003, 0.003, 0.03)),
    "DenseFC_RBF_SVM": ("fc", "rbf_svm", (0.1, 1.0, 10.0)),
    "LogEuclidean_Tuned": ("log", "lr", (0.0003, 0.003, 0.03)),
    "TangentFC_LR": ("tangent", "lr", (0.0003, 0.003, 0.03)),
    "FullLagFC_LR": ("lag", "lr", (0.0003, 0.003, 0.03)),
    "SignedArea_LR": ("area", "lr", (0.0003, 0.003, 0.03)),
}
NEURAL = ("GIN", "GCN", "GraphSAGE_GNN", "TemporalTransformer", "FDSyn_GNN")
MODELS = (*CLASSICAL, *NEURAL)
NEURAL_LRS = (0.0003, 0.001)


def classical_data(name, m, bold, tr, va):
    ids = np.r_[tr, va]
    if name == "tangent":
        # Log-Euclidean reference, estimated exclusively on the current fit set.
        eigen, basis = np.linalg.eigh(m["Lmat"][tr].mean(axis=0))
        white = (basis * np.exp(-0.5 * eigen)) @ basis.T
        x = vec(spectral(white @ m["corr"][ids] @ white, "log"))
    elif name == "lag":
        x = lag(bold[ids]).reshape(len(ids), -1)
    elif name == "area":
        # Signed polygon area with the closing segment included.
        points = bold[ids]
        following = np.roll(points, -1, axis=2)
        cross = points @ following.transpose(0, 2, 1)
        x = vec((cross - cross.transpose(0, 2, 1)) / (2 * points.shape[2]), diag=False)
    else:
        x = m[name][ids]
    x = StandardScaler().fit(x[:len(tr)]).transform(x)
    return x[:len(tr)], x[len(tr):]


def classical_score(kind, regularization, a, y, b, seed):
    if kind == "ridge":
        estimator = RidgeClassifier(alpha=1 / regularization)
    elif kind == "linear_svm":
        estimator = LinearSVC(C=regularization, dual="auto", max_iter=10000, random_state=seed)
    elif kind == "rbf_svm":
        estimator = SVC(C=regularization, kernel="rbf", gamma="scale")
    else:
        estimator = LogisticRegression(C=regularization, solver="liblinear", max_iter=1000, random_state=seed)
    return estimator.fit(a, y).decision_function(b)


class GraphClassifier(nn.Module):
    """Subject FC rows as node features, with a symmetric absolute top-12 graph."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.input = nn.Linear(90, 64)
        layers = []
        for _ in range(3):
            if kind == "GIN":
                layer = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))
            else:
                layer = nn.Linear(128 if kind == "GraphSAGE_GNN" else 64, 64)
            layers.append(layer)
        self.layers = nn.ModuleList(layers)
        self.eps = nn.Parameter(torch.zeros(3)) if kind == "GIN" else None
        self.norms = nn.ModuleList(nn.LayerNorm(64) for _ in layers)
        self.head = nn.Linear(64, 2)
        self.dropout = nn.Dropout(0.1)

    def forward(self, fc):
        nodes = fc.shape[-1]
        eye = torch.eye(nodes, dtype=torch.bool, device=fc.device)
        indices = fc.abs().masked_fill(eye, -torch.inf).topk(12, dim=-1).indices
        mask = torch.zeros_like(fc, dtype=torch.bool).scatter_(2, indices, True)
        adjacency = (mask | mask.transpose(1, 2)).to(fc.dtype)
        if self.kind == "GCN":
            adjacency = adjacency + eye
            degree = adjacency.sum(-1).rsqrt()
            adjacency = degree.unsqueeze(-1) * adjacency * degree.unsqueeze(1)
        elif self.kind == "GraphSAGE_GNN":
            adjacency = adjacency / adjacency.sum(-1, keepdim=True)
        x = self.input(fc)
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            neighbor = adjacency @ x
            if self.kind == "GIN":
                neighbor = neighbor + (1 + self.eps[i]) * x
            elif self.kind == "GraphSAGE_GNN":
                neighbor = torch.cat((x, neighbor), dim=-1)
            x = self.dropout(torch.nn.functional.gelu(norm(layer(neighbor))))
        return self.head(x.mean(dim=1))


class TemporalTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(90, 64)
        self.position = nn.Parameter(torch.zeros(1, 140, 64))
        layer = nn.TransformerEncoderLayer(64, 4, 128, 0.1, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(64, 2)

    def forward(self, bold):
        x = self.input(bold.transpose(1, 2)) + self.position
        return self.head(self.encoder(x).mean(dim=1))


def neural_score(name, lr, features, y, tr, va, *, device, epochs, seed, upstream):
    torch.manual_seed(seed)
    if name == "FDSyn_GNN":
        model_type, process_fc = upstream
        model = model_type(
            input_dim=90, hidden_dim=128, num_classes=2,
            num_heads=2, num_layers=4, sparsity=30, dropout=0.1,
        )
        batch_size = 4

        def predict(x):
            return fdsyn_logits(model, process_fc, x.transpose(1, 2).contiguous())
    else:
        model = TemporalTransformer() if name == "TemporalTransformer" else GraphClassifier(name)
        batch_size = 32
        predict = model

    model.to(device)
    training = TensorDataset(torch.from_numpy(features[tr]), torch.from_numpy(y[tr]))
    loader = DataLoader(
        training, batch_size=batch_size, shuffle=True,
        drop_last=name == "FDSyn_GNN" and len(tr) % batch_size == 1,
        generator=torch.Generator().manual_seed(seed),
    )
    weights = 1.0 / np.bincount(y[tr], minlength=2)
    criterion = nn.CrossEntropyLoss(
        weight=torch.as_tensor(weights / weights.mean(), dtype=torch.float32, device=device),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr / 10)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(loader),
        pct_start=0.2, div_factor=10, final_div_factor=1000,
    )
    for _ in range(epochs):
        model.train()
        for data, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(predict(data.to(device)), target.to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss for {name}")
    model.eval()
    with torch.inference_mode():
        outputs = []
        for ids in np.array_split(va, (len(va) + batch_size - 1) // batch_size):
            scores = predict(torch.from_numpy(features[ids]).to(device))
            outputs.append((scores[:, 1] - scores[:, 0]).cpu().numpy())
    z = np.concatenate(outputs)
    if not np.isfinite(z).all():
        raise FloatingPointError(f"Nonfinite predictions for {name}")
    return z


def matched_baseline(name, m, bold, y, tr, va, splits, *, device, epochs, seed, upstream):
    if name in CLASSICAL:
        feature, kind, grid = CLASSICAL[name]

        def evaluate(a, b, candidates):
            x, t = classical_data(feature, m, bold, a, b)
            return [classical_score(kind, hp, x, y[a], t, seed) for hp in candidates]
    else:
        grid = NEURAL_LRS
        features = bold if name in ("TemporalTransformer", "FDSyn_GNN") else m["Fmat"]

        def evaluate(a, b, candidates):
            return [
                neural_score(name, hp, features, y, a, b,
                             device=device, epochs=epochs, seed=seed, upstream=upstream)
                for hp in candidates
            ]

    fold_scores = [evaluate(a, b, grid) for a, b in splits]
    validation = [y[b] for _, b in splits]
    aucs = [
        [float(roc_auc_score(target, fold[i])) for target, fold in zip(validation, fold_scores)]
        for i in range(len(grid))
    ]
    chosen = int(np.argmax(np.mean(aucs, axis=1)))
    z_cal = np.concatenate([fold[chosen] for fold in fold_scores])
    cal = calibrate(z_cal, np.concatenate(validation))
    z, = evaluate(tr, va, (grid[chosen],))
    return z, apply_cal(z, cal), {
        "grid": list(grid), "inner_auroc": aucs, "chosen": grid[chosen],
        "hp": "C_or_inverse_alpha" if name in CLASSICAL else "max_lr",
        "calibration": cal.tolist(), "model_input_uses_site": False,
    }
