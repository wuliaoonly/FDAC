"""Matched upstream FDSyn-GNN with source calibration and post-hoc time interventions."""
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fdac_baselines import NEURAL_LRS
from train_fdsyn import logits as official_logits
from v40_models import apply_cal, calibrate
from v46_models import strict_splits

MODEL = "B08"
BATCH_SIZE = 4
EPOCHS = 30
PERMUTATIONS = 8
PERMUTATION_SEED = 50808


def make_model(model_type, seed, device):
    torch.manual_seed(seed)
    return model_type(input_dim=90, hidden_dim=128, num_classes=2, num_heads=2,
                      num_layers=4, sparsity=30, dropout=.1).to(device)


@torch.no_grad()
def static_graph(bold, process_fc, sparsity):
    fc = process_fc(bold)
    fc.diagonal(dim1=1, dim2=2).fill_(1.)
    values = fc.detach().cpu().numpy()
    cut = np.percentile(values.reshape(len(values), -1), 100 - sparsity, axis=1)
    # NumPy scalar comparison in the original forward casts its percentile to the FC dtype.
    mask = fc > torch.as_tensor(cut, dtype=fc.dtype, device=fc.device)[:, None, None]
    return fc, mask


def batch_logits(model, bold, fc, mask):
    """Compute each diagonal attention block directly with the unchanged upstream weights."""
    b, n, _ = fc.shape
    h = model.initial_linear(torch.cat([fc, model.time_series_encoder(bold)], dim=-1))
    logits = 0.
    for layer, readout, head in zip(model.gnn_layers, model.readout_modules, model.linear_layers):
        shape = (b, n, layer.num_heads, layer.head_dim)
        q = layer.q_proj(h).reshape(shape).transpose(1, 2)
        k = layer.k_proj(h).reshape(shape).transpose(1, 2)
        v = layer.v_proj(h).reshape(shape).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / (layer.head_dim ** .5)
        scores = scores.masked_fill(~mask[:, None], -torch.inf)
        out = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(b, n, -1)
        out = layer.out_proj(out) + layer.epsilon * h
        h = layer.mlp(out.reshape(b * n, -1)).reshape(b, n, -1)
        pooled, _ = readout(h, node_axis=1)
        logits = logits + model.dropout(head(pooled))
    return logits


def verify_batched_kernel(upstream, device, source_bold=None):
    model_type, process_fc = upstream
    a = make_model(model_type, 302, device)
    b = make_model(model_type, 302, device)
    bold = (torch.randn(BATCH_SIZE, 140, 90, device=device) if source_bold is None else source_bold)
    target = torch.tensor([0, 1, 0, 1], device=device)
    fc, mask = static_graph(bold, process_fc, 30)
    bsize, n, _ = fc.shape
    expected = a._collate_adjacency(fc, 30).to_dense().bool()
    actual = torch.block_diag(*[item for item in mask]).reshape(bsize*n, bsize*n)
    if not torch.equal(expected, actual):
        raise AssertionError("Batched kernel changed the upstream graph")
    torch.manual_seed(303)
    ref = official_logits(a, process_fc, bold)
    nn.functional.cross_entropy(ref, target).backward()
    torch.manual_seed(303)
    batched = batch_logits(b, bold, fc, mask)
    nn.functional.cross_entropy(batched, target).backward()
    torch.testing.assert_close(batched, ref, rtol=3e-4, atol=3e-5)
    max_gradient_error = 0.
    for param_a, param_b in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(param_a.grad, param_b.grad, rtol=3e-3, atol=3e-4)
        max_gradient_error = max(max_gradient_error, (param_a.grad-param_b.grad).abs().max().item())
    a.eval()
    b.eval()
    with torch.inference_mode():
        ea = official_logits(a, process_fc, bold)
        eb = batch_logits(b, bold, fc, mask)
        torch.testing.assert_close(eb, ea, rtol=3e-4, atol=3e-5)
    return {"mask_exact": True, "train_logits_max_abs": (ref-batched).abs().max().item(),
            "eval_logits_max_abs": (ea-eb).abs().max().item(), "gradient_max_abs": max_gradient_error}


class Study:
    def __init__(self, raw, upstream, device, kernel):
        self.model_type, self.process_fc = upstream
        self.device = torch.device(device)
        self.kernel = kernel
        raw = np.ascontiguousarray(raw.transpose(0, 2, 1), dtype=np.float32)
        self.bold = torch.from_numpy(raw).to(device)
        if kernel == "batched":
            # Subject-wise invariant quantities. Small chunks preserve the upstream FC kernel shape.
            graphs = [static_graph(x, self.process_fc, 30) for x in self.bold.split(BATCH_SIZE)]
            self.fc = torch.cat([fc for fc, _ in graphs])
            self.mask = torch.cat([mask for _, mask in graphs])

    def predict(self, model, ids, bold=None):
        bold = self.bold[ids] if bold is None else bold
        if self.kernel == "upstream":
            return official_logits(model, self.process_fc, bold)
        return batch_logits(model, bold, self.fc[ids], self.mask[ids])

    def fit(self, fit_ids, y_fit, lr, seed, epochs, name, benchmark_steps=0):
        if len(fit_ids) != len(y_fit) or set(y_fit) != {0, 1}:
            raise ValueError("Each fit must receive exactly the source indices and their labels")
        model = make_model(self.model_type, seed, self.device)
        loader = DataLoader(
            TensorDataset(torch.as_tensor(fit_ids), torch.as_tensor(y_fit)),
            batch_size=BATCH_SIZE, shuffle=True, drop_last=len(fit_ids) % BATCH_SIZE == 1,
            generator=torch.Generator().manual_seed(seed),
        )
        weights = 1. / np.bincount(y_fit, minlength=2)
        loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(weights / weights.mean(), dtype=torch.float32,
                                                               device=self.device))
        optimizer = torch.optim.Adam(model.parameters(), lr=lr / 10)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, epochs=epochs,
                                                      steps_per_epoch=len(loader), pct_start=.2,
                                                      div_factor=10, final_div_factor=1000)
        start = monotonic()
        steps = 0
        for epoch in range(1, epochs + 1):
            model.train()
            for ids, y in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(self.predict(model, ids.to(self.device)), y.to(self.device))
                loss.backward()
                optimizer.step()
                schedule.step()
                steps += 1
                if benchmark_steps and steps == benchmark_steps:
                    if self.device.type == 'cuda':
                        torch.cuda.synchronize()
                    print(f"[B08_BENCH] {self.kernel} {self.device} {steps} steps {monotonic()-start:.4f}s", flush=True)
                    return model
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite FDSyn-GNN loss")
            if epoch in (1, epochs) or epoch % 5 == 0:
                print(f"[B08_EPOCH] {name} {epoch}/{epochs} {steps} updates {monotonic()-start:.1f}s", flush=True)
        return model

    @torch.inference_mode()
    def scores(self, model, evaluate):
        model.eval()
        z = []
        for ids in np.array_split(evaluate, (len(evaluate) + BATCH_SIZE - 1) // BATCH_SIZE):
            scores = self.predict(model, torch.as_tensor(ids, device=self.device))
            z.append((scores[:, 1] - scores[:, 0]).cpu().numpy())
        return np.concatenate(z).astype(np.float64)

    @torch.inference_mode()
    def interventions(self, model, target):
        model.eval()
        result = []
        n_frames = self.bold.shape[1]
        for ids in np.array_split(target, (len(target) + BATCH_SIZE - 1) // BATCH_SIZE):
            positions = torch.as_tensor(ids, device=self.device)
            bold = self.bold[positions]
            if self.kernel == "upstream":
                fc = self.process_fc(bold)
                fc.diagonal(dim1=1, dim2=2).fill_(1.0)

            def score(values):
                # FC is order-invariant. Keep its numeric value and thresholded edge set fixed
                # when comparing time perturbations so that tie-roundoff cannot rewire the graph.
                block = (self.predict(model, positions, values) if self.kernel == "batched"
                         else model(None, fc, values)[0])
                return (block[:, 1] - block[:, 0]).cpu().numpy().astype(np.float64)

            original, reverse = score(bold), score(bold.flip(1))
            permutations = [np.random.default_rng(np.random.SeedSequence([PERMUTATION_SEED, int(i)]))
                            for i in ids]
            shuffled = []
            for _ in range(PERMUTATIONS):
                order = np.stack([rng.permutation(n_frames) for rng in permutations])
                index = torch.as_tensor(order, dtype=torch.long, device=self.device)
                # Complementing frame indices interchanges the two draws when the input
                # is reversed, so the finite Monte Carlo reference itself is reversal-even.
                complement = n_frames - 1 - index
                shuffled.extend(score(bold.gather(1, order[:, :, None].expand_as(bold)))
                                for order in (index, complement))
            result.append(np.stack([original, reverse, *shuffled], axis=1))
        scores = np.concatenate(result)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite FDSyn-GNN intervention scores")
        a, r = scores[:, 0], scores[:, 1]
        shuffle = scores[:, 2:]
        even_pair = .5 * (shuffle[:, 0::2] + shuffle[:, 1::2])
        unordered = even_pair.mean(1)
        return {"original": a, "reverse": r, "unordered": unordered,
                "even": .5 * (a + r) - unordered, "odd": .5 * (a - r),
                "unordered_mc_se": even_pair.std(1, ddof=1) / np.sqrt(PERMUTATIONS),
                **{f"perm{i + 1:02d}_{direction}": shuffle[:, 2*i + d]
                   for i in range(PERMUTATIONS) for d, direction in enumerate(("forward", "complement"))}}


def outer_fit(study, y, job, inner_root, *, prior=None, checkpoint_saved=None, before_fit=None):
    train, target = (np.asarray(job[key], dtype=np.int64) for key in ("train", "eval"))
    if np.intersect1d(train, target).size:
        raise ValueError("FDSyn outer train and target indices overlap")
    splits = strict_splits(train, y, job['seed'], 2)
    inner = [{"train": fit.tolist(), "eval": validation.tolist()} for fit, validation in splits]
    if prior:
        if prior['inner_splits'] != inner or prior['grid'] != list(NEURAL_LRS):
            raise ValueError("Incompatible upstream inner validation checkpoint")
        chosen_lr, cal, aucs = prior['chosen'], prior['calibration'], prior['inner_auroc']
    else:
        inner_root.mkdir(parents=True, exist_ok=True)
        validation = []
        for fold, (fit, heldout) in enumerate(splits):
            row = []
            for lr in NEURAL_LRS:
                name = f"{job['site']} inner {fold + 1} lr {lr}"
                cache = inner_root / f"inner-{fold + 1}-lr-{lr}.json"
                key = sha256(json.dumps(inner[fold], sort_keys=True).encode()).hexdigest()
                if cache.is_file():
                    checkpoint = json.loads(cache.read_text(encoding="utf-8"))
                    if checkpoint['split_sha'] != key:
                        raise ValueError(f"Source fold differs from {cache}")
                    z = np.asarray(checkpoint['score'], dtype=np.float64)
                else:
                    if before_fit:
                        before_fit(name)
                    model = study.fit(fit, y[fit], lr, job['seed'], EPOCHS, name)
                    z = study.scores(model, heldout)
                    if not np.isfinite(z).all():
                        raise FloatingPointError(f"Nonfinite source score for {name}")
                    temporary = cache.with_suffix('.tmp')
                    temporary.write_text(json.dumps({"split_sha": key, "score": z.tolist()}, allow_nan=False),
                                         encoding="utf-8")
                    temporary.replace(cache)
                    if checkpoint_saved:
                        checkpoint_saved(name)
                if z.shape != heldout.shape or not np.isfinite(z).all():
                    raise ValueError(f"Invalid checkpoint scores for {name}")
                row.append(z)
            validation.append(row)
        aucs = [[float(roc_auc_score(y[heldout], row[i]))
                 for (_, heldout), row in zip(splits, validation)] for i in range(len(NEURAL_LRS))]
        chosen = int(np.argmax(np.mean(aucs, axis=1)))
        chosen_lr = NEURAL_LRS[chosen]
        cal = calibrate(np.concatenate([row[chosen] for row in validation]),
                        np.concatenate([y[heldout] for _, heldout in splits])).tolist()
    name = f"{job['site']} outer lr {chosen_lr}"
    if before_fit:
        before_fit(name)
    model = study.fit(train, y[train], chosen_lr, job['seed'], EPOCHS, name)
    components = study.interventions(model, target)
    z = components['original']
    if not np.allclose(z, components['unordered'] + components['even'] + components['odd'], atol=1e-12, rtol=0.):
        raise FloatingPointError("FDSyn-GNN post-hoc score decomposition failed")
    return z, apply_cal(z, cal), components, {"grid": list(NEURAL_LRS), "inner_auroc": aucs, "chosen": chosen_lr,
                                              "calibration": cal, "inner_splits": inner, "site_supervision": False,
                                              "reused_source_calibration": bool(prior)}
