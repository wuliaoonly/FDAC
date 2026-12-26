"""Locked v5.0 STRICT22 recovery and regularization experiments."""
from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np
from sklearn.metrics import roc_auc_score

from fdac_mg import prepare_features as prepare_mg
from start_fdac_mg_recovery import REFERENCE_N
from v40_features import spectral
from v40_models import apply_cal, calibrate
from v42_models import Context, scale
from v45_models import lag, skew, sym, upper
from v46_models import source_graph, strict_splits
from v46_solver import score as logistic_score

MODEL_IDS = tuple(f"V{i:02}" for i in range(12))
REUSED = ("V00", "V01", "V08")
TRAINED = tuple(k for k in MODEL_IDS if k not in REUSED)
BLOCKS = ("static", "raw", "omega", "graph")
BUDGET = .18
EDGES = 4005


@dataclass(frozen=True)
class Recipe:
    layout: str
    multi_lag: bool
    c_ref: float
    normalize: bool = True
    multipliers: tuple = (1., 1., 1., 1.)
    rho: float = .5

    def c(self, n, stage):
        return self.c_ref * REFERENCE_N[stage] / n if self.normalize else self.c_ref


def branch_grid(multi_lag):
    # C multipliers apply relative to the original scale of each standardized block.
    return tuple(Recipe("triple", multi_lag, c, multipliers=m) for c, m in (
        (.0003, (1., 1., 1., 1.)), (.00015, (1., 1., 1., 1.)), (.0006, (1., 1., 1., 1.)),
        (.0003, (2., .5, .5, .5)), (.0003, (1., 2., .5, .5)), (.0003, (1., .5, 1., 2.)),
    ))


RECIPES = {
    "V00": (Recipe("triple", False, .0003, False),),
    "V01": (Recipe("static", False, .0003, False),),
    "V02": tuple(Recipe("static", False, c) for c in (.00015, .0003, .0006, .001, .0015, .003)),
    "V03": (Recipe("triple", False, .0003),),
    "V04": (Recipe("triple", True, .0003, False),),
    "V05": (Recipe("triple", True, .001, False),),
    "V06": (Recipe("triple", True, .0003),),
    "V07": (Recipe("graph", False, .001),),
    "V08": (Recipe("graph", True, .001),),
    "V09": branch_grid(False),
    "V10": branch_grid(True),
    "V11": tuple(Recipe("norm_graph", True, c, rho=rho)
                 for c in (.0003, .001) for rho in (.25, .5, .75)),
}


def recipe_contract():
    return {name: [asdict(recipe) for recipe in choices] for name, choices in RECIPES.items()}


def prepare_features(x):
    m = prepare_mg(x)
    raw = skew(lag(x)).astype(np.float32)
    white = spectral(m["corr"], "invsqrt")
    m["single_raw"] = raw
    m["single_omega"] = skew(white @ raw @ white).astype(np.float32)
    # Same raw aggregation as the canonical v4.8 MG feature recipe.
    from fdac_mg import multilag_anti
    m["multi_raw"] = multilag_anti(x)
    return m


class SourceFit:
    """One source fit and its targets, with shared transformations across recipes."""

    def __init__(self, x, m, labels, train, target, seed, stage):
        if np.intersect1d(train, target).size:
            raise ValueError("FDAC v5.0 source and target overlap")
        allowed = np.full(len(labels), -1, dtype=np.int64)
        allowed[train] = labels[train]
        self.ctx = Context(x, m, allowed, np.full(len(labels), "POOLED"), train, target, seed, "cpu")
        self.base, self.spec, self.static = self.ctx.base(False)
        self.stage = stage
        self.graph = source_graph(self.ctx, False)
        self.graph_sha = sha256(np.ascontiguousarray(self.graph).tobytes()).hexdigest()
        self.blocks = {}

    def dynamic(self, multi_lag, layout):
        prefix = "multi" if multi_lag else "single"
        if prefix not in self.blocks:
            ctx, g = self.ctx, self.graph
            raw = ctx.m[prefix + "_raw"][ctx.ids]
            omega = ctx.m[prefix + "_omega"][ctx.ids]
            self.blocks[prefix] = {
                "raw": scale(upper(raw), ctx.n), "omega": scale(upper(omega), ctx.n),
                "graph": scale(upper(sym(g @ omega - omega @ g)), ctx.n),
            }
        blocks = self.blocks[prefix]
        if layout == "triple":
            return [(name, blocks[name], w) for name, w in
                    zip(BLOCKS[1:], (.3/np.sqrt(2), .3/np.sqrt(2), .3))]
        if layout == "graph":
            return [("graph", blocks["graph"], np.sqrt(BUDGET))]
        return [("omega", blocks["omega"], np.sqrt(BUDGET * (1 - layout))),
                ("graph", blocks["graph"], np.sqrt(BUDGET * layout))]

    def score(self, recipe):
        multipliers = dict(zip(BLOCKS, recipe.multipliers))
        blocks = [self.static * np.sqrt(multipliers["static"])]
        if recipe.layout != "static":
            layout = recipe.rho if recipe.layout == "norm_graph" else recipe.layout
            for name, values, base_scale in self.dynamic(recipe.multi_lag, layout):
                blocks.append(values * base_scale * np.sqrt(multipliers[name]))
        matrix = np.concatenate(blocks, axis=1)
        if blocks[0].shape[1] != 8244 or any(a.shape[1] != EDGES for a in blocks[1:]):
            raise ValueError("Unexpected FDAC v5.0 feature dimensions")
        c = recipe.c(self.ctx.n, self.stage)
        raw = logistic_score(self.base, self.spec, matrix, c)
        if not np.isfinite(raw).all():
            raise FloatingPointError("Nonfinite FDAC v5.0 scores")
        return raw, {
            "C": c, "n_fit": self.ctx.n, "stage": self.stage,
            "site_supervision": False, "feature_dim": matrix.shape[1],
            "graph_sha": self.graph_sha if recipe.layout != "static" else None,
            "solver": self.base.solver_audit,
        }


def predict_job(x, m, labels, job, variants=TRAINED):
    """Fit on frozen Strict source splits, select by equal-fold AUC, and calibrate."""
    train, target = (np.asarray(job[k], dtype=int) for k in ("train", "eval"))
    seed = job["seed"]
    splits = strict_splits(train, labels, seed, 2)
    distinct = tuple(dict.fromkeys(config for v in variants for config in RECIPES[v]))
    validation = []
    for a, b in splits:
        fit = SourceFit(x, m, labels, a, b, seed, "inner")
        validation.append({config: fit.score(config)[0] for config in distinct})
        del fit
    inner_auc = {
        cfg: [float(roc_auc_score(labels[b], scores[cfg])) for (_, b), scores in zip(splits, validation)]
        for cfg in distinct
    }
    best = {v: max(RECIPES[v], key=lambda cfg: np.mean(inner_auc[cfg])) for v in variants}
    fit = SourceFit(x, m, labels, train, target, seed, "outer")
    outer = {cfg: fit.score(cfg) for cfg in dict.fromkeys(best.values())}
    result = {}
    for v, chosen in best.items():
        z = np.concatenate([scores[chosen] for scores in validation])
        cal = calibrate(z, np.concatenate([labels[b] for _, b in splits]))
        score, audit = outer[chosen]
        result[v] = score, apply_cal(score, cal), {
            "site_supervision": False, "calibration": cal.tolist(), "recipe": asdict(chosen),
            "inner_splits": [{"train": a.tolist(), "eval": b.tolist()} for a, b in splits],
            "selection": [{"recipe": asdict(cfg), "source_auroc": inner_auc[cfg]} for cfg in RECIPES[v]],
            "outer": audit,
        }
    return result
