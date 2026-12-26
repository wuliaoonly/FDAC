"""Trace and spectrum matched priors in V06's standardized directional space."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from fdac_supplement_c import DIM, I, J, MULTIPLIERS, _direction, _probe_spectrum, _quantiles, standardized_operator
from fdac_v50 import RECIPES, SourceFit
from v40_models import apply_cal, calibrate
from v45_models import sym, upper
from v46_models import strict_splits


SEEDS = {"P02":88201,"P03":88202,"P04":88203}
NAMES = ("P00","P01",*SEEDS)
REFERENCE = RECIPES["V06"][0]


def scatter_skew(edges):
    matrix = np.zeros((*edges.shape[:-1],90,90),dtype=edges.dtype)
    matrix[...,I,J],matrix[...,J,I] = edges,-edges
    return matrix


def operator_trace(graph, norm_scale, graph_scale):
    """Exact Hilbert-Schmidt norm of the standardized off-diagonal commutator."""
    total = 0.
    for ids in np.array_split(np.arange(DIM),63):
        a,b = I[ids,None],J[ids,None]
        coefficient = (graph[a,I]*(b==J) - graph[a,J]*(b==I)
                       - (a==I)*graph[J,b] + (a==J)*graph[I,b])
        factor = coefficient*norm_scale[None,:]/graph_scale[ids,None]
        total += np.sum(factor*factor,dtype=np.float64)
    return float(total)


def strict_minimum(fit, design):
    n = fit.ctx.n
    x = np.asarray(design[:n],dtype=np.float64,order="C")
    y = fit.ctx.y[fit.ctx.tr].astype(np.float64)
    c = REFERENCE.c(n,fit.stage)

    def objective(beta):
        z = x@beta[:-1]+10*beta[-1]
        err = expit(z)-y
        return (.5*(beta@beta)+c*np.sum(np.logaddexp(0,z)-y*z),
                beta+c*np.r_[x.T@err,10*err.sum()])

    opt = minimize(objective,np.zeros(x.shape[1]+1),jac=True,method="L-BFGS-B",
                   options={"maxiter":500,"ftol":1e-13,"gtol":1e-7,"maxcor":10})
    if not opt.success:
        raise RuntimeError(f"Specificity fit failed: {opt.message}")
    return design[n:]@opt.x[:-1]+10*opt.x[-1],opt.x,c


def fit_variants(fit, directions):
    ctx = fit.ctx
    g = fit.graph.astype(np.float64)
    all_omega = ctx.m["multi_omega"][ctx.ids]
    sx = StandardScaler().fit(upper(all_omega[:ctx.n]))
    sy = StandardScaler().fit(upper(sym(fit.graph@all_omega[:ctx.n]-all_omega[:ctx.n]@fit.graph)))
    fwd, adj = standardized_operator(g,sx.scale_,sy.scale_)
    a,b = MULTIPLIERS[1:]
    raw, norm, graph = [f*np.float32(w) for _,f,w in fit.dynamic(True,"triple")]
    normal_z = sx.transform(upper(all_omega))
    trace_gram = operator_trace(g,sx.scale_,sy.scale_)
    trace_prior = a*a*DIM+b*b*trace_gram
    isotropic = np.sqrt(trace_prior/DIM)
    reference = graph[:4]/b
    if np.max(abs(reference-np.stack([fwd(row) for row in normal_z[:4]])))>1e-4:
        raise ArithmeticError("Standardized graph forward does not replay V06")
    shared = (fit.static,raw)
    contrast = normal_z[:ctx.n][ctx.y[ctx.tr]==1].mean(0,dtype=np.float64)
    contrast -= normal_z[:ctx.n][ctx.y[ctx.tr]==0].mean(0,dtype=np.float64)

    def gram(vector):
        return adj(fwd(vector))

    if directions:
        eigen, weights = _probe_spectrum(gram,DIM)
        cutoff = _quantiles(eigen,weights)["p90"]
        spectral = {"operator_sv":_quantiles(np.sqrt(eigen),weights),
                    "true_and_random_prior_covariance":_quantiles(a*a+b*b*eigen,weights),
                    "true_and_random_regularization_precision":_quantiles(1/(a*a+b*b*eigen),weights),
                    "isotropic_prior_covariance":trace_prior/DIM,"high_singular_squared_cutoff":cutoff}
    predictions, audit = {}, {}
    for name in NAMES:
        permutation = signs = None
        view = (norm,graph)
        if name=="P01":
            view = (normal_z.astype(np.float32)*np.float32(isotropic),)
        elif name in SEEDS:
            rng = np.random.default_rng(SEEDS[name])
            permutation = rng.permutation(DIM)
            signs = rng.choice([-1.,1.],DIM)
            edge = normal_z[:,permutation]*signs[None,:]*sx.scale_
            omega = scatter_skew(edge)
            mapped = (g@omega-omega@g)[:,I,J]/sy.scale_
            if np.max(abs(mapped[:4]-np.stack([fwd(row[permutation]*signs) for row in normal_z[:4]])))>1e-10:
                raise ArithmeticError("Signed permutation failed the exact spectrum-matching map")
            view = (norm,(mapped*b).astype(np.float32))
        design = np.concatenate([*shared,*view],axis=1,dtype=np.float32)
        z,beta,c = strict_minimum(fit,design)
        predictions[name] = z
        info = {"source_fit_n":ctx.n,"C_fit":c,"graph_sha":fit.graph_sha,
                "trace_covariance":trace_prior,"feature_count":design.shape[1],
                "random_seed":SEEDS.get(name),"site_supervision":False}
        if directions:
            start = fit.static.shape[1]+DIM
            readout = beta[start:start+DIM]
            if name=="P01":
                effective = isotropic*readout
            else:
                induced = b*adj(beta[start+DIM:-1])
                if permutation is not None:
                    inverse = np.empty_like(induced)
                    inverse[permutation] = signs*induced
                    induced = inverse
                effective = a*readout+induced
            mapped_beta = effective if permutation is None else effective[permutation]*signs
            mapped_contrast = contrast if permutation is None else contrast[permutation]*signs
            info.update({"spectrum":spectral,"effective_coefficients":effective.tolist(),
                         "contrast_cosine":float(effective@contrast/(np.linalg.norm(effective)*np.linalg.norm(contrast))),
                         "beta_in_true_disease_axes":_direction(gram,effective,cutoff),
                         "contrast_in_true_disease_axes":_direction(gram,contrast,cutoff)})
            if name!="P01":
                info["beta_in_own_prior_axes"] = _direction(gram,mapped_beta,cutoff)
                info["contrast_in_own_prior_axes"] = _direction(gram,mapped_contrast,cutoff)
        audit[name] = info
    return predictions,audit


def predict_job(x, features, labels, job):
    train, target = (np.asarray(job[k],dtype=int) for k in ("train","eval"))
    subsets = strict_splits(train,labels,job["seed"],2)
    val = [fit_variants(SourceFit(x,features,labels,a,b,job["seed"],"inner"),False) for a,b in subsets]
    z,audit = fit_variants(SourceFit(x,features,labels,train,target,job["seed"],"outer"),True)
    y = np.concatenate([labels[b] for _,b in subsets])
    result = {}
    for k in NAMES:
        cal = calibrate(np.concatenate([fit[0][k] for fit in val]),y)
        result[k] = z[k],apply_cal(z[k],cal),{
            "site_supervision":False,"calibration":cal.tolist(),"outer":audit[k],
            "inner_audit":[fit[1][k] for fit in val],
            "inner_splits":[{"train":a.tolist(),"eval":b.tolist()} for a,b in subsets],
        }
    return result
