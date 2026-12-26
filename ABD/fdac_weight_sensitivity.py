"""One-factor sensitivity of the frozen V06 directional budget and source ridge."""

from dataclasses import replace

import numpy as np

from fdac_v50 import BUDGET, RECIPES, SourceFit
from v40_models import apply_cal, calibrate
from v46_models import strict_splits


REFERENCE = RECIPES["V06"][0]
DEFAULT = np.array([.045,.045,.09])


def allocation(raw,norm,graph):
    budgets=np.asarray([raw,norm,graph],dtype=float)
    if not np.isclose(budgets.sum(),BUDGET):
        raise ValueError("Directional allocation must preserve its total budget")
    return replace(REFERENCE,multipliers=(1.,*(budgets/DEFAULT)))


GRID = {
    "W01":allocation(.0675,.0675,.045),
    "W02":allocation(.0225,.0225,.135),
    "W03":allocation(.0675,.0225,.09),
    "W04":allocation(.0225,.0675,.09),
    "W05":replace(REFERENCE,multipliers=(1.,.5,.5,.5)),
    "W06":replace(REFERENCE,multipliers=(1.,2.,2.,2.)),
    **{f"W{i:02}":replace(REFERENCE,c_ref=c)
       for i,c in enumerate((.000075,.00015,.0006,.0012),7)},
}


def predict_weights(x,features,y,job):
    train,target = (np.asarray(job[k],dtype=int) for k in ("train","eval"))
    split = strict_splits(train,y,job["seed"],2)

    def run(a,b,stage):
        fit = SourceFit(x,features,y,a,b,job["seed"],stage)
        return {k:fit.score(recipe) for k,recipe in GRID.items()}

    validation = [run(a,b,"inner") for a,b in split]
    outer = run(train,target,"outer")
    labels = np.concatenate([y[b] for _,b in split])
    result = {}
    for name,recipe in GRID.items():
        z,details = outer[name]
        cal = calibrate(np.concatenate([v[name][0] for v in validation]),labels)
        result[name] = z,apply_cal(z,cal),{
            "site_supervision":False,"calibration":cal.tolist(),"outer":details,
            "reference_c":recipe.c_ref,"squared_budgets":(DEFAULT*np.asarray(recipe.multipliers[1:])).tolist(),
            "inner_splits":[{"train":a.tolist(),"eval":b.tolist()} for a,b in split],
        }
    return result
