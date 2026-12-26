"""Fixed-source STRICT22 representation probes for diagnosis and site."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from fdac_v50 import SourceFit


RANK = 64
SEED = 230607


def probe_readouts(x,features,y,site,outer):
    """Fit the same probe for each representation and retain identical test subjects."""
    source, target = (np.asarray(outer[k],dtype=int) for k in ("train","eval"))
    if np.intersect1d(source,target).size:
        raise ValueError("Fixed pool overlaps the external site")
    strata = np.array([f"{site[i]}:{y[i]}" for i in source])
    splitter = StratifiedShuffleSplit(n_splits=2,test_size=.2,random_state=SEED)
    rows,splits = [],[]
    for repeat,(fit_index,test_index) in enumerate(splitter.split(source,strata),1):
        a,b = np.sort(source[fit_index]),np.sort(source[test_index])
        if set(site[a])!=set(site[b]) or set(site[target]) & set(site[a]):
            raise ValueError("Site probe requires all and only known source classes")
        evaluation = np.r_[b,target]
        rep = SourceFit(x,features,y,a,evaluation,outer["seed"],"inner")
        raw,norm,graph = [data for _,data,_ in rep.dynamic(True,"triple")]
        readouts = {"FCE":rep.static,"Raw":raw,"Norm":norm,"DGDI":graph,
                    "FCE+Dynamic":np.concatenate([rep.static,raw,norm,graph],axis=1)}
        for model,matrix in readouts.items():
            scaler = StandardScaler().fit(matrix[:len(a)])
            centered = scaler.transform(matrix)
            projector = PCA(RANK,whiten=True,svd_solver="randomized",random_state=SEED).fit(centered[:len(a)])
            coords = projector.transform(centered)
            train,known,unseen = np.split(coords,[len(a),len(a)+len(b)])
            site_probe = LogisticRegression(C=1,class_weight="balanced",max_iter=1000).fit(train,site[a])
            diagnosis = LogisticRegression(C=1,class_weight="balanced",max_iter=1000).fit(train,y[a])
            prob_known = diagnosis.predict_proba(known)[:,1]
            prob_target = diagnosis.predict_proba(unseen)[:,1]
            within_site = []
            for s in sorted(set(site[b])):
                mask = site[b]==s
                if np.unique(y[b][mask]).size==2:
                    within_site.append(roc_auc_score(y[b][mask],prob_known[mask]))
            rows.append({"repeat":repeat,"representation":model,"rank":RANK,"source_n":len(a),
                         "same_sites_eval_n":len(b),"target_n":len(target),"target_site":outer["site"],
                         "site_classes":len(site_probe.classes_),"site_chance_balanced":1/len(site_probe.classes_),
                         "site_macro_balanced_accuracy":balanced_accuracy_score(site[b],site_probe.predict(known)),
                         "site_nll":log_loss(site[b],site_probe.predict_proba(known),labels=site_probe.classes_),
                         "diagnosis_auroc_known_pooled":roc_auc_score(y[b],prob_known),
                         "diagnosis_auroc_known_site_mean":float(np.mean(within_site)),
                         "diagnosis_known_sites_evaluated":len(within_site),
                         "diagnosis_auroc_unseen_site":roc_auc_score(y[target],prob_target)})
        splits.append({"repeat":repeat,"fit":a.tolist(),"seen_site_holdout":b.tolist(),
                       "unseen_site_holdout":target.tolist(),"graph_sha":rep.graph_sha})
    return rows,splits
