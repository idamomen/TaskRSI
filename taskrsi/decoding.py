"""Similarity of two tasks from decoding in the latent space, as the project defines it (cogeval_audit/field_cogeval.py; horizontal axis of Figure F1).

A logistic regression tells the states of the two tasks apart: single run-end states (48 CogEval coordinates, layer 16), at most PER_TRIAL = 150 per
response, classes balanced, held out by response (5 folds), inputs standardized on the training folds. Similarity = 2 x (1 - AUC), clipped to 0..1:
1 = the decoder cannot tell the two tasks apart, 0 = it separates them fully. decode() below is the function of field_cogeval.py, copied unchanged."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
PER_TRIAL = 150
def decode(Xa, ga, Xb, gb, seed):
    rng = np.random.default_rng(seed); m = min(len(Xa), len(Xb))
    ia = rng.choice(len(Xa), m, replace=False); ib = rng.choice(len(Xb), m, replace=False); X = np.r_[Xa[ia], Xb[ib]]; y = np.r_[np.zeros(m), np.ones(m)]; g = np.r_[ga[ia], gb[ib] + 100000]
    ua, ub = rng.permutation(np.unique(ga[ia])), rng.permutation(np.unique(gb[ib])); k = min(5, len(ua), len(ub))
    if k < 2: return np.nan
    fold = {t: i % k for i, t in enumerate(ua)}; fold.update({t + 100000: i % k for i, t in enumerate(ub)}); fo = np.array([fold[t] for t in g]); p = np.full(len(y), np.nan)   # every fold holds trials of both classes
    for f_ in range(k):
        tr, te = np.flatnonzero(fo != f_), np.flatnonzero(fo == f_)
        sc = StandardScaler().fit(X[tr]); p[te] = LogisticRegression(C=1.0, max_iter=300).fit(sc.transform(X[tr]), y[tr]).decision_function(sc.transform(X[te]))
    ok = np.isfinite(p); return roc_auc_score(y[ok], p[ok])
def sample(Z, rng, per_trial=PER_TRIAL):
    """at most per_trial states of one response, drawn at random (as SAMP in field_cogeval.py)"""
    return Z[rng.choice(len(Z), min(per_trial, len(Z)), replace=False)]
def similarity(auc): return float(np.clip(2 * (1 - auc), 0, 1))
