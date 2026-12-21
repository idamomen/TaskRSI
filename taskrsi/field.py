"""The fitted field of a set of trials. State: 48 components of the layer-16 residual stream at the end of a run (a maximal stretch of tokens in one
metacluster). Field: h(r+1) - h(r) ~ A h(r) + b, ridge (alpha = 1) on standardized states. Relaxation = one slope per component; A_G = A minus it."""
import numpy as np
ALPHA = 1.0
def stats(X, Y): X = X.astype(np.float64); Y = Y.astype(np.float64); return dict(n=len(X), sx=X.sum(0), sy=Y.sum(0), xx=X.T @ X, xy=X.T @ Y, yy=(Y * Y).sum())
def add(S): return {k: sum(s[k] for s in S) for k in S[0]}
def fit(S):
    n = S["n"]; mx = S["sx"] / n; my = S["sy"] / n; Cxx = S["xx"] / n - np.outer(mx, mx); Cxy = S["xy"] / n - np.outer(mx, my); sd = np.sqrt(np.diag(Cxx)); D = len(mx)
    W = np.linalg.solve(n * Cxx / np.outer(sd, sd) + ALPHA * np.eye(D), n * Cxy / sd[:, None]); A = (W / sd[:, None]).T; s = np.diag(Cxy) / np.diag(Cxx)
    return dict(A=A, AG=A - np.diag(s), s=s, b=my - A @ mx, c=my - s * mx)
def r2(F, S):
    """R2 of the step on the trials with statistics S, for the full map and for the relaxation alone."""
    n = S["n"]; sst = S["yy"] - n * ((S["sy"] / n) ** 2).sum(); out = []
    for A, b in ((F["A"], F["b"]), (np.diag(F["s"]), F["c"])):
        sse = S["yy"] - 2 * (np.sum(A * S["xy"].T) + S["sy"] @ b) + np.sum((A @ S["xx"]) * A) + 2 * b @ A @ S["sx"] + n * b @ b; out.append(1 - sse / sst)
    return out
def field_of_runends(Z, trial):
    """field of all trials of one run-end file (Z: run ends in order, trial: trial index of every run end)"""
    b = np.flatnonzero(np.r_[True, trial[1:] != trial[:-1], True]); Z = Z.astype(np.float64)
    return fit(add([stats(Z[a:c][:-1], Z[a:c][1:] - Z[a:c][:-1]) for a, c in zip(b[:-1], b[1:]) if c - a > 2]))
