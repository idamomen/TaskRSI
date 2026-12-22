"""Koopman operators of a task, with the definitions of the dictionary of the companion project (field_dictionary.py there), checked to reproduce its stored
operators (koopman/export_features.py: cosine 1.000000 on three stored tasks).

State of a run end: the 48 CogEval coordinates, z-scored with the CogEval run ends of the stored tasks (mu, sd of koopman/features_qwen.npz).
    klin48   Koopman, linear observables: the 48 coordinates in the whitened coordinates of the reference sample (47 kept)
    koop300  Koopman, nonlinear observables: the 48 coordinates and 1,024 random Fourier features, in the 300 coordinates that hold 99% of their variance
    koop4    the nonlinear operator in its 4 slowest shared coordinates
Each is a fit of  step = A x + b  on the run ends of one task (ridge 1 on standardized inputs), and the reading is A with the per-coordinate relaxation
removed (A_G), as for the linear field. Readings are made for all responses of a task and for its two halves (even and odd sample index)."""
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent; F = np.load(HERE / "koopman" / "features_qwen.npz"); NR = F["W"].shape[1]
MU, SD, W, PH = F["mu"], F["sd"], F["W"], F["ph"]; M3, R3 = F["non300_M"].astype(np.float64), F["non300_mref"].astype(np.float64); ML, RL = F["lin48_M"].astype(np.float64), F["lin48_mref"].astype(np.float64); Q4 = F["non4_Q"].astype(np.float64)
NAMES = ("klin48", "koop300", "koop4")
def coords(H):
    """run ends of one response (48 CogEval coordinates) -> their coordinates under the linear and the nonlinear description"""
    S = (H.astype(np.float64) - MU) / SD; return (S - RL) @ ML, (np.concatenate([S, np.sqrt(2.0 / NR) * np.cos(S @ W + PH)], 1) - R3) @ M3
def zero(r): return dict(n=0, sx=np.zeros(r), sy=np.zeros(r), xx=np.zeros((r, r)), xy=np.zeros((r, r)))
def add(S, X): x, y = X[:-1], X[1:] - X[:-1]; S["n"] += len(x); S["sx"] += x.sum(0); S["sy"] += y.sum(0); S["xx"] += x.T @ x; S["xy"] += x.T @ y
def project(S, Q): return dict(n=S["n"], sx=Q.T @ S["sx"], sy=Q.T @ S["sy"], xx=Q.T @ S["xx"] @ Q, xy=Q.T @ S["xy"] @ Q)
def fit(S, alpha=1.0):
    """the fit of field_dictionary.py: A, and A with the relaxation removed"""
    n = S["n"]; mx = S["sx"] / n; my = S["sy"] / n; Cxx = S["xx"] / n - np.outer(mx, mx); Cxy = S["xy"] / n - np.outer(mx, my); sd = np.sqrt(np.diag(Cxx)); r = len(sd)
    Wt = np.linalg.solve(n * Cxx / np.outer(sd, sd) + alpha * np.eye(r), n * Cxy / sd[:, None]); A = (Wt / sd[:, None]).T; return A, A - np.diag(np.diag(Cxy) / np.diag(Cxx))
def stats_of(responses):
    """responses: list of (sample index, run ends [n, >= 48]) of one task -> statistics per description for all responses and the two halves"""
    S = {nm: {p: zero(r) for p in ("all", "h0", "h1")} for nm, r in (("klin48", ML.shape[1]), ("koop300", M3.shape[1]))}
    for k, (i, Z) in enumerate(sorted(responses, key=lambda x: x[0])):
        if len(Z) < 3: continue
        xl, xn = coords(Z[:, :48])
        for nm, X in (("klin48", xl), ("koop300", xn)):
            for p in ("all", f"h{k % 2}"): add(S[nm][p], X)
    return S
def readings_of(S):
    """statistics of one task -> reading (A_G, flattened) per description and part"""
    out = {nm: {} for nm in NAMES}
    for p in ("all", "h0", "h1"):
        out["klin48"][p] = fit(S["klin48"][p])[1].ravel(); out["koop300"][p] = fit(S["koop300"][p])[1].ravel(); out["koop4"][p] = fit(project(S["koop300"][p], Q4))[1].ravel()
    return out
def task_readings(R, tasks):
    """R: the responses of readings.load_runends; tasks: the task list of readings.task_readings -> V[name][part] = array [tasks, dims] (float32)"""
    by = {}
    for g, st, i, srv, Z in R: by.setdefault((g, st), []).append((i, Z))
    V = {nm: {p: [] for p in ("all", "h0", "h1")} for nm in NAMES}
    for t in tasks:
        r = readings_of(stats_of(by[t]))
        for nm in NAMES:
            for p in ("all", "h0", "h1"): V[nm][p].append(r[nm][p].astype(np.float32))
    return {nm: {p: np.array(v) for p, v in V[nm].items()} for nm in NAMES}
def benchmark_reading(Z, trial):
    """the readings of a stored benchmark from its pooled run ends (Z in the 48 CogEval coordinates, trial index per run end)"""
    b = np.flatnonzero(np.r_[True, trial[1:] != trial[:-1], True]); return readings_of(stats_of([(k, Z[x:y]) for k, (x, y) in enumerate(zip(b[:-1], b[1:]))]))
