"""per_item_fair.py: the success and failure part of per_item.py on the same tasks for every item, and beside response length.
Uses results/per_item.npz (similarity of tasks under each item with the nonlinear Koopman operator, and pooled) and results/main_scored.csv.
The five items that most tasks have enough steps of: reiterating the prompt, computing forward, rechecking, evaluating the outcome, preparing next computation.
A  On the tasks that have all five: error and rank correlation with the accuracy of the prediction from the 5 nearest tasks of other generators, per item.
B  Beside response length: rank correlation of each item's prediction with the accuracy after the prediction from the task's own response lengths is
   taken out of both (partial rank correlation; p from 5,000 shuffles of the accuracy left over).
C  The five together, and with response length (least squares, one generator left out at a time).
-> results/per_item_fair.txt"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata, spearmanr
HERE = Path(__file__).parent; LOG = []; RNG = np.random.default_rng(0); K = 5
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s); open(HERE / "results" / "per_item_fair.txt", "w").write("\n".join(LOG) + "\n")
Z = np.load(HERE / "results" / "per_item.npz"); tasks = [tuple(t.split("|")) for t in Z["tasks"]]; gen = np.array([t[0] for t in tasks]); acc = Z["acc"]; T = len(tasks)
NAMES = dict(R="reiterating the prompt", F="computing forward", C="rechecking", E="evaluating the outcome", N="preparing next computation"); SIM = {m: Z[f"sim_{m}"].astype(float) for m in NAMES}; SIM["pooled"] = Z["pooled"].astype(float)
S = pd.read_csv(HERE / "results" / "main_scored.csv"); S = S[S.set == "rg"]; g = S.groupby(["generator", "setting"]); LEN = np.array([[1.0, g.get_group(t).hit_cap.mean(), np.log(g.get_group(t).n_generated.mean())] for t in tasks])
ok = np.all([np.isfinite(np.diag(SIM[m])) for m in NAMES], 0); I = np.flatnonzero(ok); say(f"tasks that have all five items: {len(I)} of {T} ({len(set(gen[I]))} generators) | their accuracy: mean {acc[I].mean():.2f}, SD {acc[I].std():.2f}")
def predict(Sm):
    out = []
    for i in I:
        c = np.array([j for j in I if gen[j] != gen[i]]); o = c[np.argsort(-Sm[i, c])[:K]]; w = np.clip(Sm[i, o], 0, None); out.append(float(acc[o] @ w / w.sum()) if w.sum() > 0 else float(acc[o].mean()))
    return np.array(out)
def logo(X, y):
    p = np.zeros(len(y))
    for u in set(gen[I]): tr = gen[I] != u; p[~tr] = X[~tr] @ np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
    return np.clip(p, 0, 1)
def boot(v, n=4000):
    u = sorted(set(gen[I])); m = {x: v[gen[I] == x] for x in u}; b = [np.concatenate([m[u[i]] for i in RNG.integers(0, len(u), len(u))]).mean() for _ in range(n)]; return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
y = acc[I]; base = np.array([acc[[j for j in I if gen[j] != gen[i]]].mean() for i in I]); eb = np.abs(base - y); pl = logo(LEN[I], y); P = {m: predict(SIM[m]) for m in SIM}
res = lambda a, b: rankdata(a) - np.polyval(np.polyfit(rankdata(b), rankdata(a), 1), rankdata(b))
say("\nA and B. per item, on the same tasks")
say(f"  {'similarity under':<28}{'error':>7}  {'minus the error of the mean':<30}{'rank corr.':>10}   beside response length: rank corr. (p)")
for m in list(NAMES) + ["pooled"]:
    e = np.abs(P[m] - y); d = boot(e - eb); r = spearmanr(P[m], y)[0]; ra, rb = res(y, pl), res(P[m], pl); pr = float(np.corrcoef(ra, rb)[0, 1]); pv = (1 + sum(abs(np.corrcoef(RNG.permutation(ra), rb)[0, 1]) >= abs(pr) for _ in range(5000))) / 5001
    say(f"  {NAMES.get(m, 'all run ends pooled'):<28}{e.mean():>7.3f}  {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]       {r:>+10.2f}   {pr:+.2f} ({pv:.4f})")
say(f"  {'the mean of the other tasks':<28}{eb.mean():>7.3f}"); say(f"  {'own response lengths':<28}{np.abs(pl - y).mean():>7.3f}  {boot(np.abs(pl - y) - eb)[0]:+.3f}" + " " * 24 + f"{spearmanr(pl, y)[0]:>+10.2f}")
say("\nC. together (least squares, one generator left out at a time)")
X5 = np.c_[np.ones(len(I)), np.array([P[m] for m in NAMES]).T]; p5 = logo(X5, y); w = np.linalg.lstsq(X5, y, rcond=None)[0]
say(f"  the five items: error {np.abs(p5 - y).mean():.3f}, rank correlation {spearmanr(p5, y)[0]:+.2f} | weights: " + ", ".join(f"{NAMES[m]} {w[i + 1]:+.2f}" for i, m in enumerate(NAMES)))
X6 = np.c_[X5, pl]; p6 = logo(X6, y); d = boot(np.abs(p6 - y) - np.abs(pl - y)); say(f"  the five items and response length: error {np.abs(p6 - y).mean():.3f}, rank correlation {spearmanr(p6, y)[0]:+.2f} | against response length alone: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
Xp = np.c_[np.ones(len(I)), P["pooled"], pl]; pp = logo(Xp, y); d = boot(np.abs(pp - y) - np.abs(pl - y)); say(f"  all run ends pooled and response length: error {np.abs(pp - y).mean():.3f} | against response length alone: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
