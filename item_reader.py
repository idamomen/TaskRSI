"""item_reader.py: can the state tell which item of the list the reasoning is at, on tasks that were not marked?

Items (marked per sentence in a sample of one response per task, marking_collect.py): R reiterating the prompt, F computing forward, C rechecking,
P predicting the outcome, E evaluating the outcome, N preparing next computation, A preparing the response, O none of these. X: the final text.
Input of the reader at a run end: the state (96 coordinates, layer 16) of that run end, of the one before and of the one after, z-scored. No position in the
response and no text.
A  Across tasks: the generators are split in 5 groups; the reader is fitted on 4 and tested on the fifth, so every test response is of a generator the
   reader never saw. Share of run ends read right, the same per item, against always saying the most frequent item. Two readers: a linear one (logistic
   regression) and one that can use combinations of coordinates (gradient boosted trees).
B  The better reader, fitted on all marked responses, is applied to every run end of the main run -> runs/runends/items_<file>.npy (the item per run end,
   -1 for a response with fewer than 3 run ends) and results/item_shares.csv (share of the run ends per item for every task).
-> results/item_reader.txt"""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from taskrsi import readings as RD
HERE = Path(__file__).parent; LOG = []; MARKS = "RFCPENAOX"; NAMES = ["reiterating the prompt", "computing forward", "rechecking", "predicting the outcome", "evaluating the outcome", "preparing next computation", "preparing the response", "none of these", "final text"]
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s); open(HERE / "results" / "item_reader.txt", "w").write("\n".join(LOG) + "\n")
def features(Z):
    """the state of every run end of one response with the state before and after it (the first and the last run end are repeated at the ends)"""
    Z = Z.astype(np.float32); return np.concatenate([Z, np.r_[Z[:1], Z[:-1]], np.r_[Z[1:], Z[-1:]]], 1)
D = np.load(HERE / "results" / "marked_runends.npz", allow_pickle=True); Z, M, RI = D["Z"], D["mark"].astype(int), D["response"]; gen = np.array([str(g) for g in D["generator"]]); b = np.flatnonzero(np.r_[True, RI[1:] != RI[:-1], True])
X = np.concatenate([features(Z[x:y]) for x, y in zip(b[:-1], b[1:])]); g_of = gen[RI]; ug = sorted(set(g_of)); rng = np.random.default_rng(0); fold = dict(zip(ug, rng.permutation(len(ug)) % 5)); F = np.array([fold[g] for g in g_of])
say(f"===== A. {len(X):,} marked run ends of {len(b) - 1} responses, {len(ug)} generators | share per item: " + " | ".join(f"{NAMES[i]} {np.mean(M == i):.3f}" for i in range(9)))
READERS = {"linear": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=0.3)), "trees": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False, random_state=0)}
PRED = {}
for name, mk in READERS.items():
    p = np.full(len(X), -1)
    for k in range(5): tr = F != k; p[~tr] = mk().fit(X[tr], M[tr]).predict(X[~tr])
    PRED[name] = p; base = np.mean(M == np.bincount(M).argmax()); rec = [np.mean(p[M == i] == i) if (M == i).any() else np.nan for i in range(9)]; pre = [np.mean(M[p == i] == i) if (p == i).any() else np.nan for i in range(9)]
    say(f"  {name}: read right {np.mean(p == M):.3f} (always the most frequent item: {base:.3f}) | mean over the items of the share read right {np.nanmean(rec):.3f} (chance {1 / len(set(M)):.3f})")
    say("     per item, share of its run ends read right / share of the run ends given that item that have it: " + " | ".join(f"{NAMES[i]} {rec[i]:.2f} / {pre[i]:.2f}" for i in range(9) if (M == i).any()))
best = max(PRED, key=lambda n: np.nanmean([np.mean(PRED[n][M == i] == i) for i in range(9) if (M == i).any()])); p = PRED[best]
C = np.array([[np.sum((M == i) & (p == j)) for j in range(9)] for i in range(9)]); say(f"  {best} reader, marked item (rows) against item read (columns), " + " ".join(MARKS)); [say("   " + MARKS[i] + " " + " ".join(f"{v:>6d}" for v in C[i])) for i in range(9)]
say(f"\n===== B. the {best} reader, fitted on all marked responses, applied to every run end of the main run"); model = READERS[best]().fit(X, M); rows = []
for f in sorted(glob.glob(str(HERE / "runs" / "runends" / "*_main_*.npz"))):
    z = np.load(f, allow_pickle=True); tr = z["trial"]; keys = [str(k) for k in z["keys"]]; bb = np.flatnonzero(np.r_[True, tr[1:] != tr[:-1], True]); out = np.full(len(tr), -1, np.int8); Zf = z["Z"]
    for s in range(0, len(bb) - 1, 400):                                   # 400 responses at a time
        e = min(len(bb) - 1, s + 400); out[bb[s]:bb[e]] = model.predict(np.concatenate([features(Zf[x:y]) for x, y in zip(bb[s:e], bb[s + 1:e + 1])]))
    np.save(str(f).replace(".npz", "").replace("runends/", "runends/items_") + ".npy", out)
    for x, y in zip(bb[:-1], bb[1:]):
        t = RD.parse(keys[tr[x]])
        if t: rows.append((t[0], t[1]) + tuple(np.bincount(out[x:y], minlength=9)))
T = pd.DataFrame(rows, columns=["generator", "setting"] + list(MARKS)).groupby(["generator", "setting"]).sum(); T = T.div(T.sum(1), axis=0); T.to_csv(HERE / "results" / "item_shares.csv")
say("  share of the run ends per item over all tasks (mean, smallest and largest task): " + " | ".join(f"{NAMES[i]} {T[m].mean():.2f} ({T[m].min():.2f} to {T[m].max():.2f})" for i, m in enumerate(MARKS)))
