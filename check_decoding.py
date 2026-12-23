"""check_decoding.py: does taskrsi/decoding.py reproduce the decoding similarities the project already has?
The project's stored result: results_field_qwen/field_results.pkl (field_cogeval.py, Qwen, layer 16): AUC of the decoder for every pair of the 13 CogEval
tasks (decoded within each of the three large graphs and averaged) and for every pair of the 6 graphs.
Here the same pairs are decoded again from the stored CogEval run ends (DATA/runends/cogeval_qwen.npz), with a new random sample of at most 150 run ends per
response. The sample differs from the stored run, so the AUCs agree up to sampling noise, not digit for digit.
-> results/check_decoding.txt"""
import pickle, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from joblib import Parallel, delayed
from taskrsi.decoding import decode, sample
HERE = Path(__file__).parent; DATA = Path("/Users/idamo/Documents/LatentSafe/data"); LOG = []; LARGE = ("n15star", "n16cluster", "n21star")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s); open(HERE / "results" / "check_decoding.txt", "w").write("\n".join(LOG) + "\n")
R = pickle.load(open(DATA / "cogeval_audit" / "results_field_qwen" / "field_results.pkl", "rb"))[16]; z = np.load(DATA / "runends" / "cogeval_qwen.npz", allow_pickle=True); Z = z["Z"]; tr = z["trial"]; keys = [str(k) for k in z["keys"]]
b = np.flatnonzero(np.r_[True, tr[1:] != tr[:-1], True]); rng = np.random.default_rng(1); par = lambda k: (lambda p: (p[0], p[2]))(k[3:].split("_") if k.startswith("2t_") else k.split("_"))
S = {}; G = {}; Tk = {}
for x, y in zip(b[:-1], b[1:]): t = int(tr[x]); S[t] = sample(Z[x:y], rng); G[t], Tk[t] = par(keys[t])
XY = lambda idx: (np.concatenate([S[t] for t in idx]), np.concatenate([np.full(len(S[t]), t) for t in idx]))
for kind in ("task", "graph"):
    names = R[kind]["names"]; pairs = R[kind]["pairs"]; old = np.asarray(R[kind]["auc"], float)
    if kind == "task":
        units = [[t for t in S if Tk[t] == n and G[t] in LARGE] for n in names]
        job = lambda i, j: float(np.nanmean([decode(*XY([t for t in units[i] if G[t] == g]), *XY([t for t in units[j] if G[t] == g]), 7 + i * 1000 + j) for g in LARGE]))
    else:
        units = [[t for t in S if G[t] == n] for n in names]; job = lambda i, j: decode(*XY(units[i]), *XY(units[j]), 7 + i * 1000 + j)
    new = np.array(Parallel(n_jobs=6)(delayed(job)(i, j) for i, j in pairs)); ok = np.isfinite(old) & np.isfinite(new)
    say(f"{kind}: {len(names)} units ({[len(u) for u in units][:6]}... responses), {len(pairs)} pairs | stored AUC median {np.median(old[ok]):.3f}, here {np.median(new[ok]):.3f} | rank correlation of stored and new {spearmanr(old[ok], new[ok])[0]:+.3f} | "
        f"Pearson {np.corrcoef(old[ok], new[ok])[0, 1]:+.3f} | mean absolute difference {np.abs(old - new)[ok].mean():.4f}, largest {np.abs(old - new)[ok].max():.4f}")
