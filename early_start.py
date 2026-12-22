"""early_start.py [W]: does where a task lands say how well the model does on it, when the task is placed from the START of its responses only?

Why: a reading made from whole responses already holds how the responses ended (a response that fails often runs long and loops), and response length is
known only afterwards and is partly the outcome itself (a response at the token limit is scored wrong). Here a task is placed from the first W generated
tokens of each response (default 200), the same number for every response, and responses shorter than W are left out. A task needs at least 20 responses.
Readings of a task from those run ends: the average state (96 coordinates), the linear Koopman operator, the nonlinear Koopman operator in its first 60
coordinates and in all 300 (taskrsi/koopman.py; relaxation removed). Similarity: cosine after the mean over tasks is subtracted. Halves: even and odd
sample index.
A  How well the start tells tasks apart (across halves): the same task, the same generator at its other difficulty, another generator of the same Reasoning
   Gym category, another category, and how far a task stands out.
B  Three things to predict per task: accuracy as scored, accuracy among the finished responses (so that the token limit is not a failure by construction),
   and the share of finished responses. Each is predicted from the 5 most similar tasks of other generators (weights: similarity, negative set to 0), from
   the 5 nearest by prompt text, and by the mean of the other tasks. Error = absolute difference; interval of the difference to the mean from 4,000
   resamplings of generators; rank correlation of prediction and truth.
C  The same when no task of the target's own Reasoning Gym category may be used (the category is left out of the pool). This says what the sample covers,
   not what is new to the model: nothing here knows what the model was trained on.
D  The same per category.
-> results/early_start_W<W>.txt"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from taskrsi import readings as RD, koopman as KP, tasks as TK
HERE = Path(__file__).parent; W = int(sys.argv[1]) if len(sys.argv) > 1 else 200; LOG = []; RNG = np.random.default_rng(0); K = 5; MINR = 20
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s); open(HERE / "results" / f"early_start_W{W}.txt", "w").write("\n".join(LOG) + "\n")
# ---------------- the start of every response
by = {}; n_all = 0; n_short = 0
for f in sorted(glob.glob(str(HERE / "runs" / "runends" / "*_main_*.npz"))):
    z = np.load(f, allow_pickle=True); Zf = z["Z"]; tok = z["tok"]; ntok = z["ntok"]; tr = z["trial"]; keys = [str(k) for k in z["keys"]]; bb = np.flatnonzero(np.r_[True, tr[1:] != tr[:-1], True])
    for x, y in zip(bb[:-1], bb[1:]):
        t = RD.parse(keys[tr[x]])
        if t is None: continue
        n_all += 1
        if ntok[x] < W: n_short += 1; continue
        e = x + int(np.searchsorted(tok[x:y], W))
        if e - x >= 5: by.setdefault((t[0], t[1]), []).append((t[2], Zf[x:e].astype(np.float32)))
tasks = sorted(t for t, v in by.items() if len(v) >= MINR); gen = np.array([t[0] for t in tasks]); cat = np.array([TK.category(g) for g in gen]); T = len(tasks)
say(f"===== the first {W} generated tokens of every response | responses {n_all:,}, shorter than {W} tokens and left out {n_short:,} | tasks with at least {MINR} responses: {T} of {len(by)} | run ends per task: median {int(np.median([sum(len(z) for _, z in by[t]) for t in tasks])):,}")
mu0 = np.concatenate([z for t in tasks for _, z in by[t]]).astype(np.float64); mu, sd = mu0.mean(0), mu0.std(0); del mu0
V = {r: {p: [] for p in ("all", "h0", "h1")} for r in ("average state", "linear Koopman", "nonlinear Koopman, 60", "nonlinear Koopman, 300")}
for t in tasks:
    rs = sorted(by[t], key=lambda q: q[0])
    for p, sel in (("all", rs), ("h0", rs[0::2]), ("h1", rs[1::2])):
        V["average state"][p].append(((np.concatenate([z for _, z in sel]).astype(np.float64) - mu) / sd).mean(0)); Sl, Sn, S6 = KP.zero(KP.ML.shape[1]), KP.zero(KP.M3.shape[1]), KP.zero(60)
        for _, z in sel:
            xl, xn = KP.coords(z[:, :48]); KP.add(Sl, xl); KP.add(Sn, xn); KP.add(S6, xn[:, :60])
        V["linear Koopman"][p].append(KP.fit(Sl)[1].ravel()); V["nonlinear Koopman, 300"][p].append(KP.fit(Sn)[1].ravel().astype(np.float32)); V["nonlinear Koopman, 60"][p].append(KP.fit(S6)[1].ravel())
V = {r: {p: np.array(v) for p, v in d.items()} for r, d in V.items()}; del by
eye = np.eye(T, dtype=bool); sg = (gen[:, None] == gen[None, :]) & ~eye; sc = (cat[:, None] == cat[None, :]) & (gen[:, None] != gen[None, :]); oc = cat[:, None] != cat[None, :]; og = gen[:, None] != gen[None, :]
say("\n===== A. how well the start of the responses tells tasks apart (across halves)"); say(f"  {'reading':<26}{'same task':>10}{'same gen.':>10}{'same cat.':>10}{'other cat.':>11}{'own task':>10}{'stands out':>11}"); SIM = {}
for r in V:
    a = V[r]["h0"] - V[r]["h0"].mean(0); b = V[r]["h1"] - V[r]["h1"].mean(0); S = RD.sim(a, b, 0); X = (S + S.T) / 2; out = np.median([(S[i, i] - S[i, og[i]].max()) / S[i, og[i]].std() for i in range(T)])
    say(f"  {r:<26}{np.diag(S).mean():>+10.2f}{X[sg].mean():>+10.2f}{X[sc].mean():>+10.2f}{X[oc].mean():>+11.2f}{np.mean(S.argmax(1) == np.arange(T)):>10.2f}{out:>11.1f}"); A_ = V[r]["all"] - V[r]["all"].mean(0); SIM[r] = RD.sim(A_, A_, 0)
# ---------------- what is predicted
S_ = pd.read_csv(HERE / "results" / "main_scored.csv"); S_ = S_[S_.set == "rg"]; g_ = S_.groupby(["generator", "setting"]); c_ = lambda d: pd.to_numeric(d.correct, errors="coerce")
Y = {"accuracy as scored": np.array([c_(g_.get_group(t)).mean() for t in tasks]), "accuracy among the finished responses": np.array([c_(g_.get_group(t)[g_.get_group(t).terminated == 1]).mean() for t in tasks]),
     "share of finished responses": np.array([g_.get_group(t).terminated.mean() for t in tasks])}; docs = {}
for f in sorted(glob.glob(str(HERE / "jobs" / "main_*.jsonl"))):
    for l in open(f):
        j = json.loads(l)
        if len(docs.setdefault((j["task"], j["graph"]), [])) < 48: docs[(j["task"], j["graph"])].append(j["users"][0])
Xt = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform([" \n".join(docs[t]) for t in tasks]); SIM["prompt text"] = (Xt @ Xt.T).toarray()
def predict(Sm, y, allowed):
    out = np.full(T, np.nan)
    for i in range(T):
        c = np.flatnonzero(allowed[i] & np.isfinite(y))
        if len(c) < K: continue
        o = c[np.argsort(-Sm[i, c])[:K]]; w = np.clip(Sm[i, o], 0, None); out[i] = float(y[o] @ w / w.sum()) if w.sum() > 0 else float(y[o].mean())
    return out
def boot(v, groups, n=4000):
    u = sorted(set(groups)); m = {x: v[groups == x] for x in u}; b = [np.concatenate([m[u[i]] for i in RNG.integers(0, len(u), len(u))]).mean() for _ in range(n)]; return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
for title, allowed in (("B. predicted from the tasks of other generators", og), ("C. predicted from tasks of other Reasoning Gym categories only (the target's own category is left out of the pool)", oc)):
    for yn, y in Y.items():
        ok = np.isfinite(y); base = np.array([y[allowed[i] & ok].mean() for i in range(T)]); eb = np.abs(base - y)
        say(f"\n===== {title}: {yn} ({int(ok.sum())} tasks, mean {np.nanmean(y):.2f}, SD {np.nanstd(y):.2f}) | error of the mean of the allowed tasks {np.nanmean(eb):.3f}")
        for r in list(V) + ["prompt text"]:
            p = predict(SIM[r], y, allowed); m = np.isfinite(p) & ok; e = np.abs(p - y); d = boot((e - eb)[m], gen[m]); rc = spearmanr(p[m], y[m])[0]
            say(f"  {r:<26} error {e[m].mean():.3f} | minus the error of the mean {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | rank correlation with the truth {rc:+.2f}")
# ---------------- D. per category, when the category is left out of the pool
y = Y["accuracy as scored"]; base = np.array([y[oc[i]].mean() for i in range(T)]); say("\n===== D. per Reasoning Gym category, its tasks predicted from the tasks of the other categories only (accuracy as scored): error of the mean of the other categories, of the average state, of the nonlinear Koopman operator (60 coordinates)")
pa = predict(SIM["average state"], y, oc); pk = predict(SIM["nonlinear Koopman, 60"], y, oc)
for c in sorted(set(cat)):
    m = cat == c; say(f"  {c:<12} {int(m.sum()):>3} tasks, accuracy {y[m].mean():.2f} | mean {np.abs(base - y)[m].mean():.3f} | average state {np.abs(pa - y)[m].mean():.3f} | nonlinear Koopman {np.abs(pk - y)[m].mean():.3f}")
