"""per_item.py: similarity of tasks taken separately for each item of the list, and which similarity goes with success and which with failure.

Every run end of the main run has an item, read from its state by the reader of item_reader.py (R reiterating the prompt, F computing forward, C rechecking,
P predicting the outcome, E evaluating the outcome, N preparing next computation, A preparing the response). For every task and item, the nonlinear Koopman
operator (300 coordinates, taskrsi/koopman.py) is fitted on the steps that start at a run end of that item, and the linear Koopman operator beside it.
A task needs at least MIN steps of an item for an operator of that item. Readings are the operators with the relaxation removed; similarity is the cosine
after the mean over tasks is subtracted; halves of a task are its responses with even and odd sample index.
A  Per item: tasks with enough steps, steps per task, agreement of the two halves of a task.
B  Gradient per item, across halves: the same task, the same generator at its other difficulty, another generator of the same Reasoning Gym category, another
   category; and how far a task stands out (same-task similarity minus the largest with a task of another generator, in spreads).
C  Are the items different notions of similarity? Rank correlation, over pairs of tasks of different generators, between the similarity under one item and
   under another.
D  Success and failure. The accuracy of each task is predicted from its 5 nearest tasks of other generators under the similarity of one item (weights: the
   similarity, negative set to 0). Error per item, against the pooled operator, the prompt text, the mean, and the task's own response lengths. Then all items
   together: least squares of the accuracy on the per-item predictions, fitted with one generator left out at a time. And for the two categories that were
   sealed as wholes (graphs, logic): the same with neighbors taken only from the open tasks.
-> results/per_item.txt, results/per_item.npz"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from taskrsi import readings as RD, koopman as KP, tasks as TK
HERE = Path(__file__).parent; LOG = []; ITEMS = "RFCPENA"; NAMES = dict(R="reiterating the prompt", F="computing forward", C="rechecking", P="predicting the outcome", E="evaluating the outcome", N="preparing next computation", A="preparing the response")
MIN = int(sys.argv[1]) if len(sys.argv) > 1 else 3000; K = 5; RNG = np.random.default_rng(0)
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s); open(HERE / "results" / "per_item.txt", "w").write("\n".join(LOG) + "\n")
# ---------------- statistics per task, item and half
ST = {}; order = {}
for f in sorted(glob.glob(str(HERE / "runs" / "runends" / "*_main_*.npz"))):
    z = np.load(f, allow_pickle=True); it = np.load(str(f).replace(".npz", "").replace("runends/", "runends/items_") + ".npy"); tr = z["trial"]; keys = [str(k) for k in z["keys"]]; bb = np.flatnonzero(np.r_[True, tr[1:] != tr[:-1], True]); Zf = z["Z"][:, :48]
    for x, y in zip(bb[:-1], bb[1:]):
        t = RD.parse(keys[tr[x]])
        if t is None or y - x < 3: continue
        task = (t[0], t[1]); half = t[2] % 2; xl, xn = KP.coords(Zf[x:y]); c = it[x:y - 1]
        for nm, X in (("klin48", xl), ("koop300", xn)):
            a, d = X[:-1], X[1:] - X[:-1]
            for i, m in enumerate(ITEMS):
                sel = c == i
                if sel.sum() < 2: continue
                for p in ("all",) + (("h0",) if half == 0 else ()):
                    S = ST.setdefault((task, m, nm, p), KP.zero(X.shape[1])); S["n"] += int(sel.sum()); S["sx"] += a[sel].sum(0); S["sy"] += d[sel].sum(0); S["xx"] += a[sel].T @ a[sel]; S["xy"] += a[sel].T @ d[sel]
    print("statistics:", Path(f).name, flush=True)
tasks = sorted({k[0] for k in ST}); gen = np.array([t[0] for t in tasks]); cat = np.array([TK.category(g) for g in gen]); T = len(tasks); sealed = np.array([g in RD.SEALED for g in gen])
def reading(task, m, nm, p):
    a = ST.get((task, m, nm, "all")); h = ST.get((task, m, nm, "h0"))
    if a is None or h is None: return None
    S = a if p == "all" else h if p == "h0" else {k: a[k] - h[k] for k in a}
    return KP.fit(S)[1].ravel().astype(np.float32) if S["n"] >= (MIN if p == "all" else MIN // 2) else None
V = {}; NST = {}
for nm in ("koop300", "klin48"):
    for m in ITEMS:
        ok = [i for i, t in enumerate(tasks) if all(reading(t, m, nm, p) is not None for p in ("all", "h0", "h1"))] if nm == "koop300" else V[("koop300", m)]["ix"]
        V[(nm, m)] = dict(ix=np.array(ok), **{p: np.array([reading(tasks[i], m, nm, p) for i in ok]) for p in ("all", "h0", "h1")}); NST[m] = np.array([ST[(tasks[i], m, "koop300", "all")]["n"] if (tasks[i], m, "koop300", "all") in ST else 0 for i in range(T)])
    print("readings:", nm, flush=True)
del ST
say(f"===== per item: {T} tasks | an operator of an item needs at least {MIN:,} steps of that item in the task")
say("\n===== A. data per item")
for m in ITEMS:
    v = V[("koop300", m)]; a = v["h0"] - v["h0"].mean(0); b = v["h1"] - v["h1"].mean(0); sn = np.diag(RD.sim(a, b, 0)); vl = V[("klin48", m)]; al = vl["h0"] - vl["h0"].mean(0); bl = vl["h1"] - vl["h1"].mean(0)
    say(f"  {NAMES[m]:<26} tasks with enough steps {len(v['ix']):>3} of {T} | steps per task, median {int(np.median(NST[m])):>6,} | two halves of a task agree: nonlinear Koopman {np.median(sn):+.2f}, linear Koopman {np.median(np.diag(RD.sim(al, bl, 0))):+.2f}")
say("\n===== B. gradient of similarity per item (nonlinear Koopman operator, across halves)")
say(f"  {'item':<26}{'same task':>10}{'same gen.':>10}{'same cat.':>10}{'other cat.':>11}{'stands out':>11} | linear Koopman: same task, same gen., same cat., other cat., stands out")
SIM = {}
for m in ITEMS:
    row = []
    for nm in ("koop300", "klin48"):
        v = V[(nm, m)]; ix = v["ix"]; g = gen[ix]; c = cat[ix]; a = v["h0"] - v["h0"].mean(0); b = v["h1"] - v["h1"].mean(0); S = RD.sim(a, b, 0); X = (S + S.T) / 2; n = len(ix); eye = np.eye(n, dtype=bool)
        sg = (g[:, None] == g[None, :]) & ~eye; sc = (c[:, None] == c[None, :]) & (g[:, None] != g[None, :]); oc = c[:, None] != c[None, :]; og = g[:, None] != g[None, :]
        out = np.median([(S[i, i] - S[i, og[i]].max()) / S[i, og[i]].std() for i in range(n)]); row.append((np.diag(S).mean(), X[sg].mean() if sg.any() else np.nan, X[sc].mean(), X[oc].mean(), out))
        full = np.full((T, T), np.nan); A_ = v["all"] - v["all"].mean(0); full[np.ix_(ix, ix)] = RD.sim(A_, A_, 0); SIM[(nm, m)] = full
    say(f"  {NAMES[m]:<26}{row[0][0]:>+10.2f}{row[0][1]:>+10.2f}{row[0][2]:>+10.2f}{row[0][3]:>+11.2f}{row[0][4]:>11.1f} | {row[1][0]:+.2f}, {row[1][1]:+.2f}, {row[1][2]:+.2f}, {row[1][3]:+.2f}, {row[1][4]:.1f}")
say("\n===== C. are the items different notions of similarity? rank correlation between the similarity under two items (pairs of tasks of different generators that have both; nonlinear Koopman)")
other = gen[:, None] != gen[None, :]; iu = np.triu_indices(T, 1); say("  " + " " * 27 + "".join(f"{m:>7}" for m in ITEMS))
for m in ITEMS:
    r_ = []
    for q in ITEMS:
        a = SIM[("koop300", m)][iu]; b = SIM[("koop300", q)][iu]; ok = other[iu] & np.isfinite(a) & np.isfinite(b); r_.append(spearmanr(a[ok], b[ok])[0] if ok.sum() > 50 else np.nan)
    say(f"  {NAMES[m]:<27}" + "".join(f"{x:>+7.2f}" for x in r_))
# ---------------- D. success and failure
S_ = pd.read_csv(HERE / "results" / "main_scored.csv"); S_ = S_[S_.set == "rg"]; g_ = S_.groupby(["generator", "setting"]); acc = np.array([pd.to_numeric(g_.get_group(t).correct, errors="coerce").mean() for t in tasks])
LEN = np.array([[1.0, g_.get_group(t).hit_cap.mean(), np.log(g_.get_group(t).n_generated.mean())] for t in tasks]); docs = {}
for f in sorted(glob.glob(str(HERE / "jobs" / "main_*.jsonl"))):
    for l in open(f):
        j = json.loads(l)
        if len(docs.setdefault((j["task"], j["graph"]), [])) < 48: docs[(j["task"], j["graph"])].append(j["users"][0])
Xt = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform([" \n".join(docs[t]) for t in tasks]); TEXT = (Xt @ Xt.T).toarray()
z = np.load(HERE / "results" / "koopman_readings_main_sealed.npz"); R0 = RD.load_runends(HERE / "runs" / "runends" / "*_main_*.npz", unseal=True); t0 = sorted({(r[0], r[1]) for r in R0}); del R0; assert t0 == tasks
A_ = z["koop300_all"] - z["koop300_all"].mean(0); POOLED = RD.sim(A_, A_, 0)
def predict(Sm, targets, pool):
    out = []
    for i in targets:
        c = np.array([j for j in pool if gen[j] != gen[i] and np.isfinite(Sm[i, j])])
        if len(c) < K or not np.isfinite(Sm[i, i]): out.append(np.nan); continue
        o = c[np.argsort(-Sm[i, c])[:K]]; w = np.clip(Sm[i, o], 0, None); out.append(float(acc[o] @ w / w.sum()) if w.sum() > 0 else float(acc[o].mean()))
    return np.array(out)
def predict_len(targets, pool):
    out = []
    for i in targets:
        c = np.array([j for j in pool if gen[j] != gen[i]]); w = np.linalg.lstsq(LEN[c], acc[c], rcond=None)[0]; out.append(float(np.clip(LEN[i] @ w, 0, 1)))
    return np.array(out)
def boot(v, groups, n=4000):
    u = sorted(set(groups)); mm = {g: v[groups == g] for g in u}; b = [np.concatenate([mm[u[i]] for i in RNG.integers(0, len(u), len(u))]).mean() for _ in range(n)]; return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
ALL = np.arange(T); OUT = {}
for title, targets, pool in (("every task, predicted from the tasks of other generators", ALL, ALL), ("the tasks of the two categories sealed as wholes (graphs, logic), predicted from the open tasks", np.flatnonzero(np.isin(cat, ["graphs", "logic"])), np.flatnonzero(~sealed))):
    say(f"\n===== D. success and failure: {title} ({len(targets)} tasks; accuracy mean {acc[targets].mean():.2f}, SD {acc[targets].std():.2f})")
    base = np.array([acc[[j for j in pool if gen[j] != gen[i]]].mean() for i in targets]); P = {"mean of the other tasks": base, "prompt text": predict(TEXT, targets, pool), "own response lengths": predict_len(targets, pool), "pooled nonlinear Koopman": predict(POOLED, targets, pool)}
    for m in ITEMS: P[NAMES[m]] = predict(SIM[("koop300", m)], targets, pool)
    eb = np.abs(base - acc[targets])
    for nm, p in P.items():
        ok = np.isfinite(p); e = np.abs(p - acc[targets]); d = boot((e - eb)[ok], gen[targets][ok]) if ok.sum() > 5 else (np.nan,) * 3; r = spearmanr(p[ok], acc[targets][ok])[0] if ok.sum() > 5 else np.nan
        say(f"  {nm:<28} tasks {int(ok.sum()):>3} | error {np.nanmean(e):.3f} | minus the error of the mean on the same tasks {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | rank correlation of the prediction with the accuracy {r:+.2f}")
    OUT[title] = {nm: p for nm, p in P.items()}
    # all items together, on the tasks that have every item
    M_ = np.array([P[NAMES[m]] for m in ITEMS]).T; ok = np.isfinite(M_).all(1)
    if ok.sum() >= 30 and title.startswith("every"):
        Xd = np.c_[np.ones(ok.sum()), M_[ok]]; y = acc[targets][ok]; gg = gen[targets][ok]; pr = np.zeros(ok.sum())
        for u in set(gg): tr = gg != u; pr[~tr] = Xd[~tr] @ np.linalg.lstsq(Xd[tr], y[tr], rcond=None)[0]
        w = np.linalg.lstsq(Xd, y, rcond=None)[0]; say(f"  all seven together (least squares, one generator left out at a time; {int(ok.sum())} tasks with every item): error {np.abs(np.clip(pr, 0, 1) - y).mean():.3f} (mean of the other tasks on these tasks {eb[ok].mean():.3f}) | weights: " + ", ".join(f"{NAMES[m]} {w[i + 1]:+.2f}" for i, m in enumerate(ITEMS)))
np.savez(HERE / "results" / "per_item.npz", tasks=np.array([f"{a}|{b}" for a, b in tasks]), acc=acc, **{f"sim_{m}": SIM[("koop300", m)].astype(np.float32) for m in ITEMS}, pooled=POOLED.astype(np.float32), **{f"n_{m}": NST[m] for m in ITEMS})
