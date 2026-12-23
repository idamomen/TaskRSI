"""search_test.py: which decoding measure finds the neighborhood of a task? A small test on 24 tasks (design/search24.json: 4 Reasoning Gym categories x 3
generators x 2 difficulty settings, drawn with a fixed seed).

The search: one task is the target, the other 23 are the known tasks. A measure gives the similarity of the target to each known task, and the known tasks
are ranked by it. The neighbor that is known for certain is the same generator at its other difficulty; a weaker second level is the 4 other tasks of the
target's Reasoning Gym category.
Measures (all on the 48 CogEval coordinates at layer 16):
  decoder, reasoning          the project's task similarity (taskrsi/decoding.py = field_cogeval.py): a logistic regression tells the run-end states of the
                              two tasks' responses apart, held out by response; similarity = 2 (1 - AUC)
  decoder, prompt reading     the same decoder on the run-end states inside the problem text while the model reads the prompt (before it writes anything),
                              held out by problem
  decoder, last prompt token  the same decoder on the state at the last prompt token, one state per problem
  one decoder, reasoning      one logistic regression trained to tell the 23 known tasks apart (at most 4,000 run-end states per task); the target's states
                              are given to it; similarity to a known task = mean probability it gives that task. No decoder is fitted on the target.
  one decoder, prompt reading the same with the states during prompt reading
  nonlinear Koopman, linear Koopman, cosine of A_G, cosine of A   cosine between the target's and the known task's fitted operator (taskrsi/koopman.py;
                              the field as in field_cogeval.py), as fitted (raw) and after the mean over the known tasks is subtracted (centered)
Scores, over the 24 targets: share of targets whose certain neighbor is ranked first (chance 1/23), mean rank of the neighbor (1 = first), and how well
the target's category is ranked above the rest among the other 22 (AUC, 0.5 = chance).
With little data of the target: the same when only n responses (or n problems, for prompt reading) of the target are used, n = 1, 5, 20 (5 random draws
each; the known tasks keep all their data). The pairwise decoder needs at least 2 responses of the target, so it starts at n = 5.
-> results/search_test.txt, results/search_test.json (every parameter, the tasks, and the rank of the neighbor for every target and measure)"""
import glob, json
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from taskrsi import readings as RD, koopman as KP
from taskrsi.decoding import decode, sample, PER_TRIAL
from taskrsi.field import stats as fstats, add as fadd, fit as ffit
HERE = Path(__file__).parent; LOG = []; SEED = 20261222; NS = (1, 5, 20); DRAWS = 5; CAP = 4000; JOBS = 8
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s); open(HERE / "results" / "search_test.txt", "w").write("\n".join(LOG) + "\n")
SEL = json.load(open(HERE / "design" / "search24.json"))["tasks"]; tasks = [(d["generator"], d["setting"]) for d in SEL]; cat = np.array([d["category"] for d in SEL]); gen = np.array([t[0] for t in tasks]); T = len(tasks); ix = {t: i for i, t in enumerate(tasks)}
# ---------------- data: run ends of the responses, and of the prompt reading
RESP = [[] for _ in tasks]; PROMPT = [[] for _ in tasks]; LAST = [[] for _ in tasks]
for f in sorted(glob.glob(str(HERE / "runs" / "runends" / "*_main_*.npz"))):
    z = np.load(f, allow_pickle=True); tr = z["trial"]; keys = [str(k) for k in z["keys"]]; bb = np.flatnonzero(np.r_[True, tr[1:] != tr[:-1], True]); Zf = None
    for x, y in zip(bb[:-1], bb[1:]):
        p = RD.parse(keys[tr[x]])
        if p is None or (p[0], p[1]) not in ix: continue
        if Zf is None: Zf = z["Z"]
        RESP[ix[(p[0], p[1])]].append(Zf[x:y, :48].astype(np.float32))
z = np.load(HERE / "runs" / "runends" / "prompt_h100_search24.npz", allow_pickle=True); tr = z["trial"]; keys = [str(k) for k in z["keys"]]; bb = np.flatnonzero(np.r_[True, tr[1:] != tr[:-1], True]); Zp = z["Z"][:, :48]; Zl = z["last"][:, :48]
for x, y in zip(bb[:-1], bb[1:]):
    p = RD.parse(keys[tr[x]]); i = ix[(p[0], p[1])]; PROMPT[i].append(Zp[x:y].astype(np.float32)); LAST[i].append(Zl[tr[x]][None].astype(np.float32))
say(f"===== {T} tasks | responses per task {min(len(r) for r in RESP)} to {max(len(r) for r in RESP)} | problems with stored prompt-reading states per task {min(len(r) for r in PROMPT)} to {max(len(r) for r in PROMPT)} "
    f"| run ends inside the problem text per problem, median {int(np.median([len(a) for r in PROMPT for a in r]))}")
rng0 = np.random.default_rng(SEED); SAMP = {"reasoning": [[sample(a, rng0) for a in r] for r in RESP], "prompt reading": [[sample(a, rng0) for a in r] for r in PROMPT], "last prompt token": LAST}
def XY(lst): return np.concatenate(lst), np.concatenate([np.full(len(a), k) for k, a in enumerate(lst)])
def pair_sim(A, B, seed): return float(np.clip(2 * (1 - decode(*XY(A), *XY(B), seed)), 0, 1))
def one_decoder(known, target_lists, seed):
    """known: list (per known task) of lists of states; target_lists: list of lists of states (one per draw). Returns per draw the mean probability of every known task."""
    r = np.random.default_rng(seed); X = []; y = []
    for k, lst in enumerate(known):
        a = np.concatenate(lst); a = a[r.choice(len(a), min(CAP, len(a)), replace=False)]; X.append(a); y.append(np.full(len(a), k))
    X = np.concatenate(X); y = np.concatenate(y); sc = StandardScaler().fit(X); m = LogisticRegression(C=1.0, max_iter=300).fit(sc.transform(X), y)
    return [m.predict_proba(sc.transform(np.concatenate(tl))).mean(0) for tl in target_lists]
def operators(lst):
    """the fitted operators of one set of responses: nonlinear Koopman, linear Koopman (A_G), and the field A_G and A in z-scored CogEval coordinates"""
    S = KP.stats_of([(k, a) for k, a in enumerate(lst)]); st = [fstats(((a - KP.MU) / KP.SD)[:-1], ((a - KP.MU) / KP.SD)[1:] - ((a - KP.MU) / KP.SD)[:-1]) for a in lst if len(a) > 2]; F = ffit(fadd(st))
    return {"nonlinear Koopman": KP.fit(S["koop300"]["all"])[1].ravel(), "linear Koopman": KP.fit(S["klin48"]["all"])[1].ravel(), "cosine of A_G": F["AG"].ravel(), "cosine of A": F["A"].ravel()}
def cosines(v, K, centered):
    c = np.mean(K, 0) if centered else 0; a = v - c; B = np.array(K) - c; return (B @ a) / (np.linalg.norm(B, axis=1) * np.linalg.norm(a))
def score(sim_rows):
    """sim_rows[i]: similarity of target i to every task (its own entry ignored). Returns share first, mean rank, category AUC, ranks."""
    ranks = []; aucs = []
    for i in range(T):
        s = np.array(sim_rows[i], float); o = np.array([j for j in range(T) if j != i]); nb = [j for j in o if gen[j] == gen[i]][0]; ranks.append(1 + int(np.sum(s[o] > s[nb])))
        rest = np.array([j for j in o if j != nb]); a = s[rest][cat[rest] == cat[i]]; b = s[rest][cat[rest] != cat[i]]; aucs.append(np.mean([(x > y_) + .5 * (x == y_) for x in a for y_ in b]))
    return float(np.mean(np.array(ranks) == 1)), float(np.mean(ranks)), float(np.mean(aucs)), ranks
def subset(lst, n, r): return [lst[k] for k in r.choice(len(lst), min(n, len(lst)), replace=False)]
OUT = dict(seed=SEED, per_trial=PER_TRIAL, cap=CAP, ns=NS, draws=DRAWS, tasks=[f"{g}|{s}" for g, s in tasks], results={})
def report(name, n, sims):          # sims: list over draws of [T x T] similarity rows
    sc = [score(s) for s in sims]; top = np.mean([x[0] for x in sc]); rk = np.mean([x[1] for x in sc]); au = np.mean([x[2] for x in sc]); OUT["results"][f"{name} | n={n}"] = dict(first=top, mean_rank=rk, category_auc=au, ranks=[x[3] for x in sc])
    say(f"  {name:<34} {str(n):>4}   neighbor first {top:.2f}   mean rank {rk:5.2f}   category above the rest {au:.2f}")
say(f"\n===== all the data of the target (chance: neighbor first {1 / (T - 1):.2f}, mean rank {T / 2:.1f}, category 0.50)")
say(f"  {'measure':<34} {'n':>4}")
# pairwise decoders with all data
for name in ("reasoning", "prompt reading", "last prompt token"):
    S_ = SAMP[name]; pairs = [(i, j) for i in range(T) for j in range(i + 1, T)]; v = Parallel(n_jobs=JOBS)(delayed(pair_sim)(S_[i], S_[j], SEED + 1000 * i + j) for i, j in pairs); M = np.zeros((T, T))
    for (i, j), s in zip(pairs, v): M[i, j] = M[j, i] = s
    report(f"decoder, {name}", "all", [M]); OUT[f"matrix decoder, {name}"] = M.tolist()
# one decoder for all known tasks, all data of the target
for name in ("reasoning", "prompt reading"):
    S_ = SAMP[name]; rows = Parallel(n_jobs=JOBS)(delayed(one_decoder)([S_[j] for j in range(T) if j != i], [S_[i]], SEED + i) for i in range(T)); M = np.zeros((T, T))
    for i in range(T): M[i, [j for j in range(T) if j != i]] = rows[i][0]
    report(f"one decoder, {name}", "all", [M])
# operators with all data
OPS = Parallel(n_jobs=JOBS)(delayed(operators)(RESP[i]) for i in range(T))
for q in ("nonlinear Koopman", "linear Koopman", "cosine of A_G", "cosine of A"):
    for cen in (False, True):
        M = np.zeros((T, T))
        for i in range(T):
            o = [j for j in range(T) if j != i]; M[i, o] = cosines(OPS[i][q], [OPS[j][q] for j in o], cen)
        report(f"{q}, {'centered' if cen else 'raw'}", "all", [M])
# ---------------- little data of the target
say("\n===== little data of the target: n responses (or n problems for prompt reading), 5 random draws each")
for n in NS:
    r = np.random.default_rng(SEED + n); DR = {name: [[subset(SAMP[name][i], n, r) for i in range(T)] for _ in range(DRAWS)] for name in ("reasoning", "prompt reading", "last prompt token")}; RAW = [[subset(RESP[i], n, r) for i in range(T)] for _ in range(DRAWS)]
    for name in ("reasoning", "prompt reading"):
        rows = Parallel(n_jobs=JOBS)(delayed(one_decoder)([SAMP[name][j] for j in range(T) if j != i], [DR[name][d][i] for d in range(DRAWS)], SEED + i) for i in range(T)); Ms = []
        for d in range(DRAWS):
            M = np.zeros((T, T))
            for i in range(T): M[i, [j for j in range(T) if j != i]] = rows[i][d]
            Ms.append(M)
        report(f"one decoder, {name}", n, Ms)
    if n >= 5:
        for name in ("reasoning", "prompt reading", "last prompt token"):
            jobs = [(d, i, j) for d in range(DRAWS) for i in range(T) for j in range(T) if j != i]; v = Parallel(n_jobs=JOBS)(delayed(pair_sim)(DR[name][d][i], SAMP[name][j], SEED + 7 * d + 1000 * i + j) for d, i, j in jobs); Ms = [np.zeros((T, T)) for _ in range(DRAWS)]
            for (d, i, j), s in zip(jobs, v): Ms[d][i, j] = s
            report(f"decoder, {name}", n, Ms)
        ops = Parallel(n_jobs=JOBS)(delayed(operators)(RAW[d][i]) for d in range(DRAWS) for i in range(T))
        for q in ("nonlinear Koopman", "linear Koopman", "cosine of A_G"):
            Ms = []
            for d in range(DRAWS):
                M = np.zeros((T, T))
                for i in range(T):
                    o = [j for j in range(T) if j != i]; M[i, o] = cosines(ops[d * T + i][q], [OPS[j][q] for j in o], True)
                Ms.append(M)
            report(f"{q}, centered", n, Ms)
json.dump(OUT, open(HERE / "results" / "search_test.json", "w"))
