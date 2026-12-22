"""analysis.py <part> open | sealed: the three questions of the README, in the form fixed there.

  open     uses only the open generators. Questions 1 (neighbors, finer patterns) and 2 (text), and the choice of the reading for question 3 by leaving one
           open generator out at a time. Writes design/frozen_<part>.json. This file is committed before the sealed generators are scored or loaded.
  sealed   needs design/frozen_<part>.json and results/<part>_scored.csv made with --unseal. Question 3 on the sealed tasks and the placing of the sealed
           graph and logic tasks against the five stored benchmarks.

Readings and similarity: taskrsi/readings.py. Halves of a task: its responses with even and with odd sample index. A similarity "across halves" compares the
first half of one task with the second half of the other (and the reverse, averaged), so the two sides share no response.

1a Neighbors. Per open generator: its own agreement (first half against second half of the same task, mean over its tasks) and its nearest other generator
   (largest similarity across halves with a task of another generator, mean over its tasks). Connected: nearest other >= half of own agreement.
   Against: fewer than half of the open generators are connected under the field in the 48 CogEval coordinates (field48).
1b Finer patterns. Per open generator with two settings: change = reading at the harder setting minus reading at the easier one. Likeness of the changes of
   two generators (cosine, across halves) against the nearness of the two generators (similarity of their mean readings, across halves).
   Against: rank correlation below 0.2, or p above 0.01 (2,000 permutations of the generators), or the changes are alike everywhere (mean likeness above 0.5
   in the quarter of pairs that are farthest apart).
2  Text. Similarity of the prompt texts of two tasks: TF-IDF (words and word pairs) of up to 48 of their questions. Pairs of tasks of different generators.
   Against: rank correlation of text similarity with the state similarity of one half >= 0.9 of the rank correlation between the similarities of the two halves.
3  Accuracy. A task's accuracy is predicted as the similarity-weighted mean accuracy of its 5 nearest open tasks of other generators (weights: similarity,
   negative ones set to 0). The same with text similarity, and the mean accuracy of all open tasks of other generators. Error: absolute difference.
   open: the reading with the smallest error over the open tasks is frozen. sealed: errors on the sealed tasks; 95% intervals from 5,000 resamplings of the
   sealed generators. Against: the interval of map minus text includes 0 or lies above it, or the map's error is not below that of the mean.
   For the record (not part of the criterion): the error of a prediction from the task's own response lengths (share at the token limit, log mean length),
   which needs no states. If the map does not beat it, what the map says about accuracy may be no more than how long the model writes.
P  Placing (sealed). Similarity of each sealed graph and logic task with each stored benchmark (benchmark reading from its pooled stored run ends).
   Stated before unsealing: graph tasks nearer to CogEval and TSP than to 3-SAT; logic tasks nearer to 3-SAT than to TSP. Intervals over generators."""
import glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from taskrsi import readings as RD
from taskrsi.field import stats, add, fit
HERE = Path(__file__).parent; part, mode = sys.argv[1], sys.argv[2]; UNSEAL = mode == "sealed"; RNG = np.random.default_rng(0); LOG = []; K = 5; TAG = os.environ.get("TASKRSI_TAG", "")          # TAG: a suffix for the outputs of a test on part of the data
PATTERN = HERE / "results" / "runends_pilot_*.npz" if part == "pilot" else HERE / "runs" / "runends" / f"*_{part}_*.npz"
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s); open(HERE / "results" / f"analysis_{part}{TAG}_{mode}.txt", "w").write("\n".join(LOG) + "\n")
# ---------------- data
R = RD.load_runends(PATTERN, unseal=UNSEAL); mu, sd = RD.scaling(R); tasks, V, N = RD.task_readings(R, mu, sd); gen = np.array([t[0] for t in tasks]); T = len(tasks)
MAIN = os.environ.get("TASKRSI_MAIN", "field48")          # the reading the verdict lines use. The run was fixed on field48; koop300 (the nonlinear Koopman operator) was set as the main reading afterwards
if os.environ.get("TASKRSI_KOOPMAN"):                     # the Koopman operators of the companion project's dictionary, fitted on the same run ends (taskrsi/koopman.py)
    from taskrsi import koopman as KP
    cache = HERE / "results" / f"koopman_readings_{part}_{mode}.npz"
    if cache.exists(): z = np.load(cache); KV = {nm: {p_: z[f"{nm}_{p_}"] for p_ in ("all", "h0", "h1")} for nm in KP.NAMES}
    else: KV = KP.task_readings(R, tasks); np.savez(cache, **{f"{nm}_{p_}": KV[nm][p_] for nm in KP.NAMES for p_ in ("all", "h0", "h1")})
    V.update(KV)
sealed = np.array([g in RD.SEALED for g in gen]); opn = ~sealed; READ = [r for r in V if np.isfinite(V[r]["all"]).all()]
S = pd.read_csv(HERE / "results" / f"{part}_scored.csv"); S = S[S.set == "rg"]; acc_of = S.groupby(["generator", "setting"]).correct.apply(lambda x: pd.to_numeric(x, errors="coerce").mean())
cap_of = S.groupby(["generator", "setting"]).hit_cap.mean(); acc = np.array([acc_of.get(t, np.nan) for t in tasks]); cat_of = S.groupby("generator").category.first(); cat = np.array([cat_of.get(g, "") for g in gen])
docs = {}
for f in sorted(glob.glob(str(HERE / "jobs" / f"{part}*.jsonl"))):
    for l in open(f):
        j = json.loads(l)
        if j["set"] == "rg" and len(docs.setdefault((j["task"], j["graph"]), [])) < 48: docs[(j["task"], j["graph"])].append(j["users"][0])
X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform([" \n".join(docs[t]) for t in tasks]); TEXT = (X @ X.T).toarray()
if part == "pilot": lvl = {t: {"c0": 0, "d": 1, "c1": 2}[t[1]] for t in tasks}
else: lvl = {(d["generator"], d["setting"]): d["pilot_tokens"] for d in json.load(open(HERE / "design" / "main.json"))["tasks"]}
say(f"===== {part}, {mode}: {T} tasks of {len(set(gen))} generators ({int(opn.sum())} open tasks of {len(set(gen[opn]))} generators" + (f", {int(sealed.sum())} sealed tasks of {len(set(gen[sealed]))} generators" if UNSEAL else "") + f") | responses per task: median {int(np.median(N[:, 0]))}, "
    f"run ends per task: median {int(np.median(N[:, 1])):,}, smallest {int(N[:, 1].min()):,} | readings: {READ}")
cen = {r: {p: V[r][p][opn].mean(0) for p in ("all", "h0", "h1")} for r in READ}                                     # the mean reading of the open tasks
SIM = {r: RD.sim(V[r]["all"], V[r]["all"], cen[r]["all"]) for r in READ}
X01 = {r: (lambda m: (m + m.T) / 2)(RD.sim(V[r]["h0"] - cen[r]["h0"], V[r]["h1"] - cen[r]["h1"], 0)) for r in READ}   # across halves (first half of one task, second half of the other), symmetric
SELF = {r: np.diag(RD.sim(V[r]["h0"] - cen[r]["h0"], V[r]["h1"] - cen[r]["h1"], 0)) for r in READ}
other = gen[:, None] != gen[None, :]; iu = np.triu_indices(T, 1)
def boot(v, groups, n=5000):
    """mean of v and its 95% interval from resampling the groups"""
    u = sorted(set(groups)); m = {g: v[groups == g] for g in u}; b = [np.concatenate([m[u[i]] for i in RNG.integers(0, len(u), len(u))]).mean() for _ in range(n)]; return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
def predict(Smat, targets, pool):
    """similarity-weighted mean accuracy of the K nearest tasks of the pool that belong to other generators"""
    out = []
    for i in targets:
        c = np.array([j for j in pool if gen[j] != gen[i] and np.isfinite(acc[j])]); o = c[np.argsort(-Smat[i, c])[:K]]; w = np.clip(Smat[i, o], 0, None); out.append(float(acc[o] @ w / w.sum()) if w.sum() > 0 else float(acc[o].mean()))
    return np.array(out)
tok_of = S.groupby(["generator", "setting"]).n_generated.mean(); LEN = np.array([[1.0, cap_of.get(t, np.nan), np.log(tok_of.get(t, np.nan))] for t in tasks])
def predict_len(targets, pool):
    """accuracy from the task's own response lengths (share at the token limit, log of the mean length): least squares on the pool's tasks of other generators"""
    out = []
    for i in targets:
        c = np.array([j for j in pool if gen[j] != gen[i] and np.isfinite(acc[j])]); w = np.linalg.lstsq(LEN[c], acc[c], rcond=None)[0]; out.append(float(np.clip(LEN[i] @ w, 0, 1)))
    return np.array(out)
OPEN = np.flatnonzero(opn); RES = dict(part=part, k=K, readings=READ)

if mode == "open":
    say("\n===== 1a. neighbors (open generators)")
    for r in READ:
        nn = np.array([np.max(X01[r][i, OPEN[other[i, OPEN]]]) for i in OPEN]); sf = SELF[r][OPEN]; g = gen[OPEN]; ug = sorted(set(g)); gs = np.array([sf[g == u].mean() for u in ug]); gn = np.array([nn[g == u].mean() for u in ug]); con = gn >= .5 * gs
        RES[f"1a_{r}"] = dict(connected=float(con.mean()), own=float(np.median(gs)), nearest=float(np.median(gn)))
        say(f"  {r}: own agreement of a generator (two halves), median {np.median(gs):+.2f} | nearest other generator, median {np.median(gn):+.2f} | connected {con.mean():.2f} of {len(ug)} generators | not connected: {[u for u, c in zip(ug, con) if not c][:12]}")
    say(f"  -> {'holds' if RES['1a_' + MAIN]['connected'] >= .5 else 'AGAINST'}: under {MAIN} {RES['1a_' + MAIN]['connected']:.2f} of the open generators are connected (at least 0.50 needed)")
    say("\n===== 1b. finer patterns: the change from the easier to the harder setting (open generators with two settings)")
    two = [u for u in sorted(set(gen[OPEN])) if (gen[OPEN] == u).sum() >= 2]
    for r in READ:
        D = {p: [] for p in ("h0", "h1")}; M = {p: [] for p in ("h0", "h1")}
        for u in two:
            o = sorted(np.flatnonzero((gen == u) & opn), key=lambda q: lvl[tasks[q]]); i, j = o[0], o[-1]          # the easiest and the hardest setting of the generator
            for p in ("h0", "h1"): D[p].append(V[r][p][j] - V[r][p][i]); M[p].append((V[r][p][j] + V[r][p][i]) / 2 - cen[r][p])
        unit = lambda A: np.array(A) / np.linalg.norm(np.array(A), axis=1, keepdims=True); d0, d1, m0, m1 = unit(D["h0"]), unit(D["h1"]), unit(M["h0"]), unit(M["h1"]); L = (d0 @ d1.T + (d0 @ d1.T).T) / 2; Nn = (m0 @ m1.T + (m0 @ m1.T).T) / 2
        k = np.triu_indices(len(two), 1); rho = spearmanr(L[k], Nn[k])[0]; cnt = 0
        for _ in range(2000):
            q = RNG.permutation(len(two)); cnt += spearmanr(L[k], Nn[q][:, q][k])[0] >= rho
        far = L[k][Nn[k] <= np.quantile(Nn[k], .25)].mean(); near = L[k][Nn[k] >= np.quantile(Nn[k], .9)].mean(); pv = (cnt + 1) / 2001
        RES[f"1b_{r}"] = dict(rho=float(rho), p=float(pv), far=float(far), near=float(near), own=float(np.median(np.diag(d0 @ d1.T))))
        say(f"  {r}: {len(two)} generators | a generator's own change, first half against second half, median cosine {np.median(np.diag(d0 @ d1.T)):+.2f} | rank correlation of the likeness of two changes with the nearness of the two generators {rho:+.2f} (p {pv:.4f}) | "
            f"mean likeness: nearest tenth of the pairs {near:+.2f}, farthest quarter {far:+.2f}")
    q = RES["1b_" + MAIN]; say(f"  -> {'holds' if q['rho'] >= .2 and q['p'] <= .01 and q['far'] <= .5 else 'AGAINST'}: under {MAIN} rank correlation {q['rho']:+.2f} (at least 0.20 needed), p {q['p']:.4f} (at most 0.01), farthest quarter {q['far']:+.2f} (at most 0.50)")
    say("\n===== 2. text (pairs of open tasks of different generators)"); pr = (other & opn[:, None] & opn[None, :])[iu]; tx = TEXT[iu][pr]; same = (cat[:, None] == cat[None, :])[iu][pr].astype(float)
    def partial(y, x, z): ry, rx, rz = rankdata(y), rankdata(x), rankdata(z); res = lambda a, b: a - np.polyval(np.polyfit(b, a, 1), b); return float(np.corrcoef(res(ry, rz), res(rx, rz))[0, 1])
    for r in READ:
        s0 = RD.sim(V[r]["h0"], V[r]["h0"], cen[r]["h0"])[iu][pr]; s1 = RD.sim(V[r]["h1"], V[r]["h1"], cen[r]["h1"])[iu][pr]; sa = SIM[r][iu][pr]; rel = spearmanr(s0, s1)[0]; rt = (spearmanr(tx, s0)[0] + spearmanr(tx, s1)[0]) / 2
        RES[f"2_{r}"] = dict(rel=float(rel), text=float(rt), ratio=float(rt / rel)); say(f"  {r}: {int(pr.sum()):,} pairs | similarity of one half against the other half {rel:+.2f} | text similarity against the similarity of one half {rt:+.2f} | ratio {rt / rel:.2f} | "
            f"same category given text: {partial(sa, same, tx):+.2f}; text given same category: {partial(sa, tx, same):+.2f}")
    q = RES["2_" + MAIN]; say(f"  -> {'holds' if q['ratio'] < .9 else 'AGAINST'}: under {MAIN} the text explains {q['ratio']:.2f} of what one half explains of the other (below 0.90 needed)")
    say(f"\n===== 3. choice of the reading on the open tasks (each open task predicted from the {K} nearest open tasks of other generators)"); ok = OPEN[np.isfinite(acc[OPEN])]; base = np.array([acc[[j for j in ok if gen[j] != gen[i]]].mean() for i in ok]); eb = np.abs(base - acc[ok]); et = np.abs(predict(TEXT, ok, ok) - acc[ok])
    say(f"  accuracy of the open tasks: mean {acc[ok].mean():.2f}, SD {acc[ok].std():.2f}, at 0: {np.mean(acc[ok] == 0):.2f}, at 1: {np.mean(acc[ok] == 1):.2f} | responses that hit the token limit: {np.mean([cap_of.get(tasks[i], np.nan) for i in ok]):.2f}")
    el = np.abs(predict_len(ok, ok) - acc[ok]); say(f"  error of the mean of the other open tasks {eb.mean():.3f} | of the {K} nearest by text {et.mean():.3f} | from the task's own response lengths, which needs no states (for the record) {el.mean():.3f}"); E = {}
    for r in READ: E[r] = float(np.abs(predict(SIM[r], ok, ok) - acc[ok]).mean()); say(f"  {r}: error {E[r]:.3f}")
    best = min(E, key=E.get); RES.update(frozen_reading=best, open_errors=E, open_error_text=float(et.mean()), open_error_mean=float(eb.mean())); say(f"  -> frozen for the sealed tasks: {best}, {K} nearest open tasks")
    json.dump(RES, open(HERE / "design" / f"frozen_{part}{TAG}.json", "w"), indent=1)
else:
    FZ = json.load(open(HERE / "design" / f"frozen_{part}{TAG}.json")); r = FZ["frozen_reading"]; SL = np.flatnonzero(sealed & np.isfinite(acc)); assert len(SL), "score the sealed generators first: python score.py <part> --unseal"
    say(f"\n===== 3. accuracy of the sealed tasks from where they land (reading frozen on the open tasks: {r}; {K} nearest open tasks)"); ok = OPEN[np.isfinite(acc[OPEN])]
    em = np.abs(predict(SIM[r], SL, ok) - acc[SL]); et = np.abs(predict(TEXT, SL, ok) - acc[SL]); eb = np.abs(acc[ok].mean() - acc[SL]); g = gen[SL]
    say(f"  {len(SL)} sealed tasks of {len(set(g))} generators | their accuracy: mean {acc[SL].mean():.2f}, SD {acc[SL].std():.2f}")
    for nm, m in (("all sealed tasks", np.ones(len(SL), bool)), ("the two whole categories (graphs, logic)", np.isin(cat[SL], ["graphs", "logic"])), ("single generators", ~np.isin(cat[SL], ["graphs", "logic"]))):
        a, b, c = boot((em - et)[m], g[m]), boot((em - eb)[m], g[m]), boot((et - eb)[m], g[m])
        say(f"  {nm} ({int(m.sum())} tasks): error of the map {em[m].mean():.3f}, of the text {et[m].mean():.3f}, of the mean of the open tasks {eb[m].mean():.3f} | map minus text {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}] | map minus mean {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}] | text minus mean {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]")
    el = np.abs(predict_len(SL, ok) - acc[SL]); c = boot(em - el, g); say(f"  for the record, accuracy from the task's own response lengths (needs no states): error {el.mean():.3f} | map minus lengths {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]")
    a, b = boot(em - et, g), boot(em - eb, g); RES.update(q3=dict(map=float(em.mean()), text=float(et.mean()), mean=float(eb.mean()), map_minus_text=a, map_minus_mean=b))
    say(f"  -> {'holds' if a[2] < 0 and b[2] < 0 else 'AGAINST'}: map minus text {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}], map minus mean {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}] (both intervals must lie below 0)")
    say("  the other readings on the sealed tasks (not the frozen one, for the record): " + " | ".join(f"{q} {np.abs(predict(SIM[q], SL, ok) - acc[SL]).mean():.3f}" for q in READ if q != r))
    say("\n===== P. placing the sealed graph and logic tasks against the five stored benchmarks (48 CogEval coordinates)"); B = {}
    for b_ in ("cogeval", "sat", "tsp", "aime", "schema"):
        z = np.load(RD.DATA / "runends" / f"{b_}_qwen.npz", allow_pickle=True); Zb = (z["Z"].astype(np.float64) - mu[:48]) / sd[:48]; tr = z["trial"]; bb = np.flatnonzero(np.r_[True, tr[1:] != tr[:-1], True])
        B[b_] = dict(state48=Zb.mean(0), field48=fit(add([stats(Zb[x:y][:-1], Zb[x:y][1:] - Zb[x:y][:-1]) for x, y in zip(bb[:-1], bb[1:]) if y - x > 2]))["AG"].ravel())
        if "koop300" in V: kb = KP.benchmark_reading(z["Z"], tr); B[b_].update({nm: kb[nm]["all"] for nm in KP.NAMES})
    for q in [x for x in ("koop300", "klin48", "field48", "state48") if x in V]:
        sb = {b_: RD.sim(V[q]["all"], B[b_][q][None], cen[q]["all"])[:, 0] for b_ in B}
        for c_, test, lab in (("graphs", lambda i: (sb["cogeval"][i] + sb["tsp"][i]) / 2 - sb["sat"][i], "CogEval and TSP minus 3-SAT"), ("logic", lambda i: sb["sat"][i] - sb["tsp"][i], "3-SAT minus TSP")):
            m = np.flatnonzero(sealed & (cat == c_)); d = np.array([test(i) for i in m]); a = boot(d, gen[m]); RES[f"P_{q}_{c_}"] = a
            say(f"  {q}, sealed {c_} tasks ({len(m)} tasks of {len(set(gen[m]))} generators): similarity with " + ", ".join(f"{b_} {sb[b_][m].mean():+.2f}" for b_ in B) + f" | {lab}: {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}] | positive in {np.mean(d > 0):.2f} of the tasks")
    hold = [RES[f"P_{MAIN}_{c_}"][1] > 0 for c_ in ("graphs", "logic")]; say(f"  -> {'holds' if any(hold) else 'AGAINST'} under {MAIN}: graphs {'yes' if hold[0] else 'no'}, logic {'yes' if hold[1] else 'no'} (against only if neither interval lies above 0)")
    json.dump(RES, open(HERE / "results" / f"analysis_{part}{TAG}_sealed.json", "w"), indent=1, default=float)
