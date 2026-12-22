"""compare_descriptions.py: how well each description of a task tells tasks apart, and the gradient of similarity (open tasks of the main run).

Descriptions: linear field (field48), linear Koopman operator (klin48), nonlinear Koopman operator (koop300), its 4 shared coordinates (koop4), and the
average state (state48). Each with the relaxation removed where it is a map, and with the mean over tasks subtracted before the cosine.
All similarities are taken across halves: the first half of the responses of one task against the second half of the other, so no response is on both sides.
A  Gradient: mean similarity of two tasks by how they are related: the same task (its two halves), the same generator at its other difficulty setting,
   another generator of the same Reasoning Gym category, a generator of another category.
B  Telling tasks apart: the first half of each task is matched to the most similar second half among all tasks. Share matched to its own task, to its own
   generator, to its own category. And the same-task similarity minus the largest similarity with a task of another generator, in units of the spread of
   the similarities with tasks of other generators (how far a task stands out from the nearest other one).
-> results/compare_descriptions.txt"""
import numpy as np
from pathlib import Path
from taskrsi import readings as RD, tasks as TK
HERE = Path(__file__).parent; LOG = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s); open(HERE / "results" / "compare_descriptions.txt", "w").write("\n".join(LOG) + "\n")
R = RD.load_runends(HERE / "runs" / "runends" / "*_main_*.npz"); mu, sd = RD.scaling(R); tasks, V, N = RD.task_readings(R, mu, sd); z = np.load(HERE / "results" / "koopman_readings_main_open.npz")
for nm in ("klin48", "koop300", "koop4"): V[nm] = {p: z[f"{nm}_{p}"] for p in ("all", "h0", "h1")}
gen = np.array([t[0] for t in tasks]); cat = np.array([TK.category(g) for g in gen]); T = len(tasks); eye = np.eye(T, dtype=bool); sg = (gen[:, None] == gen[None, :]) & ~eye; sc = (cat[:, None] == cat[None, :]) & (gen[:, None] != gen[None, :]); oc = cat[:, None] != cat[None, :]; og = gen[:, None] != gen[None, :]
say(f"{T} open tasks of {len(set(gen))} generators in {len(set(cat))} categories | pairs: same generator other setting {int(sg.sum() / 2)}, same category other generator {int(sc.sum() / 2)}, other category {int(oc.sum() / 2)}")
say("\nA. gradient of similarity (mean) and B. telling tasks apart")
say(f"{'description':<34}{'same task':>10}{'same gen.':>10}{'same cat.':>10}{'other cat.':>11} | {'own task':>9}{'own gen.':>9}{'own cat.':>9} | {'stands out':>10}")
NAMES = (("field48", "linear field"), ("klin48", "linear Koopman operator"), ("koop300", "nonlinear Koopman operator"), ("koop4", "nonlinear Koopman, 4 coordinates"), ("state48", "average state"))
for r, lab in NAMES:
    a = V[r]["h0"] - V[r]["h0"].mean(0); b = V[r]["h1"] - V[r]["h1"].mean(0); S = RD.sim(a, b, 0); X = (S + S.T) / 2; m = S.argmax(1)
    out = np.array([(S[i, i] - S[i, og[i]].max()) / S[i, og[i]].std() for i in range(T)])
    say(f"{lab:<34}{np.diag(S).mean():>+10.2f}{X[sg].mean():>+10.2f}{X[sc].mean():>+10.2f}{X[oc].mean():>+11.2f} | {np.mean(m == np.arange(T)):>9.2f}{np.mean(gen[m] == gen):>9.2f}{np.mean(cat[m] == cat):>9.2f} | {np.median(out):>10.1f}")
