"""pilot_states.py: checks of the pipeline on the states of the pilot, before the main run.

Run ends are extracted with the script of the earlier benchmarks (pipeline/runends_extract.py) from the states the two servers stored in the CogEval
coordinates of Qwen. Stored run ends of the earlier benchmarks: DATA/runends/<benchmark>_qwen.npz.
A  The 48 stored 3-SAT problems run again (24 per server; ratio 3.0 with 4 and 6 variables). Per set of responses: the average run-end state and the linear
   field (relaxation removed). Compared with the stored responses to the same problems, with yardsticks from the stored data alone: two halves of the same
   stored responses (noise), the stored 4-variable against the stored 6-variable task, stored 3-SAT against stored TSP.
   Distance of two average states: root mean square over the 48 components of the difference in SD of the CogEval run ends. Fields: cosine of the two maps.
B  The two servers: the same comparison between the responses of the H100 server and of the A100 server.
C  Where the new tasks sit: average state of every Reasoning Gym response pooled, against the five stored benchmarks.
-> results/pilot_states.txt"""
import subprocess, sys
from pathlib import Path
import numpy as np
from taskrsi.field import stats, add, fit
HERE = Path(__file__).parent; DATA = Path("/Users/idamo/Documents/LatentSafe/data"); LOG = []; RNG = np.random.default_rng(0)
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s); open(HERE / "results" / "pilot_states.txt", "w").write("\n".join(LOG) + "\n")
def load(f):
    z = np.load(f, allow_pickle=True); return dict(Z=z["Z"].astype(np.float64), trial=z["trial"], keys=[str(k) for k in z["keys"]])
def sub(R, pick):
    """the run ends of the responses whose key satisfies pick"""
    ok = np.array([pick(k) for k in R["keys"]]); m = ok[R["trial"]]; return dict(Z=R["Z"][m], trial=R["trial"][m], keys=R["keys"], n=int(ok.sum()))
def field(R, half=None):
    b = np.flatnonzero(np.r_[True, R["trial"][1:] != R["trial"][:-1], True]); S = [stats(R["Z"][a:c][:-1], R["Z"][a:c][1:] - R["Z"][a:c][:-1]) for a, c in zip(b[:-1], b[1:]) if c - a > 2]
    if half is not None: S = S[half::2]
    return fit(add(S))["AG"]
def mean(R, half=None):
    if half is None: return R["Z"].mean(0)
    u = np.unique(R["trial"]); return R["Z"][np.isin(R["trial"], u[half::2])].mean(0)
cos = lambda a, b: float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))
for srv in ("h100", "a100"):
    out = HERE / "results" / f"runends_pilot_{srv}.npz"
    subprocess.run([sys.executable, str(HERE / "pipeline" / "runends_extract.py"), str(HERE / "runs" / "pilot_fieldcb_qwen" / srv), str(HERE / "pipeline" / "maps" / "algotrace_map_qwen.npz"), str(out)], check=True)
N = {s: load(HERE / "results" / f"runends_pilot_{s}.npz") for s in ("h100", "a100")}; ST = {b: load(DATA / "runends" / f"{b}_qwen.npz") for b in ("cogeval", "sat", "tsp", "aime", "schema")}
SD = ST["cogeval"]["Z"].std(0); dist = lambda a, b: float(np.sqrt(np.mean(((a - b) / SD) ** 2)))
say("===== A and B. the stored 3-SAT problems run again (distance of average states in SD of the CogEval run ends; cosine of the fields with the relaxation removed)")
for g in ("n4", "n6"):
    pk = lambda k, g=g: k.startswith(f"{g}_sat_r3.0_s") and int(k.rsplit("_s", 1)[1]) < 24; old = sub(ST["sat"], pk); new = {s: sub(N[s], lambda k, g=g: k.startswith(f"ref_{g}_sat_r3.0_s")) for s in N}
    other = sub(ST["sat"], lambda k, g=g: k.startswith(f"{'n6' if g == 'n4' else 'n4'}_sat_r3.0_s")); tsp = ST["tsp"]
    say(f"  {g}: stored {old['n']} responses, {len(old['Z']):,} run ends | new on h100 {new['h100']['n']} responses, {len(new['h100']['Z']):,} run ends | new on a100 {new['a100']['n']}, {len(new['a100']['Z']):,}")
    say(f"     average state | new h100 against stored {dist(mean(new['h100']), mean(old)):.3f} | new a100 against stored {dist(mean(new['a100']), mean(old)):.3f} | h100 against a100 {dist(mean(new['h100']), mean(new['a100'])):.3f}"
        f" | yardsticks: two halves of the stored responses {dist(mean(old, 0), mean(old, 1)):.3f}, the other 3-SAT size {dist(mean(old), mean(other)):.3f}, TSP {dist(mean(old), mean(tsp)):.3f}")
    say(f"     field         | new h100 against stored {cos(field(new['h100']), field(old)):.3f} | new a100 against stored {cos(field(new['a100']), field(old)):.3f} | h100 against a100 {cos(field(new['h100']), field(new['a100'])):.3f}"
        f" | yardsticks: two halves of the stored responses {cos(field(old, 0), field(old, 1)):.3f}, the other 3-SAT size {cos(field(old), field(other)):.3f}, TSP {cos(field(old), field(tsp)):.3f}")
say("\n===== C. where the new tasks sit (all Reasoning Gym responses of the pilot pooled; distance of average states in SD of the CogEval run ends)")
rg = {s: sub(N[s], lambda k: not k.startswith("ref_")) for s in N}; allrg = np.concatenate([rg[s]["Z"] for s in rg])
say(f"  run ends: h100 {len(rg['h100']['Z']):,} of {rg['h100']['n']} responses, a100 {len(rg['a100']['Z']):,} of {rg['a100']['n']} | h100 against a100 {dist(mean(rg['h100']), mean(rg['a100'])):.3f}")
say("  against the stored benchmarks: " + " | ".join(f"{b} {dist(allrg.mean(0), ST[b]['Z'].mean(0)):.3f}" for b in ST) + " | between stored benchmarks: " + " | ".join(f"{a}-{b} {dist(ST[a]['Z'].mean(0), ST[b]['Z'].mean(0)):.3f}" for a, b in (("cogeval", "sat"), ("cogeval", "tsp"), ("sat", "tsp"), ("cogeval", "schema"))))
say(f"  spread of the run ends per component, new tasks against CogEval (ratio of SD, median over the 48 components): {np.median(allrg.std(0) / SD):.2f}")
