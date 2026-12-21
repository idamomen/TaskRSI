"""Readings of a task from its run ends at layer 16, and the similarity of two tasks.

A task is one generator at one setting. Its run ends come from the files made by pipeline/runends_extract.py on the two servers (Z: 96 coordinates, the first
48 are the CogEval coordinates of Qwen). Coordinates are z-scored: the first 48 with the mean and SD of the stored CogEval run ends, the 48 added ones with the
mean and SD of the open tasks of this sample.
Readings per task, for all its responses and for its two halves (responses with even and with odd sample index):
    state   the average run-end state
    field   the linear field of the step from one run end to the next (ridge 1), with the per-coordinate relaxation removed
each in the 48 CogEval coordinates (48) and in all 96 (96).
Similarity of two tasks under a reading: the cosine of their readings after the mean reading of the open tasks is subtracted from both.
Sealed generators are not loaded unless unseal=True."""
import glob, json, re
from pathlib import Path
import numpy as np
from .field import stats, add, fit
HERE = Path(__file__).resolve().parent.parent; DATA = Path("/Users/idamo/Documents/LatentSafe/data")
SEALED = set(json.load(open(HERE / "design" / "sealed.json"))["sealed"]); READINGS = ("state48", "field48", "state96", "field96")
def parse(key):
    """key of a response -> (generator, setting, sample index); keys are <setting>_<generator>_s<index>"""
    m = re.match(r"^(c0|c1|d)_(.+)_s(\d+)$", key); return (m.group(2), m.group(1), int(m.group(3))) if m else None
def load_runends(pattern, unseal=False):
    """run ends of every Reasoning Gym response in the files matching pattern -> list of (generator, setting, sample index, server, Z of the response)"""
    out = []
    for f in sorted(glob.glob(str(pattern))):
        z = np.load(f, allow_pickle=True); Z = z["Z"]; tr = z["trial"]; keys = [str(k) for k in z["keys"]]; b = np.flatnonzero(np.r_[True, tr[1:] != tr[:-1], True]); srv = "a100" if "a100" in Path(f).name else "h100"
        for a, c in zip(b[:-1], b[1:]):
            p = parse(keys[tr[a]])
            if p is None or (p[0] in SEALED and not unseal): continue
            out.append((p[0], p[1], p[2], srv, Z[a:c].astype(np.float32)))
    return out
def scaling(R):
    """mean and SD per coordinate: the first 48 from the stored CogEval run ends, the rest from the open responses in R"""
    cz = np.load(DATA / "runends" / "cogeval_qwen.npz")["Z"].astype(np.float64); mu = cz.mean(0); sd = cz.std(0); d = R[0][4].shape[1]
    if d > 48:
        n = 0; s = 0; ss = 0
        for g, st, i, srv, Z in R:
            if g in SEALED: continue
            X = Z[:, 48:].astype(np.float64); n += len(X); s = s + X.sum(0); ss = ss + (X * X).sum(0)
        m2 = s / n; mu = np.r_[mu, m2]; sd = np.r_[sd, np.sqrt(ss / n - m2 * m2)]
    return mu, sd
def task_readings(R, mu, sd):
    """-> tasks (sorted list of (generator, setting)), V[reading][part] = array [tasks, dims] with part in ('all', 'h0', 'h1'), N = responses and run ends per task"""
    by = {}
    for g, st, i, srv, Z in R: by.setdefault((g, st), []).append((i, (Z.astype(np.float64) - mu) / sd))
    tasks = sorted(by); V = {r: {p: [] for p in ("all", "h0", "h1")} for r in READINGS}; N = []
    for t in tasks:
        rs = sorted(by[t], key=lambda x: x[0]); N.append((len(rs), sum(len(z) for _, z in rs)))
        for part, sel in (("all", rs), ("h0", rs[0::2]), ("h1", rs[1::2])):
            for d in (48, 96):
                if rs[0][1].shape[1] < d: V[f"state{d}"][part].append(np.full(d, np.nan)); V[f"field{d}"][part].append(np.full(d * d, np.nan)); continue
                zs = [z[:, :d] for _, z in sel]; V[f"state{d}"][part].append(np.concatenate(zs).mean(0))
                S = [stats(z[:-1], z[1:] - z[:-1]) for z in zs if len(z) > 2]; V[f"field{d}"][part].append(fit(add(S))["AG"].ravel())
    return tasks, {r: {p: np.array(v) for p, v in V[r].items()} for r in READINGS}, np.array(N)
def sim(A, B, center):
    """cosine of every row of A with every row of B after the center is subtracted from both"""
    a = A - center; b = B - center; a = a / np.linalg.norm(a, axis=1, keepdims=True); b = b / np.linalg.norm(b, axis=1, keepdims=True); return a @ b.T
