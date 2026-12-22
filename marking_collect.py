"""marking_collect.py: collects the marks of the sampled responses, checks them, and attaches them to the run ends.

Marks (one per sentence of the reasoning; the wording is the user's list):
    R remembering / reiterating the prompt      F computing something forward        C recomputing / rechecking something
    P predicting the outcome of some computation E evaluating the outcome of some computation (comparing predictions and choosing)
    N preparing next computation                 A preparing the response (like motor output)                O none of these
Reads runs/marking/out/<key>.json (first marking) and runs/marking/out2/<key>.json (second, independent marking of 40 responses): segments [first, last, mark]
that must cover the sentences 1..n without gaps. Reads the token positions (runs/marking/spans) and the run ends (runs/runends).
A  Validity: files present, segments complete. Share of sentences per mark.
B  Agreement of the two markings on the 40 responses marked twice: share of sentences with the same mark, Cohen's kappa, and the table of mark against mark.
C  Run ends: every run end of a sampled response gets the mark of the sentence its token is in (X: the token is in the final text after the reasoning).
-> results/marking_report.txt, results/marked_runends.npz (Z [n, 96], mark index, response index, token index; keys, generators, settings)"""
import glob, json, re
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; LOG = []; MARKS = "RFCPENAO"; NAMES = dict(R="reiterating the prompt", F="computing forward", C="rechecking", P="predicting the outcome", E="evaluating the outcome", N="preparing next computation", A="preparing the response", O="none of these")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s); open(HERE / "results" / "marking_report.txt", "w").write("\n".join(LOG) + "\n")
def sentences(reas):
    out = []
    for m in re.finditer(r"[^\n]+", reas):
        line, off = m.group(0), m.start(); pos = 0
        for e in [x.end() for x in re.finditer(r"[.!?:](?=\s)", line)] + [len(line)]:
            seg = line[pos:e]
            if seg.strip(): out.append((off + pos + (len(seg) - len(seg.lstrip())), off + pos + len(seg.rstrip())))
            pos = e
    return out
def read(folder, s):
    f = HERE / "runs" / "marking" / folder / f"{s['key']}.json"
    if not f.exists(): return None, "missing"
    try: d = json.load(open(f)); lab = np.full(s["n"], -1); nxt = 1
    except Exception as e: return None, f"unreadable ({e})"
    for a, b, m in d["segments"]:
        if a != nxt or b < a or b > s["n"] or m not in MARKS: return None, f"bad segment {[a, b, m]} (expected start {nxt}, {s['n']} sentences)"
        lab[a - 1:b] = MARKS.index(m); nxt = b + 1
    return (lab, "ok") if nxt == s["n"] + 1 else (None, f"ends at {nxt - 1} of {s['n']}")
S = json.load(open(HERE / "marking" / "sample.json")); L1 = {}; L2 = {}; bad = []
for s in S:
    lab, why = read("out", s)
    if lab is None: bad.append((s["key"], "first", why))
    else: L1[s["key"]] = lab
    if s["second"]:
        lab, why = read("out2", s)
        if lab is None: bad.append((s["key"], "second", why))
        else: L2[s["key"]] = lab
say(f"===== A. {len(S)} sampled responses | first marking valid for {len(L1)} | second marking valid for {len(L2)} of {sum(s['second'] for s in S)} | not valid: {bad[:20]}")
if L1:
    allm = np.concatenate(list(L1.values())); say("  share of the sentences per mark: " + " | ".join(f"{NAMES[m]} {np.mean(allm == i):.3f}" for i, m in enumerate(MARKS)) + f" ({len(allm):,} sentences)")
both = [k for k in L2 if k in L1]
if both:
    a = np.concatenate([L1[k] for k in both]); b = np.concatenate([L2[k] for k in both]); po = np.mean(a == b); pe = sum(np.mean(a == i) * np.mean(b == i) for i in range(8)); say(f"\n===== B. agreement of two independent markings: {len(both)} responses, {len(a):,} sentences | same mark {po:.3f} | Cohen's kappa {(po - pe) / (1 - pe):.3f}")
    say("  per mark: share of the first marking's sentences that the second marking gave the same mark: " + " | ".join(f"{NAMES[m]} {np.mean(b[a == i] == i):.2f} ({int((a == i).sum())})" for i, m in enumerate(MARKS) if (a == i).sum()))
    C = np.array([[np.sum((a == i) & (b == j)) for j in range(8)] for i in range(8)]); say("  first marking (rows) against second (columns), " + " ".join(MARKS)); [say("   " + MARKS[i] + " " + " ".join(f"{v:>5d}" for v in C[i])) for i in range(8)]
# ---------------- C. marks of the run ends
T = {}
for f in glob.glob(str(HERE / "runs" / "main_*_qwen" / "*" / "traces_shard*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        if r["key"] in L1: T[r["key"]] = r["text"]
key_ix = {s["key"]: i for i, s in enumerate(S)}; Z = []; M = []; RI = []; TK = []; n_resp = 0
for f in sorted(glob.glob(str(HERE / "runs" / "runends" / "*_main_*.npz"))):
    z = np.load(f, allow_pickle=True); keys = [str(k) for k in z["keys"]]; tr = z["trial"]; b = np.flatnonzero(np.r_[True, tr[1:] != tr[:-1], True]); Zf = None; tokf = z["tok"]
    for x, y in zip(b[:-1], b[1:]):
        k = keys[tr[x]]
        if k not in L1: continue
        if Zf is None: Zf = z["Z"]                                     # an array of an .npz file is read from disk at every access: read it once
        text = T[k]; raw = text.partition("</think>")[0]; ss = sentences(raw.replace("<think>", " " * 7)); s = S[key_ix[k]]; assert len(ss) == s["n"], (k, len(ss), s["n"])
        ends = np.array(json.load(open(HERE / "runs" / "marking" / "spans" / f"{k}.json"))["ends"]); pos = ends[tokf[x:y]] - 1; starts = np.array([a for a, _ in ss]); stops = np.array([e for _, e in ss])
        j = np.searchsorted(starts, pos, side="right") - 1; inside = (j >= 0) & (pos < stops[np.clip(j, 0, None)]); j2 = np.where(inside, j, np.minimum(j + 1, len(ss) - 1))          # a token between two sentences goes to the sentence that follows
        m = np.where(pos >= len(raw), 8, L1[k][np.clip(j2, 0, len(ss) - 1)]); Z.append(Zf[x:y]); M.append(m.astype(np.int8)); RI.append(np.full(y - x, key_ix[k], np.int32)); TK.append(tokf[x:y]); n_resp += 1
if Z:
    Z = np.concatenate(Z); M = np.concatenate(M); RI = np.concatenate(RI); TK = np.concatenate(TK)
    np.savez(HERE / "results" / "marked_runends.npz", Z=Z, mark=M, response=RI, tok=TK, keys=np.array([s["key"] for s in S]), generator=np.array([s["generator"] for s in S]), setting=np.array([s["setting"] for s in S]))
    say(f"\n===== C. run ends with a mark: {len(Z):,} of {n_resp} responses | share per mark: " + " | ".join(f"{NAMES[m]} {np.mean(M == i):.3f}" for i, m in enumerate(MARKS)) + f" | in the final text {np.mean(M == 8):.3f}")
