"""marking_build.py: the sample of responses whose reasoning is marked sentence by sentence with the seven items of the list
(reiterating the prompt, computing forward, rechecking, predicting an outcome, evaluating an outcome, preparing the next computation, preparing the response).

One response per task of the main run: the finished response whose length is nearest the task's median (if a task has no finished response, the nearest of all).
40 of them, drawn with a fixed seed, are marked a second time independently. The reasoning (the text before </think>) is split into sentences at sentence ends
and line breaks; the sentences are numbered from 1.
-> runs/marking/in/<key>.txt (the problem, the numbered sentences, the final text), marking/sample.json (key, task, number of sentences, sentence texts, second marking or not)"""
import glob, json, re
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; (HERE / "marking").mkdir(exist_ok=True); IN = HERE / "runs" / "marking" / "in"
def sentences(reas):
    out = []
    for m in re.finditer(r"[^\n]+", reas):                                   # line by line, then at sentence ends inside a line; the character span of every sentence is kept
        line, off = m.group(0), m.start(); pos = 0
        for e in [x.end() for x in re.finditer(r"[.!?:](?=\s)", line)] + [len(line)]:
            seg = line[pos:e]
            if seg.strip(): out.append((off + pos + (len(seg) - len(seg.lstrip())), off + pos + len(seg.rstrip()), seg.strip()))
            pos = e
    return out
S = pd.read_csv(HERE / "results" / "main_scored.csv"); S = S[S.set == "rg"]; T = {}; J = {}
for f in glob.glob(str(HERE / "runs" / "main_*_qwen" / "*" / "traces_shard*.jsonl")):
    for l in open(f): r = json.loads(l); T[r["key"]] = r
for c in "abc":
    for l in open(HERE / "jobs" / f"main_{c}.jsonl"): j = json.loads(l); J[j["key"]] = j
sample = []
for (g, st), d in S.groupby(["generator", "setting"]):
    pool = d[d.hit_cap == 0] if (d.hit_cap == 0).any() else d; key = pool.iloc[(pool.n_generated - pool.n_generated.median()).abs().argsort()[:1]].key.iloc[0]
    text = T[key]["text"]; reas, _, final = text.partition("</think>"); reas = reas.replace("<think>", ""); ss = sentences(reas)
    sample.append(dict(key=key, generator=g, setting=st, n=len(ss), spans=[(a, b) for a, b, _ in ss], finished=int(T[key]["terminated"]), n_generated=int(T[key]["n_generated"])))
    with open(IN / f"{key}.txt", "w") as f:
        f.write(f"RESPONSE {key}\n\n=== THE PROBLEM GIVEN TO THE MODEL ===\n{J[key]['users'][0]}\n\n=== THE MODEL'S REASONING, {len(ss)} NUMBERED SENTENCES ===\n" + "\n".join(f"[{i + 1}] {t}" for i, (_, _, t) in enumerate(ss)) +
                f"\n\n=== THE MODEL'S FINAL TEXT AFTER THE REASONING (for context, not to be marked) ===\n{re.sub(r'<[|][^|>]*[|]>', '', final).strip()[:1500]}\n")
rng = np.random.default_rng(20261222); twice = set(rng.choice(len(sample), 40, replace=False).tolist())
for i, s in enumerate(sample): s["second"] = int(i in twice)
json.dump(sample, open(HERE / "marking" / "sample.json", "w"))
n = np.array([s["n"] for s in sample]); print(f"{len(sample)} responses, {int(n.sum()):,} sentences (median {int(np.median(n))}, largest {int(n.max())}), {sum(s['n_generated'] for s in sample):,} tokens | finished {sum(s['finished'] for s in sample)} | marked twice: {len(twice)} ({int(n[sorted(twice)].sum()):,} sentences)")
