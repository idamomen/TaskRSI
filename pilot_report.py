"""pilot_report.py: what the pilot says, and the design of the main run by the rules fixed in the README.

Reads results/pilot_scored.csv (score.py pilot) and the generation logs. Accuracy of sealed generators is not read (score.py leaves it empty).
A  Speed per GPU and per server, length of responses, share that hit the token limit, share of finished responses with <answer> tags.
B  The stored 3-SAT problems run again: accuracy and length per server.
C  Per task (generator and setting): finished share, mean length, accuracy (open generators only).
D  The design of the main run: per generator the settings by the fixed rule, and the number of problems per task.
-> results/pilot_report.txt, results/pilot_tasks.csv, design/main.json"""
import glob, json, math, re
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; LOG = []; TARGET = 120_000; NMIN, NMAX = 48, 200
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s); open(HERE / "results" / "pilot_report.txt", "w").write("\n".join(LOG) + "\n")
D = pd.read_csv(HERE / "results" / "pilot_scored.csv"); R = D[D.set == "rg"].copy(); S = D[D.set == "satref"]
say(f"===== A. pilot: {len(R)} responses of {R.groupby(['generator', 'setting']).ngroups} tasks ({R.generator.nunique()} generators), {int(R.n_generated.sum()):,} generated tokens; {len(S)} responses to stored 3-SAT problems")
for srv in sorted(D.server.unique()):
    sp = [float(re.findall(r"cumulative (\d+) tok/s", open(f).read())[-1]) for f in sorted(glob.glob(str(HERE / "runs" / "pilot_qwen" / srv / "log_shard*.txt"))) if re.findall(r"cumulative (\d+) tok/s", open(f).read())]
    d = R[R.server == srv]; say(f"  {srv}: tokens per second per GPU at the end of each shard {[int(x) for x in sp]} | responses {len(d)}, mean length {d.n_generated.mean():.0f}, hit the limit {d.hit_cap.mean():.2f}")
q = R.n_generated.quantile([.1, .25, .5, .75, .9]).round().astype(int).tolist(); say(f"  generated tokens per response: mean {R.n_generated.mean():.0f} | 10th, 25th, 50th, 75th, 90th percentile {q} | hit the limit of 8,000: {R.hit_cap.mean():.3f}")
fin = R[R.terminated == 1]; say(f"  finished responses with <answer> tags: {fin.has_tag.mean():.3f} | tasks where fewer than half of the finished responses have tags: {sorted(k for k, g in fin.groupby(['generator', 'setting']) if g.has_tag.mean() < .5)}")
say("\n===== B. the stored 3-SAT problems (3 variables-to-clauses ratio 3.0, 4 and 6 variables; the stored run: accuracy 1.00, 4,150 and 4,454 generated tokens)")
for (srv, st), g in S.groupby(["server", "setting"]): say(f"  {srv} {st}: {len(g)} responses | accuracy {g.correct.astype(float).mean():.2f} | mean generated tokens {g.n_generated.mean():.0f} | hit the limit {g.hit_cap.mean():.2f}")
T = R.groupby(["generator", "setting", "category", "sealed"]).agg(n=("key", "size"), finished=("terminated", "mean"), tags=("has_tag", "mean"), tokens=("n_generated", "mean"), prompt=("n_prompt", "mean")).reset_index()
acc = R[R.sealed == 0].groupby(["generator", "setting"]).correct.apply(lambda x: x.astype(float).mean()).rename("accuracy").reset_index(); T = T.merge(acc, how="left", on=["generator", "setting"]); T.to_csv(HERE / "results" / "pilot_tasks.csv", index=False)
o = T[T.sealed == 0]; say(f"\n===== C. per task | open tasks: {len(o)} | accuracy over open tasks: mean {o.accuracy.mean():.2f}, at 0: {np.mean(o.accuracy == 0):.2f}, at 1: {np.mean(o.accuracy == 1):.2f}, between: {np.mean((o.accuracy > 0) & (o.accuracy < 1)):.2f}")
say("  by category (open tasks): " + " | ".join(f"{c} {g.accuracy.mean():.2f} ({len(g)} tasks, {g.tokens.mean():.0f} tokens)" for c, g in o.groupby("category")))
say("  by setting (all tasks): " + " | ".join(f"{s}: finished {g.finished.mean():.2f}, tokens {g.tokens.mean():.0f}" + (f", accuracy {g.accuracy.mean():.2f}" if g.accuracy.notna().any() else "") for s, g in T.groupby("setting")))
say("\n===== D. the main run by the fixed rules (a setting qualifies if at least half of its pilot responses finished; the shortest and the longest qualifying setting; else the most finished one)")
tasks = []; none = []
for gname, g in T.groupby("generator"):
    ok = g[g.finished >= .5].sort_values("tokens")
    if len(ok): pick = ok.iloc[[0]] if len(ok) == 1 else ok.iloc[[0, -1]]
    else: pick = g.sort_values(["finished", "tokens"], ascending=[False, True]).iloc[[0]]; none.append(gname)
    for _, r in pick.iterrows(): tasks.append(dict(generator=gname, setting=r.setting, category=r.category, sealed=int(r.sealed), pilot_tokens=round(float(r.tokens)), pilot_finished=round(float(r.finished), 2),
                                                 problems=int(min(NMAX, max(NMIN, math.ceil(TARGET / max(1.0, r.tokens)))))))
tot = sum(t["problems"] * t["pilot_tokens"] for t in tasks); npr = sum(t["problems"] for t in tasks)
say(f"  {len(tasks)} tasks of {len({t['generator'] for t in tasks})} generators ({sum(t['sealed'] for t in tasks)} tasks sealed) | {npr:,} problems | expected generated tokens {tot:,} | generators with no qualifying setting: {none}")
say(f"  problems per task: 48 for {sum(t['problems'] == NMIN for t in tasks)} tasks, 200 for {sum(t['problems'] == NMAX for t in tasks)}, between for {sum(NMIN < t['problems'] < NMAX for t in tasks)} | expected tokens per task: median {int(np.median([t['problems'] * t['pilot_tokens'] for t in tasks])):,}")
say("  settings used: " + str(pd.Series([t["setting"] for t in tasks]).value_counts().to_dict()) + " | generators with two settings: " + str(sum(v == 2 for v in pd.Series([t["generator"] for t in tasks]).value_counts())))
json.dump(dict(rule="README, 'Rules fixed before the pilot was read'", target_tokens=TARGET, tasks=tasks), open(HERE / "design" / "main.json", "w"), indent=1)
