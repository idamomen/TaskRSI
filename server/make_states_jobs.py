"""make_states_jobs.py <jobs name>: the job list of field_states_c.py for the responses this machine generated (from its traces)."""
import glob, json, os, sys
J = sys.argv[1]; run = f"runs/{J}_qwen"; n = 0; seen = set()
with open(f"jobs/states_{J}.jsonl", "w") as f:
    for g in sorted(glob.glob(f"{run}/traces_shard*.jsonl")):
        for l in open(g):
            r = json.loads(l); t = f"{run}/tokens/{r['key']}.npy"
            if r["key"] in seen or not r.get("n_generated") or not os.path.exists(t): continue
            seen.add(r["key"]); f.write(json.dumps(dict(key=r["key"], tokens=t, n_prompt=r["n_prompt"], n_total=r["n_prompt"] + r["n_generated"], turn=1)) + "\n"); n += 1
print(f"{J}: {n} responses")
