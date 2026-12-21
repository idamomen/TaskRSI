"""build_jobs.py: job files for the generation script (cogeval_generate_b.py --all-new) and an index of the problems.

  python build_jobs.py pilot            every generator at every valid setting, 4 problems each, and 48 problems of the stored 3-SAT set as a check of the pipeline
  python build_jobs.py main DESIGN.json the tasks and numbers of problems fixed after the pilot (design/main.json, written by pilot_report.py). The problems go
                                        into three files by the pilot's mean length of the task's responses (main_a below 1,500 tokens, main_b up to 4,000,
                                        main_c above), so that a batch holds responses of similar length. Every file is spread over all GPUs.
-> jobs/<part>.jsonl (key, set, graph = setting, domain = category, task = generator, sample, system, users, expected_answer, scoring, rg = how to make the problem again)
   jobs/<part>_index.csv, jobs/<part>_entries.pkl (every problem as sent, with its metadata, for scoring)"""
import csv, json, pickle, sys
from pathlib import Path
from taskrsi import tasks as T
HERE = Path(__file__).parent; (HERE / "jobs").mkdir(exist_ok=True); part = sys.argv[1]; MAXQ = 14000
SAT = Path("/Users/idamo/Documents/LatentSafe/data/cogeval_audit/jobs_sat.jsonl")
if part == "pilot": plan = [(n, st, 4) for n in T.GENERATORS for st in T.settings(n)]
else: DES = json.load(open(sys.argv[2]))["tasks"]; plan = [(d["generator"], d["setting"], d["problems"]) for d in DES]; CLS = {(d["generator"], d["setting"]): ("a" if d["pilot_tokens"] < 1500 else "b" if d["pilot_tokens"] <= 4000 else "c") for d in DES}
jobs = []; idx = []; skipped = []; ENT = {}
for name, st, n in plan:
    seed = T.seed_of(name, st, part); ds = T.make(name, st, seed, n); seen = set(); k = 0; n0 = len(jobs)
    for i in range(n):
        e = ds[i]; q = e["question"]
        if len(q) > MAXQ: skipped.append((name, st, i, len(q))); continue
        seen.add(q); key = f"{st}_{name}_s{i}"      # a small generator makes the same problem more than once: the responses to it are separate samples, as in the stored CogEval set
        jobs.append(dict(key=key, set="rg", graph=st, domain=T.category(name), task=name, sample=i, system=T.SYSTEM, users=[q], expected_answer=T.reference(e), response_pattern=None, scoring="rg",
                         rg=dict(generator=name, setting=st, seed=seed, size=n, index=i, version=T.VERSION)))
        ENT[key] = e
        idx.append(dict(key=key, generator=name, setting=st, category=T.category(name), index=i, seed=seed, size=n, question_chars=len(q))); k += 1
if part == "pilot":                                   # the same 48 stored 3-SAT problems on every server: a check that the pipeline and the two servers give the states of the stored run
    for l in open(SAT):
        j = json.loads(l)
        if j["task"] == "sat_r3.0" and j["graph"] in ("n4", "n6") and j["sample"] < 24: j["key"] = "ref_" + j["key"]; j["set"] = "satref"; jobs.append(j); idx.append(dict(key=j["key"], generator="sat_r3.0", setting=j["graph"], category="reference", index=j["sample"], seed=-1, size=24, question_chars=len(j["users"][0])))
files = {part: jobs} if part == "pilot" else {f"main_{c}": [j for j in jobs if CLS[(j["task"], j["graph"])] == c] for c in "abc"}
for name, js in files.items():
    with open(HERE / "jobs" / f"{name}.jsonl", "w") as f:
        for j in js: f.write(json.dumps(j) + "\n")
    print(f"  jobs/{name}.jsonl: {len(js)} problems of {len({(j['task'], j['graph']) for j in js})} tasks")
with open(HERE / "jobs" / f"{part}_index.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(idx[0])); w.writeheader(); w.writerows(idx)
pickle.dump(ENT, open(HERE / "jobs" / f"{part}_entries.pkl", "wb"))          # the problems exactly as sent, for scoring (some generators do not make the same problem again in a new process)
tasks = {(d["generator"], d["setting"]) for d in idx if d["category"] != "reference"}
print(f"{part}: {len(jobs)} problems ({len({j['users'][0] for j in jobs})} distinct) | {len(tasks)} tasks of {len({t[0] for t in tasks})} generators | longest question {max(d['question_chars'] for d in idx):,} characters | left out for length: {len(skipped)} {sorted({(a, b) for a, b, _, _ in skipped})}")
