"""score.py <part> [--unseal]: scores the responses of one part of the sample (pilot, main).

Reads runs/<part>_qwen/<server>/traces_shard*.jsonl (copied from the two servers by server/fetch.sh) and jobs/<part>.jsonl. For the main run the three
files of problems are read together (main_a, main_b, main_c).
A Reasoning Gym problem is scored with the generator's own scorer against the problem stored when the jobs were built (jobs/<part>_entries.pkl). Without
that file (the pilot) the problem is made again from its generator, setting and seed; four generators do not make the same problem again in a new process, and
their responses are scored against the stored reference answer.
The answer is the text inside the last <answer> tags of the final text (the text after the reasoning), or the whole final text when there are no tags (score);
score_strict is 0 when there are no tags. No final text (the response hit the token limit): 0.
The 48 stored 3-SAT problems of the pilot are scored with the rule of the stored run (the stated assignment satisfies every clause).
Sealed generators (design/sealed.json) are not scored: their score, correct and answer stay empty, unless --unseal is given.
-> results/<part>_scored.csv, one row per response: key, set, generator, setting, category, index, sealed, server, shard, n_prompt, n_generated, reasoning_tokens,
   terminated, hit_cap, has_tag, score, correct, score_strict, correct_strict, answer (first 60 characters)"""
import csv, glob, json, pickle, re, sys
from pathlib import Path
from taskrsi import tasks as T
HERE = Path(__file__).parent; part = sys.argv[1]; UNSEAL = "--unseal" in sys.argv; (HERE / "results").mkdir(exist_ok=True)
SEALED = set(json.load(open(HERE / "design" / "sealed.json"))["sealed"]); JOBS = {}
NAMES = [part] if (HERE / "jobs" / f"{part}.jsonl").exists() else [f"{part}_{c}" for c in "abc"]          # the main run has three files of problems: main_a, main_b, main_c
for nm in NAMES:
    for l in open(HERE / "jobs" / f"{nm}.jsonl"):
        j = json.loads(l); JOBS[j["key"]] = j
SAT = None; DS = {}; EP = HERE / "jobs" / f"{part}_entries.pkl"; ENT = pickle.load(open(EP, "rb")) if EP.exists() else None
def sat_score(key, ans):
    global SAT
    if SAT is None: SAT = json.load(open("/Users/idamo/Documents/LatentSafe/data/cogeval_audit/sat_instances.json"))
    I = SAT[key[4:]]; line = [x for x in (ans or "").splitlines() if "Answer" in x]; line = line[-1] if line else (ans or "")
    if not line.strip(): return 0.0
    if re.search(r"UNSAT", line, re.I): return float(I["n_solutions"] == 0)
    v = {int(a): b.upper() == "T" for a, b in re.findall(r"x(\d+)\s*=\s*([TFtf])", line)}
    return float(len(v) >= I["n"] and all(any(v[abs(x)] == (x > 0) for x in c) for c in I["clauses"]))
rows = []; n_bad = 0
for f in sorted(x for nm in NAMES for x in glob.glob(str(HERE / "runs" / f"{nm}_qwen" / "*" / "traces_shard*.jsonl"))):
    server = Path(f).parent.name; shard = int(re.search(r"shard(\d+)", f).group(1))
    for l in open(f):
        r = json.loads(l); j = JOBS[r["key"]]; text = r.get("text") or ""; resp = r.get("response"); reas = text.split("</think>")[0]
        row = dict(key=r["key"], set=j["set"], generator=j["task"], setting=j["graph"], category=j["domain"] if j["set"] == "rg" else "reference", index=j["sample"], sealed=int(j["task"] in SEALED), server=server, shard=shard,
                   n_prompt=r["n_prompt"], n_generated=r["n_generated"], reasoning_tokens=round(r["n_generated"] * len(reas) / max(1, len(text))), terminated=int(bool(r["terminated"])), hit_cap=int(bool(r["hit_cap"])),
                   has_tag="", score="", correct="", score_strict="", correct_strict="", answer="")
        if j["set"] == "rg":
            row["has_tag"] = int(bool(resp) and T.extract_answer(resp) is not None)
            if UNSEAL or not row["sealed"]:
                g = j["rg"]; k = (g["generator"], g["setting"], g["seed"], g["size"])
                if k not in DS: DS[k] = T.make(*k)
                e = ENT[r["key"]] if ENT is not None else DS[k][g["index"]]
                if e["question"] != j["users"][0]: e = dict(question=j["users"][0], answer=j["expected_answer"], metadata={}); n_bad += 1     # not made again identically: scored against the stored reference answer
                s, st, a, _ = T.score(DS[k], e, resp); row.update(score=round(s, 4), correct=int(s >= 1 - 1e-9), score_strict=round(st, 4), correct_strict=int(st >= 1 - 1e-9), answer=(a or "")[:60].replace("\n", " "))
        else:
            s = sat_score(r["key"], resp) if resp else 0.0; row.update(has_tag=int(bool(resp) and "Answer" in resp), score=s, correct=int(s == 1), score_strict=s, correct_strict=int(s == 1), answer=(resp or "")[-60:].replace("\n", " "))
        rows.append(row)
with open(HERE / "results" / f"{part}_scored.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{part}: {len(rows)} responses scored into results/{part}_scored.csv | scored against the stored reference answer because the problem is not made again identically: {n_bad} | sealed generators {'scored' if UNSEAL else 'not scored'}")
