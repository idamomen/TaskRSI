"""make_prompt_jobs.py: token files that hold only the prompt of every problem this machine answered, and the job list for field_states_c.py to store the
states at every prompt token (the script stores positions n_prompt .. end, so the prompt is given as a sequence with n_prompt = 0).
Also the span of the problem text inside the prompt: the tokens before it (system prompt and headers) and after it (end of the user turn and the start of the
assistant turn) are the same for every problem, so their lengths are the longest common prefix and suffix of the prompts.
-> runs/prompt_tokens/<key>.npy, jobs/states_prompt.jsonl, runs/prompt_spans.json"""
import glob, json, os
import numpy as np
os.makedirs("runs/prompt_tokens", exist_ok=True); n = 0; pre = None; suf = None; first = None
with open("jobs/states_prompt.jsonl", "w") as f:
    for g in sorted(glob.glob("runs/main_*_qwen/traces_shard*.jsonl")):
        run = os.path.dirname(g)
        for l in open(g):
            r = json.loads(l); ids = np.load(f"{run}/tokens/{r['key']}.npy")[: r["n_prompt"]]; np.save(f"runs/prompt_tokens/{r['key']}.npy", ids.astype(np.int32)); x = ids.tolist()
            f.write(json.dumps(dict(key=r["key"], tokens=f"runs/prompt_tokens/{r['key']}.npy", n_prompt=0, n_total=len(x), turn=1)) + "\n"); n += 1
            if first is None: first = x; pre = len(x); suf = len(x)
            else:
                k = 0
                while k < min(pre, len(x)) and x[k] == first[k]: k += 1
                pre = k; k = 0
                while k < min(suf, len(x)) and x[-1 - k] == first[-1 - k]: k += 1
                suf = k
json.dump(dict(prefix=pre, suffix=suf, n=n), open("runs/prompt_spans.json", "w")); print(f"{n} prompts | tokens before the problem text {pre}, after it {suf}")
