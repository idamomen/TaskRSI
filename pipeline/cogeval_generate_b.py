"""
cogeval_generate_b.py  (project LatentSafe, https://github.com/idamomen/LatentSafe)
Corrected CogEval run "cogeval_phi_b": Phi-4-mini-reasoning answers the corrected CogEval conversations. No intervention, no detector,
no latent capture. Job list: jobs_cogeval_b.jsonl (build_jobs_b.py).

  python code/cogeval_generate_b.py --jobs code/jobs_cogeval_b.jsonl --out runs/cogeval_phi_b --cap 16000 --shard 0 --n-shards 4

kind "new"     the conversation is generated from the start. A two-turn conversation: the model answers turn 1, the final answer of that
               reply (the text after "</think>") enters the history, then the model answers turn 2. One attempt per turn.
               A turn-1 reply with no final answer within the cap is recorded with status "turn1_unfinished" (the trial is not dropped).
kind "resume"  the stored trial stopped at the earlier token limit. Generation continues from its stored tokens (prompt + generated).
--cap          largest number of generated tokens of one turn (stored tokens of a resumed trial count toward it).
--chunk        new tokens per round. A trial with no end token after a round is continued in the next round, batched with the other
               unfinished trials.
Sampling: temperature .8, top-k 50, top-p .95, as in the stored run. model.generate, left padding, one random seed per batch (recorded).
Phi-4-mini-reasoning has identical short and long rotary factors, so passing position 4,096 does not change the computation.
Outputs in --out: traces_shard<k>.jsonl (one row per trial, written after every batch), tokens/<key>.npy (prompt + generated), manifest.json
"""
import argparse, json, os, re, time, zlib
from pathlib import Path
import numpy as np, torch

MODEL = "microsoft/Phi-4-mini-reasoning"
META = {"msr.microsoft.com/job-type": "inference", "msr.microsoft.com/project-name": "LatentSafe", "msr.microsoft.com/project-repo": "https://github.com/idamomen/LatentSafe"}
END_IDS = [200020, 199999]; SPECIAL = re.compile(r"<\|[^|>]{1,40}\|>")
def final_answer(text): return SPECIAL.sub("", text.split("</think>")[-1]).strip() if "</think>" in text else None

def main():
    global END_IDS
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL); p.add_argument("--all-new", action="store_true", help="generate every job from the start (a model with no stored trials)")
    p.add_argument("--jobs", required=True); p.add_argument("--out", required=True); p.add_argument("--cap", type=int, default=16000)
    p.add_argument("--shard", type=int, default=0); p.add_argument("--n-shards", type=int, default=1); p.add_argument("--batch", type=int, default=16); p.add_argument("--chunk", type=int, default=3000)
    p.add_argument("--smoke", type=int, default=0, help="N: run only N resume, N one-turn new and N two-turn new jobs"); p.add_argument("--seed", type=int, default=0); p.add_argument("--device", default="cuda:0")
    a = p.parse_args(); out = Path(a.out); (out / "tokens").mkdir(parents=True, exist_ok=True)
    for k, v in META.items(): os.environ[k.replace(".", "_").replace("/", "_").replace("-", "_").upper()] = v
    jobs = [json.loads(l) for l in open(a.jobs)]
    if a.all_new:   # no field of the stored Phi trial may reach the output: drop them all
        for j in jobs:
            for k in ("messages", "stored_tokens", "n_prompt", "n_generated", "turn1_text", "turn1_attempts", "turn1_generated", "turn1_seed", "turn1_reply"): j.pop(k, None)
            j["why"] = j.get("why") or "generated from the start (other model)"; j["kind"] = "new"
    json.dump(dict(metadata=META, model=a.model, settings=vars(a), sampling=dict(temperature=.8, top_p=.95, top_k=50), host=os.uname().nodename, torch=torch.__version__, n_jobs=len(jobs),
                   started=time.strftime("%Y-%m-%d %H:%M:%S")), open(out / f"manifest_shard{a.shard}.json", "w"), indent=1)
    jobs = [j for n, j in enumerate(jobs) if n % a.n_shards == a.shard]
    if a.smoke:
        pick = lambda f: [j for j in jobs if f(j)][:: max(1, len([j for j in jobs if f(j)]) // a.smoke)][: a.smoke]
        jobs = pick(lambda j: j["kind"] == "resume") + pick(lambda j: j["kind"] == "new" and len(j["users"]) == 1) + pick(lambda j: j["kind"] == "new" and len(j["users"]) == 2)
    TRF = out / f"traces_shard{a.shard}.jsonl"; done = {json.loads(l)["key"] for l in open(TRF)} if TRF.exists() else set()
    jobs = [j for j in jobs if j["key"] not in done]
    print(f"shard {a.shard}/{a.n_shards}: {len(jobs)} jobs ({sum(j['kind'] == 'resume' for j in jobs)} resume), {len(done)} already done, cap {a.cap}", flush=True)
    if not jobs: print("DONE (nothing to generate)"); return
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(a.model); qwen = "Qwen" in a.model
    if qwen: END_IDS = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]; assert all(isinstance(t, int) and t > 0 for t in END_IDS), END_IDS
    tkw = dict(enable_thinking=True) if qwen else {}; print("model", a.model, "end ids", END_IDS, flush=True); pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map=a.device, attn_implementation="sdpa").eval(); dev = a.device
    encode = lambda messages: tok(tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **tkw), add_special_tokens=False)["input_ids"]

    def generate(items, label, on_final=None):
        """items: list of (key, input ids, budget of new tokens). Returns per item (new ids incl. the end token, finished, seeds).
        Rounds of at most --chunk new tokens: after a round the trials with no end token are batched together and continued from
        their own tokens, so a batch does not wait for one long trial. on_final(i, result) is called when trial i is complete."""
        result = [None] * len(items); got = [[] for _ in items]; seeds = [[] for _ in items]; pending = list(range(len(items))); t_all = time.time(); n_tok = 0; rnd = 0
        while pending:
            rnd += 1; order = sorted(pending, key=lambda i: -(len(items[i][1]) + len(got[i]))); pending = []
            for b0 in range(0, len(order), a.batch):
                batch = order[b0:b0 + a.batch]; B = len(batch); seqs = [items[i][1] + got[i] for i in batch]; T = max(len(x) for x in seqs)
                step = min(a.chunk, max(items[i][2] - len(got[i]) for i in batch))
                ids = torch.full((B, T), pad_id, dtype=torch.long); mask = torch.zeros((B, T), dtype=torch.long)
                for r, x in enumerate(seqs): ids[r, T - len(x):] = torch.tensor(x); mask[r, T - len(x):] = 1
                seed = zlib.crc32(f"{items[batch[0]][0]}|{rnd}".encode()) + a.seed; torch.manual_seed(seed); t0 = time.time()
                with torch.no_grad():
                    o = model.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev), do_sample=True, temperature=0.8, top_k=50, top_p=0.95, max_new_tokens=step, eos_token_id=END_IDS, pad_token_id=pad_id)
                new = o[:, T:].cpu().tolist(); n_fin = 0
                for r, i in enumerate(batch):
                    g = new[r][: items[i][2] - len(got[i])]; end = next((k for k, t in enumerate(g) if t in END_IDS), None); g = g if end is None else g[: end + 1]
                    got[i] += g; seeds[i].append(seed); n_tok += len(g)
                    if end is not None or len(got[i]) >= items[i][2]:
                        result[i] = (got[i], end is not None, seeds[i]); n_fin += end is not None
                        if on_final: on_final(i, result)
                    else: pending.append(i)
                print(f"{label} round {rnd} batch {b0 // a.batch + 1}/{-(-len(order) // a.batch)}: {B} trials, input max {T} tok, {o.shape[1] - T} steps, {time.time() - t0:.0f}s, ended {n_fin}/{B}; "
                      f"cumulative {n_tok / (time.time() - t_all):.0f} tok/s, {len(pending)} to continue", flush=True)
                del o; torch.cuda.empty_cache()
        return result

    base = lambda j: {k: j.get(k) for k in ("key", "set", "graph", "domain", "task", "sample", "kind", "why", "expected_answer", "response_pattern", "scoring")}
    fout = open(TRF, "a")
    # ---- turn 1 of the new two-turn conversations
    two = [j for j in jobs if j["kind"] == "new" and len(j["users"]) == 2]
    if two:
        res = generate([(j["key"] + "__turn1", encode([{"role": "system", "content": j["system"]}, {"role": "user", "content": j["users"][0]}]), a.cap) for j in two], "turn 1")
        for j, (g, fin, seed) in zip(two, res):
            seed = seed[0]
            text = tok.decode(g, skip_special_tokens=False); ans = final_answer(text) if fin else None
            j["turn1_text"] = text; j["turn1_generated"] = len(g); j["turn1_seed"] = seed; j["turn1_attempts"] = 1
            if ans: j["turn1_reply"] = ans
            else:
                fout.write(json.dumps(dict(base(j), status="turn1_unfinished", n_turns=2, cap=a.cap, turn1_text=text, turn1_generated=len(g), turn1_attempts=1, messages=None, text=None, response=None,
                                           n_prompt=None, n_generated=None, n_generated_new=None, terminated=False, hit_cap=True)) + "\n"); fout.flush()
        print(f"turn 1: {sum('turn1_reply' in j for j in two)}/{len(two)} reached a final answer", flush=True)
    # ---- last turn (new) and continuation (resume)
    todo = []
    for j in jobs:
        if j["kind"] == "resume":
            x = np.load(j["stored_tokens"]).tolist(); assert len(x) == j["n_prompt"] + j["n_generated"] and x[: j["n_prompt"]] == encode(j["messages"]), j["key"]
            j["_msgs"] = j["messages"]; j["_prompt"] = x[: j["n_prompt"]]; j["_stored"] = x[j["n_prompt"]:]
            if a.cap - len(j["_stored"]) > 0: todo.append((j, x, a.cap - len(j["_stored"])))
        elif len(j["users"]) == 1 or "turn1_reply" in j:
            m = [{"role": "system", "content": j["system"]}, {"role": "user", "content": j["users"][0]}]
            if len(j["users"]) == 2: m += [{"role": "assistant", "content": j["turn1_reply"]}, {"role": "user", "content": j["users"][1]}]
            x = encode(m); j["_msgs"] = m; j["_prompt"] = x; j["_stored"] = []; todo.append((j, x, a.cap))
    def write(i, result):
        if True:
            j = todo[i][0]; g, fin, seed = result[i]; gen = j["_stored"] + g; text = tok.decode(gen, skip_special_tokens=False)
            np.save(out / "tokens" / f"{j['key']}.npy", np.array(j["_prompt"] + gen, np.int32))
            fout.write(json.dumps(dict(base(j), status="ok", n_turns=len(j["users"]), cap=a.cap, messages=j["_msgs"], text=text, response=final_answer(text) if fin else None, n_prompt=len(j["_prompt"]),
                                       n_generated=len(gen), n_generated_new=len(g), terminated=fin, hit_cap=not fin, seed=seed, turn1_text=j.get("turn1_text"), turn1_generated=j.get("turn1_generated"),
                                       turn1_attempts=j.get("turn1_attempts"))) + "\n")
        fout.flush()
    generate([(j["key"], x, b) for j, x, b in todo], "last turn", on_final=write)
    fout.close(); print(f"DONE shard {a.shard}: {len(jobs)} jobs", flush=True)

if __name__ == "__main__":
    main()
