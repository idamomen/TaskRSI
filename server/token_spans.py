"""token_spans.py <file with keys, one per line>: for each response of the list that this machine generated, the character position in the generated text at
which every generated token ends (the text is the decoded generated tokens, special tokens kept, as in the traces). Used to tell which sentence a token is in.
-> runs/marking_spans/<key>.json: {"key", "n_generated", "ends": [character offset after each generated token]}"""
import glob, json, os, sys
import numpy as np
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B"); keys = {l.strip() for l in open(sys.argv[1]) if l.strip()}; os.makedirs("runs/marking_spans", exist_ok=True); n = 0; slow = 0
for f in sorted(glob.glob("runs/main_*_qwen/traces_shard*.jsonl")):
    run = os.path.dirname(f)
    for l in open(f):
        r = json.loads(l)
        if r["key"] not in keys: continue
        ids = np.load(f"{run}/tokens/{r['key']}.npy").tolist()[r["n_prompt"]:]; assert len(ids) == r["n_generated"]; text = tok.decode(ids, skip_special_tokens=False); assert text == r["text"], r["key"]
        ends = np.cumsum([len(tok.decode([i], skip_special_tokens=False)) for i in ids]).tolist()
        if ends[-1] != len(text):          # a character split over several tokens: take the lengths of the growing prefixes
            ends = [len(tok.decode(ids[:k + 1], skip_special_tokens=False)) for k in range(len(ids))]; slow += 1
        json.dump(dict(key=r["key"], n_generated=len(ids), ends=ends), open(f"runs/marking_spans/{r['key']}.json", "w")); n += 1
print(f"{n} responses of this machine, {slow} with characters split over tokens")
