"""prompt_runends.py <file with keys> <out.npz>: the states during prompt reading of the listed problems, from the stored prompt states of this machine
(runs/prompt_field96_qwen/states/<key>.npz: the state at every prompt token, layers 8, 16, 24, 96 coordinates).
Only the tokens of the problem text are used: the first `prefix` tokens (system prompt and headers) and the last `suffix` tokens (end of the user turn, start
of the assistant turn) are the same for every problem (runs/prompt_spans.json). Layer 16. As for the responses (runends_extract.py): tokens whose state norm
is above 3 times the median of the problem text are left out, and a run is a maximal stretch of tokens in one of the 8 CogEval metaclusters.
Stored: Z (run ends inside the problem text, 96 coordinates), trial (index into keys), tok (token index in the prompt), keys, last (the state at the last
prompt token, just before the model starts to write), mean (mean state over the kept tokens of the problem text), n_text (tokens of the problem text)."""
import json, os, sys
import numpy as np
keys = [l.strip() for l in open(sys.argv[1]) if l.strip()]; SP = json.load(open("runs/prompt_spans.json")); MAP = np.load("pipeline/maps/algotrace_map_qwen.npz")["state_to_meta"][1]; LI = 1
Z = []; TR = []; TK = []; K = []; LAST = []; MEAN = []; NT = []
for k in keys:
    f = f"runs/prompt_field96_qwen/states/{k}.npz"
    if not os.path.exists(f): continue
    z = np.load(f); n = len(z["norm"]); a, b = SP["prefix"], n - SP["suffix"]
    if b - a < 5: continue
    nm = z["norm"][a:b, LI]; kp = nm <= 3 * np.median(nm); idx = np.flatnonzero(kp) + a; p = MAP[z["lab"][idx, LI].astype(np.int64)]; e = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]; zz = z["Z"][:, LI]
    Z.append(zz[idx][e].astype(np.float32)); TR.append(np.full(len(e), len(K), np.int32)); TK.append(idx[e].astype(np.int32)); LAST.append(zz[n - 1].astype(np.float32)); MEAN.append(zz[idx].mean(0).astype(np.float32)); NT.append(b - a); K.append(k)
np.savez(sys.argv[2], Z=np.concatenate(Z), trial=np.concatenate(TR), tok=np.concatenate(TK), keys=np.array(K), last=np.array(LAST), mean=np.array(MEAN), n_text=np.array(NT), prefix=SP["prefix"], suffix=SP["suffix"])
print(f"{len(K)} of {len(keys)} listed problems have stored prompt states here | run ends inside the problem text: {sum(len(x) for x in Z):,} (median per problem {int(np.median([len(x) for x in Z]))}) | tokens of the problem text: median {int(np.median(NT))}")
