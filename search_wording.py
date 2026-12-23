"""search_wording.py: two checks on the 24-task search test (search_test.py). No model states are read here.

1. The wording of the prompt alone. Each task is described by the text of its problems as given to the model (the first user turn of its jobs in
   jobs/main_{a,b,c}.jsonl, the first PER_TASK of them in file order), joined into one document. Similarity of two tasks = cosine of their TF-IDF vectors
   (words and pairs of adjacent words, sublinear term frequency, scikit-learn defaults otherwise). The search is scored exactly as in search_test.py.
   If the wording alone finds the neighbors, the test cannot show that a latent measure follows what the model computes and not how the prompt is worded.
2. How the pairwise decoder similarity 2 (1 - AUC) of search_test.py is spread over the 276 pairs of tasks, for the reasoning states, the states during
   prompt reading and the state at the last prompt token (matrices stored in results/search_test.json). A measure that is 0 for nearly every pair has no
   gradient beyond the nearest task.
-> results/search_wording.txt, results/search_wording.json"""
import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
HERE = Path(__file__).parent; LOG = []; PER_TASK = 48; NGRAM = (1, 2); SUBLINEAR = True
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s); open(HERE / "results" / "search_wording.txt", "w").write("\n".join(LOG) + "\n")
O = json.load(open(HERE / "results" / "search_test.json")); tasks = [tuple(t.split("|")) for t in O["tasks"]]; T = len(tasks); gen = np.array([t[0] for t in tasks])
D = json.load(open(HERE / "design" / "search24.json"))["tasks"]; cat = np.array([d["category"] for d in D]); assert [(d["generator"], d["setting"]) for d in D] == tasks
def score(M):
    """as in search_test.py: share of targets whose certain neighbor (same generator, other difficulty) is ranked first, mean rank of it, and how well the
    target's category is ranked above the rest among the other 22 (AUC)"""
    ranks = []; aucs = []
    for i in range(T):
        s = np.array(M[i], float); o = np.array([j for j in range(T) if j != i]); nb = [j for j in o if gen[j] == gen[i]][0]; ranks.append(1 + int(np.sum(s[o] > s[nb])))
        rest = np.array([j for j in o if j != nb]); a = s[rest][cat[rest] == cat[i]]; b = s[rest][cat[rest] != cat[i]]; aucs.append(np.mean([(x > y) + .5 * (x == y) for x in a for y in b]))
    return float(np.mean(np.array(ranks) == 1)), float(np.mean(ranks)), float(np.mean(aucs)), ranks
# ---------------- 1. the wording of the prompt alone (in the job files the generator is the field "task" and the setting is the field "graph")
docs = {}; want = set(tasks)
for c in "abc":
    for l in open(HERE / "jobs" / f"main_{c}.jsonl"):
        j = json.loads(l); k = (j["task"], j["graph"])
        if k in want and len(docs.setdefault(k, [])) < PER_TASK: docs[k].append(j["users"][0])
X = TfidfVectorizer(ngram_range=NGRAM, sublinear_tf=SUBLINEAR).fit_transform([" \n".join(docs[t]) for t in tasks]); TX = (X @ X.T).toarray(); first, rank, au, ranks = score(TX)
say(f"===== 24 tasks, the wording of the prompt alone (TF-IDF of at most {PER_TASK} problems per task, {min(len(docs[t]) for t in tasks)} to {max(len(docs[t]) for t in tasks)} used; words and pairs of words; {X.shape[1]} terms)")
say(f"  chance: neighbor first {1 / (T - 1):.2f}, mean rank {T / 2:.1f}, category 0.50")
say(f"  prompt wording alone                    neighbor first {first:.2f} ({int(round(first * T))} of {T})   mean rank {rank:5.2f}   category above the rest {au:.2f}")
OUT = dict(per_task=PER_TASK, ngram_range=list(NGRAM), sublinear_tf=SUBLINEAR, tasks=O["tasks"], problems_used=[len(docs[t]) for t in tasks], wording=dict(first=first, mean_rank=rank, category_auc=au, ranks=ranks, matrix=TX.tolist()), decoder_spread={})
# ---------------- 2. spread of the pairwise decoder similarity
say("\n===== spread of the pairwise decoder similarity 2 (1 - AUC) over the 276 pairs of tasks (0 = the decoder tells the two tasks apart perfectly)")
for name in ("reasoning", "prompt reading", "last prompt token"):
    M = np.array(O[f"matrix decoder, {name}"]); v = M[np.triu_indices(T, 1)]; same = np.array([M[i, j] for i in range(T) for j in range(i + 1, T) if gen[i] == gen[j]])
    OUT["decoder_spread"][name] = dict(at_zero=float(np.mean(v == 0)), below_002=float(np.mean(v < .02)), median=float(np.median(v)), largest=float(v.max()), same_generator_median=float(np.median(same)), same_generator_at_zero=float(np.mean(same == 0)))
    say(f"  decoder, {name:<18} at 0: {np.mean(v == 0):.2f}   below 0.02: {np.mean(v < .02):.2f}   median {np.median(v):.3f}   largest {v.max():.2f}   | the 12 same-generator pairs: median {np.median(same):.3f}, at 0: {np.mean(same == 0):.2f}")
json.dump(OUT, open(HERE / "results" / "search_wording.json", "w"))
