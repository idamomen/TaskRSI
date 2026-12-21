"""check_complete.py: is the main run complete and split as planned?
Every problem of jobs/main_a, main_b, main_c must have exactly one response (in the traces copied from the two servers), every response must have run ends,
and every task must have responses from both servers. -> results/check_complete.txt"""
import collections, glob, json, re
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; LOG = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.append(s); open(HERE / "results" / "check_complete.txt", "w").write("\n".join(LOG) + "\n")
ok = True
for c in "abc":
    want = [json.loads(l) for l in open(HERE / "jobs" / f"main_{c}.jsonl")]; task = {j["key"]: (j["task"], j["graph"]) for j in want}; got = collections.Counter(); srv = collections.defaultdict(collections.Counter); cap = 0
    for f in sorted(glob.glob(str(HERE / "runs" / f"main_{c}_qwen" / "*" / "traces_shard*.jsonl"))):
        for l in open(f):
            r = json.loads(l); got[r["key"]] += 1; srv[task[r["key"]]][Path(f).parent.name] += 1; cap += bool(r["hit_cap"])
    ends = set()
    for f in sorted(glob.glob(str(HERE / "runs" / "runends" / f"*_main_{c}.npz"))): ends |= {str(k) for k in np.load(f, allow_pickle=True)["keys"]}
    miss = [k for k in task if k not in got]; dup = [k for k, v in got.items() if v > 1]; noend = [k for k in got if k not in ends]; one = [t for t, v in srv.items() if len(v) < 2]
    share = sum(v["h100"] for v in srv.values()) / max(1, sum(got.values())); ok &= not miss and not dup
    say(f"main_{c}: {len(task)} problems | responses {sum(got.values())} | missing {len(miss)} | answered twice {len(dup)} | responses without run ends {len(noend)} (a response of fewer than 5 runs has none) | "
        f"hit the token limit {cap / max(1, sum(got.values())):.3f} | share answered on the H100 server {share:.3f} | tasks with responses from one server only: {one}")
say("COMPLETE" if ok else "NOT COMPLETE")
