"""runends_extract.py <states folder> <algotrace_map.npz> <out.npz>: the layer-16 run ends of every response of one set, small enough to copy (numpy only).
A run is a maximal stretch of tokens with the same metacluster (8 metaclusters of the CogEval clusters). Tokens whose state norm is above 3 times the median of the
response are left out, as in the field fits. Stored per run end: Z (48 components, float32), p (metacluster), f (cluster), trial (index into keys), r (run index in
the response), nr (number of runs of the response), tok (token index of the run end), ntok (tokens of the response)."""
import glob, sys
from pathlib import Path
import numpy as np
src, mp, out = sys.argv[1:4]; LI = 1; MAP = np.load(mp)["state_to_meta"][LI]; Z = []; P = []; F = []; TR = []; R = []; NR = []; TK = []; NT = []; keys = []
for f in sorted(glob.glob(src + "/states/*.npz")):
    z = np.load(f); n = z["norm"][:, LI]; kp = (n <= 3 * np.median(n))[:-1]; idx = np.flatnonzero(kp); c = z["lab"][:-1, LI][kp].astype(np.int64); p = MAP[c]
    if len(p) < 5: continue
    e = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]; Z.append(z["Z"][:-1, LI][kp][e].astype(np.float32)); P.append(p[e].astype(np.int8)); F.append(c[e].astype(np.int8)); TR.append(np.full(len(e), len(keys), np.int32))
    R.append(np.arange(len(e), dtype=np.int32)); NR.append(np.full(len(e), len(e), np.int32)); TK.append(idx[e].astype(np.int32)); NT.append(np.full(len(e), len(n), np.int32)); keys.append(Path(f).stem)
np.savez(out, Z=np.concatenate(Z), p=np.concatenate(P), f=np.concatenate(F), trial=np.concatenate(TR), r=np.concatenate(R), nr=np.concatenate(NR), tok=np.concatenate(TK), ntok=np.concatenate(NT), keys=np.array(keys))
print(out, len(keys), "responses,", sum(len(x) for x in P), "runs")
