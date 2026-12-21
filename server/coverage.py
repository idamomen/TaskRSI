"""coverage.py <jobs name>: how much of the state variance of this sample lies in the CogEval coordinates of Qwen.
Reads runs/<jobs name>_field_qwen/acc_shard*.npz (step 1 of field_states_c.py: sums of the states and of their outer products per layer, on this machine's
responses) and pipeline/cogeval_basis_qwen.npz. Per layer (8, 16, 24): the share of the variance around the sample's own mean that lies in the 48 CogEval
components, the share its own 48 best components hold, the overlap of the two 48-dimensional spaces, and how much of the shift of the mean state from the
CogEval mean lies in the CogEval components."""
import glob, sys
import numpy as np
J = sys.argv[1]; B = np.load("pipeline/cogeval_basis_qwen.npz"); n = 0; s = 0; xx = 0
for f in sorted(glob.glob(f"runs/{J}_field_qwen/acc_shard*.npz")):
    z = np.load(f); n = n + np.broadcast_to(z["n"], (3,)).astype(np.float64); s = s + z["s"]; xx = xx + z["xx"]
mean = s / n[:, None]
for li, l in enumerate((8, 16, 24)):
    cov = xx[li] / n[li] - np.outer(mean[li], mean[li]); U = B["comps"][li].astype(np.float64); w, v = np.linalg.eigh(cov); w = w[::-1]; v = v[:, ::-1]; own = v[:, :48].T
    tot = np.trace(cov); inside = np.trace(U @ cov @ U.T); dm = mean[li] - B["mean"][li].astype(np.float64); ov = np.linalg.svd(U @ own.T, compute_uv=False)
    print(f"L{l}: tokens {int(n[li]):,} | share of the variance in the 48 CogEval components {inside / tot:.3f} | in its own 48 best components {w[:48].sum() / tot:.3f} | ratio {inside / w[:48].sum():.3f} | "
          f"overlap of the two spaces (mean squared cosine) {np.mean(ov ** 2):.3f} | share of the mean shift inside the CogEval components {np.sum((U @ dm) ** 2) / np.sum(dm ** 2):.3f} | "
          f"size of the mean shift in SD of CogEval states {np.sqrt(np.mean((dm / B['std'][li]) ** 2)):.2f}", flush=True)
