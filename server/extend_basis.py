"""extend_basis.py <jobs name> [check]: coordinates for the broad sample that keep the CogEval coordinates and add to them.
Reads runs/<jobs name>_field_qwen/acc_shard*.npz (step 1 of field_states_c.py on this machine's responses) and pipeline/cogeval_basis_qwen.npz.
Per layer: the 48 CogEval components, then the 48 directions orthogonal to them that hold most of the remaining variance of this sample. Mean, SD and
cluster centers stay those of CogEval, so the first 48 coordinates and the cluster of every token are the same as in the CogEval coordinates.
  -> pipeline/basis96_qwen.npz (same keys as the CogEval basis; comps [3, 96, d])
With "check": nothing is written; the share of the variance of this machine's responses that the 96 components of an existing pipeline/basis96_qwen.npz hold
(run on the other machine, whose responses were not used for the fit)."""
import glob, sys
import numpy as np
J = sys.argv[1]; CHECK = len(sys.argv) > 2; B = np.load("pipeline/cogeval_basis_qwen.npz"); n = 0; s = 0; xx = 0
for f in sorted(glob.glob(f"runs/{J}_field_qwen/acc_shard*.npz")):
    z = np.load(f); n = n + np.broadcast_to(z["n"], (3,)).astype(np.float64); s = s + z["s"]; xx = xx + z["xx"]
mean = s / n[:, None]; comps = []; X = np.load("pipeline/basis96_qwen.npz")["comps"] if CHECK else None
for li, l in enumerate((8, 16, 24)):
    cov = xx[li] / n[li] - np.outer(mean[li], mean[li]); U = B["comps"][li].astype(np.float64); tot = np.trace(cov); w = np.linalg.eigvalsh(cov)[::-1]
    if CHECK: E = X[li, 48:].astype(np.float64)
    else:
        P = np.eye(cov.shape[0]) - U.T @ U; wr, vr = np.linalg.eigh(P @ cov @ P); E = vr[:, ::-1][:, :48].T; E = E - (E @ U.T) @ U; E = np.linalg.qr(E.T)[0].T      # orthonormal, orthogonal to the CogEval components
    A = np.vstack([U, E]); comps.append(A.astype(np.float32)); orth = np.abs(A @ A.T - np.eye(96)).max()
    print(f"L{l}: tokens {int(n[li]):,} | share of the variance: 48 CogEval components {np.trace(U @ cov @ U.T) / tot:.3f}, the 48 added {np.trace(E @ cov @ E.T) / tot:.3f}, all 96 {np.trace(A @ cov @ A.T) / tot:.3f} | "
          f"the sample's own best 48: {w[:48].sum() / tot:.3f}, own best 96: {w[:96].sum() / tot:.3f} | largest deviation from orthonormal {orth:.1e}", flush=True)
if not CHECK:
    np.savez("pipeline/basis96_qwen.npz", **{k: B[k] for k in B.files if k != "comps"}, comps=np.stack(comps)); print("written pipeline/basis96_qwen.npz", np.stack(comps).shape)
