"""export_features.py: the scaling and the random Fourier features of the dictionary of the companion project, so that the same Koopman operators can be
fitted on new tasks. Run with the Python of that project; nothing of it is changed.
    /Users/idamo/Documents/AlgGrammar/.venv/bin/python koopman/export_features.py
It loads the stored tasks with koopman_similarity_benchmarks.py (load_trials, build_dictionary: z-scoring with the CogEval run ends, reference sample, 1,024
random Fourier features), takes the coordinates of the descriptions from field_dictionary/dictionary_qwen_L16.npz (lin48, non300, and the 4 shared coordinates),
and checks itself: the nonlinear operator (non300) of three stored tasks is fitted again here and compared with the stored one.
-> koopman/features_qwen.npz: mu, sd, W, ph, sig, non300_M, non300_mref, lin48_M, lin48_mref, non4_Q, lin4_Q"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; PRR = Path("/Users/idamo/Documents/AlgGrammar/schemabench_v2/paper_rerun"); sys.path.insert(0, str(PRR)); sys.argv = [sys.argv[0], "qwen", "16"]
import koopman_similarity_benchmarks as KS
T = KS.load_trials(); C = np.concatenate([t["H"] for t in T if t["bench"] == "CogEval"]).astype(np.float64); mu, sd = C.mean(0), C.std(0); rng, Sref, sig, W, ph = KS.build_dictionary(T)
D = np.load("/Users/idamo/Documents/AlgGrammar/field_dictionary/dictionary_qwen_L16.npz", allow_pickle=True); names = [str(x) for x in D["names"]]
np.savez(HERE / "features_qwen.npz", mu=mu, sd=sd, W=W, ph=ph, sig=sig, **{k: D[k] for k in ("non300_M", "non300_mref", "lin48_M", "lin48_mref", "non4_Q", "lin4_Q")})
print(f"{len(T)} responses of {len(names)} stored tasks | kernel width {sig:.3f} | W {W.shape} | non300 coordinates {D['non300_M'].shape}")
def fit(X):
    x = np.concatenate([a[:-1] for a in X]); y = np.concatenate([a[1:] - a[:-1] for a in X]); n = len(x); mx = x.mean(0); my = y.mean(0); Cxx = x.T @ x / n - np.outer(mx, mx); Cxy = x.T @ y / n - np.outer(mx, my); s = np.sqrt(np.diag(Cxx))
    Wt = np.linalg.solve(n * Cxx / np.outer(s, s) + np.eye(len(s)), n * Cxy / s[:, None]); return (Wt / s[:, None]).T
M = D["non300_M"].astype(np.float64); mref = D["non300_mref"].astype(np.float64)
for u in (names[0], names[20], names[-1]):
    X = [(np.concatenate([t["S"], np.sqrt(2.0 / KS.NR) * np.cos(t["S"] @ W + ph)], 1) - mref) @ M for t in T if t["unit"] == u]; A = fit(X); B = D["non300_A"][names.index(u)].astype(np.float64)
    print(f"  check {u}: {len(X)} responses | cosine of the operator fitted here with the stored one {np.sum(A * B) / np.sqrt(np.sum(A * A) * np.sum(B * B)):.6f} | largest absolute difference {np.abs(A - B).max():.2e} (largest entry {np.abs(B).max():.2f})")
