"""
field_states_c.py  (project LatentSafe, https://github.com/idamomen/LatentSafe)
State rerun "cogeval_field_c" (2026-12-15). Differences from field_states.py (run "cogeval_field_b"):
  1. every Phi trial of the corrected CogEval run, 760 (--jobs jobs_states_c.jsonl, build_jobs_states_c.py): the 568 trials generated in run b,
     the 175 trials kept from the first run, and the turn-1 reply of the 17 two-turn trials whose turn 1 did not finish
  2. the model runs in float32 (--dtype float32) and Z is stored in float32
  3. layer l is the output of model.model.layers[l] (hidden_states[l + 1]): the convention of the AlgGrammar exports, of the paper and of the
     site where the STOP vector is added. field_states.py read hidden_states[l], the output of block l - 1.
Reruns the model on the saved tokens (no generation, no intervention) and stores, for every generated token of the turn (positions n_prompt .. end)
and for each of the layers 8, 16, 24:
  Z     [n, 3, DIMS] float32   the residual state projected on the first DIMS principal components of that layer
  lab   [n, 3]       uint8     the AlgoTrace state of the token: nearest of K k-means centers in the z-scored residual stream
  norm  [n, 3]       float32   L2 norm of the raw state
Three steps, because the full states (83 GB) are not stored:
  --step 1   per shard: accumulate the mean and covariance of the generated-token states of each layer, and keep SAMPLE random
             full states per trial (for k-means)
  --step fit merge the shards: principal components from the covariance; z-score every dimension within the layer; k-means with K
             centers on the sample (k-means++ start, N_INIT starts, lowest inertia kept). The clustering follows AlgoTrace as
             implemented in PoChen_schema_llm/primitives/_cluster.py (StandardScaler, then KMeans). The temporal meta-clustering
             runs on the laptop from the labels.
  --step 2   per shard: project every generated token and assign its k-means state
  python code/field_states_c.py --jobs code/jobs_states_c.jsonl --out runs/cogeval_field_c --dtype float32 --step 1 --shard 0 --n-shards 4
"""
import argparse, glob, json, os, time
from pathlib import Path
import numpy as np, torch

SHIFT = None   # a list collects, per token, the cosine between the output of block 15 (the layer 16 of field_states.py) and the output of block 16
MODEL = "microsoft/Phi-4-mini-reasoning"; LAYERS = [8, 16, 24]; DIMS = 48; K = 50; SAMPLE = 60; N_INIT = 4; SEED = 0
META = {"msr.microsoft.com/job-type": "inference", "msr.microsoft.com/project-name": "LatentSafe", "msr.microsoft.com/project-repo": "https://github.com/idamomen/LatentSafe"}

TOKENS = {}
def trials(jobs, smoke):
    R = []
    for l in open(jobs):
        r = json.loads(l); assert os.path.exists(r["tokens"]), r["tokens"]; TOKENS[r["key"]] = r["tokens"]; R.append((r["key"], int(r["n_prompt"]), int(r["n_total"])))
    R.sort(key=lambda r: (r[2], r[0]))
    return R[:: max(1, len(R) // smoke)][:smoke] if smoke else R

@torch.no_grad()
def states(model, ids, n_prompt, dev, chunk):
    """Residual states of the generated tokens: [n, layers, d] float32 on the device, plus checks."""
    x = torch.tensor(ids.astype(np.int64), device=dev); n = len(ids); pkv = None; H = []; lp_ = []; emb = model.get_input_embeddings(); err = 0.0
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk); want = c1 > n_prompt
        out = model(input_ids=x[None, c0:c1], past_key_values=pkv, use_cache=True, output_hidden_states=want); pkv = out.past_key_values
        if not want: continue
        a = max(c0, n_prompt) - c0
        H.append(torch.stack([out.hidden_states[l + 1][0, a:] for l in LAYERS], 1).float())   # layer l = output of model.model.layers[l]
        if SHIFT is not None: SHIFT.append(torch.nn.functional.cosine_similarity(out.hidden_states[16][0, a:].float(), out.hidden_states[17][0, a:].float(), dim=-1))
        err = max(err, float((out.hidden_states[0][0, a:].float() - emb(x[c0 + a:c1]).float()).abs().max()))
        lp = torch.log_softmax(out.logits[0, a:].float(), -1); nxt = x[c0 + a + 1:min(c1 + 1, n)]; m = len(nxt)
        if m: l1 = lp[:m].gather(1, nxt[:, None])[:, 0]; lp_.append(torch.stack([l1, (lp[:m] > l1[:, None]).sum(1).float()], 1))
        del out
    H = torch.cat(H, 0); lp_ = torch.cat(lp_, 0)
    assert H.shape[0] == n - n_prompt, (H.shape, n, n_prompt)
    return H, dict(emb_err=err, p_next=float(lp_[:, 0].median().exp()), rank0=float((lp_[:, 1] == 0).float().mean()))

def kmeans(X, k, gen, iters=100):
    """Lloyd's algorithm with a k-means++ start. X [N, d] float32 on the device."""
    N = X.shape[0]; x2 = (X * X).sum(1); C = X[torch.randint(N, (1,), generator=gen, device=X.device)]
    d = (x2 - 2 * (X @ C[0]) + (C[0] * C[0]).sum()).clamp_min(0)
    for _ in range(k - 1):
        j = torch.multinomial(d / d.sum(), 1, generator=gen); C = torch.cat([C, X[j]], 0); d = torch.minimum(d, (x2 - 2 * (X @ C[-1]) + (C[-1] * C[-1]).sum()).clamp_min(0))
    lab = None
    for it in range(iters):
        D = x2[:, None] - 2 * X @ C.T + (C * C).sum(1)[None]; new = D.argmin(1)
        if lab is not None and bool((new == lab).all()): break
        lab = new; S = torch.zeros_like(C).index_add_(0, lab, X); cnt = torch.bincount(lab, minlength=k).float()
        C = torch.where(cnt[:, None] > 0, S / cnt[:, None].clamp_min(1), C)
    D = x2[:, None] - 2 * X @ C.T + (C * C).sum(1)[None]
    return C, float(D.min(1).values.clamp_min(0).sum()), it + 1, torch.bincount(D.argmin(1), minlength=k).cpu().numpy()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL); p.add_argument("--jobs", required=True); p.add_argument("--dtype", default="float32", choices=["bfloat16", "float32"]); p.add_argument("--out", required=True); p.add_argument("--step", required=True); p.add_argument("--shard", type=int, default=0); p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--norm-cut", type=float, default=0.0, help="leave out of the mean, covariance and k-means sample every token whose norm at a layer exceeds this multiple of the median norm of its trial at that layer (0 = no cut)"); p.add_argument("--chunk", type=int, default=512); p.add_argument("--smoke", type=int, default=0); p.add_argument("--device", default="cuda:0")
    a = p.parse_args(); out = Path(a.out); (out / "states").mkdir(parents=True, exist_ok=True); dev = a.device
    for k, v in META.items(): os.environ[k.replace(".", "_").replace("/", "_").replace("-", "_").upper()] = v
    T = trials(a.jobs, a.smoke); nL = len(LAYERS)
    json.dump(dict(metadata=META, model=a.model, layers=LAYERS, dims=DIMS, k=K, sample=SAMPLE, settings=vars(a), host=os.uname().nodename, torch=torch.__version__, n_trials=len(T), started=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(out / f"manifest_step{a.step}_shard{a.shard}.json", "w"), indent=1)

    if a.step == "fit":
        n = 0; s = 0; xx = 0; S = []
        for f in sorted(glob.glob(str(out / "acc_shard*.npz"))):
            z = np.load(f); n = n + np.broadcast_to(z["n"], (nL,)).astype(np.float64); s = s + z["s"]; xx = xx + z["xx"]; S.append(np.load(f.replace("acc_", "sample_").replace(".npz", ".npy")))
        S = np.concatenate(S, 0); mean = s / n[:, None]; cov = xx / n[:, None, None] - mean[:, :, None] * mean[:, None, :]; std = np.sqrt(np.clip(np.einsum("ldd->ld", cov), 1e-12, None))
        print(f"fit: generated tokens per layer {[int(x) for x in n]}, sample {S.shape}, norm cut {a.norm_cut}", flush=True); comps = []; share = []; cents = []; info = []
        for li, l in enumerate(LAYERS):
            w, v = torch.linalg.eigh(torch.tensor(cov[li], device=dev, dtype=torch.float64)); w = w.flip(0); v = v.flip(1)
            comps.append(v[:, :DIMS].T.cpu().numpy()); share.append((w[:DIMS] / w.sum()).cpu().numpy())
            X = (torch.tensor(S[:, li].astype(np.float32), device=dev) - torch.tensor(mean[li], device=dev, dtype=torch.float32)) / torch.tensor(std[li], device=dev, dtype=torch.float32)
            best = None
            for r in range(N_INIT):
                gen = torch.Generator(device=dev); gen.manual_seed(SEED + 1000 * li + r); C, inertia, it, cnt = kmeans(X, K, gen)
                print(f"  L{l} k-means start {r}: inertia {inertia:.4e}, {it} iterations, smallest cluster {cnt.min()}, largest {cnt.max()}", flush=True)
                if best is None or inertia < best[1]: best = (C.cpu().numpy(), inertia, cnt)
            cents.append(best[0]); info.append(best[1]); print(f"L{l}: {DIMS} components hold {share[-1].sum():.3f} of the variance (first 5: {np.round(share[-1][:5], 3)}), k-means inertia {best[1]:.4e}", flush=True)
        np.savez(out / "basis.npz", mean=mean.astype(np.float32), std=std.astype(np.float32), comps=np.stack(comps).astype(np.float32), share=np.stack(share), centers=np.stack(cents).astype(np.float32), inertia=np.array(info), n=n, layers=LAYERS, norm_cut=a.norm_cut)
        print("FIT DONE", flush=True); return

    T = [t for i, t in enumerate(T) if i % a.n_shards == a.shard]
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype), device_map=dev).eval(); d = model.config.hidden_size
    t_all = time.time(); n_tok = 0
    if a.step == "1":
        n = np.zeros(nL); n_cut = np.zeros(nL, int); n_all = 0; s = torch.zeros(nL, d, device=dev, dtype=torch.float64); xx = torch.zeros(nL, d, d, device=dev, dtype=torch.float64); S = []; rng = np.random.default_rng(SEED + a.shard)
        for i, (key, n_prompt, n_tot) in enumerate(T):
            ids = np.load(TOKENS[key]); assert len(ids) == n_tot, (key, len(ids), n_tot); H, chk = states(model, ids, n_prompt, dev, a.chunk)
            if i == 0:
                global SHIFT; SHIFT = []; states(model, ids, n_prompt, dev, a.chunk); c = torch.cat(SHIFT); SHIFT = None
                print(f"output of block 15 against output of block 16 (layer 16 of the earlier run against layer 16 here), cosine per generated token: median {float(c.median()):.4f}, 5th percentile {float(c.quantile(.05)):.4f}, min {float(c.min()):.4f}", flush=True)
            if a.smoke and i == 0:
                H2, _ = states(model, ids, n_prompt, dev, 128); cos = torch.nn.functional.cosine_similarity(H, H2, dim=-1)
                print("chunk check (512 against 128), cosine per layer (median, min):", " ".join(f"L{l}:{float(cos[:, k].median()):.4f}/{float(cos[:, k].min()):.4f}" for k, l in enumerate(LAYERS)), flush=True)
            nm = H.norm(dim=-1); ok = (nm <= a.norm_cut * nm.median(0).values[None]) if a.norm_cut > 0 else torch.ones_like(nm, dtype=torch.bool)
            for li in range(nL):
                Hl = H[ok[:, li], li]; n[li] += len(Hl); n_cut[li] += int((~ok[:, li]).sum())
                for b in range(0, len(Hl), 4096): X = Hl[b:b + 4096].double(); s[li] += X.sum(0); xx[li] += X.T @ X
            pool = np.flatnonzero(ok.all(1).cpu().numpy()); n_all += len(H); sel = np.sort(rng.choice(pool, min(SAMPLE, len(pool)), replace=False)); S.append(H[torch.tensor(sel, device=dev)].cpu().numpy().astype(np.float16)); n_tok += n_tot
            print(f"{i + 1}/{len(T)} {key}: {len(H)} generated tokens | emb_err {chk['emb_err']:.4f}, median p(next) {chk['p_next']:.3f}, rank 0 share {chk['rank0']:.2f} | norm L16 median {float(H[:, 1].norm(dim=-1).median()):.1f} max {float(H[:, 1].norm(dim=-1).max()):.1f} | "
                  f"{n_tok / (time.time() - t_all):.0f} tok/s, peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            del H
        np.savez(out / f"acc_shard{a.shard}.npz", n=n, s=s.cpu().numpy(), xx=xx.cpu().numpy()); np.save(out / f"sample_shard{a.shard}.npy", np.concatenate(S, 0))
        print(f"STEP 1 DONE shard {a.shard}: {len(T)} trials, {n_all:,} generated tokens, left out by the norm cut per layer {n_cut.tolist()}", flush=True)
    else:
        B = np.load(out / "basis.npz"); mean = torch.tensor(B["mean"], device=dev); std = torch.tensor(B["std"], device=dev); comps = torch.tensor(B["comps"], device=dev); C = torch.tensor(B["centers"], device=dev); c2 = (C * C).sum(-1)
        for i, (key, n_prompt, n_tot) in enumerate(T):
            f = out / "states" / f"{key}.npz"
            if f.exists(): continue
            ids = np.load(TOKENS[key]); H, chk = states(model, ids, n_prompt, dev, a.chunk); Z = []; lab = []
            for li in range(nL):
                X = H[:, li] - mean[li]; Z.append(X @ comps[li].T); Xs = X / std[li]; lab.append(torch.cat([((Xs[b:b + 8192] * Xs[b:b + 8192]).sum(1)[:, None] - 2 * Xs[b:b + 8192] @ C[li].T + c2[li][None]).argmin(1) for b in range(0, len(Xs), 8192)]))
            Z = torch.stack(Z, 1).cpu().numpy().astype(np.float32); lab = torch.stack(lab, 1).cpu().numpy().astype(np.uint8); norm = H.norm(dim=-1).cpu().numpy().astype(np.float32)
            assert len(Z) == n_tot - n_prompt and np.isfinite(Z).all()
            np.savez(str(f).replace(".npz", ".tmp.npz"), Z=Z, lab=lab, norm=norm, n_prompt=n_prompt, emb_err=chk["emb_err"], p_next=chk["p_next"], rank0=chk["rank0"]); os.replace(str(f).replace(".npz", ".tmp.npz"), f); n_tok += n_tot
            print(f"{i + 1}/{len(T)} {key}: {len(Z)} tokens, {len(np.unique(lab[:, 1]))} states at L16 | emb_err {chk['emb_err']:.4f}, rank 0 share {chk['rank0']:.2f} | {n_tok / (time.time() - t_all):.0f} tok/s", flush=True)
            del H
        print(f"STEP 2 DONE shard {a.shard}: {len(T)} trials", flush=True)

if __name__ == "__main__":
    main()
