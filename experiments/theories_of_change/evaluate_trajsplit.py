"""Separate operator error from inference error for rollout-trained models (TOC_TRAJ=1). Known chain, and affine inference with
the same one-way scoring the MLP uses or with a law prior. usage: SEED [N]"""
import sys, torch, world as W, evaluate as V
from train import fit, pred
torch.set_grad_enabled(False); torch.set_num_threads(3); s = int(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 200; cl = V.classes(); assert W.TRAJ
A_, B_ = V.load("affine", "wide", s), V.load("nonlin", "wide", s); g = torch.Generator().manual_seed(7)
z = torch.full((1500, 1), -1); C = fit(A_, *W.context(W.sample_laws(1500, g), z, 256, g)); mu = C.mean(0); P = torch.linalg.inv(torch.cov(C.T) + 1e-6 * torch.eye(A_.d))
ops = [A_.op(w) for w in V.WORDS]
for L in (1, 2, 3):
    for n in (64, 256):
        g = torch.Generator().manual_seed(50 + L); w = torch.randint(W.K, (N, L), generator=g); none = -torch.ones_like(w); f, h = W.sample_laws(N, g), W.sample_laws(N, g)
        (xb, yb), (xa, ya), (xg, yg) = W.context(f, none, n, g), W.context(f, w, n, g), W.context(h, none, n, g); q, t = W.rollout(h, w, 100, g, 0.); t0 = W.law(h, none, q); sc = (t - t0).pow(2).mean().sqrt()
        idx = [V.WORDS.index(tuple(r.tolist())) for r in w]; E = lambda m, c: ((pred(m, q, c) - t).pow(2).mean((1, 2)).sqrt() / sc).mean().item()
        cA, cB, gA, gB = fit(A_, xb, yb), fit(B_, xb, yb), fit(A_, xg, yg), fit(B_, xg, yg); kB = gB
        for j in range(L): kB = B_.single(kB, w[:, j])
        kA = torch.stack([ops[k][0] @ gA[e] + ops[k][1] for e, k in enumerate(idx)]); out = [f"known: affine {E(A_, kA):.3f} MLP {E(B_, kB):.3f}"]
        # one-way score for affine: push the before-law through every program, compare with the after-data
        cand = torch.stack([cA @ A.T + b for A, b in ops], 1); r1 = torch.stack([(pred(A_, xa, cand[:, k]) - ya).pow(2).mean((1, 2)) for k in range(len(ops))], 1); pick = r1.argmin(1)
        out.append(f"one-way affine acc {(cl[pick] == cl[torch.tensor(idx)]).float().mean():.2f} err {E(A_, torch.stack([ops[k][0] @ gA[e] + ops[k][1] for e, k in enumerate(pick.tolist())])):.3f}")
        print(f"L={L} context={n}: " + " | ".join(out), flush=True)
