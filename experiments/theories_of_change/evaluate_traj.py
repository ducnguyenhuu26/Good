"""Models trained on independent points, tested with context from ONE rollout (no retraining) vs independent points. usage: SEED..."""
import os, sys
os.environ["TOC_TRAJ"] = "0"
import torch, world as W, evaluate as V
from train import fit, pred
torch.set_num_threads(2); N = 50
for s in map(int, sys.argv[1:]):
    m = V.load("affine", "wide", s)
    for mode, ctx in (("points", lambda *a: W.observe(*a)[:2]), ("rollout", W.rollout)):
        for n in (64, 256):
            g = torch.Generator().manual_seed(40); w = torch.randint(W.K, (N, 2), generator=g); none = -torch.ones_like(w); f, h = W.sample_laws(N, g), W.sample_laws(N, g)
            (xb, yb), (xa, ya), (xg, yg) = ctx(f, none, n, g), ctx(f, w, n, g), ctx(h, none, n, g); q, _, t = W.observe(h, w, 200, g); qt = W.rollout(h, w, 100, g); t0 = W.law(h, none, q)
            cg = fit(m, xg, yg); P = []; kn = []; cl = V.classes(); idx = [V.WORDS.index(tuple(r.tolist())) for r in w]; ok = 0
            for e in range(N):
                k, _ = V.infer(m, "affine", xb[e:e+1], yb[e:e+1], xa[e:e+1], ya[e:e+1], None); A, b = m.op(V.WORDS[k]); P.append(A @ cg[e] + b); ok += int(cl[k] == cl[idx[e]]); A, b = m.op(V.WORDS[idx[e]]); kn.append(A @ cg[e] + b)
            sc = (t - t0).pow(2).mean().sqrt(); E = lambda c, x, y: ((pred(m, x, torch.stack(c)) - y).pow(2).mean((1, 2)).sqrt() / sc).mean().item()
            print(f"seed {s} context {mode:8s} n={n:4d}: program acc {ok/N:.2f}  transfer on points {E(P, q, t):.3f}  transfer on rollout states {E(P, *qt):.3f}  known chain {E(kn, q, t):.3f}", flush=True)
