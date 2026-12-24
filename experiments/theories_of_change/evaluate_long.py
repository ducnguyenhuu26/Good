"""Chains of length 4: longer than anything the *chain baselines saw (<=3); operators saw length 1 only. usage: evaluate_long.py [N]"""
import sys, torch
import world as W
import evaluate as V
from train import fit, pred
torch.set_grad_enabled(False); torch.set_num_threads(5); N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
V.WORDS = W.words(4); m = V.load("affine", "wide", 0)
for L in (3, 4):
    g = torch.Generator().manual_seed(90 + L); w = torch.randint(W.K, (N, L), generator=g); none = -torch.ones_like(w); n = 64
    f, h = W.sample_laws(N, g), W.sample_laws(N, g); xb, yb, _ = W.observe(f, none, n, g); xa, ya, _ = W.observe(f, w, n, g); xg, yg, _ = W.observe(h, none, n, g)
    q, _, t = W.observe(h, w, 200, g); t0 = W.law(h, none, q); E = lambda p: ((p - t).pow(2).mean((1, 2)).sqrt() / (t - t0).pow(2).mean().sqrt())
    r = {}; cg = fit(m, xg, yg); out = []
    for e in range(N):
        k, _ = V.infer(m, "affine", xb[e:e+1], yb[e:e+1], xa[e:e+1], ya[e:e+1], None); A, b = m.op(V.WORDS[k]); out.append(A @ cg[e] + b)
    r["affine (single changes only)"] = E(pred(m, q, torch.stack(out)))
    for name in ("mono", "icl", "monochain", "iclchain"):
        z = V.load(name, "wide", 0); r[name] = E(z([(xb, yb), (xa, ya), (xg, yg)], q) if "icl" in name else pred(z, q, z.transfer(fit(z, xb, yb), fit(z, xa, ya), fit(z, xg, yg))))
    print("length", L); [print(f"  {a:30s} {v.mean():.3f} +- {1.96*v.std()/N**.5:.3f}") for a, v in r.items()]
