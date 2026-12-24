"""Non-affine changes: known-chain error by kind of chain, plus the best possible affine map for each single change. usage (TOC_EXTRA=1): SEED"""
import sys, torch, world as W
from evaluate import load
from train import fit, pred
torch.set_grad_enabled(False); torch.set_num_threads(2); s = int(sys.argv[1]); N = 200
ms = {n: load(n, "wide", s) for n in ("affine", "nonlin")}
def run(w, seed):
    g = torch.Generator().manual_seed(seed); n = len(w); none = -torch.ones_like(w); h = W.sample_laws(n, g); xg, yg = W.context(h, none, 64, g); q, _, t = W.observe(h, w, 200, g); t0 = W.law(h, none, q); r = []
    for m in ms.values():
        c = fit(m, xg, yg)
        for j in range(w.shape[1]): c = m.single(c, w[:, j])
        r.append(((pred(m, q, c) - t).pow(2).mean((1, 2)).sqrt() / (t - t0).pow(2).mean().sqrt()).median().item())
    return r
print("seed", s, "single change:  affine / MLP");
for i in range(W.K): print(f"  {W.NAMES[i]:6s} %.3f / %.3f" % tuple(run(torch.full((N, 1), i), 1)))
g = torch.Generator().manual_seed(9); w = torch.randint(W.K, (4000, 3), generator=g); k = (w >= 6).sum(1)
for c in range(4): v = w[k == c][:N]; print(f"  3-chains with {c} non-affine changes (n={len(v)}): %.3f / %.3f" % tuple(run(v, 2)))
