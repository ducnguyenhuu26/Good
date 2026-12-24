"""Known chain, unseen world: how deep do changes learned one at a time compose? usage: evaluate_depth.py COV SEED..."""
import sys, torch
import world as W
from evaluate import load, chain
from train import fit, pred
torch.set_grad_enabled(False); torch.set_num_threads(3); cov = sys.argv[1]
print("median over worlds of error / size of change; chains sampled uniformly")
for s in map(int, sys.argv[2:]):
    for name in ("affine", "nonlin"):
        m = load(name, cov, s); row = []
        for L in (1, 2, 3, 4, 6, 8):
            g = torch.Generator().manual_seed(L); N = 300; w = torch.randint(W.K, (N, L), generator=g); none = -torch.ones_like(w)
            h = W.sample_laws(N, g, cov == "wide"); c = fit(m, *W.observe(h, none, 64, g)[:2]); q, _, t = W.observe(h, w, 200, g); t0 = W.law(h, none, q)
            for j in range(L): c = m.single(c, w[:, j])
            e = (pred(m, q, c) - t).pow(2).mean((1, 2)).sqrt() / (t - t0).pow(2).mean().sqrt(); row.append(f"L{L}={e.median():.3f}")
        print(f"  {name:7s} {cov} seed {s}: ", "  ".join(row))
