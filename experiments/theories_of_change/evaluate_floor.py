"""Is a change hard to learn, or just small? Size of each change, error of the operator, and error of fitting the changed law
directly from 64 noisy points (floor of the basis). Absolute RMS. usage (TOC_EXTRA=1): SEED"""
import sys, torch, world as W
from evaluate import load
from train import fit, pred
torch.set_grad_enabled(False); torch.set_num_threads(3); s = int(sys.argv[1]); N = 200; ms = [load(n, "wide", s) for n in ("affine", "nonlin")]
print("seed", s, "  size | operator affine, MLP | direct fit affine-basis, MLP-basis")
for i in range(W.K):
    g = torch.Generator().manual_seed(1); w = torch.full((N, 1), i); none = -torch.ones_like(w); h = W.sample_laws(N, g); a, b = W.observe(h, none, 64, g)[:2], W.observe(h, w, 64, g)[:2]; q, _, t = W.observe(h, w, 200, g); t0 = W.law(h, none, q)
    R = lambda p: (p - t).pow(2).mean((1, 2)).sqrt().median().item()
    print(f"  {W.NAMES[i]:6s} {R(t0):.3f} | " + " ".join(f"{R(pred(m, q, m.single(fit(m, *a), w[:, 0]))):.3f}" for m in ms) + " | " + " ".join(f"{R(pred(m, q, fit(m, *b))):.3f}" for m in ms))
