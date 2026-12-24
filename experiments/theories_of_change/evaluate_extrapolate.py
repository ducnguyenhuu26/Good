"""Longer than any training chain: ours (single changes only) against a program-free model trained on chains of length 1-3.
Paired on identical unseen worlds. usage: evaluate_extrapolate.py SEED [N] [LENGTHS]"""
import json, os, sys, torch, world as W, evaluate as V
from method import Theory
from train import fit, pred
torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get("TOC_THREADS", 4)))
sd = int(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 100; Ls = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [3, 4, 5]
S = [k for k in ("affine", "affinebal", "nonlin", "mono", "monochain", "iclchain") if os.path.exists(f"{W.OUT}/{k}_wide_{sd}.pt")]; have = {k: V.load(k, "wide", sd) for k in S}; base = Theory(have["affine"]); out = []
for L in Ls:
    g = torch.Generator().manual_seed(26000 + L); w = torch.randint(W.K, (N, L), generator=g); none = -torch.ones_like(w); f, h = W.sample_laws(N, g), W.sample_laws(N, g)
    b, a, t = W.context(f, none, 64, g), W.context(f, w, 64, g), W.context(h, none, 64, g); q, _, y = W.observe(h, w, 200, g); size = (y - W.law(h, none, q)).pow(2).mean().sqrt()
    E = {}; R = lambda p: (p - y).pow(2).mean((1, 2)).sqrt() / size
    for k, m in have.items():
        if k in ("affine", "affinebal", "nonlin"): T = Theory(m, L=L, like=base if k == "affine" else None); E[k] = R(T.transfer(T.infer(b, a), t, q)[0])
        elif k.startswith("mono"): E[k] = R(pred(m, q, m.transfer(fit(m, *b), fit(m, *a), fit(m, *t))))
        else: E[k] = R(m([b, a, t], q))
    for k, e in E.items():
        d = e - E["affine"]; out.append(dict(method=k, length=L, error=e.mean().item(), median=e.median().item(), diff=d.mean().item(), ci=1.96 * d.std().item() / N ** .5))
        print(f"{W.ENV} seed {sd} length {L} {k:10s} {e.mean():.3f} (median {e.median():.3f})  minus affine {d.mean():+.3f}+-{out[-1]['ci']:.3f}", flush=True)
json.dump(out, open(f"{W.OUT}/extrapolate_{sd}.json", "w"), indent=1)
