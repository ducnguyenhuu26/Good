"""Everything trained and tested on rollouts (TOC_TRAJ=1): transfer error on states of a held-out rollout of the changed target world. usage: SEED [N]"""
import sys, torch, world as W, evaluate as V
from train import fit, pred
torch.set_num_threads(2); s = int(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 60; cl = V.classes(); assert W.TRAJ
ms = {n: V.load(n, "wide", s) for n in ("affine", "nonlin", "mono")}
for L in (1, 2, 3):
    for n in (64, 256):
        g = torch.Generator().manual_seed(50 + L); w = torch.randint(W.K, (N, L), generator=g); none = -torch.ones_like(w); f, h = W.sample_laws(N, g), W.sample_laws(N, g)
        (xb, yb), (xa, ya), (xg, yg) = W.context(f, none, n, g), W.context(f, w, n, g), W.context(h, none, n, g); q, t = W.rollout(h, w, 100, g, 0.); t0 = W.law(h, none, q)
        sc = (t - t0).pow(2).mean().sqrt(); E = lambda m, c: ((pred(m, q, c) - t).pow(2).mean((1, 2)).sqrt() / sc); idx = [V.WORDS.index(tuple(r.tolist())) for r in w]; out = []
        for name, m in ms.items():
            c, ca, cg = fit(m, xb, yb), fit(m, xa, ya), fit(m, xg, yg)
            if name == "mono": e = E(m, m.transfer(c, ca, cg)); out.append(f"mono {e.mean():.3f} (med {e.median():.3f})"); continue
            for tag, add in ((name, False),) + ((("additive", True),) if name == "affine" else ()):
                P, ok = [], 0
                for e in range(N):
                    k, _ = V.infer(m, name, xb[e:e+1], yb[e:e+1], xa[e:e+1], ya[e:e+1], c[e:e+1], add); ok += int(cl[k] == cl[idx[e]])
                    if name == "affine": A, b = m.op(V.WORDS[k], add); P.append(A @ cg[e] + b)
                    else: P.append(V.chain(m, cg[e:e+1], V.WORDS[k])[0])
                e = E(m, torch.stack(P)); out.append(f"{tag} {e.mean():.3f} (med {e.median():.3f}, acc {ok/N:.2f})")
        print(f"L={L} context={n}: " + " | ".join(out), flush=True)
