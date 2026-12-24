"""RQ1 (near-symmetric demo worlds) and RQ2 (before/after budgets) with LEARNED operators. usage: evaluate_theory.py SEED rq1|rq2 [N]"""
import sys, torch
import world as W
from evaluate import load, WORDS, classes
from train import fit, pred
torch.set_num_threads(3); torch.set_grad_enabled(False)
seed, rq = int(sys.argv[1]), sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 60
m = load("affine", "wide", seed); cl = classes(); IDX = [k for k, w in enumerate(WORDS) if len(w) <= 2]; WS = [WORDS[k] for k in IDX]
AB = [m.op(w) for w in WS]; A, b = torch.stack([a for a, _ in AB]), torch.stack([z for _, z in AB]); lam0 = m.lam.item()


def score(xb, yb, xa, ya, sg):
    n, k = xb.shape[1] + xa.shape[1], len(WS)
    m.lam.data.fill_(lam0 + torch.log(torch.tensor((sg / W.SIGMA) ** 2 * 64 / n)).item())  # same prior, noise/sample-size corrected
    Fa = m.feat(xa); F = torch.cat([m.feat(xb).expand(k, -1, -1), Fa @ A], 1)
    y = torch.cat([yb.flatten(1).expand(k, -1), ya.flatten(1) - b @ Fa[0].T], 1); c = m.fit(F, y)
    r = (y - (F @ c[..., None])[..., 0]).pow(2).sum(1) + sg ** 2 * 0
    m.lam.data.fill_(lam0); return r, c


pool = [j for j, w in enumerate(WS) if len(w) == 2]
if rq == "rq1":
    act = [j for j in pool if set(WS[j]) & {0, 1, 2}]  # chains containing an actuator change
    print("actuator strength of demo world | error same world | error new world | rejected-program share | (absolute rms)")
    for amp in (0., .03, .1, .3, 1.):
        g = torch.Generator().manual_seed(5); f, h = W.sample_laws(N, g), W.sample_laws(N, g); f["amp"] = f["amp"] * 0 + amp; h["amp"] = h["amp"] * 0 + 1
        J = [act[i] for i in torch.randint(len(act), (N,), generator=g)]; w = W.pad([WS[j] for j in J], 2); none = -torch.ones_like(w)
        xb, yb, _ = W.observe(f, none, 64, g); xa, ya, _ = W.observe(f, w, 64, g); xg, yg, _ = W.observe(h, none, 64, g); q, _, t = W.observe(h, w, 200, g); qs, _, ts = W.observe(f, w, 200, g)
        cg = fit(m, xg, yg); S, T, ok = [], [], []
        for e in range(N):
            r, c = score(xb[e:e+1], yb[e:e+1], xa[e:e+1], ya[e:e+1], W.SIGMA); k = int(r.argmin())
            S.append(A[k] @ c[k] + b[k]); T.append(A[k] @ cg[e] + b[k]); ok.append(cl[IDX[k]] == cl[IDX[J[e]]])
        R = lambda p, z: (p - z).pow(2).mean((1, 2)).sqrt().mean().item()
        print(f"  {amp:4.2f}  same {R(pred(m, qs, torch.stack(S)), ts):.4f}  new {R(pred(m, q, torch.stack(T)), t):.4f}  program acc {torch.stack(ok).float().mean():.2f}")
else:
    sg = .15; print("noise", sg)
    for n, k in ((64, 64), (40, 160), (160, 40), (36, 288), (288, 36), (32, 32), (32, 512), (512, 32), (128, 128), (256, 256)):
        g = torch.Generator().manual_seed(6); f = W.sample_laws(N, g); J = [pool[i] for i in torch.randint(len(pool), (N,), generator=g)]
        w = W.pad([WS[j] for j in J], 2); none = -torch.ones_like(w); xb, yb, _ = W.observe(f, none, n, g, sg); xa, ya, _ = W.observe(f, w, k, g, sg); ok = []
        for e in range(N): ok.append(cl[IDX[int(score(xb[e:e+1], yb[e:e+1], xa[e:e+1], ya[e:e+1], sg)[0].argmin())]] == cl[IDX[J[e]]])
        print(f"  before {n:4d} after {k:4d} total {n+k:4d} n_eff {n*k/(n+k):6.1f}: program acc {torch.stack(ok).float().mean():.3f}")
