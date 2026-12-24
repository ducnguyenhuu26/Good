"""Does the theory predict where a TRAINED model fails? usage: theory_vs_learned.py SEED leak|order
leak : how far a single change pushes laws out of the span of the training laws (from single changes only) against the extra error of chains i, j (true program).
order: chance of confusing i,j with j,i predicted from the learned operators alone, against the measured rate."""
import json, sys, torch, world as W, evaluate as V
from method import Theory
from train import fit, pred
torch.set_grad_enabled(False); torch.set_num_threads(3); sd, what = int(sys.argv[1]), sys.argv[2]; m = V.load("affine", "wide", sd); K = W.K; g = torch.Generator().manual_seed(50)
cor = lambda a, b: torch.corrcoef(torch.stack([a, b]))[0, 1].item(); rk = lambda v: v.argsort().argsort().float(); one = lambda n, *w: torch.tensor([w] * n) if w else -torch.ones(n, 1, dtype=torch.long)
if what == "leak":
    x = W.points(1, 1500, g); F = m.feat(x)[0]; R = torch.linalg.cholesky(F.T @ F / len(F) + 1e-6 * torch.eye(m.d)).T   # coordinates in which length = size of the function
    law = lambda f, *w: fit(m, *W.context(f, one(len(next(iter(f.values()))), *w), 256, g)) @ R.T
    f = W.sample_laws(1200, g); a, b = law(f).chunk(2); mu = a.mean(0); U, s, _ = torch.linalg.svd((a - mu).T, full_matrices=False); out = {}
    for keep in (.99, .999):
        P = U[:, :int((s.pow(2).cumsum(0) / s.pow(2).sum() < keep).sum()) + 1]; res = lambda z: ((z - mu) - (z - mu) @ P @ P.T).pow(2).sum(1).mean().sqrt().item(); h = W.sample_laws(300, g); out[keep] = (P.shape[1], res(b), [res(law(h, i)) for i in range(K)])
    ex = torch.zeros(K, K); n = 80
    for i in range(K):
        for j in range(K):
            h = W.sample_laws(n, g); c = fit(m, *W.context(h, one(n), 64, g)); q, _, y = W.observe(h, one(n, i, j), 100, g); t = lambda z: torch.full((n,), z); e = lambda c: (pred(m, q, c) - y).pow(2).mean()
            ex[i, j] = e(m.single(m.single(c, t(i)), t(j))) - e(fit(m, *W.context(h, one(n, i, j), 64, g)))
    ex = ex.clamp(min=0).sqrt(); print(W.OUT, "extra error by first change", {W.NAMES[i]: round(ex[i].mean().item(), 3) for i in range(K)})
    for k, (r, base, l) in out.items(): l = torch.tensor(l); print(f"  span {k}: dim {r}, base laws outside {base:.3f}, after a change", {W.NAMES[i]: round(l[i].item(), 3) for i in range(K)}, f"| mean leak/base {l.mean()/base:.2f} | corr with extra error of first change {cor(l, ex.mean(1)):.2f}")
else:
    T = Theory(m, L=2); n = 100; P, Q, N = [], [], []; f = W.sample_laws(n, g); B = W.context(f, one(n), 64, g); c = fit(m, *B); at = {w: k for k, w in enumerate(T.words)}
    for i in range(K):
        for j in range(K):
            if i == j: continue
            x, y = W.context(f, one(n, i, j), 64, g); y0 = W.law(f, one(n, j, i), x); y1 = W.law(f, one(n, i, j), x); true = ((y0 - y1).pow(2).mean() / (y1 - W.law(f, one(n), x)).pow(2).mean()).sqrt().item()
            if true < .02: continue   # the order does not matter in the real world
            Fx = m.feat(x); Y = T.preds(x, c); a, b = Y[:, at[i, j]], Y[:, at[j, i]]; D = T.score(Fx, a - b).clamp(min=1e-12) * T.tau; e = T.score(Fx, y.flatten(1) - a) > T.score(Fx, y.flatten(1) - b)
            P.append(torch.special.ndtr(-.5 * D.sqrt()).mean().item()); Q.append(e.float().mean().item()); N.append(f"{W.NAMES[i]},{W.NAMES[j]}"); print(f"  {W.ENV} {N[-1]:16s} true order effect {true:.2f}  predicted confusion {P[-1]:.2f}  measured {Q[-1]:.2f}")
    json.dump(dict(names=N, predicted=P, measured=Q), open(f"{W.OUT}/order_{sd}.json", "w")); print(f"  {W.OUT}: correlation {cor(torch.tensor(P), torch.tensor(Q)):.2f}")
