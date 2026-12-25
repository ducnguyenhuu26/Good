"""Score the trained networks again with the noise-corrected operators of denoise.py, so that the clean learner is not weakened by measurement noise. No training.
usage: rescore.py SEED   Writes rescore_SEED.json
price: length 3, program known. Clean learner = best of plain and corrected ridge over all strengths, chosen ON THE TESTS (favours clean). Dirty learners choose estimator and strength on held-out single changes only.
rivals: length 3, program unknown, same demo and test worlds as refit.py; paired differences ours - rival."""
import sys
sd_ = sys.argv[1]; sys.argv = ["refit.py", sd_, "6000", "240", "12", "none"]
from refit import *
g = G_(31 + sd); f = W.sample_laws(1200, g); b0 = -torch.ones(1200, 1, dtype=torch.long); u, v = (one(fits(*W.context(f, b0, 64, g))) for _ in range(2)); Z = (u - v).T @ (u - v) / 2400 / 2   # as in denoise.py
LAM = (.01, .1, 1., 10., 30., 100., 300., 1000.); PL = (1e-3, .01, .1, 1., 10., 100.)
def solve(i, x, y, lam):
    A = []
    for a in range(K):
        X_, R_ = x[i == a], y[i == a] - x[i == a] @ J; n = len(X_); e, U = torch.linalg.eigh(X_.T @ X_ - n * Z); A.append(J + U @ ((U.T @ (X_.T @ R_ + n * Z @ J)) / (e.clamp_min(0) + lam)[:, None]))
    return torch.stack(A)
def mixed(D): return C if D is None else tuple(torch.cat([p[:N - len(q)], q])[torch.randperm(N, generator=G_(5))] for p, q in zip(C, D))
def corrected(D=None): i, x, y = mixed(D); v = torch.arange(N) // K % 5 == 0; return solve(i, x, y, min((heldout(i[v], x[v], y[v], solve(i[~v], x[~v], y[~v], l)), l) for l in LAM)[1])
ci = lambda z: [z.mean().item(), 1.96 * z.std().item() / len(z) ** .5]; R = dict(folder=W.OUT, seed=sd, opening=opening.tolist(), names=list(names))
g = G_(760 + sd); t3 = test_set(torch.randint(K, (K * K * T, 3), generator=g), g); i, x, y = C
grid = {("plain", l): score(ridge(i, x, y, l), t3) for l in PL} | {("corrected", l): score(solve(i, x, y, l), t3) for l in LAM}; o = min(grid, key=lambda q: grid[q].mean()); best = grid[o]; plain, corr = score(A0, t3), score(corrected(), t3)
R["clean"] = dict(plain=plain.mean().item(), corrected=corr.mean().item(), best=best.mean().item(), best_is=list(o)); print(f"  length 3, program known: clean plain {plain.mean():.4f}, corrected {corr.mean():.4f}, best on the tests {best.mean():.4f} ({o[0]} {o[1]:g})", flush=True)
low = torch.zeros(K).double(); low[order[-3:]] = 1 / 3; R["price"] = {}
for name, p in (("design", pi), ("random", torch.full((K,), 1 / K).double()), ("closed", low)):
    row = []
    for c in (30, 60, 240, 960):
        D = [pasts(p, c, G_(970 + 10 * z + sd)) for z in range(2)]; e = {k: torch.stack([score(fn(d), t3) for d in D]).mean(0) for k, fn in (("plain", refit), ("corrected", corrected))}; row.append([c, {k: [z.mean().item()] + ci(z - best) for k, z in e.items()}])
    R["price"][name] = row; print(f"    {name:7s}" + " | ".join(f"{c}: plain {q['plain'][0]:.4f} corrected {q['corrected'][0]:.4f} ({q['corrected'][1]:+.4f}+-{q['corrected'][2]:.4f}, {q['corrected'][1] / best.mean().item():+.0%} vs best clean)" for c, q in row), flush=True)
O = opening > 10; w = t3[0]; safe = ~(O[w[:, 0]] | O[w[:, 1]]); e = score(corrected(pasts(pi, 240, G_(970 + sd))), t3) - best; R["split"] = dict(safe=ci(e[safe]) if safe.sum() > 1 else None, other=ci(e[~safe]) if (~safe).sum() > 1 else None, share_safe=safe.float().mean().item()); print(f"    240 design, chains without an open past {R['split']['safe']}, with one {R['split']['other']}")
# the real task, next to models without a program
n = 100 if W.MUJOCO else 200; g = G_(20003); w = torch.randint(K, (n, 3), generator=g); none = -torch.ones_like(w); f, h = W.sample_laws(n, g), W.sample_laws(n, g); b, a, t = W.context(f, none, 64, g), W.context(f, w, 64, g), W.context(h, none, 64, g); q, _, Y = W.observe(h, w, 200, g); sz = (Y - W.law(h, none, q)).pow(2).mean().sqrt(); E = {}
for name, A in (("trained", trained), ("clean plain", A0), ("clean corrected", corrected()), ("ours 240", corrected(pasts(pi, 240, G_(930 + sd)))), ("ours 960", corrected(pasts(pi, 960, G_(930 + sd))))):
    m.b.copy_(A[:, 0].float()); m.A.copy_(A[:, 1:].transpose(1, 2).float() - torch.eye(d)); Q = Theory(m); E[name] = (Q.transfer(Q.infer(b, a), t, q)[0] - Y).pow(2).mean((1, 2)).sqrt() / sz
for name in [z for z in MODELS if z.startswith("mono") and os.path.exists(f"{W.OUT}/{z}_wide_{sd}.pt")]: z = V.load(name, "wide", sd); E[name] = (pred(z, q, z.transfer(fit(z, *b), fit(z, *a), fit(z, *t))) - Y).pow(2).mean((1, 2)).sqrt() / sz
R["unknown"] = {k: [e.mean().item()] + ci(E["ours 240"] - e) for k, e in E.items()}; print("  length 3, program unknown (ours 240 minus it): " + "; ".join(f"{k} {v[0]:.4f} ({v[1]:+.4f}+-{v[2]:.4f})" for k, v in R["unknown"].items()), flush=True); json.dump(R, open(f"{W.OUT}/rescore_{sd}.json", "w"), indent=1)
