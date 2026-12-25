"""Is part of the clean/dirty gap only measurement noise? In a direction clean worlds never excite, the regressor is pure noise, so least squares learns 'the law is erased' instead of 'nothing changes'.
Correction with the known noise covariance Z of the regressor: solve (X'X - n Z + lam I) D = X'(Y - X) + n Z. Ridge strength from held-out single changes in both cases.
usage: denoise.py SEED [TESTS]   Writes denoise_SEED.json"""
import json, sys
sd, n_t = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 432; sys.argv = ["refit.py", sd, "6000", "240", "6", "none"]
from refit import *
g = G_(31 + int(sd)); f = W.sample_laws(1200, g); b0 = -torch.ones(1200, 1, dtype=torch.long); u, v = (one(fits(*W.context(f, b0, 64, g))) for _ in range(2)); Z = (u - v).T @ (u - v) / 2400 / 2   # x is the mean of two measurements
def solve(i, x, y, lam):
    A = []
    for a in range(K):
        X_, R_ = x[i == a], y[i == a] - x[i == a] @ J; n = len(X_); e, U = torch.linalg.eigh(X_.T @ X_ - n * Z); A.append(J + U @ ((U.T @ (X_.T @ R_ + n * Z @ J)) / (e.clamp_min(0) + lam)[:, None]))
    return torch.stack(A)
LAM = (.01, .1, 1., 10., 30., 100., 300., 1000.)
def refit2(D=None):
    i, x, y = C if D is None else (torch.cat([p[:N - len(q)], q])[torch.randperm(N, generator=G_(5))] for p, q in zip(C, D))
    v = torch.arange(N) // K % 5 == 0; l = min((heldout(i[v], x[v], y[v], solve(i[~v], x[~v], y[~v], l)), l) for l in LAM)[1]; return solve(i, x, y, l), l
g = G_(780 + int(sd)); t = test_set(torch.randint(K, (n_t, 3), generator=g), g); t1 = test_set(torch.randint(K, (n_t, 1), generator=g), g); R, E = {}, {}
D = [pasts(pi, 240, G_(990 + 10 * r + int(sd))) for r in range(2)]
for name, As in (("plain clean", [refit()]), ("plain dirty", [refit(q) for q in D]), ("corrected clean", [refit2()[0]]), ("corrected dirty", [refit2(q)[0] for q in D])):
    e = torch.stack([score(A, t) for A in As]).mean(0); E[name] = e; R[name] = [torch.stack([score(A, t1) for A in As]).mean().item(), e.mean().item(), 1.96 * e.std().item() / n_t ** .5]
print(f"{W.OUT} ridge of the corrected fit on clean data {refit2()[1]}; error at length 1 / 3"); [print(f"   {k:16s} {v[0]:.4f} / {v[1]:.4f} +- {v[2]:.4f}") for k, v in R.items()]
best = min(("plain", "corrected"), key=lambda k: R[k + " clean"][1]); bd = min(("plain", "corrected"), key=lambda k: R[k + " dirty"][1])   # chosen on the same tests: favours the clean learner as much as the dirty one
for nm, a, b in (("plain, clean - dirty", "plain clean", "plain dirty"), ("corrected, clean - dirty", "corrected clean", "corrected dirty"), ("best clean - best dirty", best + " clean", bd + " dirty")):
    z = E[a] - E[b]; R[nm] = [z.mean().item(), 1.96 * z.std().item() / n_t ** .5]; print(f"   {nm:26s} {R[nm][0]:+.4f} +- {R[nm][1]:.4f}")
# mechanism: the direction that open pasts add. How much of it does each learned operator keep? (theory: plain ~ s/(s+noise) -> 0, corrected ~ 1)
S_c = x.T @ x / N - Z; o = order[0]; yo = one(y[i == o]); Lz = torch.linalg.cholesky(S_c.clamp_min(-1e9) @ torch.eye(d + 1).double() + Z * 1.0 + 1e-6 * M.diagonal().mean() * I); W_ = torch.linalg.inv(Lz); ev, V_ = torch.linalg.eigh(W_ @ (yo.T @ yo / len(yo)) @ W_.T); q = W_.T @ V_[:, -1]
p = (yo.T @ yo / len(yo)) @ q; p = p / p.norm()   # the pattern along which open laws stick out; q reads it off
keep = lambda A: [(p @ A[a] @ q[1:] / (p[1:] @ q[1:])).item() for a in range(K)]; R["keep"] = dict(plain=keep(refit()), corrected=keep(refit2()[0]), dirty=keep(refit(D[0])))
O = opening > 10; safe = ~(O[t[0][:, 0]] | O[t[0][:, 1]]); ci = lambda z: [z.mean().item(), 1.96 * z.std().item() / len(z) ** .5]; R["safe"] = {}
for nm in ("plain", "corrected"):
    z = E[nm + " clean"] - E[nm + " dirty"]; R["safe"][nm] = dict(gain_safe=ci(z[safe]), gain_not=ci(z[~safe]), clean_safe=E[nm + " clean"][safe].mean().item(), clean_not=E[nm + " clean"][~safe].mean().item(), dirty_not=E[nm + " dirty"][~safe].mean().item()); r_ = R["safe"][nm]
    print(f"   {nm:9s} gain of dirty worlds on safe chains {r_['gain_safe'][0]:+.4f}+-{r_['gain_safe'][1]:.4f}, on the others {r_['gain_not'][0]:+.4f}+-{r_['gain_not'][1]:.4f} ({r_['clean_not']:.3f} -> {r_['dirty_not']:.3f})")
g = G_(840 + int(sd)); tp = test_set(torch.tensor([(a, b) for a in range(K) for b in range(K)]).repeat(8, 1), g); PP = {n_: score(A, tp).reshape(8, K, K).mean(0) for n_, A in (("pc", refit()), ("cc", refit2()[0]), ("pd", refit(D[0])), ("cd", refit2(D[0])[0]))}; R["pairs"] = {a: b.tolist() for a, b in PP.items()}
top = (PP["pc"] - PP["pd"]).flatten().argsort(descending=True)[:3].tolist(); print("   pairs, plain clean / corrected clean / plain dirty: " + "; ".join(f"{names[j // K]}->{names[j % K]} {PP['pc'].flatten()[j]:.3f}/{PP['cc'].flatten()[j]:.3f}/{PP['pd'].flatten()[j]:.3f}" for j in top))
print("   share of the new direction kept: " + "; ".join(f"{k} " + " ".join(f"{z:.2f}" for z in v) for k, v in R["keep"].items()), flush=True); json.dump(R, open(f"{W.OUT}/denoise_{sd}.json", "w"))
