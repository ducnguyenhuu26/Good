"""RQ2: is the before/after asymmetry an artefact of the score, or real? Bayesian evidence with an empirical law prior,
and the exact pairwise separation  S = min_{c'} n|c-c'|^2_G + m|O_P c - O_Q c'|^2_G + sg^2 |c'|^2_prior  for non-isometric changes.
usage: evaluate_budget.py SEED [N] [NOISE]"""
import sys, torch
import world as W
from evaluate import load, WORDS, classes
from train import fit
torch.set_num_threads(3); torch.set_grad_enabled(False); torch.set_default_dtype(torch.float32)
seed = int(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 120
m = load("affine", "wide", seed); cl = classes(); IDX = [k for k, w in enumerate(WORDS) if len(w) <= 2]; WS = [WORDS[k] for k in IDX]; CL = cl[torch.tensor(IDX)]
AB = [m.op(w) for w in WS]; A, b = torch.stack([a for a, _ in AB]).double(), torch.stack([z for _, z in AB]).double()
g0 = torch.Generator().manual_seed(77); p = W.sample_laws(1500, g0); C = fit(m, *W.observe(p, -torch.ones(1500, 1, dtype=torch.long), 128, g0)[:2]).double()
mu = C.mean(0); Lc = torch.linalg.cholesky(torch.cov(C.T) + 1e-6 * torch.eye(m.d).double())   # c = mu + Lc z, z ~ N(0, I)
Fg = m.feat(W.points(1, 4000, g0))[0].double(); Gm = Fg.T @ Fg / 4000                              # |c|_G^2 = E|f(x)|^2 (both outputs)
I = torch.eye(m.d).double(); pool = [j for j, w in enumerate(WS) if len(w) == 2]


def evidence(xb, yb, xa, ya, sg):
    k = len(WS); Fa = m.feat(xa)[0].double(); Fb = m.feat(xb)[0].double()
    F = torch.cat([(Fb @ Lc).expand(k, -1, -1), Fa @ A @ Lc], 1)
    r = torch.cat([(yb.flatten().double() - Fb @ mu).expand(k, -1), ya.flatten().double() - (A @ mu + b) @ Fa.T], 1)
    M = F.transpose(1, 2) @ F / sg ** 2 + I; h = (F.transpose(1, 2) @ r[..., None])[..., 0] / sg ** 2; Lm = torch.linalg.cholesky(M)
    s = torch.linalg.solve_triangular(Lm, h[..., None], upper=False)[..., 0]
    q = r.pow(2).sum(1) / sg ** 2 - s.pow(2).sum(1)
    return q, q + 2 * Lm.diagonal(dim1=1, dim2=2).log().sum(1)


def separation(c, j, n, k, sg):
    """Smallest S/sigma^2 over functionally different programs, at true coefficients c."""
    z = torch.linalg.solve_triangular(Lc, (c - mu)[:, None], upper=False)[:, 0]
    H = n * Lc.T @ Gm @ Lc / sg ** 2; AL = A @ Lc; Ka = k * AL.transpose(1, 2) @ Gm @ AL / sg ** 2
    e = (A[j] @ c + b[j]) - (A @ mu + b)                                   # target minus offset for every Q
    M = H + Ka + I; h = H @ z + k * (AL.transpose(1, 2) @ (e @ Gm)[..., None])[..., 0] / sg ** 2 
    S = z @ H @ z + k * ((e @ Gm) * e).sum(1) / sg ** 2 - (h * torch.linalg.solve(M, h)).sum(1)
    return (S - S[j])[CL != CL[j]].min()


sg = float(sys.argv[3]) if len(sys.argv) > 3 else .15; rows = []; print("noise", sg)
print("before after  n_eff | acc residual  acc evidence | median predicted separation")
for n, k in ((64, 64), (40, 160), (160, 40), (36, 288), (288, 36), (32, 32), (32, 512), (512, 32), (16, 128), (128, 16), (16, 1024), (1024, 16), (128, 128)):
    g = torch.Generator().manual_seed(6); f = W.sample_laws(N, g); J = [pool[i] for i in torch.randint(len(pool), (N,), generator=g)]
    w = W.pad([WS[j] for j in J], 2); none = -torch.ones_like(w); xb, yb, _ = W.observe(f, none, n, g, sg); xa, ya, _ = W.observe(f, w, k, g, sg)
    ct = fit(m, *W.observe(f, none, 400, g, 0.)[:2]).double(); o1, o2, sp = [], [], []
    for e in range(N):
        q, ev = evidence(xb[e:e+1], yb[e:e+1], xa[e:e+1], ya[e:e+1], sg)
        o1.append(CL[int(q.argmin())] == CL[J[e]]); o2.append(CL[int(ev.argmin())] == CL[J[e]]); sp.append(separation(ct[e], J[e], n, k, sg))
    o1, o2, sp = [torch.stack(v).double() for v in (o1, o2, sp)]; rows += [(n, k, float(a), float(s)) for a, s in zip(o2, sp)]
    print(f"{n:5d} {k:5d} {n*k/(n+k):7.1f} | {o1.mean():.3f}  {o2.mean():.3f} | {sp.median():.1f}")
R = torch.tensor(rows, dtype=torch.double); before = R[:, 0] > R[:, 1]; after = R[:, 0] < R[:, 1]
print("collapse check: accuracy by predicted separation, before-heavy vs after-heavy budgets")
for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 1e9)):
    s = (R[:, 3] >= lo) & (R[:, 3] < hi); print(f"  S in [{lo},{hi}): before-heavy {R[s&before,2].mean():.2f} (n={int((s&before).sum())})  after-heavy {R[s&after,2].mean():.2f} (n={int((s&after).sum())})")
torch.save(R, f"{W.OUT}/budget_{seed}_{sg}.pt")
