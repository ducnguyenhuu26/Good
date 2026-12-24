"""Why does a trained network forget or keep the dirty worlds? Same basis, same metric as evaluate_main (program known): the operators found by
gradient descent against operators refitted in closed form on a training-like set of WORLDS worlds, each showing ONE change.
usage: pool_refit.py SEED N DIRTY_TOTALS [DRAWS]   (environment variables select the checkpoint)"""
import sys, torch, world as W, evaluate as V
from train import fit, pred, design
torch.set_grad_enabled(False); torch.set_num_threads(3); sd, N = int(sys.argv[1]), int(sys.argv[2]); ks = [int(k) for k in sys.argv[3].split(",")]; R = int(sys.argv[4]) if len(sys.argv) > 4 else 3
m = V.load("affine", "wide", sd); K, d = W.K, m.d; one = lambda c: torch.cat([torch.ones(len(c), 1), c], 1).double(); tests = []
for L in (1, 2, 3):
    g = torch.Generator().manual_seed(31000 + L); w = torch.randint(K, (400, L), generator=g); none = -torch.ones_like(w); h = W.sample_laws(400, g); t = fit(m, *W.context(h, none, 64, g)); q, _, y = W.observe(h, w, 100, g)
    tests.append((w, t, q, y, (y - W.law(h, none, q)).pow(2).mean().sqrt()))
def score(step):
    out = []
    for w, c, q, y, size in tests:
        for j in range(w.shape[1]): c = step(c, w[:, j])
        out.append(((pred(m, q, c) - y).pow(2).mean((1, 2)).sqrt() / size).mean())
    return torch.stack(out)
show = lambda e: "/".join(f"{x:.3f}" for x in e); print(f"{W.OUT} seed {sd}: relative error at length 1/2/3, program known\n  gradient descent                                    {show(score(m.single))}")
def data(n, dirty, g):
    i = torch.arange(n) % K; f = W.sample_laws(n, g); h = torch.randint(K, (n, 1), generator=g) if dirty else -torch.ones(n, 1, dtype=torch.long)
    u, v = (one(fit(m, *W.context(f, h, 64, g))) for _ in range(2)); return i, u, v, fit(m, *W.context(f, torch.cat([h, i[:, None]], 1), 64, g)).double()
E = {}
for r in range(R):
    g = torch.Generator().manual_seed(500 + r); C, D = data(N, False, g), data(max(max(ks), K), True, g)
    for k in ks:
        i, u, v, y = (torch.cat([a[:N - k], b[:k]]) for a, b in zip(C, D)); x, z = (u + v) / 2, (u - v) / 2; Z = z.T @ z / len(z) + 1e-8 * torch.eye(d + 1).double()
        J = torch.cat([torch.zeros(1, d), torch.eye(d)]).double()   # 'nothing changes': the starting point of gradient descent
        for lam in (1e-3, .1, 1., 10., 100.):
            A = torch.stack([J + torch.linalg.solve(x[i == a].T @ x[i == a] + lam * torch.eye(d + 1), x[i == a].T @ (y[i == a] - x[i == a] @ J)) for a in range(K)])
            E.setdefault((k, f"ridge to identity {lam:g}"), []).append(score(lambda c, a: torch.einsum("ni,nij->nj", one(c), A[a]).float()))
        for name, q in (("least squares ", torch.ones(N).double()), ("design weights", design(x, Z) * N)):
            A = torch.stack([torch.linalg.solve((x[i == a] * q[i == a][:, None]).T @ x[i == a] + 1e-3 * torch.eye(d + 1), (x[i == a] * q[i == a][:, None]).T @ y[i == a]) for a in range(K)])
            E.setdefault((k, name), []).append(score(lambda c, a: torch.einsum("ni,nij->nj", one(c), A[a]).float()))
for (k, name), e in E.items(): e = torch.stack(e); print(f"  {name:24s} dirty {k:4d} ({k//K:3d} per change) {show(e.mean(0))}  (s.e. at 3: {e[:,2].std()/R**.5:.3f})")
