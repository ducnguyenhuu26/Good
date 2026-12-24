"""Bayesian inference of a program and a law, the same for affine and MLP operators.
Default prior = the ridge the operators were trained with (an EM prior hurt: see diag_bayes.py). The two noise levels (law
uncertainty before, residual after) maximise the evidence of single changes in TRAINING worlds; chains are never used.
Before-data give c ~ N(c0, P). A program h is linearised at c0 (exact when affine): after ~ N(F h(c0), F J P J' F' + s2a)."""
import torch, world as W
from train import pred
from evaluate import WORDS

NODES = [w for w in WORDS if len(w) < 3]; POS = {w: k for k, w in enumerate(WORDS)}


class Bayes:
    def __init__(s, m, n=64, N=1500, seed=11, iters=60, s2=None, ridge=True):
        s.m = m; g = torch.Generator().manual_seed(seed); d = m.d; I = torch.eye(d).double()
        f = W.sample_laws(N, g); i = torch.arange(N) % W.K; x, y = W.context(f, -torch.ones(N, 1, dtype=torch.long), n, g); xa, ya = W.context(f, i[:, None], n, g)
        G, h, yy = s.stats(x, y); s.mu = torch.zeros(d).double(); s.Sg = I.clone(); s.s2 = 1e-3; M = y[0].numel()
        if not ridge:
            for _ in range(iters):
                c, P = s.post(G, h); s.mu = c.mean(0); e = c - s.mu; s.Sg = (P.sum(0) + e.T @ e) / N + 1e-8 * I
                if s2: s.s2 = s2; continue   # tempered
                s.s2 = float((yy - 2 * (c * h).sum(1) + torch.einsum("ni,nij,nj->n", c, G, c) + (G * P).sum((1, 2))).sum() / (N * M))
        k = torch.arange(300); Ga, ha, ya2 = s.stats(xa[k], ya[k]); r = float(m.lam.exp()) * M; best = (-1e99,)
        for v1 in ([1e-4 * 4 ** j for j in range(6)] if ridge else [s.s2]):
            if ridge: s.mu, s.s2, s.Sg = m.mean.double(), v1, v1 / r * I
            c, P = s.post(G[k], h[k]); push = [s.push_one(c[e], P[e], (int(i[e]),)) for e in range(300)]
            for v in [1e-4 * 2 ** j for j in range(8)]:
                best = max(best, (sum(float(s.evidence(Ga[e], ha[e], ya2[e], M, *push[e], v)) for e in range(300)), v1, v))
        _, s.s2, s.s2a = best
        if ridge: s.Sg = s.s2 / r * I

    def stats(s, x, y):
        F = s.m.feat(x).double(); y = y.flatten(1).double(); return F.transpose(1, 2) @ F, (F.transpose(1, 2) @ y[..., None])[..., 0], y.pow(2).sum(1)

    def post(s, G, h):
        Q = torch.linalg.inv(s.Sg); P = torch.linalg.inv(G / s.s2 + Q); P = (P + P.transpose(-1, -2)) / 2
        return (P @ (h / s.s2 + Q @ s.mu)[..., None])[..., 0], P

    def step(s, c, i):
        """One operator and its Jacobian at each row of c."""
        if not hasattr(s.m, "ops"): A = torch.eye(s.m.d) + s.m.A[i]; return c @ A.T.double() + s.m.b[i].double(), A.double().expand(len(c), -1, -1)
        f = lambda z: z + s.m.ops[i](z); z = c.float(); return f(z).double(), torch.func.vmap(torch.func.jacrev(f))(z).double()

    def push(s, c0):
        """All words up to length 3: images h(c0) and Jacobians."""
        H, J = {(): c0}, {(): torch.eye(s.m.d).double()}
        for L in (0, 1, 2):
            pre = [w for w in NODES if len(w) == L]; C = torch.stack([H[w] for w in pre]); D = torch.stack([J[w] for w in pre])
            for i in range(W.K):
                h, j = s.step(C, i); j = j @ D
                for k, w in enumerate(pre): H[w + (i,)], J[w + (i,)] = h[k], j[k]
        return torch.stack([H[w] for w in WORDS]), torch.stack([J[w] for w in WORDS])

    def push_one(s, c0, P, w):
        J = torch.eye(s.m.d).double()
        for i in w: c0, j = s.step(c0[None], i); c0 = c0[0]; J = j[0] @ J
        return c0[None], J[None], P

    def evidence(s, G, h, yy, M, H, J, P, v=None):
        """log p(after | before, program) for a stack of programs, from sufficient statistics of the after-data."""
        v = v or s.s2a; L = J @ torch.linalg.cholesky(P + 1e-10 * torch.eye(len(P)).double()); I = torch.eye(len(P)).double()
        rr = yy - 2 * H @ h + ((H @ G) * H).sum(1); u = (L.transpose(1, 2) @ (h - H @ G)[..., None])[..., 0] / v
        K = torch.linalg.cholesky(I + L.transpose(1, 2) @ G @ L / v); z = torch.linalg.solve_triangular(K, u[..., None], upper=False)[..., 0]
        return -.5 * (rr / v - z.pow(2).sum(1) + 2 * K.diagonal(dim1=1, dim2=2).log().sum(1) + M * torch.log(torch.tensor(v)))

    def infer(s, b, a):
        """Posterior over programs for each demo world. b, a = (x, y) before / after."""
        c, P = s.post(*s.stats(*b)[:2]); G, h, yy = s.stats(*a); M = a[1][0].numel()
        return torch.stack([s.evidence(G[e], h[e], yy[e], M, *s.push(c[e]), P[e]) for e in range(len(c))])

    def law(s, x, y): return s.post(*s.stats(x, y)[:2])[0]
