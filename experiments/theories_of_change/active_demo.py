"""Demo phase: the law before the change is known from 64 points; spend T steps AFTER the change to find out which program acted.
  random4: random held actions;  law: curiosity about the changed law;  program: actions on which plausible programs disagree
usage: SEED N TESTSEED T..."""
import sys, torch
import world as W, evaluate as V
import active as Ac
from active import *
from bayes import Bayes
from scores import ErrCov

B = Bayes(m, N=300); Er = ErrCov(B, 64); cl = V.classes(); OPS = [m.op(w) for w in V.WORDS]; OA, Ob = torch.stack([o[0] for o in OPS]), torch.stack([o[1] for o in OPS])
g = torch.Generator().manual_seed(ts); w = torch.randint(W.K, (N, 2), generator=g); none = -torch.ones_like(w); f, h = W.sample_laws(N, g), W.sample_laws(N, g); x, y, _ = W.observe(f, none, 64, g); c = fit(m, x, y)
q, _, yq = W.observe(h, w, 200, g); sc = (yq - W.law(h, none, q)).pow(2).mean().sqrt(); cg = fit(m, *W.observe(h, none, 64, g)[:2]); idx = torch.tensor([V.WORDS.index(tuple(r.tolist())) for r in w])
HF, HG = torch.einsum("kij,nj->nki", OA, c) + Ob, torch.einsum("kij,nj->nki", OA, cg) + Ob; DI = torch.linalg.inv(Er.D)


def scores(X, Y): G, u, yy = B.stats(X, Y); return torch.stack([Er.score(G[e], u[e], yy[e], HF[e].double()) for e in range(N)])


def run(T, policy):
    g = torch.Generator().manual_seed(ts + 1); z = W.points(N, 1, g)[:, 0, :4]; X, Y = [], []; r = torch.arange(N); val = Ac.GQ.expand(N, -1, -1)
    for t in range(T):
        if t % H_ == 0:
            if policy == "random4": a = 1.6 * torch.rand(N, 2, generator=g) - .8
            else:
                A = 1.6 * torch.rand(N, C_, SEG, 2, generator=g) - .8; A[:, : C_ // 2] = A[:, : C_ // 2, :1]
                s = scores(torch.stack(X, 1), torch.stack(Y, 1)) if X else torch.zeros(N, len(cl)).double(); p = (-.5 * (s - s.min(1, keepdim=True)[0])).softmax(1).float()
                p = .9 * p + .1 / p.shape[1]; best = p.argmax(1)     # never fully rule a program out
                F = sim(HF[r, best], z, A)
                if policy == "program":
                    Dl = HF - (p[..., None] * HF).sum(1, keepdim=True); gain = torch.einsum("nk,nckj->nc", p, (torch.einsum("ncjd,nkd->nckj", F, Dl)).pow(2))
                else:
                    P = Sg.expand(N, -1, -1) if not X else post(m.feat(torch.stack(X, 1)), torch.stack(Y, 1).flatten(1))[1]
                    PF = P[:, None] @ F.transpose(2, 3); K = F @ PF + S2 * torch.eye(F.shape[2]); gain = torch.einsum("ncij,ncji->nc", torch.linalg.inv(K), PF.transpose(2, 3) @ (val[:, None] @ PF))
                a = A[r, gain.argmax(1), 0]
        x = torch.cat([z, a], -1); y = W.law(f, w, x[:, None])[:, 0] + W.SIGMA * torch.randn(N, 2, generator=g); X.append(x); Y.append(y); v = z[:, :2] + .05 * y; z = torch.cat([v, z[:, 2:] + .05 * v], -1)
    k = scores(torch.stack(X, 1), torch.stack(Y, 1)).argmin(1); return (cl[k] == cl[idx]).float(), (pred(m, q, HG[r, k]) - yq).pow(2).mean((1, 2)).sqrt() / sc


ek = (pred(m, q, HG[torch.arange(N), idx]) - yq).pow(2).mean((1, 2)).sqrt() / sc; print(f"seed {sd}: transfer with the program known {ek.mean():.3f}")
for T in TS:
    ref = None
    for p in ("random4", "law", "program"):
        a, e = run(T, p); ref = (a, e) if ref is None else ref; D = lambda u, v: f"{(u-v).mean():+.3f} +- {1.96*(u-v).std()/N**.5:.3f}"
        print(f"  T={T:3d} {p:8s} program accuracy {a.mean():.3f} ({D(a, ref[0])}) | transfer error {e.mean():.3f} ({D(e, ref[1])})", flush=True)
