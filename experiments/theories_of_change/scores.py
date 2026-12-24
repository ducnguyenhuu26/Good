"""Program scores compared on the same worlds; every constant is set on TRAINING worlds with single changes only.
one-way    : |ya - F h(c)|^2, law taken from before-data alone
learned-err: same residual, whitened by an error covariance F D F' + v I estimated from known single changes (EM)
evidence   : analytic law uncertainty (v1, v2) chosen by how well it tells SINGLE changes apart
usage: SEED N TESTSEED [CONTEXT]"""
import sys, torch, world as W, evaluate as V
from train import fit, pred
from bayes import Bayes


class ErrCov:
    def __init__(s, B, n=64, N=1500, seed=21):
        g = torch.Generator().manual_seed(seed); f = W.sample_laws(N, g); i = torch.arange(N) % W.K; m = B.m; s.B = B
        c = fit(m, *W.context(f, -torch.ones(N, 1, dtype=torch.long), n, g)); x, y = W.context(f, i[:, None], n, g); F = m.feat(x).double()
        r = y.flatten(1).double() - (F @ m.single(c, i).double()[..., None])[..., 0]; G = F.transpose(1, 2) @ F; u = (F.transpose(1, 2) @ r[..., None])[..., 0]; I = torch.eye(m.d).double(); s.D, s.v = 1e-3 * I, 1e-4
        for _ in range(100):
            P = torch.linalg.inv(G / s.v + torch.linalg.inv(s.D)); d = (P @ u[..., None])[..., 0] / s.v; s.D = (P.sum(0) + d.T @ d) / N + 1e-9 * I
            s.v = float((r.pow(2).sum(1) - 2 * (d * u).sum(1) + torch.einsum("ni,nij,nj->n", d, G, d) + (G * P).sum((1, 2))).sum() / r.numel())

    def score(s, G, h, yy, H):
        S = torch.linalg.inv(G / s.v + torch.linalg.inv(s.D)); u = h - H @ G; return (yy - 2 * H @ h + ((H @ G) * H).sum(1)) / s.v - ((u @ S) * u).sum(1) / s.v ** 2


if __name__ == "__main__":
    torch.set_grad_enabled(False); torch.set_num_threads(3); sd, N, ts = map(int, sys.argv[1:4]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 64; cl = V.classes(); tot = {}
    for k in ("affine", "nonlin"):
        m = V.load(k, "wide", sd); B = Bayes(m, N=300) ; C = ErrCov(B, n); print(k, "learned error: noise std %.4f, tr D %.4f" % (C.v ** .5, C.D.trace()))
        for L in (1, 2, 3):
            g = torch.Generator().manual_seed(ts + L); w = torch.randint(W.K, (N, L), generator=g); none = -torch.ones_like(w); f, h = W.sample_laws(N, g), W.sample_laws(N, g)
            b, a, t = W.context(f, none, n, g), W.context(f, w, n, g), W.context(h, none, n, g); q, y = W.rollout(h, w, 100, g, 0.) if W.TRAJ else (lambda o: (o[0], o[2]))(W.observe(h, w, 100, g)); sc = (y - W.law(h, none, q)).pow(2).mean().sqrt()
            idx = torch.tensor([V.WORDS.index(tuple(r.tolist())) for r in w]); G, u, yy = B.stats(*a); c, cg = fit(m, *b).double(), fit(m, *t).double(); pk = {"one-way": [], "learned-err": []}; Hg = torch.stack([B.push(z)[0] for z in cg]).float()
            for e in range(N):
                H = B.push(c[e])[0]; pk["one-way"].append(int((((H @ G[e]) * H).sum(1) - 2 * H @ u[e]).argmin())); pk["learned-err"].append(int(C.score(G[e], u[e], yy[e], H).argmin()))
            if k == "affine": pk["joint refit"] = [V.infer(m, k, b[0][e:e+1], b[1][e:e+1], a[0][e:e+1], a[1][e:e+1], None)[0] for e in range(N)]
            pk["known"] = idx.tolist(); s = []
            for nm, p in pk.items():
                p = torch.tensor(p); er = (pred(m, q, Hg[torch.arange(N), p]) - y).pow(2).mean((1, 2)).sqrt() / sc; tot.setdefault((k, nm), []).append(er); s.append(f"{nm} {er.mean():.3f} (acc {(cl[p]==cl[idx]).float().mean():.2f})")
            print(f"  L={L} " + " | ".join(s), flush=True)
    for nm in ("one-way", "learned-err", "known"):
        d = torch.cat(tot["affine", nm]) - torch.cat(tot["nonlin", nm]); print(f"affine - MLP, {nm}: {d.mean():+.4f} +- {1.96*d.std()/len(d)**.5:.4f}")
