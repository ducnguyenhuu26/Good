"""The method, in one place. A law is a coefficient vector c (ridge fit in a learned basis); a change is an operator on c; a theory is a chain.
Inference: every chain is pushed through the law of the BEFORE data and compared with the AFTER data. Residuals are whitened by an error
covariance F D F' + v I and a temperature, all three estimated from known SINGLE changes in training worlds. No chain is ever used.
Certificate: how much the still-plausible chains disagree about the TARGET world; needs no ground truth."""
import torch, world as W, evaluate as V
from train import fit, past, pred


class Theory:
    def __init__(s, m, n=64, N=900, seed=21, L=3, whiten=True, additive=False, iters=60, like=None):
        s.m, s.words, s.L, s.add = m, W.words(L), L, additive; s.prog = W.pad(s.words, L); s.lin = type(m).__name__ == "Affine"
        s.par = torch.tensor([0] + [s.words.index(w[:-1]) for w in s.words[1:]]); s.lvl = [torch.tensor([k for k, w in enumerate(s.words) if len(w) == l]) for l in range(L + 1)]
        if like: s.D, s.v, s.tau = like.D, like.v, like.tau; return   # calibration only involves single changes, so variants share it
        g = torch.Generator().manual_seed(seed); f = W.sample_laws(N, g); i = torch.arange(N) % W.K; none = past(N, g) if W.HIST else -torch.ones(N, 1, dtype=torch.long)   # calibrate on the kind of worlds used in training
        c = fit(m, *W.context(f, none, n, g)); x, y = W.context(f, torch.cat([none, i[:, None]], 1), n, g); F = m.feat(x).double(); I = torch.eye(m.d).double()
        r = (y - s.single(x, c, i)).flatten(1).double(); s.D, s.v, s.tau = 1e-3 * I, float(r.pow(2).mean()), 1.
        if whiten:
            G = F.transpose(1, 2) @ F; u = (F.transpose(1, 2) @ r[..., None])[..., 0]; s.v = 1e-4
            for _ in range(iters):
                P = torch.linalg.inv(G / s.v + torch.linalg.inv(s.D)); d = (P @ u[..., None])[..., 0] / s.v; s.D = (P.sum(0) + d.T @ d) / N + 1e-9 * I
                s.v = float((r.pow(2).sum(1) - 2 * (d * u).sum(1) + torch.einsum("ni,nij,nj->n", d, G, d) + (G * P).sum((1, 2))).sum() / r.numel())
        else: s.D = 1e-12 * I
        k = torch.arange(200); one = torch.stack([s.score(F[k], y[k].flatten(1) - s.single(x[k], c[k], torch.full((200,), j)).flatten(1)) for j in range(W.K)], 1)
        s.tau = min((float(torch.nn.functional.cross_entropy(-.5 * one / t, i[k])), t) for t in (1., 2., 4., 8., 16., 32., 64.))[1]

    def single(s, x, c, i): return s.m.act(x, pred(s.m, x, c), i) if hasattr(s.m, "act") else pred(s.m, x, s.m.single(c, i))

    def images(s, c):
        """[N, d] -> [N, words, d], growing the tree of chains level by level."""
        H = torch.zeros(len(c), len(s.words), s.m.d); H[:, 0] = c
        if s.add:   # ablation: effects of single changes simply add up, order cannot matter
            e = torch.stack([s.m.single(c, torch.full((len(c),), i)) - c for i in range(W.K)], 1); n = torch.stack([(s.prog == i).sum(1) for i in range(W.K)], 1).float()
            return c[:, None] + torch.einsum("ki,nid->nkd", n, e)
        for l in range(1, s.L + 1):
            k = s.lvl[l]; z = H[:, s.par[k]]; H[:, k] = s.m.single(z.reshape(-1, s.m.d), s.prog[k, l - 1].repeat(len(c))).reshape(len(c), -1, s.m.d)
        return H

    def preds(s, x, c):
        """Predictions of every chain, [N, words, 2n]."""
        if not hasattr(s.m, "act"): return torch.einsum("npd,nkd->nkp", s.m.feat(x), s.images(c))
        N, n = x.shape[:2]; Y = torch.zeros(N, len(s.words), n, W.DY); Y[:, 0] = pred(s.m, x, c)
        for l in range(1, s.L + 1):
            k = s.lvl[l]; xx = x[:, None].expand(-1, len(k), -1, -1).reshape(-1, n, W.DX); Y[:, k] = s.m.act(xx, Y[:, s.par[k]].reshape(-1, n, W.DY), s.prog[k, l - 1].repeat(N)).reshape(N, len(k), n, W.DY)
        return Y.flatten(2)

    def score(s, F, r):
        """Whitened squared residual; F [N,2n,d], r [N,2n] or [N,words,2n]."""
        F, r = F.double(), r.double(); S = torch.linalg.inv(F.transpose(1, 2) @ F / s.v + torch.linalg.inv(s.D)); q = r if r.dim() == 3 else r[:, None]; u = q @ F
        o = (q.pow(2).sum(-1) / s.v - ((u @ S) * u).sum(-1) / s.v ** 2) / s.tau; return o if r.dim() == 3 else o[:, 0]

    def infer(s, before, after):
        """Log posterior over chains, [N, words]."""
        out = []
        for e in torch.arange(len(before[0])).split(20):
            c = fit(s.m, before[0][e], before[1][e]); x, y = after[0][e], after[1][e]; out.append(-.5 * s.score(s.m.feat(x), y.flatten(1)[:, None] - s.preds(x, c)))
        return torch.cat(out).log_softmax(1)

    def transfer(s, lp, target, q):
        """Prediction of the best chain in the target world, and the certificate (rms disagreement of plausible chains there)."""
        P, C = [], []
        for e in torch.arange(len(q)).split(20):
            Y = s.preds(q[e], fit(s.m, target[0][e], target[1][e])); w = lp[e].exp().float(); mu = (w[..., None] * Y).sum(1)
            P.append(Y[torch.arange(len(e)), w.argmax(1)]); C.append(((w[..., None] * (Y - mu[:, None]).pow(2)).sum(1).mean(1)).sqrt())
        return torch.cat(P).reshape(len(q), -1, W.DY), torch.cat(C)
