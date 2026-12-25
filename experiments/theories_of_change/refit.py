"""After training: refit the operators in closed form, find the changes that OPEN unseen directions, and seed worlds with those pasts.
usage: refit.py SEED [WORLDS] [DIRTY] [TESTS_PER_PAIR] [PARTS]   PARTS from: score,pairs,seed,chain (default all). Writes refit_SEED.json.
The network was trained on clean worlds. Ridge toward 'nothing changes'; its strength is chosen on held-out SINGLE changes, never on chains.
score: opening score of each change, from clean data only.  pairs: error of every (past -> next) pair without / with many dirty worlds (program known).
seed: DIRTY worlds with random pasts, with the top opener only, or with pasts chosen by the optimal design of Theorem 3 (clean data only).
chain: the real task, a chain of length 3 read off one demo world.
price (only when asked for; writes price_SEED.json): error against the NUMBER of dirty worlds, for pasts chosen by the design, at random, or among
the three changes with the LOWEST opening score (control: theory says these are worth nothing), next to program-free models on the same tests."""
import json, os, sys, torch, world as W, evaluate as V
from method import Theory
from train import MODELS, fit, pred
torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get("TOC_THREADS", 3))); arg = sys.argv[1:] + [""] * 5
sd, N, k, T = int(arg[0]), int(arg[1] or 6000), int(arg[2] or 240), int(arg[3] or 12); parts = (arg[4] or "score,pairs,seed,chain").split(",")
m = V.load("affine", "wide", sd); K, d = W.K, m.d; I = torch.eye(d + 1).double(); J = torch.cat([torch.zeros(1, d), torch.eye(d)]).double(); POOL = int(os.environ.get("TOC_POOL", 6000))
one = lambda c: torch.cat([torch.ones(len(c), 1), c.float()], 1).double(); fits = lambda x, y: torch.cat([fit(m, a, b) for a, b in zip(x.split(500), y.split(500))]); G_ = lambda s: torch.Generator().manual_seed(s)


def worlds(h, g):
    """h [n]: the unrecorded past of each world, -1 = clean. -> (change, measured law before, measured law after)"""
    n = len(h); i = torch.arange(n) % K; file = f"{W.OUT}/pool_single_{1000 + sd}_{POOL}_64.pt"
    if W.MUJOCO and (h < 0).all() and os.path.exists(file) and n <= POOL: P = [tuple(z[:n] for z in c) for c in torch.load(file)[:3]]
    else: f = W.sample_laws(n, g); w = torch.stack([h, i], 1); b = h[:, None]; P = [W.context(f, z, 64, g) for z in (b, b, w)]
    return i, one((fits(*P[0]) + fits(*P[1])) / 2), fits(*P[2]).double()


def test_set(w, g): none = -torch.ones_like(w); h = W.sample_laws(len(w), g); t = fit(m, *W.context(h, none, 64, g)); q, _, y = W.observe(h, w, 100, g); return w, t, q, y, (y - W.law(h, none, q)).pow(2).mean().sqrt()
def score(A, test):
    w, c, q, y, size = test
    for j in range(w.shape[1]): c = torch.einsum("ni,nij->nj", one(c), A[w[:, j]]).float()
    return (pred(m, q, c) - y).pow(2).mean((1, 2)).sqrt() / size
def ridge(i, x, y, lam): return torch.stack([J + torch.linalg.solve(x[i == a].T @ x[i == a] + lam * I, x[i == a].T @ (y[i == a] - x[i == a] @ J)) for a in range(K)])
g = G_(1); q = W.observe(W.sample_laws(64, g), -torch.ones(64, 1, dtype=torch.long), 32, g)[0]; F = m.feat(q).double().flatten(0, 1); G = F.T @ F / len(F)   # distance between laws in function space
def heldout(i, x, y, A): r = torch.einsum("ni,nij->nj", x, A[i]) - y; return torch.einsum("ni,ij,nj->n", r, G, r).mean().item()
def refit(D=None):
    i, x, y = C if D is None else (torch.cat([u[:N - len(v)], v])[torch.randperm(N, generator=G_(5))] for u, v in zip(C, D))
    v = torch.arange(N) // K % 5 == 0; return ridge(i, x, y, min((heldout(i[v], x[v], y[v], ridge(i[~v], x[~v], y[~v], l)), l) for l in (1e-3, .01, .1, 1., 10., 100.))[1])
def diff(e, r): z = e - r; return f"{e.mean():.3f} ({z.mean():+.3f}+-{1.96 * z.std() / len(z) ** .5:.3f})"


C = worlds(torch.full((N,), -1), G_(900 + sd)); i, x, y = C; names = W.NAMES; out = dict(folder=W.OUT, env=W.ENV, seed=sd, worlds=N, dirty=k, names=list(names)); print(f"{W.OUT} seed {sd}, {N} worlds", flush=True)
# opening score: how far the after-laws of a change leave the span of the clean laws
mu = x[:, 1:].mean(0); X = x[:, 1:] - mu; M = X.T @ X / N; H = torch.linalg.inv(M + 1e-3 * M.diagonal().mean() * torch.eye(d)); size = lambda z: ((z @ H) * z).sum(1).mean()
opening = torch.stack([size(y[i == a] - mu) for a in range(K)]) / size(X); order = opening.argsort(descending=True)
# optimal design over the pasts of the k dirty worlds: maximise log det(clean + k/N sum_j pi_j S_j)
S = torch.stack([one(y[i == a]).T @ one(y[i == a]) / (i == a).sum() for a in range(K)]); S0 = x.T @ x / N + 1e-3 * M.diagonal().mean() * I; pi = torch.full((K,), 1 / K).double()
for _ in range(3000): A = torch.linalg.inv((1 - k / N) * S0 + k / N * torch.einsum("j,jab->ab", pi, S)); r = torch.einsum("jab,ba->j", S, A); pi = pi * r; pi = pi / pi.sum()
out.update(opening=opening.tolist(), design=pi.tolist()); print("  opening score: " + ", ".join(f"{names[j]} {opening[j]:.1f}" for j in order) + "\n  design of pasts: " + ", ".join(f"{names[j]} {pi[j]:.2f}" for j in order), flush=True)
rnd = lambda n, g: worlds(torch.randint(K, (n,), generator=g), g); A0 = refit()
trained = torch.stack([J + torch.cat([m.b[a][None], m.A[a].T]).double() for a in range(K)])
if {"pairs", "seed"} & set(parts):
    g = G_(700 + sd); two = test_set(torch.tensor([(a, b) for a in range(K) for b in range(K)]).repeat(T, 1), g); t3 = test_set(torch.randint(K, (K * K * T, 3), generator=g), g); t1 = test_set(torch.randint(K, (K * K * T, 1), generator=g), g)
if "pairs" in parts:
    A1 = refit(rnd(N // 2, G_(910 + sd))); a, b = score(A0, two), score(A1, two); P = [z.reshape(T, K, K).mean(0) for z in (a, b)]; gain = (P[0] - P[1]); out.update(pairs_clean=P[0].tolist(), pairs_dirty=P[1].tolist(), one_step=[score(z, t1).mean().item() for z in (trained, A0, A1)])
    top = gain.flatten().argsort(descending=True)[:5]; print(f"  error at length 1: clean {out['one_step'][1]:.3f}, half the worlds dirty {out['one_step'][2]:.3f}\n  mean gain after each past: " + ", ".join(f"{names[j]} {gain[j].mean():+.3f}" for j in order) + "\n  pairs: " + "; ".join(f"{names[j // K]}->{names[j % K]} {P[0].flatten()[j]:.3f}->{P[1].flatten()[j]:.3f}" for j in top.tolist()), flush=True)
def pasts(p, n, g): h = torch.multinomial(p.float(), n, True, generator=g); return worlds(h, g)
if "seed" in parts:
    R = {}; top1 = torch.zeros(K).double(); top1[order[0]] = 1
    for name, p in (("random", torch.full((K,), 1 / K).double()), ("top opener", top1), ("design", pi)): R[name] = torch.stack([torch.stack([score(A, two), score(A, t3)]) for A in (refit(pasts(p, k, G_(920 + 10 * z + sd))) for z in range(3))]).mean(0)
    base = (score(A0, two), score(A0, t3)); print(f"  {k} dirty worlds, program known, length 2 / 3 (difference to random pasts), 3 draws; clean only {base[0].mean():.3f} / {base[1].mean():.3f}; network as trained {score(trained, two).mean():.3f} / {score(trained, t3).mean():.3f}")
    for name, e in R.items(): print(f"    {name:11s} {diff(e[0], R['random'][0])}   {diff(e[1], R['random'][1])}", flush=True)
    out["seeding"] = {n: e.mean(1).tolist() for n, e in R.items()}
if "price" in parts:
    low = torch.zeros(K).double(); low[order[-3:]] = 1 / 3; g = G_(740 + sd); t3 = test_set(torch.randint(K, (K * K * T, 3), generator=g), g); ks = (0, 30, 60, 120, 240, 480, 960); base = score(A0, t3); out["price"] = {}; out["closed"] = [names[j] for j in order[-3:]]
    print(f"  program known, length 3, clean only {base.mean():.3f}; difference to clean only, 2 draws; control pasts: {', '.join(out['closed'])}")
    for name, p in (("design", pi), ("random", torch.full((K,), 1 / K).double()), ("closed", low)):
        E = [base] + [torch.stack([score(refit(pasts(p, c, G_(950 + 10 * z + sd))), t3) for z in range(2)]).mean(0) for c in ks[1:]]
        out["price"][name] = [[c, e.mean().item(), (e - base).mean().item(), 1.96 * (e - base).std().item() / len(e) ** .5] for c, e in zip(ks, E)]; print(f"    {name:7s} " + "  ".join(f"{c}: {diff(e, base)}" for c, e in zip(ks[1:], E[1:])), flush=True)
if {"chain", "price"} & set(parts):
    n = 100 if W.MUJOCO else 200; g = G_(20003); w = torch.randint(K, (n, 3), generator=g); none = -torch.ones_like(w); f, h = W.sample_laws(n, g), W.sample_laws(n, g); E = {}; out["chain"] = {}
    b, a, t = W.context(f, none, 64, g), W.context(f, w, 64, g), W.context(h, none, 64, g); q, _, Y = W.observe(h, w, 200, g); sz = (Y - W.law(h, none, q)).pow(2).mean().sqrt(); idx = torch.tensor([V.WORDS.index(tuple(r.tolist())) for r in w]); cl = V.classes()
    for name, A in [("trained", trained), ("refit clean", A0), ("refit design", refit(pasts(pi, k, G_(930 + sd))))] + [(f"refit design {c}", refit(pasts(pi, c, G_(930 + sd)))) for c in (60, 960) if "price" in parts]:
        m.b.copy_(A[:, 0].float()); m.A.copy_(A[:, 1:].transpose(1, 2).float() - torch.eye(d)); Q = Theory(m); lp = Q.infer(b, a); E[name] = e = (Q.transfer(lp, t, q)[0] - Y).pow(2).mean((1, 2)).sqrt() / sz; acc = (cl[lp.argmax(1)] == cl[idx]).float().mean().item()
        out["chain"][name] = [e.mean().item(), acc]; print(f"  chain unknown, length 3, {name:13s} {diff(e, E['trained'])}  program accuracy {acc:.2f}", flush=True)
    for name in [z for z in MODELS if z.startswith("mono") and os.path.exists(f"{W.OUT}/{z}_wide_{sd}.pt") and "price" in parts]:   # no program: demo in, prediction out
        z = V.load(name, "wide", sd); e = (pred(z, q, z.transfer(fit(z, *b), fit(z, *a), fit(z, *t))) - Y).pow(2).mean((1, 2)).sqrt() / sz; out["chain"][name] = [e.mean().item()]; print(f"  chain unknown, length 3, {name:13s} {diff(e, E['trained'])}", flush=True)
if parts != ["none"]: json.dump(out, open(f"{W.OUT}/{'price' if 'price' in parts else 'refit'}_{sd}.json", "w"), indent=1)
