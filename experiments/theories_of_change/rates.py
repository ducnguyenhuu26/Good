"""Theorems F and G on a TRAINED basis. usage: rates.py SEED dirty|number|noise|worlds   (run with TOC_HIST=1)
dirty : operators refitted by ridge from n worlds per change, a fraction eps of them with one unrecorded past change. One-step error against chains, program known.
number: is it the FRACTION or the NUMBER of dirty worlds that matters? k dirty worlds added to n clean ones.
noise : same as number, several draws of the CLEAN worlds too, laws measured with m points (argument 3); least squares against design weights (Kiefer-Wolfowitz on the recorded worlds, half mixed with uniform; nobody says which worlds are dirty).
worlds: unknown chain of length 3, demo in k worlds with m after-points each: error in the demo world against error in a new world, both minus the error of the true chain."""
import sys, torch, world as W, evaluate as V
from method import Theory
from train import fit, pred
torch.set_grad_enabled(False); torch.set_num_threads(3); sd, what = int(sys.argv[1]), sys.argv[2]; m = V.load("affine", "wide", sd); K = W.K; g = torch.Generator().manual_seed(70 + sd)
no = lambda n: -torch.ones(n, 1, dtype=torch.long); rms = lambda e: e.pow(2).mean().sqrt().item()
if what == "dirty":
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000; one = lambda c: torch.cat([torch.ones(len(c), 1), c], 1).double()
    def batch(n, h):   # laws before and after change i, h = past programs
        f = W.sample_laws(n, g); return fit(m, *W.context(f, h, 64, g)), lambda i: fit(m, *W.context(f, torch.cat([h, torch.full((n, 1), i)], 1), 64, g))
    clean, dirty = batch(n, no(n)), batch(n, torch.randint(K, (n, 1), generator=g)); after = [(clean[1](i), dirty[1](i)) for i in range(K)]
    N = 400; f = W.sample_laws(N, g); c0 = fit(m, *W.context(f, no(N), 64, g)); test = []
    for L in (1, 2, 3): w = torch.randint(K, (N, L), generator=g); q, _, y = W.observe(f, w, 100, g); test.append((w, q, y))
    print(W.OUT, f"{n} worlds per change; columns: eps | error at length 1, 2, 3 (true program given)")
    for eps in (0, .01, .02, .05, .1, .2, .35, .5, .75, 1):
        k = round(eps * n); best = None; x = one(torch.cat([clean[0][k:], dirty[0][:k]])); G = x.T @ x / n
        Y = [torch.cat([a[k:], b[:k]]).double() for a, b in after]; out = {}
        for lam in (1e-6, 1e-5, 1e-4, 1e-3):
            A = [torch.linalg.solve(G + lam * torch.eye(len(G)), x.T @ y / n) for y in Y]
            def run(w):
                c = c0.double()
                for j in range(w.shape[1]): c = torch.stack([one(c[r:r+1])[0] @ A[int(w[r, j])] for r in range(N)])
                return c.float()
            out[lam] = [rms(pred(m, q, run(w)) - y) for w, q, y in test]
        lam = min(out, key=lambda l: out[l][0]); print(f"  {eps:4.2f} | " + " ".join(f"{v:.3f}" for v in out[lam]) + f" | ridge {lam:g} (chosen on length 1)  best chain over ridges {min(o[2] for o in out.values()):.3f}")
elif what == "number":
    one = lambda c: torch.cat([torch.ones(len(c), 1), c], 1).double(); n1, k1 = 1600, 160
    def batch(n, h): f = W.sample_laws(n, g); return one(fit(m, *W.context(f, h, 64, g))), [fit(m, *W.context(f, torch.cat([h, torch.full((n, 1), i)], 1), 64, g)).double() for i in range(K)]
    N = 400; f = W.sample_laws(N, g); c0 = fit(m, *W.context(f, no(N), 64, g)).double(); (cx, cy), test = batch(n1, no(n1)), []
    for L in (1, 3): w = torch.randint(K, (N, L), generator=g); q, _, y = W.observe(f, w, 60, g); test.append((w, m.feat(q), y.flatten(1)))
    D = [batch(k1, torch.randint(K, (k1, 1), generator=g)) for _ in range(3)]
    print(W.OUT, "error at length 1 / 3; rows: clean worlds n, columns: dirty worlds k (mean of 3 draws)"); ks = (0, 5, 10, 20, 40, 80, 160); print("      n " + "".join(f"  k={k:<9d}" for k in ks))
    for n in (200, 400, 800, 1600):
        row = []
        for k in ks:
            e = torch.zeros(2)
            for dx, dy in D:
                x = torch.cat([cx[:n], dx[:k]]); A = torch.stack([torch.linalg.solve(x.T @ x + float(sys.argv[3] if len(sys.argv) > 3 else 1e-2) * torch.eye(x.shape[1]), x.T @ torch.cat([cy[i][:n], dy[i][:k]])) for i in range(K)])
                for t, (w, F, y) in enumerate(test):
                    c = c0
                    for j in range(w.shape[1]): c = torch.einsum("ni,nij->nj", torch.cat([torch.ones(N, 1).double(), c], 1), A[w[:, j]])
                    e[t] += rms(torch.einsum("npd,nd->np", F, c.float()) - y) / 3
            row.append(f"{e[0]:.3f}/{e[1]:.3f}")
        print(f"   {n:4d} " + "  ".join(row))
elif what == "noise":
    m_, R, ns, ks = int(sys.argv[3]), int(sys.argv[4]), (200, 1600), (0, 10, 40)
    rep = [1, 1]
    if len(sys.argv) > 5: ns, rep, ks = (1600,) * 4, [1, 10, 100, 1000], (0, 40)   # every clean world counted rep times: the limit of very many clean worlds
    one = lambda c: torch.cat([torch.ones(len(c), 1), c], 1).double()
    def batch(n, h):   # two independent measurements of the law before, one after
        f = W.sample_laws(n, g); return [one(fit(m, *W.context(f, h, m_, g))) for _ in range(2)], [fit(m, *W.context(f, torch.cat([h, torch.full((n, 1), i)], 1), m_, g)).double() for i in range(K)]
    N = 300; f = W.sample_laws(N, g); c0 = one(fit(m, *W.context(f, no(N), 256, g))); test = []
    for L in (1, 3): w = torch.randint(K, (N, L), generator=g); q, _, y = W.observe(f, w, 60, g); test.append((w, m.feat(q).double(), y.flatten(1)))
    E = torch.zeros(2, len(ns), len(ks), 2, R); share = torch.zeros(len(ns), len(ks), R)
    for r in range(R):
        (u, v), cy = batch(ns[-1], no(ns[-1])); (du, dv), dy = batch(ks[-1], torch.randint(K, (ks[-1], 1), generator=g))
        for a, n in enumerate(ns):
            for b, k in enumerate(ks):
                x, z = torch.cat([u[:n], du[:k]]), torch.cat([v[:n], dv[:k]]); D = (x - z) / 2; x = (x + z) / 2; I = torch.eye(x.shape[1]).double(); Z = D.T @ D / len(D) + 1e-8 * I
                q0 = torch.ones(len(x)).double(); q0[:n] = rep[a]
                for e, q in enumerate((q0, design(x, Z, q0) * q0.sum())):
                    if e: share[a, b, r] = q[n:].sum() / q.sum()
                    H = (x * q[:, None]).T; A = torch.stack([torch.linalg.solve(H @ x + 1e-3 * I, H @ torch.cat([cy[i][:n], dy[i][:k]])) for i in range(K)])
                    for t, (w, F, y) in enumerate(test):
                        c = c0
                        for j in range(w.shape[1]): c = torch.cat([torch.ones(N, 1).double(), torch.einsum("ni,nij->nj", c, A[w[:, j]])], 1)
                        E[e, a, b, t, r] = rms(torch.einsum("npd,nd->np", F, c[:, 1:]) - y)
    print(W.OUT, f"laws measured with {m_} points, {R} draws; error at length 1 / 3 (standard error of the latter)")
    for e, name in enumerate(("least squares ", "design weights")):
        for a, n in enumerate(ns): print(f"  {name} n={n*rep[a]:7d} " + "  ".join(f"k={k}: {E[e,a,b,0].mean():.3f}/{E[e,a,b,1].mean():.3f}({E[e,a,b,1].std()/R**.5:.3f})" for b, k in enumerate(ks)))
    print("  weight given to the dirty worlds: " + "; ".join(f"n={n*rep[a]} " + " ".join(f"{share[a,b].mean():.2f}" for b in range(len(ks))) for a, n in enumerate(ns)))
else:
    T = Theory(m, L=3, whiten=False); N, KM, M, R = 120, 4, 64, 40; r = torch.arange(N); w = torch.stack([torch.randperm(K, generator=g)[:3] for _ in range(N)]); at = torch.tensor([T.words.index(tuple(v.tolist())) for v in w]); D, X = [], []
    chunks = lambda x, c: torch.cat([T.preds(x[e], c[e]) for e in r.split(30)])
    for j in range(KM + 1):   # demo worlds, then the new world
        f = W.sample_laws(N, g); c = fit(m, *W.context(f, no(N), 64, g)); q, _, _ = W.observe(f, w, 60, g); Y = chunks(q, c); X.append((Y - Y[r, at][:, None]).pow(2).mean(2))
        if j < KM: x, y = W.context(f, w, M, g); D.append((y.flatten(1), chunks(x, c)))
    print(W.OUT, "noise on the demo; k worlds with m points each | wrong chain | squared error added in the demo world, in a new world | ratio")
    for s in (.2, .4, .8):
        for tot in (16, 64):
            for k in (1, 2, 4):
                h = tot // k; a = t = b = 0
                for _ in range(R):
                    S = 0
                    for y, Y in D[:k]: S = S + (y[:, None, :2 * h] + s * torch.randn(N, 1, 2 * h, generator=g) - Y[:, :, :2 * h]).pow(2).sum(2)
                    z = S.argmin(1); a += X[0][r, z].mean().item() / R; t += X[KM][r, z].mean().item() / R; b += (X[KM][r, z] > 1e-3).float().mean().item() / R
                print(f"  noise {s} total {tot:3d} k={k} m={h:3d} | {b:.3f} | {a:.5f} {t:.5f} | {t/a:.1f}")
