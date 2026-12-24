"""How many training worlds per change are needed? Basis frozen (from a trained model); only the operators are re-learned from
W worlds per change, by ridge toward 'no change' (affine) or by Adam on a residual MLP. Coefficients whitened. usage: SEED affine|nonlin|mono (whose basis)"""
import sys, torch
import world as W
from evaluate import load
from train import fit, pred
from models import mlp
torch.set_grad_enabled(True); torch.set_num_threads(2); seed = int(sys.argv[1]); BASIS = sys.argv[2]; torch.manual_seed(seed); m = load(BASIS, "wide", seed); print("basis trained with", BASIS, "seed", seed)
none = lambda n, L=1: -torch.ones(n, L, dtype=torch.long)
with torch.no_grad():
    g = torch.Generator().manual_seed(300 + seed); C = fit(m, *W.observe(W.sample_laws(3000, g), none(3000), 64, g)[:2])
    mu = C.mean(0); ev, U = torch.linalg.eigh(torch.cov(C.T)); ev, U = ev.flip(0), U.flip(1); Wh = U / ev.clamp(min=ev[0] * 1e-7).sqrt(); Un = U * ev.clamp(min=ev[0] * 1e-7).sqrt()
    print("directions holding 99% / 99.9% / 99.99% of law variance:", [int((ev.cumsum(0) / ev.sum() < q).sum()) + 1 for q in (.99, .999, .9999)], "of", m.d)
    tr, va = [], []
    for i in range(W.K):
        for store, n in ((tr, 512), (va, 64)):
            f = W.sample_laws(n, g); a, b = fit(m, *W.observe(f, none(n), 64, g)[:2]), fit(m, *W.observe(f, none(n) * 0 + i, 64, g)[:2]); store.append(((a - mu) @ Wh, (b - mu) @ Wh))
    tests = {}
    for L in (1, 3):
        w = torch.randint(W.K, (300, L), generator=g); h = W.sample_laws(300, g); c = fit(m, *W.observe(h, none(300), 64, g)[:2]); q, _, t = W.observe(h, w, 150, g)
        tests[L] = (w, (c - mu) @ Wh, q, t, (t - W.law(h, none(300), q)).pow(2).mean().sqrt())


def affine(x, y, lam):
    X = torch.cat([x, torch.ones(len(x), 1)], 1); D = y - x
    M = torch.linalg.solve(X.T @ X + lam * torch.eye(X.shape[1]), X.T @ D); return lambda z: z + torch.cat([z, torch.ones(len(z), 1)], 1) @ M


def net(x, y, xv, yv, S):
    o = mlp(m.d, m.d, 128, 2); o[-1].weight.data.zero_(); o[-1].bias.data.zero_(); opt = torch.optim.AdamW(o.parameters(), 2e-3, weight_decay=1e-2); best, keep = 1e9, None
    for k in range(600):
        j = torch.randint(len(x), (min(64, len(x)),)); l = ((x[j] + o(x[j]) - y[j]) * S).pow(2).mean(); opt.zero_grad(); l.backward(); opt.step()
        if k % 25 == 24:
            with torch.no_grad(): v = ((xv + o(xv) - yv) * S).pow(2).mean().item()
            if v < best: best, keep = v, {a: b.clone() for a, b in o.state_dict().items()}
    o.load_state_dict(keep); return lambda z: z + o(z)


S = ev.clamp(min=ev[0] * 1e-7).sqrt() / ev[0].sqrt()  # errors weighted by law variance
print("worlds | affine 1 change, 3 changes | MLP 1 change, 3 changes   (median error / size of change)")
for n in (4, 8, 16, 32, 48, 64, 128, 512):
    row = []
    for kind in ("affine", "mlp"):
        ops = []
        for i in range(W.K):
            x, y = tr[i][0][:n], tr[i][1][:n]; xv, yv = va[i]   # both methods use the same 64 validation worlds for selection
            if kind == "affine":
                with torch.no_grad(): ops.append(min((affine(x, y, l) for l in (1e-3, 1e-2, .1, 1., 10., 100.)), key=lambda o: ((o(xv) - yv) * S).pow(2).mean().item()))
            else: ops.append(net(x, y, xv, yv, S))
        with torch.no_grad():
            for L, (w, z, q, t, sc) in tests.items():
                u = z.clone()
                for j in range(L):
                    u = torch.stack([o(u) for o in ops], 1)[torch.arange(len(u)), w[:, j]]
                row.append(((pred(m, q, mu + u @ Un.T) - t).pow(2).mean((1, 2)).sqrt() / sc).median().item())
    print(f"{n:6d} | {row[0]:.3f} {row[1]:.3f} | {row[2]:.3f} {row[3]:.3f}", flush=True)
