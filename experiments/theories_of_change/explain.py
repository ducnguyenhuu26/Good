"""Read a trained model: what does each opaque change do, and which changes interact? The learner only ever saw labels 0..5 and single changes.
1. formula: fit y' = M f(W x + s) + B x + b to the LEARNED operator (no simulator, no data), print the entries that differ from "nothing changes".
2. algebra: interaction and order effects of every pair, from composed operators, against the simulator.
usage: explain.py SEED [formula|algebra]   (environment variables select the run folder)"""
import json, os, sys, torch, world as W, evaluate as V
from train import fit, pred
torch.set_grad_enabled(True); torch.set_num_threads(int(os.environ.get("TOC_THREADS", 2)))
sd = int(sys.argv[1]); what = sys.argv[2] if len(sys.argv) > 2 else "both"; m = V.load("affine", "wide", sd); [p.requires_grad_(False) for p in m.parameters()]
X = {"point": "vx vy qx qy ax ay".split()}.get(W.ENV, [f"x{i}" for i in range(W.DX)]); Y = {"point": ["fx", "fy"]}.get(W.ENV, [f"y{i}" for i in range(W.DY)])


def laws(n, seed): g = torch.Generator().manual_seed(seed); f = W.sample_laws(n, g); return f, fit(m, *W.context(f, -torch.ones(n, 1, dtype=torch.long), 64, g)), g


def formula(i, c, g, steps=700, l1=2e-3):
    I, J = torch.eye(W.DX), torch.eye(W.DY); P = [torch.zeros(*s, requires_grad=True) for s in ((W.DX, W.DX), (W.DX,), (W.DY, W.DY), (W.DY, W.DX), (W.DY,))]; opt = torch.optim.Adam(P, .02); d = m.single(c, torch.full((len(c),), i))
    def gap(x, k): w, s, M, B, b = P; y0 = pred(m, x, c[k]); return pred(m, x @ (I + w).T + s, c[k]) @ (J + M).T + x @ B.T + b, pred(m, x, d[k]), y0
    for t in range(steps):
        for q in opt.param_groups: q["lr"] = .02 * (1 - t / steps) + 1e-4
        k = torch.randint(len(c) // 2, (48,), generator=g); p, y, y0 = gap(W.points(48, 48, g), k); s2 = (y - y0).pow(2).mean()
        l = (p - y).pow(2).mean() / s2 + l1 / s2.sqrt() * sum(q.abs().sum() for q in P); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): k = torch.arange(len(c) // 2, len(c)); p, y, y0 = gap(W.points(len(k), 100, g), k); r2 = 1 - ((p - y).pow(2).mean() / (y - y0).pow(2).mean()).item()   # laws not used in the fit
    return [q.detach() for q in P], r2


def show(P, tol):
    w, s, M, B, b = P; o = []
    for a, x in enumerate(X):
        r = [f"{(w[a, j] + (a == j)).item():+.2f} {X[j]}" for j in range(W.DX) if abs(w[a, j]) > tol or (a == j and w[a].abs().max() > tol)] + ([f"{s[a].item():+.2f}"] if abs(s[a]) > tol else [])
        if len(r) and (w[a].abs().max() > tol or abs(s[a]) > tol): o.append(f"{x} <- " + " ".join(r if w[a].abs().max() > tol else [x] + r))
    for a, y in enumerate(Y):
        r = [f"{(M[a, j] + (a == j)).item():+.2f} {Y[j]}" for j in range(W.DY) if abs(M[a, j]) > tol or a == j] + [f"{B[a, j].item():+.2f} {X[j]}" for j in range(W.DX) if abs(B[a, j]) > tol] + ([f"{b[a].item():+.2f}"] if abs(b[a]) > tol else [])
        if M[a].abs().max() > tol or B[a].abs().max() > tol or abs(b[a]) > tol: o.append(f"{y} <- " + " ".join(r))
    return "; ".join(o) or "(nothing above the threshold)"


out = {}
if what in ("both", "formula"):
    _, c, g = laws(200, 31); print("change (hidden name) | R2 on new laws | what the learned operator does")
    for i in range(W.K): P, r2 = formula(i, c, g); out[W.NAMES[i]] = dict(r2=r2, text=show(P, .06)); print(f"{i} ({W.NAMES[i]}) | {r2:.3f} | {out[W.NAMES[i]]['text']}", flush=True)
if what in ("both", "algebra"):
    torch.set_grad_enabled(False); n = 150; f, c, g = laws(n, 32); x = W.points(n, 80, g); L, T = {}, {}
    act = lambda w: pred(m, x, __import__("functools").reduce(lambda z, i: m.single(z, torch.full((n,), i)), w, c)); true = lambda w: W.law(f, W.pad([w] * n, 2), x)
    for F, D in ((act, L), (true, T)): D[()] = F(()); D.update({(i,): F((i,)) for i in range(W.K)}); D.update({(i, j): F((i, j)) for i in range(W.K) for j in range(W.K)})
    rms = lambda z: z.pow(2).mean().sqrt().item(); pairs = [(i, j) for i in range(W.K) for j in range(W.K)]
    inter = lambda D: torch.tensor([rms(D[p] - D[p[:1]] - D[p[1:]] + D[()]) / rms(D[p] - D[()]) for p in pairs]); order = lambda D: torch.tensor([rms(D[i, j] - D[j, i]) / rms(D[i, j] - D[()]) for i, j in pairs if i < j])
    for name, F in (("interaction", inter), ("order effect", order)):
        a, b = F(L), F(T); q = [p for p in pairs if name == "interaction" or p[0] < p[1]]; yes, no = a[b > .05], a[b < .01]; print(f"{name}: correlation learned/true {torch.corrcoef(torch.stack([a, b]))[0, 1]:.3f}; mean gap {(a - b).abs().mean():.3f}; true>.05: learned min {yes.min() if len(yes) else float('nan'):.3f} (n={len(yes)}); true<.01: learned max {no.max() if len(no) else float('nan'):.3f} (n={len(no)})")
        if name == "order effect": print("   ", "  ".join(f"{W.NAMES[i]}/{W.NAMES[j]} {u:.2f}|{v:.2f}" for (i, j), u, v in zip(q, a, b)), " (learned|true)")
        out[name] = dict(pairs=q, learned=a.tolist(), true=b.tolist())
json.dump(out, open(f"{W.OUT}/explain_{sd}.json", "w"), indent=1)
