"""Old scores vs Bayes, same worlds. usage: SEED N TESTSEED [CONTEXT]  (TOC_TRAJ / TOC_EXTRA as in training)"""
import os, sys, torch, world as W, evaluate as V
from train import fit, pred
from bayes import Bayes
torch.set_grad_enabled(False); torch.set_num_threads(3); s, N, ts = map(int, sys.argv[1:4]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 64; cl = V.classes(); out = {}
B = {k: Bayes(V.load(k, "wide", s)) for k in ("affine", "nonlin")}; print("seed", s, "context", n, "noise std before/after:", {k: (round(b.s2 ** .5, 4), round(b.s2a ** .5, 4)) for k, b in B.items()})
mono = V.load("mono", "wide", s) if os.path.exists(f"{W.OUT}/mono_wide_{s}.pt") else None; bank = []
for L in (1, 2, 3):
    g = torch.Generator().manual_seed(ts + L); w = torch.randint(W.K, (N, L), generator=g); none = -torch.ones_like(w); f, h = W.sample_laws(N, g), W.sample_laws(N, g)
    b, a, t = W.context(f, none, n, g), W.context(f, w, n, g), W.context(h, none, n, g)
    q, y = W.rollout(h, w, 100, g, 0.) if W.TRAJ else (lambda o: (o[0], o[2]))(W.observe(h, w, 100, g)); sc = (y - W.law(h, none, q)).pow(2).mean().sqrt()
    idx = torch.tensor([V.WORDS.index(tuple(r.tolist())) for r in w]); E = lambda m, c: (pred(m, q, c) - y).pow(2).mean((1, 2)).sqrt() / sc; row = []
    for k, z in B.items():
        m = z.m; c, cg = fit(m, *b), fit(m, *t); old = torch.tensor([V.infer(m, k, b[0][e:e+1], b[1][e:e+1], a[0][e:e+1], a[1][e:e+1], c[e:e+1])[0] for e in range(N)])
        lp = z.infer(b, a); new = lp.argmax(1); cb = z.law(*t); H = torch.stack([z.push(cb[e])[0] for e in range(N)]).float(); r = torch.arange(N)
        Ho = torch.stack([z.push(cg[e].double())[0][old[e]] for e in range(N)]).float()
        # disagreement between plausible programs about the NEW world: an uncertainty the learner can compute itself
        pw = lp.softmax(1); Fq = m.feat(q); Y = torch.einsum("nqd,nkd->nkq", Fq, H); mean = (pw[..., None] * Y).sum(1); dis = (pw[..., None] * (Y - mean[:, None]).pow(2)).sum(1).mean(1).sqrt() / sc
        en, eo, ek = E(m, H[r, new]), E(m, Ho), E(m, H[r, idx]); ea = (mean.reshape(N, -1, 2) - y).pow(2).mean((1, 2)).sqrt() / sc
        row.append(f"{k}: old {eo.mean():.3f} (acc {(cl[old]==cl[idx]).float().mean():.2f}) -> Bayes {en.mean():.3f} (acc {(cl[new]==cl[idx]).float().mean():.2f}), averaged {ea.mean():.3f}, known chain {ek.mean():.3f}")
        out[k, L] = (eo, en, ea, ek)
    if mono is not None: row.append(f"mono: {E(mono, mono.transfer(fit(mono, *b), fit(mono, *a), fit(mono, *t))).mean():.3f}")
    print(f"L={L}\n   " + "\n   ".join(row), flush=True)
for j, nm in enumerate(("old", "Bayes", "averaged", "known")):
    d = torch.cat([out["affine", L][j] - out["nonlin", L][j] for L in (1, 2, 3)]); print(f"affine - MLP, {nm}: {d.mean():+.4f} +- {1.96*d.std()/len(d)**.5:.4f}")
