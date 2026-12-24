"""Evaluate on unseen chains in unseen worlds. usage: evaluate.py SEED COV [worlds_per_length]"""
import json, os, sys, time
import torch
import world as W
from models import *
from train import MODELS, fit, pred

torch.set_grad_enabled(False); torch.set_num_threads(4)
WORDS = W.words(3); SIG = None


def classes():
    """Exact functional classes of all words (equal on generic laws)."""
    g = torch.Generator().manual_seed(7); p1 = W.sample_laws(4, g); x1 = W.points(4, 40, g)
    n = len(WORDS); S = []
    for k in range(4):
        p = {a: b[k:k + 1].expand(n, -1, -1) for a, b in p1.items()}
        S.append(W.law(p, W.pad(WORDS, 3), x1[k:k + 1].expand(n, -1, -1)).flatten(1))
    D = torch.cdist(torch.cat(S, 1).double(), torch.cat(S, 1).double()) < 1e-3
    return D.float().argmax(1)


def load(name, cov, seed):
    d = torch.load(f"{W.OUT}/{name}_{cov}_{seed}.pt", map_location="cpu"); m = MODELS[name](); m.load_state_dict(d["state"]); m.eval(); return m


def chain(m, c, w):
    for i in w: c = m.single(c, torch.full((len(c),), i))
    return c


def infer(m, name, xb, yb, xa, ya, cb, additive=False):
    """Best word for one demo world: joint refit of the law (affine) or chain rollout (nonlinear)."""
    Fb, Fa = m.feat(xb), m.feat(xa); yb, ya = yb.flatten(1), ya.flatten(1)
    if name == "affine":
        AB = [m.op(w, additive) for w in WORDS]; A, b = torch.stack([a for a, _ in AB]), torch.stack([b for _, b in AB])
        F = torch.cat([Fb.expand(len(WORDS), -1, -1), Fa @ A], 1); y = torch.cat([yb.expand(len(WORDS), -1), ya - b @ Fa[0].T], 1)
        c = m.fit(F, y); r = (y - (F @ c[..., None])[..., 0]).pow(2).sum(1)
        k = int(r.argmin()); return k, A[k] @ c[k] + b[k]
    prog = W.pad(WORDS, 3); c = cb.expand(len(WORDS), -1).clone()
    for j in range(3):
        n = m.single(c, prog[:, j].clamp(min=0)); c = torch.where(prog[:, j:j + 1] < 0, c, n)
    k = int((ya - c @ Fa[0].T).pow(2).sum(1).argmin()); return k, c[k]


if __name__ == "__main__":
    seed, cov = int(sys.argv[1]), sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    have = [n for n in MODELS if os.path.exists(f"{W.OUT}/{n}_{cov}_{seed}.pt")]; ms = {n: load(n, cov, seed) for n in have}
    cl = classes(); g = torch.Generator().manual_seed(555); out = {}
    inter = {(i, j): W.interacts(i, j, torch.Generator().manual_seed(1)) > .05 for i in range(W.K) for j in range(W.K)}
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    for L in (1, 2, 3):
        pool = [k for k, w in enumerate(WORDS) if len(w) == L]; idx = [pool[j] for j in torch.randint(len(pool), (N,), generator=g)]
        w = W.pad([WORDS[k] for k in idx], 3); none = torch.full_like(w, -1)
        f, h = W.sample_laws(N, g, cov == "wide"), W.sample_laws(N, g, cov == "wide")
        (xb, yb), (xa, ya), (xg, yg) = W.context(f, none, n, g), W.context(f, w, n, g), W.context(h, none, n, g)
        qf, _, tf = W.observe(f, w, 200, g); qh, _, th = W.observe(h, w, 200, g); t0 = W.law(h, none, qh); t0f = W.law(f, none, qf)
        E = lambda p, t, z: ((p - t).pow(2).mean((1, 2)).sqrt() / (t - z).pow(2).mean().sqrt())  # 1 = predict no change
        res = {}
        for name, m in ms.items():
            if name.startswith("icl"):
                res[name] = dict(transfer=E(m([(xb, yb), (xa, ya), (xg, yg)], qh), th, t0), same=E(m([(xb, yb), (xa, ya), (xb, yb)], qf), tf, t0f)); continue
            c, ca, cg = fit(m, xb, yb), fit(m, xa, ya), fit(m, xg, yg)
            if name.startswith("mono"):
                res[name] = dict(transfer=E(pred(m, qh, m.transfer(c, ca, cg)), th, t0), same=E(pred(m, qf, m.transfer(c, ca, c)), tf, t0f)); continue
            for tag, add in ((name, False),) + (((name + "+additive", True),) if name == "affine" else ()):
                ks, tr, sm, kn = [], [], [], []
                for e in range(N):
                    k, cp = infer(m, name, xb[e:e + 1], yb[e:e + 1], xa[e:e + 1], ya[e:e + 1], c[e:e + 1], add); ks.append(k); sm.append(cp)
                    ap = (lambda z, u: (lambda A, b: z @ A.T + b)(*m.op(u, add))) if name == "affine" else (lambda z, u: chain(m, z, u))
                    tr.append(ap(cg[e:e + 1], WORDS[k])[0]); kn.append(ap(cg[e:e + 1], WORDS[idx[e]])[0])
                res[tag] = dict(transfer=E(pred(m, qh, torch.stack(tr)), th, t0), same=E(pred(m, qf, torch.stack(sm)), tf, t0f),
                                known=E(pred(m, qh, torch.stack(kn)), th, t0), acc=(cl[torch.tensor(ks)] == cl[torch.tensor(idx)]).float())
            if name == "affine": res["refit"] = dict(same=E(pred(m, qf, ca), tf, t0f)); res["target law"] = dict(transfer=(pred(m, qh, cg) - t0).pow(2).mean((1, 2)).sqrt() / (th - t0).pow(2).mean().sqrt())
        it = torch.tensor([any(inter[p] for p in zip(WORDS[k], WORDS[k][1:])) for k in idx])
        print(f"== length {L}  (error relative to the size of the change; 1 = 'nothing changed')")
        for a, r in res.items():
            print(f"  {a:16s}", "  ".join(f"{b}={v.mean():.3f}" for b, v in r.items()), f" transfer|interacting={r['transfer'][it].mean():.3f}" if "transfer" in r and it.any() else "")
        out[L] = {a: {b: v.tolist() for b, v in r.items()} for a, r in res.items()}; out[f"inter{L}"] = it.tolist()
    json.dump(out, open(f"{W.OUT}/eval_{cov}_{seed}.json", "w"))
