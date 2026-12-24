"""One table for every method present in a run folder, on identical unseen worlds. Writes JSON next to the checkpoints.
usage: evaluate_main.py SEED [N] [CONTEXT]   (environment variables select the run folder, as in training)"""
import json, os, sys, torch, world as W, evaluate as V
from method import Theory
from train import MODELS, fit, pred
torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get("TOC_THREADS", 2)))
sd = int(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 100; n = int(sys.argv[3]) if len(sys.argv) > 3 else 64
have = {k: V.load(k, "wide", sd) for k in MODELS if os.path.exists(f"{W.OUT}/{k}_wide_{sd}.pt")}; cl = V.classes(); out = []
runs = {k: Theory(m, n) for k, m in have.items() if k in ("affine", "affinebal", "nonlin", "pointop")}
if "affine" in have: runs["affine: additive"] = Theory(have["affine"], n, additive=True, like=runs["affine"]); runs["affine: no error model"] = Theory(have["affine"], n, whiten=False)
for L in (1, 2, 3):
    g = torch.Generator().manual_seed(20000 + L); w = torch.randint(W.K, (N, L), generator=g); none = -torch.ones_like(w); f, h = W.sample_laws(N, g), W.sample_laws(N, g)
    b, a, t = W.context(f, none, n, g), W.context(f, w, n, g), W.context(h, none, n, g); seen = W.context(h, w, n, g)
    q, y = W.rollout(h, w, 100, g, 0.) if W.TRAJ else (lambda o: (o[0], o[2]))(W.observe(h, w, 200, g)); size = (y - W.law(h, none, q)).pow(2).mean().sqrt(); idx = torch.tensor([V.WORDS.index(tuple(r.tolist())) for r in w])
    def add(k, p, **kw): e = (p - y).pow(2).mean((1, 2)).sqrt() / size; out.append(dict(method=k, length=L, error=e.mean().item(), ci=1.96 * e.std().item() / N ** .5, median=e.median().item(), **kw)); return e
    for k, T in runs.items():
        lp = T.infer(b, a); p, cert = T.transfer(lp, t, q); pick = lp.argmax(1); one = torch.full_like(lp, -1e9); one[torch.arange(N), idx] = 0
        known = (T.transfer(one, t, q)[0] - y).pow(2).mean((1, 2)).sqrt() / size; e = add(k, p, accuracy=(cl[pick] == cl[idx]).float().mean().item(), known=known.mean().item())
        rk = lambda v: v.argsort().argsort().float(); out[-1]["certificate_rank_corr"] = torch.corrcoef(torch.stack([rk(cert), rk(e)]))[0, 1].item()
    if "affine" in have:   # earlier inference: law and chain refitted together, no error model
        m = have["affine"]; J = min(N, 40); k = [V.infer(m, "affine", b[0][e:e+1], b[1][e:e+1], a[0][e:e+1], a[1][e:e+1], None)[0] for e in range(J)]; H = runs["affine"].images(fit(m, *t)); e = (pred(m, q[:J], H[torch.arange(J), k]) - y[:J]).pow(2).mean((1, 2)).sqrt() / size
        out.append(dict(method="affine: joint refit (first 40 worlds)", length=L, error=e.mean().item(), ci=1.96 * e.std().item() / J ** .5, accuracy=(cl[torch.tensor(k)] == cl[idx[:J]]).float().mean().item()))
        add("oracle: fitted on the changed target", pred(m, q, fit(m, *seen)))
    for k, m in have.items():
        if k.startswith("mono"): add(k, pred(m, q, m.transfer(fit(m, *b), fit(m, *a), fit(m, *t))))
        if k.startswith("icl"): add(k, m([b, a, t], q))
json.dump(dict(env=W.ENV, folder=W.OUT, seed=sd, worlds=N, context=n, rows=out), open(f"{W.OUT}/main_{sd}.json", "w"), indent=1)
for k in dict.fromkeys(r["method"] for r in out):
    r = [z for z in out if z["method"] == k]; print(f"{k:38s} " + "  ".join(f"{z['error']:.3f}+-{z['ci']:.3f}" for z in r) + ("   acc " + "/".join(f"{z['accuracy']:.2f}" for z in r) if "accuracy" in r[0] else "") + ("   known " + "/".join(f"{z['known']:.3f}" for z in r) if "known" in r[0] else ""))
