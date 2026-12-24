"""RQ1: can the learner tell, without ground truth, that a demo did not teach it the change? Demo worlds have actuators of random strength
(many almost blind). Signals: disagreement in the target world (certificate), residual in the demo world, posterior entropy. usage: SEED [N]"""
import sys, torch, world as W, evaluate as V
from method import Theory
from train import fit, pred
torch.set_grad_enabled(False); torch.set_num_threads(2); sd = int(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 200; KEY = dict(point=("amp",), arm=("k1", "k2"))[W.ENV]
T = Theory(V.load("affine", "wide", sd)); g = torch.Generator().manual_seed(16000); w = torch.randint(W.K, (N, 2), generator=g); w[:, 0] = torch.randint(3, (N,), generator=g); none = -torch.ones_like(w)
f, h = W.sample_laws(N, g), W.sample_laws(N, g); amp = 10 ** (-2.5 * torch.rand(N, 1, 1, generator=g))
for k in KEY: f[k] = f[k] * amp
b, a, t = W.context(f, none, 64, g), W.context(f, w, 64, g), W.context(h, none, 64, g); q, _, y = W.observe(h, w, 200, g); qs, _, ys = W.observe(f, w, 200, g); R = lambda p, z: (p - z).pow(2).mean((1, 2)).sqrt()
lp = T.infer(b, a); p, cert = T.transfer(lp, t, q); e = R(p, y); same = R(T.transfer(lp, b, qs)[0], ys); resid = R(T.transfer(lp, b, a[0])[0], a[1]); ent = -(lp.exp() * lp).sum(1).float()
rk = lambda v: v.argsort().argsort().float(); sp = lambda u, v: torch.corrcoef(torch.stack([rk(u), rk(v)]))[0, 1].item(); bad = e > .1
def auc(s): d = s[bad][:, None] - s[~bad][None]; return ((d > 0).float() + .5 * (d == 0)).mean().item()
print(f"seed {sd} tau {T.tau}: transfer error mean {e.mean():.3f}, share above 0.1: {bad.float().mean():.2f}; error in the demo world itself {same.mean():.3f}")
for nm, s in (("certificate (target)", cert), ("demo residual", resid), ("posterior entropy", ent)):
    o = s.argsort(); print(f"  {nm:22s} rank corr {sp(s, e):+.2f}  AUROC {auc(s):.2f}  error if it answers only the surest 25/50/75%: " + " / ".join(f"{e[o[:int(N*c)]].mean():.3f}" for c in (.25, .5, .75)))
