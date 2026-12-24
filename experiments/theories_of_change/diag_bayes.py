"""Why did the Bayes law estimate hurt? Law-only error (no operator) vs error after one known operator, for several estimators. usage: SEED"""
import sys, torch, world as W, evaluate as V
from train import fit, pred
from bayes import Bayes
torch.set_grad_enabled(False); torch.set_num_threads(3); m = V.load("affine", "wide", int(sys.argv[1])); N = 200; n = 64
g = torch.Generator().manual_seed(8000); i = torch.arange(N) % W.K; none = -torch.ones(N, 1, dtype=torch.long); f = W.sample_laws(N, g); b = W.context(f, none, n, g); q0, y0 = W.rollout(f, none, 100, g, 0.); q1, y1 = W.rollout(f, i[:, None], 100, g, 0.)
R = lambda c, q, y: (pred(m, q, c.float()) - y).pow(2).mean((1, 2)).sqrt()
def show(nm, c):
    a = R(c, q0, y0); o = R(m.single(c.float(), i), q1, y1); print(f"{nm:42s} law: med {a.median():.4f} mean {a.mean():.4f} | after known change: med {o.median():.4f} mean {o.mean():.4f} | |c| {c.norm(dim=1).mean():.2f}")
print("ridge strength lam =", float(m.lam.exp())); show("model ridge", fit(m, *b)); F = m.feat(b[0]); 
for r in (.1, .01): m.lam.data += torch.log(torch.tensor(r)); show(f"ridge x{r}", fit(m, *b)); m.lam.data -= torch.log(torch.tensor(r))
for std in (.0125, .025, .05, .1, .2, .4):
    z = Bayes(m, s2=std ** 2); show(f"EM prior, noise std {std} (after {z.s2a**.5:.3f})", z.law(*b))
