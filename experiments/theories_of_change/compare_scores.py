"""Paired comparison of inference scores on many worlds, chains of length 1-3. usage: SEED TESTSEED [N] [METHOD]"""
import sys, torch, world as W, evaluate as V
from method import Theory
from train import fit
torch.set_grad_enabled(False); torch.set_num_threads(2); sd, ts = int(sys.argv[1]), int(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 400; nm = sys.argv[4] if len(sys.argv) > 4 else "affine"
m = V.load(nm, "wide", sd); T = Theory(m); cl = V.classes(); g = torch.Generator().manual_seed(ts); w = torch.randint(W.K, (N, 3), generator=g); w[torch.arange(3) >= torch.randint(1, 4, (N, 1), generator=g)] = -1; none = -torch.ones_like(w); f = W.sample_laws(N, g)
b, a = W.context(f, none, 64, g), W.context(f, w, 64, g); idx = torch.tensor([V.WORDS.index(tuple(i for i in r.tolist() if i >= 0)) for r in w]); ln = (T.prog >= 0).sum(1); S = {k: [] for k in ("one-way", "whitened", "whitened, grows with length", "same, + length prior")}
I = torch.eye(m.d).double()
for e in torch.arange(N).split(20):
    F = m.feat(a[0][e]).double(); r = a[1][e].flatten(1).double()[:, None] - T.preds(a[0][e], fit(m, b[0][e], b[1][e])).double(); rr = r.pow(2).sum(-1); u = r @ F; G = F.transpose(1, 2) @ F
    S["one-way"].append(-.5 * rr / rr.min(1, keepdim=True)[0] * 128); S["whitened"].append(-.5 * T.score(F, r)); Lq = torch.zeros(len(e), len(ln)).double()
    for l in range(4):
        D = T.D * max(l, .5); C = torch.linalg.inv(G / T.v + torch.linalg.inv(D)); k = ln == l; ld = torch.logdet(I + G @ D / T.v)[:, None]
        Lq[:, k] = -.5 * (rr[:, k] / T.v - ((u[:, k] @ C) * u[:, k]).sum(-1) / T.v ** 2 + ld)
    S["whitened, grows with length"].append(Lq); S["same, + length prior"].append(Lq - ln * torch.log(torch.tensor(float(W.K))))
same = cl[None] == cl[idx][:, None]; ref = None
for k, v in S.items():
    lp = torch.cat(v).log_softmax(1); ok = (cl[lp.argmax(1)] == cl[idx]).float(); ref = ok if ref is None else ref; pc = torch.stack([(lp.exp() * same).sum(1), torch.ones(N)]).double()[0]; L = (w >= 0).sum(1)
    print(f"seed {sd} {nm} {k:30s} acc {ok.mean():.3f} ({(ok-ref).mean():+.3f} +- {1.96*(ok-ref).std()/N**.5:.3f}) by length " + "/".join(f"{ok[L==l].mean():.2f}" for l in (1, 2, 3)) + f"  -log p(true class) {-(pc.clamp(min=1e-12).log()).mean():.2f}", flush=True)
