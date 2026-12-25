"""Threshold-free certificate, depth and record regime on trained networks. usage: soft.py SEED [TESTS_PER_CHAIN]   Writes soft_SEED.json
soft : predicted squared error of a chain = sum over its later steps of v_i tr(S_past (X'X + lam_i I)^-1); v_i, lam_i by marginal likelihood, X'X corrected for measurement noise. Clean data only.
       Compared with the measured error of all 36 pairs and with the hard rule (opening score of the past).
closed: how much of the open pasts' value do 960 worlds with the three lowest-scoring pasts have? predicted against measured (price_SEED.json).
depth : do laws after TWO changes leave the span of clean laws and laws after ONE change? and do worlds with two past changes teach more than worlds with one, on chains of length 4?
record: share of dirty worlds that a clean-data test at level 1% recognises one by one (theory: a record is worth nothing when they are recognisable, and up to sqrt(n) when not)."""
import json, sys
sd, T_ = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12; sys.argv = ["refit.py", sd, "6000", "240", "6", "none"]
from refit import *
rank = lambda z: z.argsort().argsort().double(); rho = lambda a, b: torch.corrcoef(torch.stack([rank(a), rank(b)]))[0, 1].item()
# coordinates in which the Euclidean norm is the distance between functions
e, U = torch.linalg.eigh(G); L = torch.block_diag(torch.ones(1, 1).double(), U * e.clamp_min(1e-9) ** .5 @ U.T); Li = torch.linalg.inv(L)
g = G_(31 + int(sd)); f = W.sample_laws(600, g); b0 = -torch.ones(600, 1, dtype=torch.long); u, v = (one(fits(*W.context(f, b0, 64, g))) @ L for _ in range(2)); Z = (u - v).T @ (u - v) / 1200   # noise of ONE measurement
xx, yy = x @ L, one(y) @ L; psd = lambda A: (lambda e, U: U * e.clamp_min(0) @ U.T)(*torch.linalg.eigh((A + A.T) / 2)); Id = torch.eye(d + 1).double()
S0 = psd(xx.T @ xx / N - Z / 2); Sj = torch.stack([psd(yy[i == a].T @ yy[i == a] / (i == a).sum() - Z) for a in range(K)]); hyp = []
for a in range(K):   # marginal likelihood of (rho^2, tau^2) for the rows of T_a - I
    X_, R_ = xx[i == a], (yy[i == a] - xx[i == a])[:, 1:]; s, V_ = torch.linalg.eigh(X_.T @ X_); z = V_.T @ X_.T @ R_ / s.clamp_min(1e-9)[:, None] ** .5; rest = (R_ ** 2).sum() - (z ** 2).sum(); D = d; best = None
    for l in torch.logspace(-6, 6, 97).double():
        w = 1 / (1 + s / l); t2 = (rest + (z ** 2 * w[:, None]).sum()) / R_.numel(); ll = -R_.numel() / 2 * t2.log() + D / 2 * w.log().sum()
        if best is None or ll > best[0]: best = (ll, l.item(), t2.item())
    hyp.append(best[1:])
risk = lambda S, gram, a: hyp[a][1] * d * torch.trace(S @ torch.linalg.inv(gram + hyp[a][0] * Id)).item(); n = N // K; clean = n * S0
g = G_(810 + int(sd)); two = test_set(torch.tensor([(a, b) for a in range(K) for b in range(K)]).repeat(T_, 1), g); err = (score(A0, two) ** 2).reshape(T_, K, K).mean(0); t1 = test_set(torch.arange(K).repeat(4 * T_)[:, None], g); err1 = (score(A0, t1) ** 2).reshape(-1, K).mean(0) * (t1[4] / two[4]) ** 2
predp = torch.tensor([[risk(Sj[a], clean, b) for b in range(K)] for a in range(K)]); hard = opening[:, None].expand(K, K); out = dict(hyper=hyp)
out["pairs"] = dict(soft=rho(predp.flatten(), err.flatten()), hard=rho(hard.flatten() + 1e-9 * torch.arange(K * K), err.flatten()), past_soft=rho(predp.mean(1), err.mean(1)), past_hard=rho(opening, err.mean(1)), pred=predp.tolist(), err=err.tolist())
print(f"{W.OUT}: rank correlation with the measured error of 36 pairs: soft {out['pairs']['soft']:.2f}, opening score {out['pairs']['hard']:.2f}; of 6 pasts: {out['pairs']['past_soft']:.2f}, {out['pairs']['past_hard']:.2f}")
print("   past      score | predicted | measured (mean over the next change)"); 
for a in order.tolist(): print(f"   {names[a]:9s} {opening[a]:6.1f} | {predp[a].mean():.4f} | {err[a].mean():.4f}")
low = order[-3:]; mix = lambda p, k: clean + k / K * torch.einsum("j,jab->ab", p, Sj); q = torch.zeros(K).double(); q[low] = 1 / 3; val = lambda gram: sum(risk(Sj[a], gram, b) for a in range(K) for b in range(K)) / K ** 2
c0, cl, op = val(clean), val(mix(q, 960)), val(mix(pi, 960)); out["closed"] = dict(pred=(c0 - cl) / (c0 - op)); 
try: P = json.load(open(f"{W.OUT}/price_{sd}.json"))["price"]; out["closed"]["meas"] = P["closed"][-1][2] / P["design"][-1][2]
except Exception: out["closed"]["meas"] = None
print(f"   share of the design's gain that 960 closed pasts reach: predicted {out['closed']['pred']:.2f}, measured {out['closed']['meas']}", flush=True)
# record
Hi = torch.linalg.inv(M + 1e-3 * M.diagonal().mean() * torch.eye(d)); q99 = (((x[:, 1:] - mu) @ Hi) * (x[:, 1:] - mu)).sum(1)
g = G_(850 + int(sd)); h = torch.arange(600) % K; dl = (fits(*W.context(W.sample_laws(600, g), h[:, None], 64, g)).double() - mu); cc = u @ Li; q99 = (((cc[:, 1:] - mu) @ Hi) * (cc[:, 1:] - mu)).sum(1).quantile(.99); hit = (((dl @ Hi) * dl).sum(1) > q99).double(); out["recognised"] = [hit[h == a].mean().item() for a in range(K)]
print("   recognised as dirty at level 1%: " + ", ".join(f"{names[a]} {out['recognised'][a]:.2f}" for a in order.tolist()), flush=True)
# depth
g = G_(870 + int(sd)); pp = torch.randint(K, (720, 2), generator=g); s1 = (S0 + Sj.sum(0)) / (K + 1); s1i = torch.linalg.inv(s1 + 1e-3 * s1.diagonal().mean() * Id); s0i = torch.linalg.inv(S0 + 1e-3 * S0.diagonal().mean() * Id)
def deep(h, g): n_ = len(h); f = W.sample_laws(n_, g); w = torch.arange(n_) % K; a, b_, c = W.context(f, h, 64, g), W.context(f, h, 64, g), W.context(f, torch.cat([h, w[:, None]], 1), 64, g); return w, one((fits(*a) + fits(*b_)) / 2), fits(*c).double()
def lev(z, Hm): return ((z @ Hm) * z).sum(1).mean().item()
O = opening > 10; keep = torch.where(O[pp[:, 0]], pp[:, 0], pp[:, 1])[:, None]   # matched control: ONE past change, the open one if the pair has any, so both sets hold equally many open pasts
D2, D1 = ([deep(h_[240 * r_:240 * (r_ + 1)], G_(880 + 7 * r_ + int(sd))) for r_ in range(3)] for h_ in (pp, keep))
z0, z1, z2 = u, torch.cat([a[1] for a in D1]) @ L, torch.cat([a[1] for a in D2]) @ L; out["depth"] = dict(one_past=lev(z1, s0i) / lev(z0, s0i), two_vs_one=lev(z2, s1i) / lev(z1, s1i))
g = G_(890 + int(sd)); t4 = test_set(torch.randint(K, (216, 4), generator=g), g); base = score(A0, t4); e1, e2 = (torch.stack([score(refit(a), t4) for a in D_]).mean(0) for D_ in (D1, D2)); z = e2 - e1; out["depth"].update(clean=base.mean().item(), one=e1.mean().item(), two=e2.mean().item(), diff=[z.mean().item(), 1.96 * z.std().item() / len(z) ** .5])
print(f"   leverage: after one change against clean {out['depth']['one_past']:.1f}; after two changes against one {out['depth']['two_vs_one']:.2f}\n   length 4: clean {base.mean():.3f}, 240 worlds with one past change {e1.mean():.3f}, with two {e2.mean():.3f} (same number of open pasts; difference {z.mean():+.4f}+-{out['depth']['diff'][1]:.4f})", flush=True)
json.dump(out, open(f"{W.OUT}/soft_{sd}.json", "w"))
