"""What should the learner DO so that a world reveals what it needs? Models trained on independent points; data from one rollout.
Target phase: explore a new world g with T steps, then predict O_P g everywhere (program P known, to isolate exploration).
  random4 / random16 : random action held 4 / 16 steps
  law    : plan to learn the law g itself (largest drop in variance of g)
  theory : plan to learn what P will need (largest drop in variance of O_P g); wrong = same but for a random other program
Planning uses only the learner's current estimate. usage: SEED N TESTSEED T..."""
import sys, torch, world as W, evaluate as V
from train import fit, pred
torch.set_grad_enabled(False); torch.set_num_threads(3); H_, C_, SEG = 4, 32, 3
sd, N, ts = map(int, sys.argv[1:4]); TS = [int(t) for t in sys.argv[4:]] or [32, 64]; m = V.load("affine", "wide", sd); d = m.d; I = torch.eye(d)
g0 = torch.Generator().manual_seed(77); CC = fit(m, *W.observe(W.sample_laws(3000, g0), -torch.ones(3000, 1, dtype=torch.long), 128, g0)[:2])
mu = CC.mean(0); Sg = torch.cov(CC.T) + 1e-6 * I; Si = torch.linalg.inv(Sg.double()).float(); S2 = .02 ** 2   # training-world law prior; noise std .02 covers basis misfit
Fq = m.feat(W.points(1, 4000, g0))[0]; GQ = Fq.T @ Fq / 8000


def post(F, y):
    P = torch.linalg.inv((F.transpose(1, 2) @ F / S2 + Si).double()).float(); P = (P + P.transpose(1, 2)) / 2
    return mu + (P @ (F.transpose(1, 2) @ (y - F @ mu)[..., None]))[..., 0] / S2, P


def sim(c, z, acts):
    """Roll the ESTIMATED law forward for candidate plans; z [N,4], acts [N,C,SEG,2] -> features [N,C,2*SEG*H_,d]."""
    n, k = acts.shape[:2]; z = z[:, None].expand(n, k, 4).clone(); out = []
    for t in range(SEG * H_):
        x = torch.cat([z, acts[:, :, t // H_]], -1); F = m.feat(x); out.append(F.reshape(n, k, 2, d)); y = (F @ c[..., None])[..., 0].reshape(n, k, 2)
        v = (z[..., :2] + .05 * y).clamp(-4, 4); z = torch.cat([v, (z[..., 2:] + .05 * v).clamp(-4, 4)], -1)
    return torch.cat(out, 2)


def explore(f, prog, T, policy, g, M=None):
    """M [N,d,d]: value matrix, reduces tr(M P)."""
    N = prog.shape[0]; z = W.points(N, 1, g)[:, 0, :4]; X, Y = [], []; a = None
    for t in range(T):
        if policy.startswith("random"):
            if t % int(policy[6:]) == 0: a = 1.6 * torch.rand(N, 2, generator=g) - .8
        elif t % H_ == 0:
            A = 1.6 * torch.rand(N, C_, SEG, 2, generator=g) - .8; A[:, : C_ // 2] = A[:, : C_ // 2, :1]   # half of the plans hold one action
            if t == 0: c, P = mu.expand(N, -1), Sg.expand(N, -1, -1)
            else: c, P = post(m.feat(torch.stack(X, 1)), torch.stack(Y, 1).flatten(1))
            F = sim(c, z, A); PF = P[:, None] @ F.transpose(2, 3); K = F @ PF + S2 * torch.eye(F.shape[2]); gain = torch.einsum("ncij,ncji->nc", torch.linalg.inv(K), PF.transpose(2, 3) @ (M[:, None] @ PF))
            a = A[torch.arange(N), gain.argmax(1), 0]
        x = torch.cat([z, a], -1); y = W.law(f, prog, x[:, None])[:, 0] + W.SIGMA * torch.randn(N, 2, generator=g); X.append(x); Y.append(y); v = z[:, :2] + .05 * y; z = torch.cat([v, z[:, 2:] + .05 * v], -1)
    return torch.stack(X, 1), torch.stack(Y, 1)


if __name__ == "__main__":
    g = torch.Generator().manual_seed(ts); L = 2; w = torch.randint(W.K, (N, L), generator=g); none = -torch.ones_like(w); h = W.sample_laws(N, g); q, _, y = W.observe(h, w, 200, g); y0 = W.law(h, none, q); sc = (y - y0).pow(2).mean().sqrt()
    op = [m.op(r.tolist()) for r in w]; A, b = torch.stack([o[0] for o in op]), torch.stack([o[1] for o in op]); r2 = torch.randperm(N, generator=g); Mt = A.transpose(1, 2) @ GQ @ A
    E = lambda c, t: (pred(m, q, c) - t).pow(2).mean((1, 2)).sqrt() / sc; push = lambda c: (A @ c[..., None])[..., 0] + b
    f0 = fit(m, *W.observe(h, none, 64, g)[:2]); print(f"seed {sd}: reference with 64 independent points: law {E(f0, y0).mean():.3f}, transferred {E(push(f0), y).mean():.3f}; no exploration at all (prior mean) {E(push(mu.expand(N, -1)), y).mean():.3f}")
    for T in TS:
        # how much to trust T correlated steps: noise level tuned on 150 separate training worlds explored at random
        g3 = torch.Generator().manual_seed(500); tr = W.sample_laws(150, g3); z1 = -torch.ones(150, 1, dtype=torch.long); X, Y = explore(tr, z1, T, "random4", g3); qt, _, yt = W.observe(tr, z1, 200, g3); err = {}
        for sd2 in (.01, .02, .035, .05, .07, .1, .14, .2): S2 = sd2 ** 2; err[sd2] = (pred(m, qt, post(m.feat(X), Y.flatten(1))[0]) - yt).pow(2).mean((1, 2)).sqrt().mean().item()
        S2 = min(err, key=err.get) ** 2; print(f"  T={T}: calibrated noise std {S2**.5:.3f}")
        ref = None
        for p, M in (("random4", None), ("random16", None), ("law", GQ.expand(N, -1, -1)), ("theory", Mt), ("wrong", Mt[r2])):
            gg = torch.Generator().manual_seed(ts + 1); X, Y = explore(h, none, T, p, gg, M); c, _ = post(m.feat(X), Y.flatten(1)); e = E(push(c), y); ref = e if ref is None else ref
            print(f"  T={T:3d} {p:8s} transferred {e.mean():.3f} (vs random4 {(e-ref).mean():+.3f} +- {1.96*(e-ref).std()/N**.5:.3f}) | law itself {E(c, y0).mean():.3f} | with the plain ridge {E(push(fit(m, X, Y)), y).mean():.3f}", flush=True)
