"""Train on SINGLE changes only. usage: train.py METHOD SEED MINUTES [wide|narrow] [threads]"""
import json, math, os, sys, time
import torch, torch.nn.functional as F
import world as W
from models import *

MODELS = dict(affine=Affine, nonlin=NonlinearOp, pointop=PointOp, mono=MonoLatent, icl=ICL, affinebal=Affine, monochain=MonoLatent, iclchain=ICL, mono240=MonoLatent, mono2400=MonoLatent)  # *chain: trained directly on random chains of length 1-3 (extra data); affinebal: worlds drawn with design weights; monoN: mono whose pool has N chain worlds, the rest clean single changes


def pred(m, x, c): return (m.feat(x) @ c[..., None])[..., 0].reshape(x.shape[0], -1, W.DY)


def fit(m, x, y): return m.fit(m.feat(x), y.flatten(1))


def step(m, q, c, i): return m.act(q, pred(m, q, c), i) if hasattr(m, "act") else pred(m, q, m.single(c, i))


POOL, DEV = {}, os.environ.get("TOC_DEVICE", "cpu")


def past(n, g):
    """Unrecorded earlier changes of n training worlds, [n, HIST], -1 = none. The learner never learns that they happened."""
    if W.DIRTY >= 0:
        h = torch.full((n, W.HIST), -1); j = torch.randperm(n, generator=g)[:round(n * W.DIRTY / W.WORLDS)]; w = torch.randint(W.K, (len(j), W.HIST), generator=g)
        w[torch.arange(W.HIST) >= torch.randint(1, W.HIST + 1, (len(j), 1), generator=g)] = -1; h[j] = w; return h
    h = torch.randint(W.K, (n, W.HIST), generator=g); h[torch.arange(W.HIST) >= torch.randint(W.HIST + 1, (n, 1), generator=g)] = -1; return h


def design(x, Z, q=None, it=40):
    """World weights: half uniform (q), half maximising log det(sum_i w_i x_i x_i' + 10 Z), Z = measurement noise of x. Every direction shown by even one
    world stays visible however many ordinary worlds there are (Theorem 9). Uses no knowledge of which worlds have a past."""
    q = torch.ones(len(x), dtype=x.dtype, device=x.device) if q is None else q; q = q / q.sum(); w = q
    for _ in range(it): w = w * ((x @ torch.linalg.inv(x.T @ (x * w[:, None]) + 10 * Z)) * x).sum(1); w = w / w.sum()
    return .5 * w + .5 * q


@torch.no_grad()
def balance(m, every=200):
    """Design weights of the pool in the current basis; the two rollouts before the change measure every law twice."""
    if POOL.setdefault("age", 0) % every == 0:
        u, v = (torch.cat([fit(m, x, y) for x, y in zip(*(z.split(500) for z in POOL["d"][k]))]).double() for k in (0, 1)); one = torch.ones(len(u), 1, dtype=u.dtype, device=u.device)
        D = torch.cat([0 * one, (u - v) / 2], 1); POOL["w"] = design(torch.cat([one, (u + v) / 2], 1), D.T @ D / len(D) + 1e-8 * torch.eye(D.shape[1], dtype=D.dtype, device=D.device)).float().cpu()
    POOL["age"] += 1; return POOL["w"]


def budget_words(M, N, g):
    """M - N worlds with one change, then N/2 chains of length 2-3 that are each seen in two worlds."""
    H = N // 2; w = torch.full((M, 3), -1); w[:M - N, 0] = torch.arange(M - N) % W.K; c = torch.randint(W.K, (H, 3), generator=g)
    c[torch.arange(3) >= torch.randint(2, 4, (H, 1), generator=g)] = -1; w[M - N:] = c.repeat(2, 1); return w


def budget_pairs(M, N, B, g):
    """Demo world a and target world b with the same chain; every second pair comes from the chain worlds."""
    S = (M - N) // W.K * W.K; a = torch.randint(S, (B,), generator=g); b = (a + W.K * torch.randint(S // W.K, (B,), generator=g)) % S
    c = torch.randint(N, (B,), generator=g); k = torch.arange(B) % 2 == 1; a, b = torch.where(k, M - N + c, a), torch.where(k, M - N + (c + N // 2) % N, b)
    return a, torch.where(torch.rand(B, generator=g) < .25, a, b)


def budget_loss(m, g, B, wide, n, M, N):
    """Program-free model on the SAME number of worlds as ours: M - N clean single changes and N worlds with a chain of length 2-3 (N/2 chains, two worlds each).
    Half of every batch comes from the chain worlds, otherwise they would hardly be seen."""
    if not POOL:
        w = budget_words(M, N, g)
        file = f"{W.OUT}/pool_single_{g.initial_seed()}_{M}_{n}.pt"; g2 = torch.Generator().manual_seed(g.initial_seed() + 50000)
        def sim(v): f = W.sample_laws(len(v), g2, wide); o = torch.full_like(v, -1); return [W.context(f, z, n, g2) for z in (o, o, v, v)]
        clean = [tuple(z[:M - N] for z in c) for c in torch.load(file)] if W.MUJOCO and os.path.exists(file) else sim(w[:M - N, :1]); d = [tuple(torch.cat(z) for z in zip(p, q)) for p, q in zip(clean, sim(w[M - N:]))]
        assert all(torch.isfinite(y).all() and y.abs().max() < 50 for _, y in d), "unstable simulation"; POOL["d"] = [tuple(z.to(DEV) for z in c) for c in d]
    a, b = budget_pairs(M, N, B, g)
    D = lambda k, j: (POOL["d"][k][0][j], POOL["d"][k][1][j]); q0, t0 = D(1, b); q1, t1 = D(3, b); cg = fit(m, *D(0, b))
    return F.mse_loss(pred(m, q0, cg), t0) + F.mse_loss(pred(m, q1, fit(m, *D(2, b))), t1) + 2 * F.mse_loss(pred(m, q1, m.transfer(fit(m, *D(0, a)), fit(m, *D(2, a)), cg)), t1)


def pool_loss(name, m, g, B, wide, n, M=6000):
    """Trajectory data only: every world gives two rollouts before and two after ONE change (context, target)."""
    if not POOL:
        i = torch.arange(M) % W.K; f = W.sample_laws(M, g, wide); w, P = i[:, None], W.K
        if name.endswith("chain"):   # M/2 random chains of length 1-3, each seen in two worlds
            P = M // 2; w = torch.randint(W.K, (P, 3), generator=g); w[torch.arange(3) >= torch.randint(1, 4, (P, 1), generator=g)] = -1; w = w[torch.arange(M) % P]
        none = torch.full_like(w, -1)
        if W.HIST and P == W.K: none = past(M, g); w = torch.cat([none, w], 1)
        file = f"{W.OUT}/pool_{'chain' if P > W.K else 'single'}_{g.initial_seed()}_{M}_{n}.pt"   # simulating is slow, methods share the data
        if W.MUJOCO and os.path.exists(file): d = torch.load(file)
        else:
            d = [W.context(f, z, n, g) for z in (none, none, w, w)]; assert all(torch.isfinite(y).all() and y.abs().max() < 50 for _, y in d), "unstable simulation"
            if W.MUJOCO: os.makedirs(W.OUT, exist_ok=True); tmp = f"{file}.{os.getpid()}"; torch.save(d, tmp); os.replace(tmp, file)
        POOL.update(i=i, P=P, d=[tuple(z.to(DEV) for z in c) for c in d])
    name = name.removesuffix("chain"); P = POOL["P"]; a = torch.multinomial(balance(m), B, True, generator=g) if name == "affinebal" else torch.randint(M, (B,), generator=g); b = (a + P * torch.randint(M // P, (B,), generator=g)) % M  # same change, another world
    if name == "icl": D = lambda k, j: (POOL["d"][k][0][j], POOL["d"][k][1][j]); q, t = D(3, b); return F.mse_loss(m([D(0, a), D(2, a), D(0, b)], q), t)
    if name == "mono": b = torch.where(torch.rand(B, generator=g) < .25, a, b)
    D = lambda k, j: (POOL["d"][k][0][j], POOL["d"][k][1][j]); i = POOL["i"][a].to(DEV)
    q0, t0 = D(1, b if name == "mono" else a); q1, t1 = D(3, b if name == "mono" else a); c, ca = fit(m, *D(0, a)), fit(m, *D(2, a))
    if name == "mono":
        cg = fit(m, *D(0, b)); return F.mse_loss(pred(m, q0, cg), t0) + F.mse_loss(pred(m, q1, fit(m, *D(2, b))), t1) + 2 * F.mse_loss(pred(m, q1, m.transfer(c, ca, cg)), t1)
    return F.mse_loss(pred(m, q0, c), t0) + F.mse_loss(pred(m, q1, ca), t1) + 2 * F.mse_loss(step(m, q1, c, i), t1)


def loss_fn(name, m, g, B, wide, n=64):
    if name[4:].isdigit(): return budget_loss(m, g, B, wide, n, int(os.environ.get("TOC_POOL", 6000)), int(name[4:]))
    if W.TRAJ or W.WORLDS or W.MUJOCO: return pool_loss(name, m, g, B, wide, n, W.WORLDS or int(os.environ.get("TOC_POOL", 6000)))
    assert name != "affinebal", "design weights need a fixed set of worlds (TOC_WORLDS)"
    C, O = (lambda *z: tuple(v.to(DEV) for v in W.context(*z))), (lambda *z: tuple(v.to(DEV) for v in W.observe(*z)))   # worlds are simulated on the CPU
    i = torch.randint(W.K, (B,), generator=g); w = i[:, None]
    if name.endswith("chain"):
        w = torch.randint(W.K, (B, 3), generator=g); w[torch.arange(3) >= torch.randint(1, 4, (B, 1), generator=g)] = -1; name = name[:-5]
    none = noneh = torch.full_like(w, -1); wh = w
    if W.HIST and w.shape[1] == 1: none, noneh = past(B, g), past(B, g); wh = torch.cat([noneh, w], 1); w = torch.cat([none, w], 1)
    f = W.sample_laws(B, g, wide)
    (xb, yb), (xa, ya) = C(f, none, n, g), C(f, w, n, g)
    if name in ("affine", "nonlin", "pointop"):
        c, ca = fit(m, xb, yb), fit(m, xa, ya)
        q0, t0, _ = O(f, none, n, g); q1, t1, _ = O(f, w, n, g)
        return F.mse_loss(pred(m, q0, c), t0) + F.mse_loss(pred(m, q1, ca), t1) + 2 * F.mse_loss(step(m, q1, c, i.to(DEV)), t1)
    h = W.sample_laws(B, g, wide); same = torch.rand(B, generator=g) < .25  # target world = demo world a quarter of the time
    h = {k: torch.where(same.view(-1, 1, 1), f[k], h[k]) for k in h}
    if W.HIST and none.shape[1] == W.HIST: noneh = torch.where(same[:, None], none, noneh); wh = torch.cat([noneh, w[:, -1:]], 1)
    xg, yg = C(h, noneh, n, g); q1, t1, _ = O(h, wh, n, g)
    if name == "mono":
        c, ca, cg = fit(m, xb, yb), fit(m, xa, ya), fit(m, xg, yg); q0, t0, _ = O(h, noneh, n, g)
        return F.mse_loss(pred(m, q0, cg), t0) + F.mse_loss(pred(m, q1, fit(m, *C(h, wh, n, g))), t1) + 2 * F.mse_loss(pred(m, q1, m.transfer(c, ca, cg)), t1)
    return F.mse_loss(m([(xb, yb), (xa, ya), (xg, yg)], q1), t1)


if __name__ == "__main__":
    name, seed, mins = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); cov = sys.argv[4] if len(sys.argv) > 4 else "wide"
    torch.set_num_threads(int(sys.argv[5]) if len(sys.argv) > 5 else 2)
    torch.set_flush_denormal(True); torch.manual_seed(seed); g = torch.Generator().manual_seed(1000 + seed)
    m = MODELS[name]().to(DEV); B = (12 if name.startswith("icl") else 24) * int(os.environ.get("TOC_BATCH", 1))
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-5); t0 = time.time(); k = 0; run = 0; log = []
    STEPS = int(os.environ.get("TOC_STEPS", 0))  # fixed step budget; wall clock is unsafe if the machine sleeps
    while (fr := k / STEPS if STEPS else (time.time() - t0) / (60 * mins)) < 1:
        for q in opt.param_groups: q["lr"] = 1.5e-3 * min(1, (k + 1) / 200) * (.02 + .98 * .5 * (1 + math.cos(math.pi * fr)))
        l = loss_fn(name, m, g, B, cov == "wide"); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
        k += 1; run = l.item() if k == 1 else .98 * run + .02 * l.item()
        if k % 100 == 0: log.append((k, run)); print(name, seed, cov, k, f"{run:.5f} {time.time()-t0:.0f}s", flush=True)
    os.makedirs(W.OUT, exist_ok=True)
    torch.save(dict(state=m.state_dict(), name=name, seed=seed, cov=cov, steps=k, log=log, mins=mins), f"{W.OUT}/{name}_{cov}_{seed}.pt")
