"""Two predictions made before running.
(1) A theory helps exploration when the question is NARROW and the change moves the region one must know. Question: what happens in the
    changed world for actions near a fixed direction? Policies: law (learn everything), naive (learn g where the question is, ignoring
    the change), theory (learn g where O_P will look), wrong (another world's program). turn = three rotations (90 degrees); mixed = random chains.
(2) One long rollout is poor because the system settles: the same number of steps split into restarts closes the gap.
usage: SEED N TESTSEED"""
import sys; sys.argv = sys.argv[:4] + ["32"]
import active as Ac
from active import *
def calibrate(run):
    g = torch.Generator().manual_seed(500); tr = W.sample_laws(150, g); z = -torch.ones(150, 1, dtype=torch.long); X, Y = run(tr, z, g); qt, _, yt = W.observe(tr, z, 200, g); err = {}
    for s in (.01, .02, .035, .05, .07, .1, .14): Ac.S2 = s * s; err[s] = (pred(m, qt, Ac.post(m.feat(X), Y.flatten(1))[0]) - yt).pow(2).mean((1, 2)).sqrt().mean().item()
    s = min(err, key=err.get); Ac.S2 = s * s; return s
def region(n, k, g):
    x = W.points(n, k, g); x[..., 4:] = torch.tensor([.65, 0.]) + .1 * torch.randn(n, k, 2, generator=g); return x
for kind in ("turn", "mixed"):
    g = torch.Generator().manual_seed(ts); w = torch.zeros(N, 3, dtype=torch.long) if kind == "turn" else torch.randint(W.K, (N, 3), generator=g); none = -torch.ones_like(w); h = W.sample_laws(N, g)
    q = region(N, 200, g); y = W.law(h, w, q); sc = (y - W.law(h, none, q)).pow(2).mean().sqrt(); Fr = m.feat(region(1, 4000, g))[0]; GR = Fr.T @ Fr / 8000
    ops = [m.op(r.tolist()) for r in w]; A, b = torch.stack([o[0] for o in ops]), torch.stack([o[1] for o in ops]); Mt = A.transpose(1, 2) @ GR @ A; E = lambda c: (pred(m, q, (A @ c[..., None])[..., 0] + b) - y).pow(2).mean((1, 2)).sqrt() / sc
    Mw = GR.expand(N, -1, -1) if kind == "turn" else Mt[torch.randperm(N, generator=g)]
    for T in (8, 16, 32):
        s = calibrate(lambda f, z, g: explore(f, z, T, "random4", g)); r = {}
        for p, M in (("random4", None), ("law", GQ.expand(N, -1, -1)), ("naive", GR.expand(N, -1, -1)), ("theory", Mt), ("wrong", Mw)):
            if kind == "turn" and p == "wrong": continue
            gg = torch.Generator().manual_seed(ts + 1); X, Y = explore(h, none, T, p, gg, M); r[p] = E(Ac.post(m.feat(X), Y.flatten(1))[0])
        D = lambda a, c: f"{(r[a]-r[c]).mean():+.3f} +- {1.96*(r[a]-r[c]).std()/N**.5:.3f}"
        print(f"seed {sd} narrow question, {kind} T={T}: " + "  ".join(f"{k} {v.mean():.3f}" for k, v in r.items()) + f" | theory-law {D('theory','law')}  theory-naive {D('theory','naive')}", flush=True)
g = torch.Generator().manual_seed(ts + 5); h = W.sample_laws(N, g); none = -torch.ones(N, 1, dtype=torch.long); q, _, y = W.observe(h, none, 200, g); y0 = y.pow(2).mean().sqrt()
for R in (1, 4, 16, 128):
    def run(f, z, g, R=R): o = [explore(f, z, 128 // R, "random4", g) for _ in range(R)]; return torch.cat([a for a, _ in o], 1), torch.cat([a for _, a in o], 1)
    s = calibrate(run); X, Y = run(h, none, g); e = (pred(m, q, Ac.post(m.feat(X), Y.flatten(1))[0]) - y).pow(2).mean((1, 2)).sqrt() / y0; print(f"seed {sd} 128 steps as {R:3d} rollouts of {128//R:3d}: law error {e.mean():.3f}, calibrated noise {s}", flush=True)
