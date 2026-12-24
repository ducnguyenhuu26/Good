"""2D laws y = f(v,q,a) and changes acting on arbitrary laws. Learners only see (x, y) samples and opaque change labels."""
import itertools, math, os
import torch

NAMES = ("rot", "gain", "sat", "mass", "drag", "wind")
EXTRA = os.environ.get("TOC_EXTRA") == "1"   # adds two changes that are NOT affine on law space
TRAJ = os.environ.get("TOC_TRAJ") == "1"     # context data come from one rollout instead of independent points
if EXTRA: NAMES += ("cap", "stick")
OUT = os.environ.get("TOC_ROOT", "../../results") + "/toc" + ("_nonaffine" if EXTRA else "") + ("_rollout" if TRAJ else "")
ENV = os.environ.get("TOC_ENV", "point")
MUJOCO = ENV in ("swimmer", "cheetah")
if ENV != "point": OUT += f"_{ENV}"
WORLDS = int(os.environ.get("TOC_WORLDS", 0))  # train everything (basis too) from this many worlds, one change each
NET = os.environ.get("TOC_NET", "gated" if MUJOCO else "mlp")   # network of the basis functions
DIM = int(os.environ.get("TOC_D", 48))          # number of basis functions
HID = int(os.environ.get("TOC_H", 128))         # width of the basis network
HIST = int(os.environ.get("TOC_HIST", 0))        # training worlds went through 0..HIST earlier changes that nobody recorded
OUT += (f"_w{WORLDS}" if WORLDS else "") + (f"_h{HID}" if HID != 128 else "") + (f"_d{DIM}" if DIM != 48 else "") + (f"_hist{HIST}" if HIST else "")
DIRTY = int(os.environ.get("TOC_DIRTY", -1))      # exactly this many of the TOC_WORLDS training worlds have a past (needs TOC_HIST); -1 = lengths 0..HIST equally likely
assert DIRTY < 0 or (HIST and WORLDS >= DIRTY), "TOC_DIRTY needs TOC_HIST and TOC_WORLDS"
OUT += f"_dirty{DIRTY}" if DIRTY >= 0 else ""
K, DX, DY = len(NAMES), 6, 2
SIGMA = 0.01


def u(g, n, lo, hi):
    return lo + (hi - lo) * torch.rand(n, 1, 1, generator=g)


def sample_laws(n, g, wide=True):
    """Random laws: saturating actuation + linear/quadratic/Coulomb drag + spring + Magnus force + bias."""
    th, s1, s2, sh = u(g, n, -math.pi, math.pi) if wide else u(g, n, -.3, .3), u(g, n, .6, 1.6), u(g, n, .6, 1.6), u(g, n, -.4, .4)
    c, s = th.cos(), th.sin()
    R = torch.cat([torch.cat([c, -s], 2), torch.cat([s, c], 2)], 1)
    S = torch.cat([torch.cat([s1, sh], 2), torch.cat([0 * sh, s2], 2)], 1)
    return dict(B=R @ S, d=u(g, n, .1, .8), b=u(g, n, 0, .6), k=u(g, n, .1, .9), cf=u(g, n, 0, .2), mg=u(g, n, -.4, .4),
                bias=.2 * torch.randn(n, 1, 2, generator=g), amp=u(g, n, .7, 1.3))


def base(p, x):
    v, q, a = x[..., :2], x[..., 2:4], x[..., 4:]
    r = v.norm(dim=-1, keepdim=True)
    return (p["amp"] * torch.tanh(a @ p["B"].transpose(1, 2)) - p["d"] * v - p["b"] * r * v - p["k"] * q
            - p["cf"] * v / (r ** 2 + .01).sqrt() + p["mg"] * r * torch.stack([-v[..., 1], v[..., 0]], -1) + p["bias"])


_c, _s = math.cos(math.pi / 6), math.sin(math.pi / 6)
ROT = torch.tensor([[_c, -_s], [_s, _c]])
WIND = torch.tensor([.4, -.25])


def phi(i, x):
    v, q, a = x[..., :2], x[..., 2:4], x[..., 4:]
    if i == 0: a = a @ ROT.T
    elif i == 1: a = a * torch.tensor([1.5, 1.])
    elif i == 2: a = .5 * torch.tanh(a / .5)
    elif i == 5: v = v - WIND
    return torch.cat([v, q, a], -1)


def psi(i, y, x):
    if i == 6: return .5 * torch.tanh(y / .5)                       # limit on the TOTAL force
    if i == 7: r = y.pow(2).sum(-1, keepdim=True); return y * r / (r + .09)  # weak total force is lost
    return y / 1.4 if i == 3 else y - .4 * x[..., :2] if i == 4 else y


def law(p, prog, x):
    """(O_{i_L} o ... o O_{i_1} f)(x); prog: LongTensor [n, L], -1 = no change."""
    xs = []
    for j in reversed(range(prog.shape[1])):
        xs.append(x)
        x = sum((prog[:, j] == i)[:, None, None] * phi(i, x) for i in range(K)) + (prog[:, j] < 0)[:, None, None] * x
    y = base(p, x)
    for j in range(prog.shape[1]):
        z = xs[prog.shape[1] - 1 - j]
        y = sum((prog[:, j] == i)[:, None, None] * psi(i, y, z) for i in range(K)) + (prog[:, j] < 0)[:, None, None] * y
    return y


def points(n, m, g):
    x = torch.randn(n, m, 6, generator=g)
    return torch.cat([.7 * x[..., :4], 1.6 * torch.rand(n, m, 2, generator=g) - .8], -1)


def rollout(p, prog, m, g, sigma=SIGMA, h=.05):
    """One trajectory of m steps; the noisy velocity increment drives the state, so inputs are correlated and law-dependent."""
    z = points(prog.shape[0], 1, g); X, Y = [], []
    for t in range(m):
        if t % 4 == 0: z = torch.cat([z[..., :4], 1.6 * torch.rand(prog.shape[0], 1, 2, generator=g) - .8], -1)
        y = law(p, prog, z) + sigma * torch.randn(prog.shape[0], 1, 2, generator=g); X.append(z); Y.append(y)
        v = z[..., :2] + h * y; z = torch.cat([v, z[..., 2:4] + h * v, z[..., 4:]], -1)
    return torch.cat(X, 1), torch.cat(Y, 1)


def context(p, prog, m, g, sigma=SIGMA):
    return rollout(p, prog, m, g, sigma) if TRAJ else observe(p, prog, m, g, sigma)[:2]


def observe(p, prog, m, g, sigma=SIGMA):
    x = points(prog.shape[0], m, g)
    y = law(p, prog, x)
    return x, y + sigma * torch.randn(y.shape, generator=g), y


def words(L):
    return [w for l in range(L + 1) for w in itertools.product(range(K), repeat=l)]


def pad(ws, L):
    return torch.tensor([list(w) + [-1] * (L - len(w)) for w in ws])


def interacts(i, j, g, n=200, m=100):
    """Non-additivity of the pair, relative to the joint effect, averaged over laws."""
    p = sample_laws(n, g); x = points(n, m, g)
    f = lambda w: law(p, pad([w] * n, 2), x)
    e, f0 = f((i, j)), f(())
    return ((e - f((i,)) - f((j,)) + f0).pow(2).mean() / (e - f0).pow(2).mean()).sqrt().item()


if ENV != "point":   # swap the law family; everything above that calls these names follows
    if MUJOCO: from mj import ENVS
    else: from envs import ENVS
    _E = ENVS[ENV](); NAMES, sample_laws, points, law = _E.NAMES, _E.sample, _E.points, _E.law; DX, DY = getattr(_E, "DX", 6), getattr(_E, "DY", 2)
    assert not EXTRA and not (TRAJ and ENV != "arm"), "rollouts exist for point and arm only"

if __name__ == "__main__":
    torch.set_num_threads(2); g = torch.Generator().manual_seed(0)
    n = [(interacts(i, j, g), NAMES[i], NAMES[j]) for i in range(K) for j in range(K)]
    print("interacting ordered pairs", sum(a > .01 for a, *_ in n), "of", len(n)); print(sorted([(round(a, 2), b, c) for a, b, c in n], reverse=True))
    p = sample_laws(300, g); x = points(300, 100, g); f0 = law(p, pad([()] * 300, 1), x)
    print("effect rms", {NAMES[i]: round((law(p, pad([(i,)] * 300, 1), x) - f0).pow(2).mean().sqrt().item(), 3) for i in range(K)}, "law rms", f0.pow(2).mean().sqrt().item())
