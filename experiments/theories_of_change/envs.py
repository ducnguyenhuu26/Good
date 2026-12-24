"""Two further law families with the same interface as world.py (6 inputs, 2 outputs, 6 opaque changes). TOC_ENV=arm|rd
arm: two-link arm, x = (joint speeds, joint angles, motor commands) -> joint accelerations. Payload, damping and tilt change the
     physics through the inverse mass matrix, so they are NOT affine on law space; the three wiring changes are, and do not commute.
rd : local law of a two-species reaction-diffusion field, x = (u, v, u_x, v_x, u_xx, v_xx) -> (u_t, v_t)."""
import torch


def U(g, n, lo, hi): return lo + (hi - lo) * torch.rand(n, 1, 1, generator=g)


class Arm:
    NAMES = ("mix", "gear", "sat", "payload", "damp", "tilt")

    def sample(s, n, g, wide=True):
        return dict(m1=U(g, n, .6, 1.4), m2=U(g, n, .4, 1.), l1=U(g, n, .7, 1.1), l2=U(g, n, .5, .9), G=U(g, n, .3, 1.), d=U(g, n, .1, .5), k1=U(g, n, .8, 1.6), k2=U(g, n, .4, .9),
                    th=U(g, n, -.3, .3), cf=U(g, n, 0, .15), x=U(g, n, -.5, .5))

    def points(s, n, m, g):
        x = torch.randn(n, m, 6, generator=g); return torch.cat([.7 * x[..., :2], 1. * x[..., 2:4], 1.6 * torch.rand(n, m, 2, generator=g) - .8], -1)

    def wrap(s, i, x):   # changes of the wiring: act on the command only
        a = x[..., 4:]
        if i == 0: a = torch.stack([.8 * a[..., 0] - .6 * a[..., 1], .6 * a[..., 0] + .8 * a[..., 1]], -1)
        elif i == 1: a = a * torch.tensor([.5, 1.3])
        elif i == 2: a = .4 * torch.tanh(a / .4)
        return torch.cat([x[..., :4], a], -1)

    def law(s, p, prog, x):
        c = lambda i: (prog == i).sum(1).float()[:, None, None]
        for j in reversed(range(prog.shape[1])): x = sum((prog[:, j] == i)[:, None, None] * s.wrap(i, x) for i in range(3)) + ((prog[:, j] < 0) | (prog[:, j] > 2))[:, None, None] * x
        v1, v2, q1, q2 = x[..., :1], x[..., 1:2], x[..., 2:3], x[..., 3:4]; m1, m2, l1, l2 = p["m1"], p["m2"] + .4 * c(3), p["l1"], p["l2"]; d = p["d"] + .4 * c(4); th = p["th"] + .5 * c(5); G = p["G"]
        cs, sn = q2.cos(), q2.sin(); t1 = p["k1"] * (x[..., 4:5] + p["x"] * x[..., 5:]); t2 = p["k2"] * x[..., 5:]
        M11 = (m1 + m2) * l1 ** 2 + m2 * l2 ** 2 + 2 * m2 * l1 * l2 * cs; M12 = m2 * l2 ** 2 + m2 * l1 * l2 * cs; M22 = m2 * l2 ** 2
        g2 = m2 * G * l2 * (q1 + q2 + th).sin(); g1 = (m1 + m2) * G * l1 * (q1 + th).sin() + g2; h = m2 * l1 * l2 * sn; fr = lambda v: d * v + p["cf"] * v / (v ** 2 + .02).sqrt()
        r1 = t1 + h * (2 * v1 * v2 + v2 ** 2) - g1 - fr(v1); r2 = t2 - h * v1 ** 2 - g2 - fr(v2); D = M11 * M22 - M12 ** 2
        return .3 * torch.cat([(M22 * r1 - M12 * r2) / D, (M11 * r2 - M12 * r1) / D], -1)   # rescaled so that the noise level means the same as in 2D


class RD:
    NAMES = ("wind", "diffuse", "source", "inhibit", "catalyst", "slow")

    def sample(s, n, g, wide=True):
        return dict(Du=U(g, n, .1, .6), Dv=U(g, n, .1, .8), a=U(g, n, .3, 1.2), b=U(g, n, .1, .5), c=U(g, n, .3, 1.), e=U(g, n, .2, .8), d=U(g, n, .3, 1.), k=U(g, n, -.4, .4), ad=U(g, n, -.3, .3), I=.2 * torch.randn(n, 1, 2, generator=g), s=U(g, n, 0, .8))

    def points(s, n, m, g): return .8 * torch.randn(n, m, 6, generator=g)

    def phi(s, i, x):
        if i == 1: return x * torch.tensor([1, 1, 1, 1, 1.7, 1.7])
        if i == 3: return torch.cat([x[..., :1], .4 * torch.tanh(x[..., 1:2] / .4), x[..., 2:]], -1)
        return x

    def psi(s, i, y, x):
        if i == 0: return y - .5 * x[..., 2:4]
        if i == 2: return y + torch.tensor([.35, 0.])
        if i == 4: return y * torch.tensor([1.5, 1.])
        return y / 1.5 if i == 5 else y

    def base(s, p, x):
        u, v = x[..., :1], x[..., 1:2]; k = p["k"] * u * v
        return torch.cat([p["Du"] * x[..., 4:5] + p["a"] * u - p["b"] * u ** 3 - p["c"] * v + k, p["Dv"] * x[..., 5:] + p["e"] * u - p["d"] * v + p["s"] * torch.tanh(2 * u) - k], -1) - p["ad"] * x[..., 2:4] + p["I"]

    def law(s, p, prog, x):
        xs = []
        for j in reversed(range(prog.shape[1])): xs.append(x); x = sum((prog[:, j] == i)[:, None, None] * s.phi(i, x) for i in range(6)) + (prog[:, j] < 0)[:, None, None] * x
        y = s.base(p, x)
        for j in range(prog.shape[1]): z = xs[prog.shape[1] - 1 - j]; y = sum((prog[:, j] == i)[:, None, None] * s.psi(i, y, z) for i in range(6)) + (prog[:, j] < 0)[:, None, None] * y
        return y


ENVS = dict(arm=Arm, rd=RD)
