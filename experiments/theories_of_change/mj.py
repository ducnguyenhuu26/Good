"""MuJoCo laws with the interface of world.py, built from Gymnasium's own swimmer.xml and half_cheetah.xml. TOC_ENV=swimmer|cheetah
x = (positions without the global offset, velocities, motor commands), standardised; y = change of all joint velocities over one control
step (0.04 s / 0.05 s, as in Gymnasium), standardised. A world is a random body: masses, motor strengths, damping, fluid or friction.
Changes: three act on the commands (order matters), three on the physics (they reach the law through the full simulator).
A physics change adds a constant to a parameter, so repeating it is the same map on laws every time."""
import copy, os
import gymnasium, mujoco, numpy as np, torch
from mujoco import rollout
A = os.path.join(os.path.dirname(gymnasium.__file__), "envs", "mujoco", "assets")


def U(g, n, k, lo, hi): return lo + (hi - lo) * torch.rand(n, 1, k, generator=g)


class Mj:
    def __init__(s):
        s.m = mujoco.MjModel.from_xml_path(os.path.join(A, s.XML)); T = int(os.environ.get("TOC_THREADS", 2)); s.data = [mujoco.MjData(s.m) for _ in range(T)]; s.pool = rollout.Rollout(nthread=T)
        s.m.opt.timestep = s.DT; s.m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST   # Gymnasium uses RK4 or Euler; strong fluid drag needs the implicit one
        s.nq, s.nv, s.nu = s.m.nq, s.m.nv, s.m.nu; s.DX, s.DY = s.nq - s.SKIP + s.nv + s.nu, s.nv; s.ys = 1.
        with torch.random.fork_rng(): g = torch.Generator().manual_seed(77); s.bank = s.states(20000, g)
        q = s.sample(200, g); y = s.law(q, -torch.ones(200, 1, dtype=torch.long), s.points(200, 50, g)); s.ys = 1.5 * y.flatten(0, 1).std(0)

    def points(s, n, m, g):
        b = s.bank[torch.randint(len(s.bank), (n, m), generator=g)]; return torch.cat([b, 1.6 * torch.rand(n, m, s.nu, generator=g) - .8], -1)

    def wire(s, i, a):
        if i == 0: h = s.nu // 2; return torch.cat([.8 * a[..., :h] - .6 * a[..., h:], .6 * a[..., :h] + .8 * a[..., h:]], -1)
        return a * torch.tensor([.5, 1.3]).repeat(s.nu)[:s.nu] if i == 1 else .4 * torch.tanh(a / .4)

    def law(s, p, prog, x):
        n, M = x.shape[:2]; S, a = x[..., :-s.nu], x[..., -s.nu:]
        for j in reversed(range(prog.shape[1])): a = sum((prog[:, j] == i)[:, None, None] * s.wire(i, a) for i in range(3)) + ((prog[:, j] < 0) | (prog[:, j] > 2))[:, None, None] * a
        c = torch.stack([(prog == i).sum(1) for i in (3, 4, 5)], 1).numpy(); P = {k: v[:, 0].double().numpy() for k, v in p.items()}; out = []
        S = (S * s.scale).double().numpy(); a = a.double().numpy(); o = np.zeros((n, M, s.SKIP))
        for lo in range(0, n, 500):   # a few hundred models in memory at a time
            e = range(lo, min(n, lo + 500)); ms = [k for i in e for k in [s.build({z: v[i] for z, v in P.items()}, c[i])] * M]; k = slice(lo, lo + len(e))
            z = np.concatenate([np.zeros((len(ms), 1)), np.concatenate([o[k], S[k]], -1).reshape(len(ms), -1)], 1)
            r = s.pool.rollout(ms, s.data, z, np.repeat(a[k].reshape(len(ms), 1, -1), s.FRAME, 1), skip_checks=False)[0]; out.append((r[:, -1, 1 + s.nq:] - z[:, 1 + s.nq:]).reshape(len(e), M, -1))
        return torch.tensor(np.concatenate(out)).float() / s.ys

    def build(s, p, c):
        m = copy.copy(s.m); k = p["mass"].copy(); k[0] += .8 * c[0]; m.body_mass[1:] *= k; m.body_inertia[1:] *= k[:, None]; m.actuator_gear[:, 0] *= p["gear"]
        s.physics(m, p, c); mujoco.mj_setConst(m, s.data[0]); return m


class Swimmer(Mj):
    NAMES = ("mix", "gear", "sat", "payload", "thick", "wind"); XML = "swimmer.xml"; SKIP = 2; FRAME = 4; DT = .01
    scale = torch.tensor([1., 1., 1., 1., 1., 1.5, 1.5, 1.5]) / .7

    def sample(s, n, g, wide=True): return dict(mass=U(g, n, 3, .6, 1.5), gear=U(g, n, 2, .6, 1.3), fluid=U(g, n, 1, .3, .9), damp=U(g, n, 2, 0., 10.), wind=U(g, n, 2, -.5, .5))

    def states(s, n, g): return .7 * torch.randn(n, 8, generator=g).clamp(-2, 2)

    def physics(s, m, p, c): m.opt.density *= p["fluid"][0] + .36 * c[1]; m.dof_damping[3:] += p["damp"]; m.opt.wind[:2] = p["wind"] + c[2] * np.array([.8, -.5])


class Cheetah(Mj):
    NAMES = ("mix", "gear", "sat", "payload", "damp", "slope"); XML = "half_cheetah.xml"; SKIP = 1; FRAME = 5; DT = .01
    scale = torch.tensor([.2, .6, .6, .6, .5, .6, .7, .4, 1.5, 1., 2., 6., 6., 6., 6., 6., 6.]) / .7

    def sample(s, n, g, wide=True): return dict(mass=U(g, n, 7, .7, 1.4), gear=U(g, n, 6, .6, 1.3), damp=U(g, n, 6, .5, 1.5), fric=U(g, n, 1, .5, 2.), slope=U(g, n, 1, -.1, .1))

    def states(s, n, g):
        """Random poses, each lowered until its lowest point is between 1 cm inside and 25 cm above the floor."""
        d = s.data[0]; R = torch.tensor(s.m.jnt_range[3:]).float(); q = torch.cat([torch.zeros(n, 2), .4 * torch.randn(n, 1, generator=g), R[:, 0] + (R[:, 1] - R[:, 0]) * (.1 + .8 * torch.rand(n, 6, generator=g))], 1).double().numpy()
        z = np.zeros(n); G = [i for i in range(s.m.ngeom) if s.m.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE]
        for i in range(n): d.qpos[:] = q[i]; mujoco.mj_kinematics(s.m, d); z[i] = (d.geom_xpos[G, 2] - np.abs(d.geom_xmat[G, 8]) * s.m.geom_size[G, 1] - s.m.geom_size[G, 0]).min()
        q[:, 1] = -z - .01 + .26 * torch.rand(n, generator=g).numpy(); v = .7 * torch.randn(n, 9, generator=g).clamp(-2, 2)
        return torch.cat([torch.tensor(q[:, 1:]).float() / s.scale[:8], v], 1)

    def physics(s, m, p, c):
        m.dof_damping[3:] *= p["damp"] + c[1]; m.geom_friction[:, 0] *= p["fric"][0]; t = p["slope"][0] + .35 * c[2]; m.opt.gravity[:] = 9.81 * np.array([-np.sin(t), 0, -np.cos(t)])


ENVS = dict(swimmer=Swimmer, cheetah=Cheetah)
