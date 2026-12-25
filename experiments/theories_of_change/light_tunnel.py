"""Design study for a real optical experiment (Causal Chambers light tunnel), simulated here; criteria in docs/light_tunnel_plan.md.
usage: light_tunnel.py W PAIRS NOISE [SEEDS] [guided] [real | realled | mk2]    real: constants measured on the prototype, two rotations open; realled: same with the weak measured leds; mk2: leds as strong as first assumed (a guess)    guided: pasts only from changes whose opening score exceeds 10    W: diversity of clean worlds, PAIRS per change, NOISE multiplier"""
import json, sys
import numpy as np
MODE = next((m for m in ("realled", "real", "mk2") if m in sys.argv), ""); K = 6; LAM = tuple(10. ** np.arange(-5, 3))
if MODE:   # light_calibrate.py: sensor 3 of the prototype, units = reading under full white light and parallel polarisers (ir 3250, vis 940)
    A0, A1 = np.array([[754.1, 520.4, 374.8], [74.7, 143.4, 255.3]]), np.array([[688.4, 451.1, 299.3], [65.3, 128.5, 221.0]]); U_ = np.array([[3250.], [940.]]); SRC, TP, TC = 1.05 * (A0 + A1) / U_, np.ones((2, 3)), (A0 - A1) / (A0 + A1)   # 1.05: matches the reading under full white light
    LED = np.array([[.016, .019], [.006, .005]]) if MODE != "mk2" else np.array([[.35, .02], [.03, .3]]); REL, FLOOR, JIT, LV = .025, np.array([3 / 3250, 3 / 940]), .4, (1., .53, .26)
else:
    SRC = np.array([[.55, .12, .08], [.18, .40, .35]]); TP, TC = np.repeat([[.75], [.9]], 3, 1), np.repeat([[.25], [.06]], 3, 1); LED = np.array([[.35, .02], [.03, .3]]); REL, FLOOR, JIT, LV = .01, .002, 0., (1., .5, .25)   # assumed constants
NAMES = ["rotate+", "rotate-", "expo_ir", "expo_vis", "diode_ir", "diode_vis"] if MODE == "real" else ["rotate", "led_ir", "led_uv", "expo_ir", "expo_vis", "diode_ir"]; NO = 2 if MODE == "real" else 3   # the first NO are predicted open


def worlds(n, w, r):   # state: angle of polariser 2, the two leds, the two sensitivities
    return np.c_[r.normal(0, 20 * w, n), r.uniform(0, w, (n, 2)), r.choice(LV, n) * r.choice([1., .6], n), r.choice(LV, n)]


def change(s, i):
    s = s.copy()
    if MODE == "real":
        if i < 2: s[..., 0] += (35, -50)[i]
        else: s[..., (3, 4, 3, 4)[i - 2]] *= (.52, .5, .56, .42)[i - 2]
    elif i == 0: s[..., 0] += 35
    elif i < 3: s[..., i] = 1.
    else: s[..., {3: 3, 4: 4, 5: 3}[i]] *= {3: .5, 4: .5, 5: .6}[i]
    return s


def read(s, x, r=None, noise=1.):   # s (n, 5), x (n, q, 4) = r, g, b in [0, 1] and angle of polariser 1; returns (n, q, 2)
    t = x[..., 3:] - s[:, None, :1]; t = t + noise * JIT * r.normal(size=t.shape) if r is not None else t; m = TC + (TP - TC) * (np.cos(np.deg2rad(t)) ** 2)[..., None]; y = s[:, None, 3:] * ((m * SRC * x[..., None, :3]).sum(-1) + (s[:, 1:3] @ LED.T)[:, None])
    if r is not None: y = y + noise * ((.7 ** .5 * r.normal(size=y.shape[:2] + (1,)) + .3 ** .5 * r.normal(size=y.shape)) * REL * y + FLOOR * r.normal(size=y.shape))   # lamp flicker is mostly shared by the two channels
    return y if MODE == "real" else np.minimum(y, 1.6)


def feat(x):
    a = np.deg2rad(2 * x[..., 3]); c, q = np.stack([np.ones_like(a), np.cos(a), np.sin(a)], -1), np.concatenate([np.ones_like(x[..., :1]), x[..., :3]], -1); return (q[..., None] * c[..., None, :]).reshape(*a.shape, 12)


def inputs(n, r, angles=4, per=6):   # few angles: motors are slow
    a = r.uniform(0, 45, (n, 1)) + np.arange(angles) * 180 / angles; c = r.uniform(0, 1, (n, angles * per, 3)) if not MODE else (np.argsort(r.random((n, angles, 8)), -1)[..., :per, None] >> np.arange(3) & 1).reshape(n, angles * per, 3).astype(float)
    return np.concatenate([c, np.repeat(a, per, 1)[..., None]], -1)


def law(s, r, noise):
    x = inputs(len(s), r); P = feat(x); return np.linalg.solve(np.swapaxes(P, 1, 2) @ P + 1e-6 * np.eye(12), np.swapaxes(P, 1, 2) @ read(s, x, r, noise)).reshape(len(s), 24)


def fit(X, Y, S, lam, kind):   # Y ~ X + a + X B, as in real_yeast.py; units where every coefficient has unit size over clean laws
    mx, R = X.mean(0), Y - X; a = R.mean(0)
    if kind == "const": return a, np.zeros((24, 24))
    Z = X - mx; n = len(X) if kind == "corrected" else 0; e, U = np.linalg.eigh(Z.T @ Z - n * S); B = U @ ((U.T @ (Z.T @ R + n * S)) / (np.maximum(e, 0) + lam)[:, None]); return a - mx @ B, B


pred = lambda m, X: X + m[0] + X @ m[1]
MODELS = [("const", 0.)] + [(k, l) for k in ("plain", "corrected") for l in LAM]


def cv(X, Y, S, err):
    f = np.arange(len(X)) % 4; return min(MODELS, key=lambda c: sum(((pred(fit(X[f != j], Y[f != j], S, c[1], c[0]), X[f == j]) - Y[f == j]) ** 2).sum() for j in range(4)))


def once(seed, w, m, noise, guided=False):
    r = np.random.default_rng(seed); pool = [worlds(m, w, r) for _ in range(K)]; sc = law(worlds(400, 1., r), r, 0.).std() ; z = (law(np.repeat(worlds(30, w, r), 10, 0), r, noise) / sc).reshape(30, 10, 24); z = (z - z.mean(1, keepdims=True)).reshape(300, 24); S = z.T @ z / 270   # noise from repeated measurements of the same world
    L = lambda s: law(s, r, noise) / sc; D = []; q = max(1, m // 4)
    C = [(L(a), L(change(a, i))) for i, a in enumerate(pool)]
    X = np.concatenate([c[0] for c in C]); mu = X.mean(0); W = np.linalg.inv(np.cov(X.T) + S + 1e-6 * np.eye(24)); size = lambda z: np.einsum("ij,jk,ik->i", z - mu, W, z - mu).mean(); op = np.array([size(c[1]) for c in C]) / size(X)
    for i, a in enumerate(pool):   # same worlds; the first q pairs get one unrecorded past change
        o = [p for p in range(K) if p != i and (op[p] > 10 or not guided)] or [p for p in range(K) if p != i]; b = np.stack([change(a[j], o[(j + i) % len(o)]) for j in range(q)]); D.append((np.r_[L(b), C[i][0][q:]], np.r_[L(change(b, i)), C[i][1][q:]]))
    n = 12; T = [(p, i, change(t := worlds(n, w, r), p)) for p in range(K) for i in range(K) if i != p]; x = inputs(n, r, 8, 6); P = feat(x); G = np.full((3, K, K), np.nan)   # tests: chains p then i, past not told; the clean reference (i alone) sits on the diagonal
    T += [(i, i, worlds(n, w, r)) for i in range(K)]; Q = [(L(b), read(change(b, i), x)) for p, i, b in T]
    E = lambda A, i, k: np.sqrt((((P @ (pred(A, Q[k][0]) * sc).reshape(n, 12, 2)) - Q[k][1]) ** 2).mean()); ref = np.sqrt(np.mean([(y - y.mean((0, 1))) ** 2 for _, y in Q]))
    Ec = np.array([[E(fit(*C[i], S, l, kd), i, k) for k, (p, i, _) in enumerate(T)] for kd, l in MODELS]) / ref; dm = [cv(*D[i], S, None) for i in range(K)]; Ed = np.array([E(fit(*D[i], S, dm[i][1], dm[i][0]), i, k) for k, (p, i, _) in enumerate(T)]) / ref
    cm = [cv(*C[i], S, None) for i in range(K)]; Ev = np.array([E(fit(*C[i], S, cm[i][1], cm[i][0]), i, k) for k, (p, i, _) in enumerate(T)]) / ref
    ch = np.array([p != i for p, i, _ in T]); best = np.array([Ec[np.argmin(np.where([[ (k[1] == i and k[0] != i) for k in T]], Ec, 0).sum(1))] [j] for j, (_, i, _) in enumerate(T)])   # clean learner: best model per change on the tests
    for j, (p, i, _) in enumerate(T): G[:, p, i] = Ev[j], best[j], Ed[j]
    return op, G


def cost(m, tests=30, angles=4, per=6, move=.5 if MODE else 1.5, meas=.16 if MODE else .15): return (2 * K * m + 2 * K * max(1, m // 4) + 2 * tests * 2) * (angles * move + angles * per * meas + .5)   # seconds; measured on the prototype in the real modes, guesses otherwise


if __name__ == "__main__":
    w, m, noise = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); R = [once(s, w, m, noise, "guided" in sys.argv) for s in range(int(sys.argv[4]) if len(sys.argv) > 4 else 20)]; op = np.array([r[0] for r in R]); G = np.array([r[1] for r in R]); off = ~np.eye(K, dtype=bool); mo, mc = off & (np.arange(K) < NO)[:, None], off & (np.arange(K) >= NO)[:, None]
    f = lambda k, M: G[:, k][:, M].mean(1); red = 1 - f(2, mo) / f(1, mo); ok = ((op > 10) == (np.arange(K) < NO)).all(1)
    print(f"{MODE} {'guided ' if 'guided' in sys.argv else ''}w {w} pairs {m} noise x{noise}: open pasts clean(cv) {f(0, mo).mean():.3f} clean(best) {f(1, mo).mean():.3f} dirty {f(2, mo).mean():.3f} cut {red.mean():.0%}, >=20% in {np.mean(red >= .2):.0%} of seeds | closed pasts {f(1, mc).mean():.3f} -> {f(2, mc).mean():.3f} | no past {G[:, 1][:, ~off].mean():.3f} -> {G[:, 2][:, ~off].mean():.3f} | opening " + " ".join(f"{a}:{b:.1f}" for a, b in zip(NAMES, np.median(op, 0))) + f" | all six classified {ok.mean():.0%} | {cost(m):.0f}s", flush=True)
    if w == .1 and m == 16 and noise == 1: print("gain, rows = past, columns = next\n", np.round((G[:, 1] - G[:, 2]).mean(0), 3)); print("clean best\n", np.round(G[:, 1].mean(0), 3))
