"""Attempts to refute four conjectures on exact systems.
A (no threshold): under a Gaussian prior T - I ~ rho^2, the best achievable risk at past w is EXACTLY tau^2 D tr(S_w (X'X + tau^2/rho^2 I)^-1).
B (depth): the spans V_0 < V_1 < ... of laws after pasts of length <= h stop growing at some h*; pasts up to h* determine chains of every length, pasts up to h* - 1 do not.
C (record): one new direction, measured with noise nu. Dirty worlds needed: ~ sqrt(N) for the best learner without records, constant with records.
   (First conjecture, ~ N for least squares, was refuted: its error never falls below (nu / (s + nu))^2.)
D (erasure): with noisy laws, least squares and ridge towards the identity on clean data converge to the operator that ERASES every new direction; subtracting the noise covariance restores the identity there, provided lam / sqrt(n) -> infinity and lam / n -> 0."""
import numpy as np
rng = np.random.default_rng(3); tr = np.trace
print("A: Bayes risk, exact / formula")
D, v = 6, 3; S0 = np.diag([1.] * v + [0] * (D - v)); W = rng.normal(size=(D, D)); Sw = W @ S0 @ W.T
for n, k, rho, tau in ((20, 0, .5, .2), (20, 2, .5, .2), (200, 5, 1., .5), (2000, 3, .3, 1.)):
    X = np.zeros((n + k, D)); X[:n, :v] = rng.normal(size=(n, v)); X[n:] = (rng.normal(size=(k, v)) @ W[:, :v].T); lam = tau ** 2 / rho ** 2; G = X.T @ X; A = np.linalg.inv(G + lam * np.eye(D))
    print(f"   clean {n:4d} dirty {k}: {tr(Sw @ (rho ** 2 * lam ** 2 * A @ A + tau ** 2 * A @ G @ A)) / (tau ** 2 * tr(Sw @ A)):.12f}")
print("B: dimension of V_h; then worst change of a chain when all operators are perturbed off V_h, chains up to length 7")
D = 9; N1, N2 = np.zeros((2, D, D))   # change 1 opens 0,1 -> 2,3 ; change 2 opens 2 -> 4 and 3 -> 5; both also act inside
for a in range(6): N1[a, a] = N2[a, a] = 1
N1[2, 0], N1[3, 1], N2[4, 2], N2[5, 3], N2[0, 1], N1[1, 0] = .9, .7, .8, 1.1, .4, .3; N1[6:, 6:] = N2[6:, 6:] = rng.normal(size=(3, 3)); T = [N1, N2]
B = np.eye(D)[:, :2]; P = []
for h in range(5):
    U, s, _ = np.linalg.svd(B); r = (s > 1e-9).sum(); P.append(U[:, :r] @ U[:, :r].T); B = np.hstack([B] + [t @ B for t in T])
print("   dims", [int(round(tr(p))) for p in P])
import itertools
for h, p in enumerate(P[:4]):
    Z = [t + rng.normal(size=(D, D)) @ (np.eye(D) - p) for t in T]; out = []
    for L in range(1, 8):
        g = 0
        for w in itertools.product((0, 1), repeat=L):
            a = b = np.eye(D)[:, :2]
            for i in w: a, b = T[i] @ a, Z[i] @ b
            g = max(g, np.abs(a - b).max())
        out.append(g)
    print(f"   pasts up to length {h}: first wrong chain length", next((L + 1 for L, g in enumerate(out) if g > 1e-9), "none"))
print("C: smallest k reaching squared error 0.25 theta^2 (theta = 1, s = 0.25, nu = 1, tau = 0.5)")
s, nu, tau, R = .25, 1., .5, 300
def err(N, k):
    e = np.zeros(3)
    for _ in range(R):   # sums over clean worlds drawn exactly enough: simulate in full
        b = np.zeros(N); b[:k] = s ** .5 * rng.normal(size=k); x = b + nu ** .5 * rng.normal(size=N); y = b + tau * rng.normal(size=N); xy = x * y
        e += (np.array([xy.sum() / (x * x).sum(), xy.sum() / (k * s), xy[:k].sum() / (x[:k] ** 2).sum() * (s + nu) / s]) - 1) ** 2 / R
    return e
Ns = (1000, 4000, 16000); K_ = []
for N in Ns:
    row = [None] * 3; k = 8
    while None in row and k <= N:
        e = err(N, int(k)); row = [r if r is not None else (int(k) if z < .25 else None) for r, z in zip(row, e)]; k *= 1.25
    K_.append(row); print(f"   N {N:6d}: least squares {row[0]}, moment estimator without records {row[1]}, with records {row[2]}", flush=True)
print("   growth exponents in N:", [round(np.log(K_[-1][c] / K_[0][c]) / np.log(16), 2) if K_[-1][c] else None for c in range(3)], "(conjecture 1, 1/2, 0)")
# lower bound: chi-square between the two mixtures, closed form against integration
eps, th = .05, .3; a, b = 1 / nu + th ** 2 / tau ** 2, 1 / nu - th ** 2 / tau ** 2; f = 2 * ((1 - (s * a) ** 2) ** -.5 - (1 - (s * b) ** 2) ** -.5)
g = np.linspace(-9, 9, 1201); x, y = np.meshgrid(g, g * tau); pdf = lambda S: np.exp(-.5 * (np.linalg.inv(S)[0, 0] * x * x + 2 * np.linalg.inv(S)[0, 1] * x * y + np.linalg.inv(S)[1, 1] * y * y)) / (2 * np.pi * np.linalg.det(S) ** .5)
p0, p, q = pdf(np.diag([nu, tau ** 2])), *(pdf(np.array([[s + nu, t * s], [t * s, t * t * s + tau ** 2]])) for t in (th, -th)); dA = (g[1] - g[0]) ** 2 * tau
print(f"   integral (p+ - p-)^2 / p0: closed form {f:.6f}, numerical {((p - q) ** 2 / p0).sum() * dA:.6f}, bound 12.4 s^2 th^2/(nu tau^2) = {12.4 * s * s * th * th / nu / tau ** 2:.6f}")
print("D: operator learned from n clean worlds, applied to a new direction g: |T_hat g - T g|^2")
D, v = 6, 3; T = np.eye(D) + .4 * rng.normal(size=(D, D)); R = rng.normal(size=(D, D)); Psi = .1 * (R @ R.T / D + np.eye(D)); V = np.zeros((D, D)); V[:v, :v] = np.eye(v); g = Psi @ np.eye(D)[:, 4]; C = np.linalg.cholesky(Psi)
new = g - V @ g; goal = ((T @ new - new) ** 2).sum(); out = {n: [] for n in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6)}   # the part of g orthogonal to V
for n in out:
    for _ in range(3 if n == 10 ** 6 else 20):
        x = rng.normal(size=(n, D)) @ V; y = x @ T.T + .1 * rng.normal(size=(n, D)); X = x + rng.normal(size=(n, D)) @ C.T; G, r_ = X.T @ X, (y - X).T @ X; e_, U = np.linalg.eigh(G - n * Psi); q = [((( np.eye(D) + r_ @ np.linalg.inv(G + np.eye(D))) @ g - T @ g) ** 2).sum()]
        for lam in (.2 * n ** .5, .2 * n ** .75): q.append(((np.eye(D) @ g + (r_ + n * Psi) @ U @ np.diag(1 / (e_.clip(0) + lam)) @ U.T @ g - T @ g) ** 2).sum())
        out[n].append(q)
    m = np.mean(out[n], 0); print(f"   n {n:8d}: ridge {m[0]:.4f} (erased: |T g|^2 = {((T @ g) ** 2).sum():.4f});  corrected, lam ~ sqrt(n) {m[1]:.4f}, lam ~ n^3/4 {m[2]:.4f} (theory |(T - I) g_new|^2 = {goal:.4f})")
