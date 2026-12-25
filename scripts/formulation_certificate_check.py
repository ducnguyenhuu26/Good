"""Exact check of (D) the first-exit dichotomy and (E) the finite-sample ridge-to-identity bound."""
import numpy as np
rng = np.random.default_rng(1); v, p, R = 5, 8, .7; P = np.zeros((p, p)); P[v:, v:] = np.eye(p - v); V = np.eye(p) - P
closed = lambda: np.block([[np.eye(v) + .3 * rng.normal(size=(v, v)), .3 * rng.normal(size=(v, p - v))], [np.zeros((p - v, v)), np.eye(p - v) + .3 * rng.normal(size=(p - v, p - v))]])
C1, C2, O = closed(), closed(), np.eye(p) + .3 * rng.normal(size=(p, p)); T = dict(a=C1, b=C2, o=O); f = np.zeros((p, 20000)); f[:v] = rng.normal(size=(v, 20000))
def run(ops, word):
    x = f
    for c in word: x = ops[c] @ x
    return x
print("D: two worlds that agree on every clean law; gap = min over learners of the worse squared error, bound = R^2 E dist^2 at the first exit")
for word in ("ab", "abo", "aoa", "ob", "oo", "abob"):
    j = next((n for n in range(1, len(word)) if np.abs(P @ run(T, word[:n])).max() > 1e-9), None)
    if j is None:   # safe: perturb every operator off V at random, nothing changes
        W = {c: T[c] + rng.normal(size=(p, p)) @ P for c in T}; print(f"  {word:5s} safe   change after perturbing all operators off V: {np.abs(run(W, word) - run(T, word)).max():.1e}"); continue
    U = np.linalg.qr(rng.normal(size=(p, p)))[0]; c = word[j]; hi, lo = ({**T, c: T[c] @ V + s * R * U @ P} for s in (1, -1)); g = run(T, word[:j])
    print(f"  {word:5s} exits before step {j + 1}: gap {((run(hi, word[:j + 1]) - run(lo, word[:j + 1])) ** 2).sum(0).mean() / 4:.4f}  bound {R ** 2 * ((P @ g) ** 2).sum(0).mean():.4f}")
print("E: risk / bound, bound = (lam |T-I|^2 + tau^2 d) tr(S_w (X'X + lam I)^-1)")
D = O - np.eye(p); nD, tau = np.linalg.norm(D, 2) ** 2, .2; r = []
for n, k in ((50, 0), (50, 5), (200, 20), (2000, 20), (2000, 200)):
    x = np.zeros((n + k, p)); x[:n, :v] = rng.normal(size=(n, v)); z = np.zeros((k, p)); z[:, :v] = rng.normal(size=(k, v)); x[n:] = z @ C1.T @ O.T; S = O @ C1 @ V @ C1.T @ O.T
    for lam in (.1, tau ** 2 * p / nD, 10.):
        A = np.linalg.inv(x.T @ x + lam * np.eye(p)); bias = lam ** 2 * np.trace(D @ A @ S @ A @ D.T); var = tau ** 2 * p * np.trace(S @ A @ x.T @ x @ A); b = (lam * nD + tau ** 2 * p) * np.trace(S @ A)
        sim = np.mean([np.trace(E @ S @ E.T) for E in ((np.eye(p) + ((x @ D.T + tau * rng.normal(size=x.shape)).T @ x @ A)) - O for _ in range(400))]); r.append((bias + var) / b)
        print(f"  clean {n:4d} dirty {k:3d} lam {lam:6.3f}: formula {bias + var:.4f} simulated {sim:.4f} bound {b:.4f}")
print("  largest risk / bound:", round(max(r), 3))
