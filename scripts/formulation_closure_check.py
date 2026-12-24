"""Proposition 6: which histories make single changes enough for chains? Affine operators on R^d, base laws in a small affine subspace.
Operators are recovered by minimum-norm least squares from single changes whose worlds had 0..h unrecorded earlier changes."""
import numpy as np

rng = np.random.default_rng(0); d, K, base, closed, N = 12, 3, 3, 7, 400


def world():
    """Operators that keep a subspace of dimension `closed` invariant; base laws span only `base` of its directions."""
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]; T = []
    for _ in range(K):
        A = rng.normal(size=(d, d)) / d ** .5; A[closed:, :closed] = 0; b = np.r_[rng.normal(size=closed), np.zeros(d - closed)]; T.append((Q @ A @ Q.T, Q @ b))
    return T, Q[:, :closed] @ rng.normal(size=(closed, base))


def run(T, w, f):
    for i in w: f = f @ T[i][0].T + T[i][1]
    return f


def rank(X): s = np.linalg.svd(X - X.mean(0), compute_uv=False); return int((s > 1e-8 * s[0]).sum())


print("history h | dim of the affine span of training laws | relative error of chains of length 1..5")
for h in range(5):
    T, S = world(); f = lambda n: rng.normal(size=(n, base)) @ S.T; X = np.concatenate([run(T, rng.integers(K, size=rng.integers(h + 1)), f(1)) for _ in range(N)])
    Z = np.c_[X, np.ones(N)]; That = []
    for A, b in T: M = np.linalg.pinv(Z, rcond=1e-9) @ (X @ A.T + b); That.append((M[:d].T, M[d]))
    E = []
    for L in range(1, 6):
        g = f(1); W = [rng.integers(K, size=L) for _ in range(50)]; E.append(np.mean([np.linalg.norm(run(That, w, g) - run(T, w, g)) / np.linalg.norm(run(T, w, g)) for w in W]))
    print(h, rank(X), " ".join(f"{e:.1e}" for e in E))
