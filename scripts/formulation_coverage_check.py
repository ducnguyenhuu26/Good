"""Theorem 4, exact case: laws form an affine space of dimension D closed under every change. Learn each change from W worlds
(single changes only, minimum-norm fit), then predict chains of length 1/3/8 in new worlds. Relative error; medians over draws."""
import numpy as np


def run(D, W, noise, r):
    k = 4; ops = []
    for _ in range(k):  # random well-conditioned affine changes that do not commute
        Q, _ = np.linalg.qr(r.normal(size=(D, D))); A = np.eye(D) + .5 * (Q - np.eye(D)); ops.append((A, .3 * r.normal(size=D)))
    hat = []
    for A, b in ops:
        X = r.normal(size=(W, D)); Y = X @ A.T + b + noise * r.normal(size=(W, D)); X = X + noise * r.normal(size=X.shape)
        hat.append(np.linalg.lstsq(np.c_[X, np.ones(W)], Y - X, rcond=None)[0])
    out = []
    for L in (1, 3, 8):
        f = r.normal(size=(50, D)); t, p = f.copy(), f.copy()
        for i in r.integers(k, size=L):
            t = t @ ops[i][0].T + ops[i][1]; p = p + np.c_[p, np.ones(50)] @ hat[i]
        out.append(np.linalg.norm(p - t) / np.linalg.norm(t - f))
    return out


if __name__ == "__main__":
    r = np.random.default_rng(0)
    for D in (12, 48):
        for noise in (0., .01):
            print(f"D={D} noise={noise}: worlds -> error at chain length 1 / 3 / 8")
            for W in (D // 2, D - 1, D, D + 1, D + 2, D + 8, 2 * D, 4 * D):
                e = np.median([run(D, W, noise, r) for _ in range(20)], 0); print(f"  W={W:4d} (D+1{W-D-1:+d}): " + " / ".join(f"{x:.2g}" for x in e))
