"""Laws measured with error: is a fixed NUMBER of dirty worlds still enough? Exact linear system, seconds.
Input g + e, e ~ N(0, nu I). Least squares keeps only a = k s / (k s + (n+k) nu) of the operator on an unseen direction of energy s."""
import numpy as np
rng = np.random.default_rng(0); d, p0, q, tau, k, s = 14, 3, 3, .05, 40, 1.
B = np.linalg.qr(rng.normal(size=(d, d)))[0]; V, U = B[:, :p0], B[:, p0:p0 + q]; T = rng.normal(size=(d, d)) / d ** .5
def design(X, lam, it=40):   # weights maximising log det(sum w x x' + lam I): Kiefer-Wolfowitz on the recorded worlds, no labels
    w = np.full(len(X), 1 / len(X))
    for _ in range(it): l = np.einsum("ni,ij,nj->n", X, np.linalg.inv((X * w[:, None]).T @ X + lam * np.eye(d)), X); w = w * l; w /= w.sum()
    return w
def run(n, nu):
    a, b = rng.normal(size=(n + k, p0)) @ V.T, np.r_[np.zeros((n, d)), rng.normal(size=(k, q)) * s ** .5 @ U.T]; g = a + b
    X = g + nu ** .5 * rng.normal(size=g.shape); Y = g @ T.T + tau * rng.normal(size=g.shape); I = np.eye(d)
    def fit(w, c=0.): return np.linalg.solve((X * w[:, None]).T @ X - c * I + 1e-9 * I, (X * w[:, None]).T @ Y).T
    one = np.full(n + k, 1 / (n + k)); w = design(X, 10 * nu)
    out = np.sum((X - X @ V @ V.T) ** 2, 1); top = (out > 2 * (d - p0) * nu).astype(float); top = top if top.sum() > d else one   # oracle V_0, for reference
    rel = lambda A, D: np.sum(((A - T) @ D) ** 2) / np.sum((T @ D) ** 2)
    return [f(A) for A in (fit(one), fit(one, nu), fit(w), fit(top / top.sum())) for f in (lambda A: rel(A, V), lambda A: rel(A, U))] + [w[n:].sum()]
print(f"k={k} dirty worlds; relative squared error of the operator, first step / next step (mean of draws)")
for nu in (.003, .03):
    print(f" nu={nu}\n      n | theory next | least squares  | noise-corrected | design weights | detected dirty (V0 known) | weight on dirty")
    for n in (100, 1000, 10000, 60000):
        r = np.mean([run(n, nu) for _ in range(12 if n < 5000 else 4)], 0); th = ((n + k) * nu / (k * s + (n + k) * nu)) ** 2
        print(f"  {n:5d} |   {th:.3f}     | " + " | ".join(f"{r[2*i]:.4f}/{r[2*i+1]:.3f}  " for i in range(4)) + f" | {r[8]:.2f}")
