"""Checks of Theorems F and G on exact affine systems (seconds, CPU).
F: demo y_j = T_P f_j + sigma*noise in k worlds, operators known, program one of two. Bayes risk of predicting T_P f_1 against T_P g in a new world g.
   Claim: sigma^(k r + 2) against sigma^(k r), r = rank of T_P - T_Q.
G: operators fitted by least squares from n single changes, a fraction eps in worlds with one unrecorded past change.
   Claim: one-step risk on fresh worlds <= p0/(1-eps), second-step risk ~ a/eps, in units tau^2 d/n; at eps = 0 the second step never improves."""
import numpy as np
rng = np.random.default_rng(0)
print("F  rank worlds | exponent of prediction (theory) | exponent of transfer (theory)")
sig = np.array([.04, .02, .01, .005]); N = 4_000_000
for r, k in [(1, 1), (1, 2), (2, 1), (3, 1), (1, 3)]:
    A = rng.normal(size=(6, r)) @ np.linalg.qr(rng.normal(size=(6, r)))[0].T; A /= np.linalg.norm(A, 2); s = np.linalg.svd(A)[1][:r]
    # importance sampling: only the r singular coordinates matter; draw them uniformly in a box around the blind set (f uniform on [-1,1]^d)
    pr, tr = [], []
    for sg in sig:
        half = np.minimum(1, 12 * sg / s); z = rng.uniform(-1, 1, (N // (r * k), k, r)) * half; w = np.prod(half) ** k
        q = ((z * s) ** 2).sum(2); S2 = q.sum(1); l = (np.sqrt(S2) * rng.normal(size=len(S2)) / sg + S2 / (2 * sg ** 2)); p = 1 / (1 + np.exp(np.clip(l, -50, 50)))
        v = p * (1 - p); pr.append(w * (v * q[:, 0]).mean()); tr.append(w * v.mean())
    e = lambda a: np.polyfit(np.log(sig), np.log(a), 1)[0]; print(f"   {r}    {k}    | {e(pr):.2f} ({k*r+2}) | {e(tr):.2f} ({k*r})")

print("G  eps | one-step risk (bound p0/(1-eps)) | second-step risk (small-eps law a/eps + const) ; units tau^2 d / n")
d, p0, n, tau = 12, 4, 4000, .1; V = np.linalg.qr(rng.normal(size=(d, p0)))[0]; Q = lambda: np.linalg.qr(rng.normal(size=(d, d)))[0]; T1, T2 = Q(), Q()
new = lambda n: rng.normal(size=(n, p0)) @ V.T
S0 = V @ V.T; S1 = T1 @ S0 @ T1.T   # second moments of fresh laws and of laws after T1
W_ = np.linalg.svd(np.c_[V, T1 @ V])[0][:, :2 * p0]
for eps in (0, .003, .01, .03, .1, .3, .5, .8):
    a = b = 0
    for _ in range(60):
        h = rng.random(n) < eps; f = new(n); f[h] = f[h] @ T1.T; y = f @ T2.T + tau * rng.normal(size=(n, d)); E = np.linalg.pinv(f, rcond=1e-8) @ y - T2.T
        a += np.trace(E.T @ S0 @ E) / 60; b += np.trace(E.T @ S1 @ E) / 60
    u = tau ** 2 * d / n; M = W_.T @ ((1 - eps) * S0 + eps * S1) @ W_
    th = [np.trace(np.linalg.solve(M, W_.T @ S @ W_)) for S in (S0, S1)] if eps else [p0, np.inf]
    print(f"   {eps:5.3f} | {a/u:7.2f}  exact {th[0]:6.2f}  bound {p0/(1-eps):6.2f} | {b/u:10.1f}  exact {th[1]:8.1f}")
