"""Checks of the 'clean experiment paradox' theorems on exact linear systems (CPU, about a minute). Risks in units tau^2 d / n unless said otherwise."""
import itertools, numpy as np
rng = np.random.default_rng(1); d, p0, K, tau = 14, 3, 3, .05
Q = lambda: np.linalg.qr(rng.normal(size=(d, d)))[0]
# K changes that keep a p-dimensional space invariant, so that closure is reached: block-diagonal in a random basis
B = Q(); p = 8
def op(): X = np.zeros((d, d)); X[:p, :p] = rng.normal(size=(p, p)) * .35 + .5 * np.eye(p); X[p:, p:] = rng.normal(size=(d - p, d - p)) * .3; return B @ X @ B.T
T = [op() for _ in range(K)]; V = B[:, :p] @ np.linalg.qr(rng.normal(size=(p, p0)))[0]
words = [w for l in range(3) for w in itertools.product(range(K), repeat=l)]
def comp(w):
    A = np.eye(d)
    for i in w: A = T[i] @ A
    return A
S = {w: comp(w) @ V @ V.T @ comp(w).T for w in words}; pinv = lambda M: np.linalg.pinv(M, rcond=1e-9)
rank = lambda M: np.linalg.matrix_rank(M, tol=1e-9); r = lambda w, pi: np.trace(S[w] @ pinv(sum(q * S[u] for u, q in pi.items())))
print("1  conservation law: sum_w pi_w r_w = p for ANY design")
for t in range(3): x = rng.dirichlet(np.ones(len(words))); pi = dict(zip(words, x)); print(f"   random design {t}: {sum(pi[w]*r(w, pi) for w in words):.6f}  (p = {rank(sum(S.values()))}),  worst past {max(r(w, pi) for w in words):.2f}")
pi = {w: 1 / len(words) for w in words}
for _ in range(1500): R = {w: r(w, pi) for w in words}; pi = {w: pi[w] * R[w] / p for w in words}; pi = {w: v for w, v in pi.items() if v > 0}; 
R = {w: r(w, pi) for w in words}; print(f"   optimal design (Kiefer-Wolfowitz): worst past {max(R.values()):.4f} = p;  fresh worlds {R[()]:.2f}, p0 = {p0}; pasts used {sum(v > 1e-3 for v in pi.values())} of {len(words)}; weight of clean worlds {pi[()]:.3f}")

print("2  k dirty worlds + infinitely many clean ones: second-step risk in units tau^2 d, against q/(k-q-1)")
V1 = T[0] @ V; q = rank(np.c_[V, V1]) - p0; P = np.eye(d) - V @ V.T
for k in (q - 1, q, q + 2, q + 4, 2 * q + 4, 6 * q, 20 * q):
    if k < q: print(f"   k={k:3d} (q={q}): directions never seen: {q-k} -> no bound"); continue
    e = []
    for _ in range(8000 if k < 30 else 1500):
        X = rng.normal(size=(k, p0)) @ V1.T @ P; e.append(np.trace(S[(0,)] @ P @ pinv(X.T @ X) @ P))
    print(f"   k={k:3d} | mean {np.mean(e):9.3f}  median {np.median(e):7.3f} | theory {q/(k-q-1) if k>q+1 else np.inf:.3f}")

print("3  risk of a chain without repeats, leading order: (tau^2/n) sum_j |T_after j Pi|_F^2 r_{past j}, Pi = projection on the span seen in training;   measured / predicted")
n = 3000; Pi = B[:, :p] @ B[:, :p].T; pi = {w: 1 / len(words) for w in words}; Mi = pinv(sum(v * S[w] for w, v in pi.items())); cw = {w: comp(w) for w in words}
for prog in [(0,), (0, 1), (1, 2), (2, 0, 1), (0, 1, 2)]:
    th = 0
    for j in range(len(prog)):
        A = np.eye(d)
        for i in prog[j + 1:]: A = T[i] @ Pi @ A
        th += np.linalg.norm(A) ** 2 * np.trace(S[prog[:j]] @ Mi) * tau ** 2 / n
    m = []
    for _ in range(60):
        E = []
        for i in range(K):
            c = rng.multinomial(n, list(pi.values())); X = np.concatenate([rng.normal(size=(a, p0)) @ (cw[w] @ V).T for a, w in zip(c, pi)]); Y = X @ T[i].T + tau * rng.normal(size=X.shape); E.append((pinv(X.T @ X) @ X.T @ Y).T)
        A, H = V, V
        for i in prog: A, H = T[i] @ A, E[i] @ H
        m.append(np.sum((A - H) ** 2))
    print(f"   {prog}: {np.mean(m)/th:.3f} +- {np.std(m)/th/60**.5:.3f}")

print("4  any model class, misspecified: price on clean worlds <= eps/(1-eps) * gap")
V = B[:, :p] @ np.linalg.qr(rng.normal(size=(p, 6)))[0]; N = 20000   # base family large enough to overlap with its image
f0 = rng.normal(size=(N, 6)) @ V.T; f1 = f0 @ T[0].T; tr = lambda f: np.tanh(1.2 * f) @ T[1].T; L = lambda A, f: np.mean(np.sum((f @ A.T - tr(f)) ** 2, 1))
ls = lambda a, b: (pinv(a / N * f0.T @ f0 + b / N * f1.T @ f1) @ (a / N * f0.T @ tr(f0) + b / N * f1.T @ tr(f1))).T
A0, A1 = ls(1, 0), ls(0, 1); lim = ls(1, 1e-7)   # best on dirty worlds among the best on clean worlds
for eps in (.01, .05, .2, .5): A = ls(1 - eps, eps); print(f"   eps {eps:.2f}: price {L(A,f0)-L(A0,f0):.5f} <= {eps/(1-eps)*(L(lim,f1)-L(A1,f1)):.5f} | next step: clean {L(A0,f1):.3f}, this {L(A,f1):.3f}, best possible {L(A1,f1):.3f}")
