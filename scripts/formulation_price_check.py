"""Exact check of the price theorems. Laws in R^p, clean laws span V (dimension v); K changes, some closed (map V into V), some open.
A: closed pasts leave the operator unidentified, whatever their number.  B: the minimax price is tau^2 d r / k.
C: k worlds with uniform pasts are worth k m / K worlds with pasts uniform over the m open changes."""
import numpy as np
rng = np.random.default_rng(0); v, r, K, tau = 6, 4, 6, .1; p = v + r; P = np.zeros((p, p)); P[v:, v:] = np.eye(r)   # P: projection off V
S0 = np.zeros((p, p)); S0[:v, :v] = np.eye(v)
def change(dims):   # open directions reached by this change
    T = np.eye(p) + .3 * rng.normal(size=(p, p)); T[v:, :v] = 0
    if dims: T[np.ix_(dims, range(v))] = rng.normal(size=(len(dims), v))
    return T
T = [change([v, v + 1]), change([v + 1, v + 2, v + 3])] + [change([]) for _ in range(K - 2)]; S = [t @ S0 @ t.T for t in T]; Q = [s[v:, v:] for s in S]; m = 2
rank = lambda A: np.linalg.matrix_rank(A, tol=1e-9)
print("A: rank seen with clean worlds", rank(S0), "| plus closed pasts", rank(S0 + sum(S[2:])), "| plus open pasts", rank(S0 + sum(S[:2])))
risk = lambda pi, j, k: tau ** 2 * p * np.trace(Q[j] @ np.linalg.inv(k * sum(a * q for a, q in zip(pi, Q))))
pi = np.ones(K) / K
for _ in range(20000): pi = pi * np.array([np.trace(q @ np.linalg.inv(sum(a * b for a, b in zip(pi, Q)))) for q in Q]); pi /= pi.sum()
k = 100; law = tau ** 2 * p * r / k; worst = lambda z: max(risk(z, j, k) for j in range(K)); rand = [worst(np.r_[a, 1 - a, np.zeros(K - 2)]) for a in rng.uniform(.02, .98, 2000)]
print(f"B: tau^2 d r / k = {law:.5f}; worst past under the optimal design {worst(pi):.5f}; best of 2000 other designs {min(rand):.5f}")
u, o = np.ones(K) / K, np.r_[np.ones(m) / m, np.zeros(K - m)]
print("C: uniform with k / open-uniform with k m / K:", [round(risk(u, j, k) / risk(o, j, k * m / K), 10) for j in range(m)], "| uniform / optimal, worst past:", round(worst(u) / worst(pi), 3), "<= K =", K)
# simulation of B with sampled worlds: known on V, least squares on the new directions
A = rng.normal(size=(p, r)); err = []
for _ in range(3000):
    j = rng.choice(K, size=400, p=pi); f = rng.normal(size=(400, v)); X = np.stack([(T[a][v:, :v] @ b) for a, b in zip(j, f)]); Y = X @ A.T + tau * rng.normal(size=(400, p)); E = np.linalg.lstsq(X, Y, rcond=None)[0].T - A; err.append([np.trace(E @ Q[a] @ E.T) for a in range(2)])
print(f"B simulated, k = 400: {np.mean(err, 0).round(6)}, law {tau ** 2 * p * r / 400:.6f}")
