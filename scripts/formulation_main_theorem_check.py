"""Numerical checks of the main theorem and its companions (docs/theory_theories_of_change.md). Exact linear algebra, a few seconds."""
import itertools, math, numpy as np
rng = np.random.default_rng(0); Phi = np.vectorize(lambda z: .5 * math.erfc(-z / 2 ** .5))


def system(d=10, base=3, closed=6, K=3):
    """Affine maps written as linear maps on (1, c). A `closed`-dimensional affine subspace is invariant, base laws span `base` of its directions."""
    T = []
    for _ in range(K):
        A = rng.normal(size=(d, d)) / d ** .5; A[closed:, :closed] = 0; M = np.eye(d + 1); M[1:, 1:] = A; M[1:, 0] = np.r_[rng.normal(size=closed) / 2, np.zeros(d - closed)]; T.append(M)
    return T, np.r_[np.zeros((1, base)), rng.normal(size=(closed, base)), np.zeros((d - closed, base))]


def run(T, w, F):
    for i in w: F = T[i] @ F
    return F


def draw(S, n): F = S @ rng.normal(size=(S.shape[1], n)); F[0] = 1; return F


def learn(T, S, h, n=300):
    X = np.concatenate([run(T, rng.integers(len(T), size=rng.integers(h + 1)), draw(S, 1)) for _ in range(n)], 1); U, s, _ = np.linalg.svd(X, full_matrices=False); U = U[:, s > 1e-9 * s[0]]
    return U, [t @ U @ U.T for t in T]   # what single changes determine (minimum-norm completion)


print("A. one demo in a random world, unknown program of length 3, transfer to another world: relative error (median, max over 200)")
for h in (0, 1, 2):
    E = []
    for _ in range(200):
        T, S = system(); _, H = learn(T, S, h, 80); w = tuple(rng.integers(3, size=3)); f, g = draw(S, 1), draw(S, 1); W = list(itertools.product(range(3), repeat=3))
        q = min(W, key=lambda v: np.linalg.norm(run(H, v, f) - run(T, w, f))); E.append(np.linalg.norm(run(H, q, g) - run(T, w, g)) / np.linalg.norm(run(T, w, g) - g))
    print(f"   {h} hidden past changes: {np.median(E):.1e} {max(E):.1e}")

print("C. chance that a random demo world hides the difference of two programs up to delta grows like delta^rank")
for rank in (1, 2, 3):
    A = rng.normal(size=(5, rank)) @ rng.normal(size=(rank, 4)); d = np.linalg.norm(rng.uniform(-1, 1, size=(4000000, 4)) @ A.T, axis=1); z = np.linalg.svd(A, compute_uv=False)[rank - 1]; a, b = .15 * z, .3 * z; print(f"   rank {rank}: measured exponent {math.log((d < b).mean() / (d < a).mean()) / math.log(b / a):.2f}")

print("D. two learners with different coordinates give the same interaction table")
T, S = system(); U, H = learn(T, S, 1); G = rng.normal(size=(11, 11)); Gi = np.linalg.inv(G); B = rng.normal(size=(50, 11)); f = draw(S, 20)
tab = lambda T, B, f: np.array([np.linalg.norm(B @ (T[i] @ T[j] - T[j] @ T[i]) @ f) for i in range(3) for j in range(i)])
print("   true", tab(T, B, f).round(6), " learner 1", tab(H, B, f).round(6), " learner 2", tab([G @ t @ Gi for t in H], B @ Gi, G @ f).round(6))

print("E. chance of preferring the wrong program Q over P when the learner's own predictions a, b are imperfect")
for eps in (0, .5, 1.):
    a = rng.normal(size=8); D = .8 * rng.normal(size=8); b = a - D; e = eps * rng.normal(size=8) / 8 ** .5; y = a + e + rng.normal(size=(400000, 8)); sim = (((y - b) ** 2).sum(1) < ((y - a) ** 2).sum(1)).mean(); n = np.linalg.norm(D)
    print(f"   model error {eps}: simulated {sim:.4f}  formula {Phi(-(n / 2 + D @ e / n)):.4f}")
