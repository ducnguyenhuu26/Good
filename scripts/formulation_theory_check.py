"""Numerical checks for docs/formulation_theories_of_change.md (toy, exact operators, unknown law).

Laws: band-limited functions on the circle (d = 2H+1 unknown coefficients).
Changes: the 24 elements of the dihedral group D12 (rotations by 30 deg, reflection), non-commuting,
isometric on L2(uniform).  Inference: joint least squares over the unknown law for every candidate.
"""
import numpy as np

H = 6
G = [(k, s) for k in range(12) for s in (1, -1)]


def basis(x):
    return np.concatenate([np.ones((len(x), 1))] + [np.sqrt(2) * np.c_[np.cos(j * x), np.sin(j * x)] for j in range(1, H + 1)], 1)


def move(g, x):  # (O_g f)(x) = f(g^-1 x)
    return g[1] * (x - g[0] * np.pi / 6)


GRID = np.linspace(0, 2 * np.pi, 241)[:-1]
OPS = [basis(move(g, GRID)) for g in G]


def law(r, sym=1):
    c = np.zeros(2 * H + 1)
    for j in range(1, H + 1):
        if j % sym == 0:
            c[2 * j - 1:2 * j + 1] = r.normal(size=2)
    return c / np.linalg.norm(c)


def infer(r, c, p, n, m, sg):
    x, z = r.uniform(0, 2 * np.pi, n), r.uniform(0, 2 * np.pi, m)
    y = np.r_[basis(x) @ c, basis(move(G[p], z)) @ c] + r.normal(0, sg, n + m)
    A, rss = basis(x), []
    for g in G:
        X = np.r_[A, basis(move(g, z))]
        rss.append(np.sum((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2))
    return int(np.argmin(rss))


def gap(c, p):
    d = [np.mean((OPS[q] @ c - OPS[p] @ c) ** 2) for q in range(len(G)) if q != p]
    return min(d)


def main():
    r = np.random.default_rng(0)
    print("[1] symmetry decides transfer (low noise; law f has 3-fold symmetry or none)")
    for sym in (1, 2, 3):
        same = tr = 0
        for _ in range(150):
            f, g, p = law(r, sym), law(r), int(r.integers(24))
            q = infer(r, f, p, 100, 100, .02)
            same += np.mean((OPS[q] @ f - OPS[p] @ f) ** 2) < 1e-9
            tr += np.mean((OPS[q] @ g - OPS[p] @ g) ** 2) < 1e-9
        print(f"  symmetry order {sym}: right law in the same world {same/150:.2f}, right law in a new world {tr/150:.2f}, theory {1/sym:.2f}")
    print("[2] same effective size nm/(n+m)=100, very different budgets")
    laws = [(law(r), int(r.integers(24))) for _ in range(400)]
    laws = [(c, p, np.sqrt(100 * gap(c, p) / 12)) for c, p in laws]  # fixes n_eff*gap/sigma^2 = 12
    for n, m in ((200, 200), (125, 500), (500, 125), (110, 1100), (1100, 110)):
        print(f"  n={n:5d} m={m:5d} total={n+m:5d}: accuracy {np.mean([infer(r, c, p, n, m, s) == p for c, p, s in laws]):.3f}")
    print("[3] more after-change data cannot replace before-change data (n=50 fixed)")
    for m in (50, 200, 800, 3200):
        print(f"  m={m:5d} n_eff={50*m/(50+m):5.1f}: accuracy {np.mean([infer(r, c, p, 50, m, s) == p for c, p, s in laws]):.3f}")
    print(f"  both 800, n_eff=400: accuracy {np.mean([infer(r, c, p, 800, 800, s) == p for c, p, s in laws]):.3f}")


if __name__ == "__main__":
    main()
