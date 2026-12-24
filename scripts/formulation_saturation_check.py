"""Proposition 5: with misfit (covariance C across situations) and noise sigma^2/n, the separation of two theories is
d'(C + sigma^2/n I)^-1 d <= d'C^-1 d. Repeating the same R situations saturates; new situations do not. Simulated Bayes test vs formula."""
import numpy as np
from math import erf, sqrt
g = np.random.default_rng(0); s, sig, delta, T = .1, .3, .1, 40000; Phi = lambda z: .5 * (1 + erf(z / sqrt(2)))
print("situations  repeats  samples  accuracy  predicted  ceiling (infinite repeats)")
for R, n in [(1, 1), (1, 64), (1, 4096), (4, 16), (4, 1024), (16, 4), (16, 256), (64, 1), (64, 64)]:
    d = np.full(R, delta); y = g.normal(0, s, (T, R)) + g.normal(0, sig / n ** .5, (T, R))      # data from theory A (mean 0)
    acc = (((y - d) ** 2).sum(1) > (y ** 2).sum(1)).mean(); S = (d ** 2).sum() / (s ** 2 + sig ** 2 / n)
    print(f"{R:10d} {n:8d} {R*n:8d} {acc:9.3f} {Phi(S**.5/2):10.3f} {Phi((d@d)**.5/s/2):9.3f}")
