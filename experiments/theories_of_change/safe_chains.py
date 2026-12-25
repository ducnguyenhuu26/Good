"""Certificate for chains, from clean data only: a chain is SAFE if none of the changes before its last step is open (opening score above 10).
Theory: on safe chains clean data already suffice and dirty worlds add nothing; on the others they must help. Program known, all three networks'
operators on the same tests. usage: safe_chains.py SEED [TESTS]   Writes safe_SEED.json"""
import json, sys
sd, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 400; sys.argv = ["refit.py", sd, "6000", "240", "6", "none"]
from refit import *
O = opening > 10; g = G_(780 + int(sd)); t = test_set(torch.randint(K, (n, 3), generator=g), g); safe = ~(O[t[0][:, 0]] | O[t[0][:, 1]]); D = refit(pasts(O.double() / O.sum(), 240, G_(990 + int(sd)))); R = {}
ci = lambda e: 1.96 * e.std().item() / len(e) ** .5
for name, A in (("trained", trained), ("clean", A0), ("dirty", D)):
    e = score(A, t); R[name] = [e[safe].mean().item(), ci(e[safe]), e[~safe].mean().item(), ci(e[~safe])]
d = score(A0, t) - score(D, t); auc = (score(A0, t)[~safe][:, None] > score(A0, t)[safe][None]).float().mean().item()
R["gain"] = [d[safe].mean().item(), ci(d[safe]), d[~safe].mean().item(), ci(d[~safe])]; print("open:", [names[j] for j in range(K) if O[j]], f"safe {int(safe.sum())}/{n}, AUC of clean error {auc:.2f}")
for k, v in R.items(): print(f"  {k:8s} safe {v[0]:.4f}+-{v[1]:.4f}   not safe {v[2]:.4f}+-{v[3]:.4f}", flush=True)
json.dump(dict(open=[names[j] for j in range(K) if O[j]], n_safe=int(safe.sum()), n=n, auc=auc, **R), open(f"{W.OUT}/safe_{sd}.json", "w"))
