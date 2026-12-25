"""Price of a random past, on trained networks: k worlds with uniform pasts should be worth k m / K worlds whose pasts are uniform over the m open changes.
Open = opening score above 10, read from clean data. usage: collapse.py SEED [DRAWS]   Writes collapse_SEED.json"""
import json, sys
sd, draws = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3; sys.argv = ["refit.py", sd, "6000", "240", "6", "none"]
from refit import *
O = [j for j in range(K) if opening[j] > 10]; p1, p2 = torch.full((K,), 1 / K).double(), torch.zeros(K).double(); p2[O] = 1 / len(O); g = G_(760 + int(sd)); t = test_set(torch.randint(K, (216, 3), generator=g), g); base = score(A0, t).mean().item(); R = []
print("open:", [names[j] for j in O], f"clean only {base:.3f}", flush=True)
for c in (60, 120, 240, 480):
    e = [torch.stack([score(refit(pasts(p, n, G_(970 + 10 * z + sd_))), t).mean() for z in range(draws)]) for p, n, sd_ in ((p1, c, int(sd)), (p2, round(c * len(O) / K), 5 + int(sd)), (p2, c, 5 + int(sd)))]
    R.append([c] + [x.mean().item() for x in e]); print(f"  uniform {c}: {e[0].mean():.4f}+-{e[0].std():.4f}   open only {round(c * len(O) / K)}: {e[1].mean():.4f}+-{e[1].std():.4f}   open only {c}: {e[2].mean():.4f}", flush=True)
json.dump(dict(open=[names[j] for j in O], clean=base, rows=R), open(f"{W.OUT}/collapse_{sd}.json", "w"))
