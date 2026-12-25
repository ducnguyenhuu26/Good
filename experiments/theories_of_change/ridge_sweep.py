"""Strongest clean-only learner of the family: noise-corrected ridge with the strength chosen by ORACLE on the chain test itself, against dirty worlds with the strength chosen on single changes.
usage: ridge_sweep.py SEED   (length 3, program known)   Writes sweep_SEED.json"""
import sys
sys.argv = ["denoise.py", sys.argv[1], "432"]
from denoise import *
i, x, y = C; row = {l: score(solve(i, x, y, l), t) for l in (.1, 1., 3., 10., 30., 100., 300.)}; j_, xd, yd = (torch.cat([p[:N - len(q)], q]) for p, q in zip(C, D[0])); rowd = {l: score(solve(j_, xd, yd, l), t) for l in row}
o = min(row, key=lambda l: row[l].mean()); fair = min(E["plain dirty"], E["corrected dirty"], key=lambda e: e.mean()); z = row[o] - fair; ns = ~safe
print("SWEEP", W.OUT, sys.argv[1], "clean by lam: " + " ".join(f"{l:g}:{e.mean():.4f}" for l, e in row.items()) + " | dirty: " + " ".join(f"{l:g}:{e.mean():.4f}" for l, e in rowd.items()))
print(f"SWEEP   oracle clean {row[o].mean():.4f}, dirty {fair.mean():.4f}, gain {z.mean():+.4f}+-{1.96 * z.std() / len(z) ** .5:.4f}; safe {z[safe].mean():+.4f}; not safe {row[o][ns].mean():.3f} -> {fair[ns].mean():.3f} ({z[ns].mean():+.4f}+-{1.96 * z[ns].std() / ns.sum() ** .5:.4f})")
json.dump(dict(clean={l: e.mean().item() for l, e in row.items()}, dirty={l: e.mean().item() for l, e in rowd.items()}, oracle=o, gain=ci(z), safe=ci(z[safe]), notsafe=ci(z[ns]), clean_not=row[o][ns].mean().item(), dirty_not=fair[ns].mean().item()), open(f"{W.OUT}/sweep_{sys.argv[1]}.json", "w"))
