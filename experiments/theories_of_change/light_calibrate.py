"""Constants of the light tunnel (sensor 3, prototype Mk1) from the public recordings lt_malus_v1, lt_interventions_standard_v1. Prints them; writes results/real_light/constants.json"""
import csv, glob, json, os
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/real_light")
def load(name):
    with open(glob.glob(f"{ROOT}/raw/*/*/{name}.csv")[0]) as f: r = csv.DictReader(f); rows = list(r)
    return {k: np.array([float(q[k]) for q in rows]) for k in rows[0] if k != "config"}
def feats(d):
    a = np.deg2rad(2 * (d["pol_1"] - d["pol_2"])); c = np.stack([d[k] / 255 for k in ("red", "green", "blue")], 1)
    return np.concatenate([c, c * np.cos(a)[:, None], c * np.sin(a)[:, None], d["l_31"][:, None] / 255, d["l_32"][:, None] / 255, np.ones((len(a), 1))], 1)
LAB = ["r", "g", "b", "r cos", "g cos", "b cos", "r sin", "g sin", "b sin", "l31", "l32", "1"]; Q = {}
M = [load(f"{c}_{v}") for c in ("white", "red", "green", "blue") for v in (64, 128, 255)]; R = load("uniform_reference"); Rn = [load(f"uniform_{n}") for n in ("pol_1_mid", "pol_1_strong", "pol_2_mid", "pol_2_strong", "l_31_mid", "l_32_mid", "red_strong", "green_strong", "blue_strong")]
for s in ("ir_3", "vis_3"):
    D = M + [R] + Rn; X = np.concatenate([feats(d) for d in D]); y = np.concatenate([d[s] for d in D]); w = 1 / (3 + .01 * y); k = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]; e = y - X @ k; n = np.cumsum([0] + [len(d["red"]) for d in D])
    print(f"\n{s}: " + ", ".join(f"{a} {b:.1f}" for a, b in zip(LAB, k)) + f"\n   max reading {y.max():.0f}; residual sd by level:", end=" ")
    for lo, hi in ((0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2000), (2000, 4000)):
        z = (X @ k >= lo) & (X @ k < hi)
        if z.sum() > 50: print(f"[{lo},{hi}) mean {y[z].mean():.0f} bias {e[z].mean():+.1f} sd {e[z].std():.1f} mad-sd {1.4826 * np.median(abs(e[z] - np.median(e[z]))):.1f};", end=" ")
    b = np.concatenate([X, X[:, :1] * X[:, 1:2], X[:, :3] ** 2, X[:, 9:11] ** 2], 1); k2 = np.linalg.lstsq(b * w[:, None], y * w, rcond=None)[0]; e2 = y - b @ k2; print(f"\n   weighted rms: linear {np.sqrt(((e * w) ** 2).mean()):.2f}, with squares of colours and leds {np.sqrt(((e2 * w) ** 2).mean()):.2f}; curvature of leds {k2[-2:].round(1)}"); Q[s] = dict(zip(LAB, k.tolist()))
    r0 = feats(R) @ k
    for g, v in [(f"t_{s}", "weak"), (f"t_{s}", "mid"), (f"t_{s}", "strong"), (f"diode_{s}", "mid")] + ([(f"diode_{s}", "strong")] if s == "ir_3" else []):
        d = load(f"uniform_{g}_{v}"); p = feats(d) @ k; F = np.stack([p, np.ones_like(p)], 1); q = np.linalg.lstsq(F, d[s], rcond=None)[0]; L = feats(d); src, led = L[:, :9] @ k[:9], L[:, 9:11] @ k[9:11]; u = np.linalg.lstsq(np.stack([src, led, np.ones_like(p)], 1), d[s], rcond=None)[0]
        print(f"   {g} {v}: gain {q[0]:.4f}, offset {q[1]:+.1f}, separately source {u[0]:.4f} led {u[1]:.4f}, residual sd {np.std(d[s] - F @ q):.1f} at level {d[s].mean():.0f}"); Q[s][f"{g}_{v}"] = q.tolist()
dt = np.concatenate([np.diff(d["timestamp"]) for d in M]); mv = np.concatenate([np.maximum(abs(np.diff(d["pol_1"])), abs(np.diff(d["pol_2"]))) for d in M]); ok = dt < 10; F = np.stack([mv, np.ones_like(mv)], 1)[ok]; c = np.linalg.lstsq(F, dt[ok], rcond=None)[0]; z = np.diff(R["timestamp"])
print(f"\ntime per step: malus {c[1]:.2f} s + {c[0] * 90:.2f} s per 90 degrees (residual {np.std(dt[ok] - F @ c):.2f}); reference data median {np.median(z):.2f} s; osr {M[0]['osr_c'][0]}"); Q["time"] = c.tolist(); json.dump(Q, open(f"{ROOT}/constants.json", "w"), indent=1)
print("\nnoise at one brightness (residual of Malus' law, relative to the fitted level; only levels above the median):")
for c in ("white", "red", "green", "blue"):
    for v in (64, 128, 255):
        d = load(f"{c}_{v}"); a = np.deg2rad(2 * (d["pol_1"] - d["pol_2"])); A = np.c_[np.ones(len(a)), np.cos(a), np.sin(a)]; o = []
        for s in ("ir_3", "vis_3"):
            p = A @ np.linalg.lstsq(A, d[s], rcond=None)[0]; e = (d[s] - p) / np.maximum(p, 1); q = p > np.median(p); z = e[q]; p2 = (d[s] - p)[p < np.quantile(p, .15)]; o.append(f"{s} {z.std():.3f} (robust {1.4826 * np.median(abs(z - np.median(z))):.3f}), dark end sd {p2.std():.1f} at {d[s][p < np.quantile(p, .15)].mean():.0f}")
        print(f"   {c}_{v}: " + "; ".join(o))
print("\nled response of sensor 3 (reading minus the colour model), by led setting:")
for l in ("31", "32"):
    d, h = load("uniform_reference"), load(f"uniform_l_{l}_mid"); A = lambda d: np.c_[feats(d)[:, :9], np.ones(len(d["red"]))]; o = []
    for s in ("ir_3", "vis_3"):
        k = np.linalg.lstsq(A(d), d[s], rcond=None)[0]; e = h[s] - A(h) @ k; b = h[f"l_{l}"]; o.append(s + " " + ", ".join(f"{lo}-{lo + 16}: {e[(b >= lo) & (b < lo + 17)].mean():+.0f}+-{e[(b >= lo) & (b < lo + 17)].std() / ((b >= lo) & (b < lo + 17)).sum() ** .5:.0f}" for lo in (171, 188, 205, 222, 239)))
    print(f"   l_{l}: " + "; ".join(o))
