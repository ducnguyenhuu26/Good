"""Real measurement of the clean-experiment paradox on the remote light tunnel (Mk2, sensor 3). Plan and criteria: docs/light_tunnel_plan.md.

usage: light_lab.py rehearse SIZE [SEEDS]                         whole experiment on a fake tunnel: offline, free
       light_lab.py plan SIZE STAGE                               write the measurement plan and estimate its seconds: offline, free
       light_lab.py quote SIZE STAGE --chamber ID --credentials FILE     ask the lab for the price: measures nothing, free
       light_lab.py submit SIZE STAGE --chamber ID --credentials FILE --max-credits N    THE ONLY COMMAND THAT SPENDS CREDITS; refuses above N, or twice
       light_lab.py fetch SIZE STAGE --credentials FILE           download the readings of a finished stage
       light_lab.py report SIZE STAGE                             pilot: go / no-go; clean: opening scores; final: verdict
SIZE: free (4 changes, meant to fit the free credits) or full (6 changes). STAGE, in order: pilot, clean, final (final needs the clean readings: the pasts are chosen from them).
The script never tops up credits. It never prints or stores the credentials."""
import argparse, json, sys
from pathlib import Path
import numpy as np
if __name__ == "__main__": ARGV, sys.argv = sys.argv, [sys.argv[0], "real"]
sys.path.insert(0, str(Path(__file__).parent))
from light_tunnel import MODELS, SRC, TC, TP, U_, cv, feat, fit, pred

ROOT = Path(__file__).resolve().parents[2] / "results/real_light/lab"; NAMES = ["rotate+", "rotate-", "expo_ir", "expo_vis", "diode_ir", "diode_vis"]; SETS = ["pol_2", "t_ir_3", "diode_ir_3", "t_vis_3", "diode_vis_3"]; STAGES = ["pilot", "clean", "final"]; SEED = 20261225
SIZE = {"free": dict(K=4, m=8, q=2, rep=(2, 5), n_open=2, n_closed=1, control=False), "full": dict(K=6, m=16, q=4, rep=(3, 6), n_open=3, n_closed=1, control=True)}
OPEN = 10.   # threshold on the opening score, fixed before any real reading


# ---------------------------------------------------------------- design
def worlds(n, r): return np.c_[np.round(r.normal(0, 2, n), 2), r.choice([3, 2, 1], n), r.choice([2, 1], n), r.choice([3, 2, 1], n), np.full(n, 2)].astype(float)


def change(z, i):
    z = np.array(z, float); z[..., [0, 0, 1, 3, 2, 4][i]] += [35, -50, -1, -1, -1, -1][i]; return z


def inputs(n, r):   # 4 angles of the first polariser, 6 of the 8 on/off colour mixtures at each
    a = np.round(r.uniform(0, 45, (n, 1)), 2) + np.arange(4) * 45 - 90; c = np.argsort(r.random((n, 4, 8)), -1)[..., :6, None] >> np.arange(3) & 1
    return np.concatenate([c.reshape(n, 24, 3), np.repeat(a, 6, 1)[..., None]], -1).astype(float)


def bundle(Z, tag, r):   # laws in random order, so that slow drifts of the lamp cannot imitate a change
    Z = np.array(Z); return dict(Z=Z, X=inputs(len(Z), r), order=r.permutation(len(Z)), tag=np.array(tag))


def pilot(S, r):
    a, b = S["rep"]; w = worlds(a, r); w[:, 1:] = (3, 2, 3, 2); return bundle(np.repeat(w, b, 0), [[k, 0, 0, 0] for k in range(a) for _ in range(b)], r)


def clean(S, r):   # tag = change, pair, 0 before / 1 after, 0
    w = worlds(S["K"] * S["m"], r); return bundle([change(w[i * S["m"] + j], i) if k else w[i * S["m"] + j] for i in range(S["K"]) for j in range(S["m"]) for k in (0, 1)], [[i, j, k, 0] for i in range(S["K"]) for j in range(S["m"]) for k in (0, 1)], r)


def final(S, r, C, op):   # tag = change, past, 0 / 1, arm (1 dirty pairs, 2 control pairs with closed pasts, 3 tests); 'idx' = pair replaced, or test world
    K, o = S["K"], [i for i in range(S["K"]) if op[i] > OPEN]; c = [i for i in range(K) if i not in o]; assert o and c, "every change is open, or none is: this design cannot test the claim, stop here"
    start = {(t[0], t[1]): z for z, t in zip(C["Z"], C["tag"]) if t[2] == 0}; Z, tag, idx = [], [], []
    def add(z, p, i, arm, j):
        b = change(z, p)
        for k in (0, 1): Z.append(change(b, i) if k else b); tag.append([i, p, k, arm]); idx.append(j)
    for arm, pasts in ((1, o), (2, c))[:1 + S["control"]]:
        for i in range(K):
            P = [p for p in pasts if p != i]
            for j in range(S["q"]):
                if P: add(start[i, j], P[(j + i) % len(P)], i, arm, j)
    j = 0
    for p in range(K):
        for i in range(K):
            if i != p:
                for z in worlds(S["n_open"] if p in o else S["n_closed"], r): add(z, p, i, 3, j); j += 1
    return bundle(Z, tag, r) | dict(idx=np.array(idx))


def emit(P, exp, sweep):   # the same instructions go to the real queue and to the fake tunnel
    now = {}
    def put(k, v):
        v = round(float(v), 2) if k.startswith("pol") else int(v)
        if now.get(k) != v: exp.set(k, v); now[k] = v
    for turn, l in enumerate(P["order"]):
        for k, v in zip(SETS, P["Z"][l]): put(k, v)
        for x in P["X"][l][::-1 if turn % 2 else 1]:   # sweep the angle back and forth: less motor travel
            put("pol_1", x[3]); [put(c, 255 * v) for c, v in zip(("red", "green", "blue"), x)]; exp.measure(n=1)
    if sweep:   # sensitivity settings one by one, full light, parallel polarisers
        [put(k, v) for k, v in zip(("red", "green", "blue", "pol_1", *SETS), (255, 255, 255, 0, 0, 3, 2, 3, 2))]
        for k, top in zip(SETS[1:], (3, 2, 3, 2)):
            for v in range(top, -1, -1): put(k, v); exp.measure(n=3)
            put(k, top)


def rows(P, sweep):   # settings every row of the returned table must show
    q = [np.r_[255 * x[:3], x[3], P["Z"][l]] for turn, l in enumerate(P["order"]) for x in P["X"][l][::-1 if turn % 2 else 1]]
    if sweep:
        for k, top in enumerate((3, 2, 3, 2)):
            for v in range(top, -1, -1): t = [255, 255, 255, 0, 0, 3, 2, 3, 2]; t[5 + k] = v; q += [np.array(t, float)] * 3
    return np.array(q)


def collect(P, df, sweep):   # table -> readings in plan order, after checking that the tunnel did what was asked
    want = rows(P, sweep); got = np.stack([np.asarray(df[c], float) for c in ("red", "green", "blue", "pol_1", *SETS)], 1); assert got.shape == want.shape, f"expected {len(want)} rows, got {len(got)}"; bad = np.abs(got - want).max(1) > .02; assert not bad.any(), f"{bad.sum()} rows show other settings than planned, first at row {bad.argmax()}"
    y = np.stack([np.asarray(df[c], float) for c in ("ir_3", "vis_3")], 1); n = P["Z"].shape[0]; Y = np.empty((n, 24, 2))
    for turn, l in enumerate(P["order"]): b = y[24 * turn:24 * turn + 24]; Y[l] = b[::-1] if turn % 2 else b
    return Y, y[24 * n:]


# ---------------------------------------------------------------- analysis
def laws(P, Y, unit):   # least squares per law, and its error covariance from the scatter around the fit
    F = feat(P["X"]); G = np.linalg.inv(np.swapaxes(F, 1, 2) @ F + 1e-6 * np.eye(12)) @ np.swapaxes(F, 1, 2); y = Y / unit; c = G @ y; e = (y - F @ c) * 2 ** .5; return c.reshape(len(y), 24), np.einsum("nfq,nqa,nqb,ngq->nfagb", G, e, e, G).reshape(len(y), 24, 24)   # 2 = 24 readings / (24 - 12)


def basis(S, D):   # units, noise covariance, opening scores: from pilot and clean readings only
    unit = D["clean"][1].max((0, 1)); A, V = laws(*D["clean"], unit); B, W = laws(*D["pilot"], unit); a, b = S["rep"]; g = B.reshape(a, b, 24); rep = ((g - g.mean(1, keepdims=True)) ** 2).sum() / (a * (b - 1)); infl = max(1., rep / np.trace(W.mean(0)))   # repeats also see motor errors, which one fit cannot
    t = D["clean"][0]["tag"]; X = A[t[:, 2] == 0]; sc = X.std(); X = X / sc; N = V[t[:, 2] == 0].mean(0) * infl / sc ** 2; mu = X.mean(0); M = np.linalg.inv(np.cov(X.T) + N + 1e-6 * np.eye(24)); size = lambda z: np.einsum("ij,jk,ik->i", z - mu, M, z - mu).mean()
    Yc = A[t[:, 2] == 1] / sc; op = np.array([size(Yc[t[t[:, 2] == 1][:, 0] == i]) for i in range(S["K"])]) / size(X); return unit, sc, N, op, X, Yc, infl


def verdict(S, D, boots=2000):
    unit, sc, N, op, X, Yc, infl = basis(S, D); P, Y = D["final"]; A = laws(P, Y, unit)[0] / sc; t, idx, F, K, m = P["tag"], P["idx"], feat(P["X"]), S["K"], S["m"]; fits = {}
    for arm in (0, 1, 2)[:2 + S["control"]]:
        for i in range(K):
            a, b = X[i * m:i * m + m].copy(), Yc[i * m:i * m + m].copy()
            for l in np.flatnonzero((t[:, 0] == i) & (t[:, 3] == arm) & (arm > 0)): (b if t[l, 2] else a)[idx[l]] = A[l]
            k = cv(a, b, N, None); fits[arm, i] = fit(a, b, N, k[1], k[0])
            if arm == 0: grid = [fit(a, b, N, l, kd) for kd, l in MODELS]; fits["grid", i] = grid
    T = [(t[l, 1], t[l, 0], l) for l in np.flatnonzero((t[:, 3] == 3) & (t[:, 2] == 0))]; ref = np.sqrt(np.mean([((Y[l + 1] - Y[l + 1].mean(0)) / unit) ** 2 for *_, l in T])); err = lambda f, l: np.sqrt((((F[l + 1] @ (pred(f, A[l:l + 1])[0] * sc).reshape(12, 2)) - Y[l + 1] / unit) ** 2).mean()) / ref
    own = np.array([np.sqrt(((F[l + 1] @ (A[l + 1] * sc).reshape(12, 2) - Y[l + 1] / unit) ** 2).mean() * 2) / ref for *_, l in T])
    isop = np.array([op[p] > OPEN for p, *_ in T]); nx = np.array([i for _, i, _ in T]); E = {a: np.array([err(fits[a, i], l) for _, i, l in T]) for a in (0, 1, 2)[:2 + S["control"]]}; Q = np.array([[err(g, l) for g in fits["grid", i]] for _, i, l in T]); best = np.empty(len(T))
    for i in range(K): s = nx == i; best[s] = Q[s, Q[s & isop].mean(0).argmin()] if (s & isop).any() else Q[s, Q[s].mean(0).argmin()]   # strongest clean learner: tuned on the tests themselves
    cut = lambda k: 1 - E[1][k].mean() / best[k].mean(); o, c = np.flatnonzero(isop), np.flatnonzero(~isop); r = np.random.default_rng(0); bo = np.array([cut(r.choice(o, len(o))) for _ in range(boots)]); f = lambda v, k: float(v[k].mean())
    return dict(opening={NAMES[i]: round(float(op[i]), 1) for i in range(K)}, classified=bool(((op > OPEN) == (np.arange(K) < 2)).all()), noise_factor=round(float(infl), 2), open_clean_cv=f(E[0], o), open_clean_best=f(best, o), open_dirty=f(E[1], o), open_control=f(E[2], o) if S["control"] else None, cut=float(cut(o)), cut95=[float(v) for v in np.quantile(bo, [.025, .975])], closed_clean=f(best, c), closed_dirty=f(E[1], c), noise_floor=float(own.mean()), tests=[len(o), len(c)])


def pilot_check(S, D):
    P, Y, sw = D["pilot"][0], D["pilot"][1], D["sweep"]; unit = Y.max((0, 1)); c, V = laws(P, Y, unit); F = feat(P["X"]); e = Y / unit - F @ c.reshape(-1, 12, 2); r2 = 1 - 2 * (e ** 2).mean((0, 1)) / (Y / unit).var((0, 1)); a, b = S["rep"]; q = c.reshape(-1, 12, 2).mean(0); w = q.reshape(4, 3, 2).sum(0)
    con = np.hypot(w[1], w[2]) / w[0]; g, k, gains = sw.reshape(-1, 3, 2).mean(1), 0, {}
    for s, (nm, n) in enumerate(zip(SETS[1:], (4, 3, 4, 3))): v = g[k:k + n, s // 2]; gains[nm] = [round(float(x), 3) for x in v / v[0]]; k += n
    z = c.reshape(a, b, 24); res = dict(max_ir=float(max(Y[..., 0].max(), sw[:, 0].max())), max_vis=float(max(Y[..., 1].max(), sw[:, 1].max())), fit_r2=[round(float(v), 4) for v in r2], contrast=[round(float(v), 3) for v in con], gains=gains, repeat_sd=round(float(np.sqrt((z - z.mean(1, keepdims=True)).var(1, ddof=1).mean()) / c.std()), 4)); used = [gains[k][1] for k in SETS[1:]]
    res["go"] = bool(min(r2) > .95 and min(con) > .6 and max(used) < .8 and min(res["max_ir"], res["max_vis"]) > 100 and max(res["max_ir"], res["max_vis"]) < 65000); return res


# ---------------------------------------------------------------- fake tunnel, same interface as the lab's client
class Fake:
    def __init__(self, r, noise=1.):   # the rental tunnel is not the calibrated one: sensitivities, leakage, alignment and colour mixing are drawn anew
        self.r, self.nz = r, noise; self.src = SRC * r.uniform(.8, 1.2, SRC.shape); self.tc = np.clip(TC * r.uniform(.6, 1.6, TC.shape), .02, .3); self.unit = U_[:, 0] * r.uniform(.6, 1.2, 2); self.off = r.normal(0, 2); self.mix = r.uniform(.94, 1.0); self.gain = [np.r_[np.cumprod(r.uniform(.45, .6, n))[::-1], 1.] for n in (3, 2, 3, 2)]; self.t0 = r.uniform(0, 6)

    def new_experiment(self, *_): self.log, self.s, self.time, self.at = [], dict(red=0, green=0, blue=0, pol_1=0., pol_2=0., t_ir_3=3, diode_ir_3=2, t_vis_3=3, diode_vis_3=2), 0., {"pol_1": 0., "pol_2": 0.}; return self

    def set(self, k, v):
        if k in self.at: self.time += .05 + abs(v - self.s[k]) / 90; self.at[k] = v + .4 * self.nz * self.r.normal()   # the motor lands a little off, and stays there
        self.s[k] = v

    def measure(self, n=1):
        for _ in range(n):
            self.time += .16; s = self.s; c = np.array([s["red"], s["green"], s["blue"]]) / 255; m = self.tc + (TP - self.tc) * np.cos(np.deg2rad(self.at["pol_1"] - self.at["pol_2"] + self.off)) ** 2; g = np.array([self.gain[0][s["t_ir_3"]] * self.gain[1][s["diode_ir_3"]], self.gain[2][s["t_vis_3"]] * self.gain[3][s["diode_vis_3"]]])
            y = g * (m * self.src * c).sum(1) * self.mix ** max(0, (c > 0).sum() - 1) * (1 + .01 * np.sin(self.time / 300 + self.t0)); y = self.unit * y * (1 + self.nz * .025 * (.7 ** .5 * self.r.normal() + .3 ** .5 * self.r.normal(size=2))) + 3 * self.nz * self.r.normal(size=2); self.log.append(dict(s) | dict(zip(("ir_3", "vis_3"), np.maximum(0, np.round(y)))))

    def table(self): return {k: np.array([d[k] for d in self.log]) for k in self.log[0]}


def make(size, stage, seed, D=None):
    S = SIZE[size]; r = np.random.default_rng([seed, STAGES.index(stage)]); return dict(pilot=pilot, clean=clean)[stage](S, r) if stage != "final" else final(S, r, D["clean"][0], basis(S, D)[3])


def rehearse(size, seed, noise=1.):
    lab, D, sec = Fake(np.random.default_rng([seed, 99]), noise), {}, []
    for stage in STAGES:
        try: P = make(size, stage, seed, D)
        except AssertionError as e: return dict(stopped=str(e), seconds=sec)
        e = lab.new_experiment(); emit(P, e, stage == "pilot"); Y, sw = collect(P, e.table(), stage == "pilot"); D[stage] = (P, Y); sec.append(round(e.time))
        if stage == "pilot":
            D["sweep"] = sw; g = pilot_check(SIZE[size], D)
            if not g["go"]: return dict(stopped="pilot says no-go", pilot=g, seconds=sec)
    return verdict(SIZE[size], D, 300) | dict(seconds=sec)


# ---------------------------------------------------------------- command line
def load(size, stage):
    d = ROOT / size; p = np.load(d / f"{stage}_plan.npz"); y = np.load(d / f"{stage}_readings.npz"); return {k: p[k] for k in p.files}, y["Y"], y["sweep"]


def loaded(size, stages):
    D = {}
    for s in stages:
        P, Y, sw = load(size, s); D[s] = (P, Y)
        if s == "pilot": D["sweep"] = sw
    return D


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("do", choices=["rehearse", "plan", "quote", "submit", "fetch", "report"]); a.add_argument("size", choices=SIZE); a.add_argument("stage", nargs="?", default="20"); a.add_argument("--chamber"); a.add_argument("--credentials"); a.add_argument("--max-credits", type=int); a.add_argument("--noise", type=float, default=1.); a = a.parse_args(ARGV[1:]); d = ROOT / a.size
    if a.do == "rehearse":
        R = [rehearse(a.size, s, a.noise) for s in range(int(a.stage))]; ok = [r for r in R if "cut" in r]; [print("stopped:", r) for r in R if "cut" not in r]; g = lambda k: np.mean([r[k] for r in ok])
        print(f"{a.size}, noise x{a.noise}, {len(ok)}/{len(R)} finished: open pasts, clean best {g('open_clean_best'):.3f} (cv {g('open_clean_cv'):.3f}) dirty {g('open_dirty'):.3f}" + (f" control {g('open_control'):.3f}" if SIZE[a.size]["control"] else "") + f" noise floor {g('noise_floor'):.3f} | cut mean {g('cut'):.0%}, min {min(r['cut'] for r in ok):.0%}, >=20% in {np.mean([r['cut'] >= .2 for r in ok]):.0%}, interval above 0 in {np.mean([r['cut95'][0] > 0 for r in ok]):.0%} | closed pasts {g('closed_clean'):.3f} -> {g('closed_dirty'):.3f} | classified {g('classified'):.0%} | noise factor {g('noise_factor'):.2f} | seconds {np.mean([r['seconds'] for r in ok], 0).round().tolist()} total {np.mean([sum(r['seconds']) for r in ok]):.0f}"); return
    assert a.stage in STAGES, "STAGE must be one of " + ", ".join(STAGES); f, j = d / f"{a.stage}_plan.npz", d / f"{a.stage}_job.json"; job = json.loads(j.read_text()) if j.exists() else {}
    if a.do == "plan":
        assert not job, "this stage was already submitted: its plan must not change"; before = STAGES[:STAGES.index(a.stage)]
        if before: D = loaded(a.size, before); assert pilot_check(SIZE[a.size], D)["go"], "the pilot says no-go"
        P = make(a.size, a.stage, SEED, D if before else None); d.mkdir(parents=True, exist_ok=True); np.savez(f, **P); e = Fake(np.random.default_rng(0)).new_experiment(); emit(P, e, a.stage == "pilot"); print(f"{f}: {len(P['Z'])} laws, {len(e.log)} readings, about {e.time:.0f} s if the rental tunnel is as fast as the prototype. Nothing was sent."); return
    if a.do == "report":
        D = loaded(a.size, STAGES[:STAGES.index(a.stage) + 1]); S = SIZE[a.size]; out = pilot_check(S, D) if a.stage == "pilot" else {NAMES[i]: round(float(v), 1) for i, v in enumerate(basis(S, D)[3])} if a.stage == "clean" else verdict(S, D); (d / f"{a.stage}_report.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); return
    from causalchamber import lab
    assert a.credentials, "give --credentials FILE"; assert f.exists(), "run plan first"; P = dict(np.load(f)); L = lab.login(credentials_file=a.credentials, verbose=False)
    if a.do == "fetch":
        assert job.get("id"), "no finished submission recorded for this stage"; df = L.download_data(job["id"], root=str(d)).dataframe; df.to_csv(d / f"{a.stage}_raw.csv", index=False); Y, sw = collect(P, df, a.stage == "pilot"); np.savez(d / f"{a.stage}_readings.npz", Y=Y, sweep=sw); print(f"saved {len(df)} rows; the settings match the plan"); return
    assert a.chamber, "give --chamber ID"; e = L.new_experiment(chamber_id=a.chamber, config="standard"); emit(P, e, a.stage == "pilot"); price = e.cost(verbose=False); print(f"{a.stage}: at most {price} credits")
    if a.do == "quote": print("Nothing was submitted."); return
    assert not job, f"already submitted or attempted ({j}); check the lab's experiment list before doing anything else"; assert a.max_credits is not None and price <= a.max_credits, f"not submitted: the price is {price}, --max-credits is {a.max_credits}"
    j.write_text(json.dumps(dict(state="attempting", price=price))); i = e.submit(tag=f"{a.size}-{a.stage}"); j.write_text(json.dumps(dict(state="submitted", id=i, price=price))); print("submitted:", i)


if __name__ == "__main__": main()
