"""Clean-experiment paradox on a real 10-locus yeast landscape; criteria fixed in docs/real_yeast_plan.md.
usage: real_yeast.py null|pair SEED    synthetic landscapes: additive effects only | additive + pairwise interactions
real_yeast.py look|real all|hap|hom|quiet    measured data: coverage and noise only | analysis
run(F, S): F = (1024, d) fitness, nan where missing, row = genotype bits; S = (d, d) covariance of the measurement noise of one entry."""
import glob, itertools, json, os, sys, zipfile
import xml.etree.ElementTree as ET
import numpy as np
L, LAM = 10, (.03, .3, 3., 30., 300.)


def fit(X, Y, S, lam, kind):
    """Y ~ X + a + X B; intercept never shrunk. fixed: B = 0. corrected: X'X minus the noise it contains (noise of X also sits in Y - X)."""
    mx, r = X.mean(0), Y - X; a = r.mean(0); d = X.shape[1]
    if kind == "const": return a, np.zeros((d, d))
    Z = X - mx; n = len(X) if kind == "corrected" else 0; e, U = np.linalg.eigh(Z.T @ Z - n * S)
    B = U @ ((U.T @ (Z.T @ r + n * S)) / (np.maximum(e, 0) + lam)[:, None]); return a - mx @ B, B


pred = lambda m, X: X + m[0] + X @ m[1]
rmse = lambda P, Y: np.sqrt(((P - Y) ** 2).mean(1))


def cv(X, Y, S, kind):
    if kind == "const": return 0., np.nan
    f = np.arange(len(X)) % 4; e = [np.mean([((pred(fit(X[f != k], Y[f != k], S, l, kind), X[f == k]) - Y[f == k]) ** 2).mean() for k in range(4)]) for l in LAM]
    return LAM[int(np.argmin(e))], min(e)


def learn(X, Y, S, kinds=("const", "plain", "corrected")):
    o = {}
    for k in kinds:
        l, e = cv(X, Y, S, k)
        if k == "const": f = np.arange(len(X)) % 4; e = np.mean([((pred(fit(X[f != j], Y[f != j], S, 0, k), X[f == j]) - Y[f == j]) ** 2).mean() for j in range(4)])
        o[k] = (fit(X, Y, S, l, k), e)
    return o


def run(F, S, seed=0):
    sd = np.nanstd(F, 0); F = (F - np.nanmean(F, 0)) / sd; S = S / np.outer(sd, sd); ok = ~np.isnan(F).any(1); rng = np.random.default_rng(seed); rows = []
    for Bk in itertools.combinations(range(L), 5):
        C = [i for i in range(L) if i not in Bk]; b = rng.permutation([sum(1 << l for l, z in zip(Bk, q) if z) for q in itertools.product((0, 1), repeat=5)]); tr, te = b[:24], b[24:]
        cl = F[tr[ok[tr]]]; mu = cl.mean(0); W = np.linalg.pinv(np.cov(cl.T) + S)
        op = {p: np.mean([(v - mu) @ W @ (v - mu) for v in F[(tr | 1 << p)[ok[tr | 1 << p]]]]) / F.shape[1] for p in C}   # opening score: laws after p, seen in clean single-change data
        for i in C:
            P = [p for p in C if p != i]; past = np.array([1 << P[k % 4] for k in range(8)]); g = np.concatenate([tr[8:], tr[:8] | past]); keep = lambda z: z[ok[z] & ok[z | 1 << i]]
            both = ok[tr] & ok[tr | 1 << i] & ok[g[np.r_[16:24, 0:16]]] & ok[g[np.r_[16:24, 0:16]] | 1 << i]; a, q = tr[both], g[np.r_[16:24, 0:16]][both]   # same worlds and same number of pairs on both sides
            if len(a) < 12: continue
            mc, md = learn(F[a], F[a | 1 << i], S), learn(F[q], F[q | 1 << i], S); dk = min(md, key=lambda k: md[k][1]); t0 = keep(te)
            c0 = {k: rmse(pred(mc[k][0], F[t0]), F[t0 | 1 << i]).mean() if len(t0) else np.nan for k in mc}; d0 = rmse(pred(md[dk][0], F[t0]), F[t0 | 1 << i]).mean() if len(t0) else np.nan
            for p in P:
                t = keep(te | 1 << p)
                if len(t): rows.append([p, i, op[p]] + [rmse(pred(mc[k][0], F[t]), F[t | 1 << i]).mean() for k in mc] + [rmse(pred(md[dk][0], F[t]), F[t | 1 << i]).mean()] + list(c0.values()) + [d0])
    R = np.array(rows); loc = np.array([np.nanmean(R[R[:, 0] == p], 0) for p in range(L)]); kb, k0 = 3 + np.argmin(loc[:, 3:6].mean(0)), 7 + np.argmin(loc[:, 7:10].mean(0))   # clean learner: best of three on the tests
    cl, dr = loc[:, kb], loc[:, 6]; g = cl - dr; ci = 2.262 * g.std(ddof=1) / L ** .5; rk = lambda z: np.argsort(np.argsort(z)); rho = np.corrcoef(rk(loc[:, 2]), rk(g))[0, 1]
    pv = np.mean([np.corrcoef(rk(loc[:, 2]), rng.permutation(rk(g)))[0, 1] >= rho for _ in range(5000)]); noise = np.sqrt(2 * np.trace(S) / len(S)); price = loc[:, 10].mean() / loc[:, k0].mean() - 1
    o = dict(clean_kind=["const", "plain", "corrected"][kb - 3], clean=cl.mean(), dirty=dr.mean(), gain=g.mean(), ci=ci, reduction=g.mean() / cl.mean(), rho=rho, p=pv, price=price, noise=noise, opening=loc[:, 2].tolist(), gains=g.tolist(), all_clean=loc[:, 3:6].mean(0).tolist())
    o.update(H1=bool(o["reduction"] >= .1 and g.mean() > ci), H2=bool(rho > 0 and pv < .05), H3=bool(price <= .05), H4=bool(cl.mean() > 1.5 * noise)); return o


def synthetic(kind, seed, d=12, s=.15):
    r = np.random.default_rng(seed); G = np.array([[g >> l & 1 for l in range(L)] for g in range(1 << L)], float); F = G @ (r.normal(size=(L, d)) * np.exp(r.normal(0, .8, (L, 1))))
    if kind == "pair": Q = np.array([[r.normal(size=d) * .5 for _ in range(L)] for _ in range(L)]); F += np.einsum("gi,gj,ijd->gd", G, G, np.triu(np.ones((L, L)), 1)[..., None] * Q)
    F += s * r.normal(size=F.shape); F[r.random(1 << L) < .15] = np.nan; return F, s ** 2 * np.eye(d)


def sheets(path):
    """Minimal .xlsx reader: {sheet name: rows of strings}."""
    n = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"; z = zipfile.ZipFile(path); ss = ["".join(t.text or "" for t in q.iter(n + "t")) for q in ET.fromstring(z.read("xl/sharedStrings.xml"))]
    names = [q.get("name") for q in ET.fromstring(z.read("xl/workbook.xml")).iter(n + "sheet")]
    val = lambda c: ss[int(c.find(n + "v").text)] if c.get("t") == "s" else "".join(c.itertext())
    return {k: [[val(c) for c in r if len(c)] for r in ET.fromstring(z.read(f"xl/worksheets/sheet{j + 1}.xml")).find(n + "sheetData")] for j, k in enumerate(names)}


def real(which="all"):
    T = sheets(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/real_yeast/raw/*S2.xlsx"))[0]); C = [k for k in T if not (which == "quiet" and k[4:] in ("salt", "YPDA")) and k[:4] in {"all": ("hap_", "hom_"), "quiet": ("hap_", "hom_"), "hap": ("hap_",), "hom": ("hom_",)}[which]]
    g = {r[0]: int(r[2].zfill(10), 2) for r in T["passedfilter_well-bc-genotype"] if len(r) == 3 and set(r[2]) <= set("01")}; V = {b: np.full(len(C), np.nan) for b in g}
    for j, c in enumerate(C):
        for r in T[c][1:]:
            if r[0] in V: V[r[0]][j] = float(r[1])
    B = np.array(list(V.values())); G = np.array([g[b] for b in V]); full = ~np.isnan(B).any(1); F = np.full((1024, len(C)), np.nan); R, n, m = [], [], 0
    for h in np.unique(G):
        q = B[(G == h) & full]
        if len(q): F[h] = q.mean(0); n.append(len(q))
        if len(q) > 1: R.append(q - q.mean(0)); m += len(q) - 1
    R = np.concatenate(R); S = R.T @ R / m * np.mean(1 / np.array(n))
    print(f"{which}: {len(G)} lines, {full.sum()} measured in all {len(C)} conditions, {len(n)} genotypes, {sum(k > 1 for k in n)} with replicates"); print("   signal sd / noise sd per condition: " + ", ".join(f"{c} {a:.4f}/{b:.4f}" for c, a, b in zip(C, np.nanstd(F, 0), np.sqrt(np.diag(S)))), flush=True); return F, S


if __name__ == "__main__":
    o = run(*(real(sys.argv[2]) if sys.argv[1] == "real" else synthetic(sys.argv[1], int(sys.argv[2])))) if sys.argv[1] != "look" else sys.exit(real(sys.argv[2]) and None)
    if sys.argv[1] == "real": json.dump(o, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"../../results/real_yeast/{sys.argv[2]}.json"), "w"))
    print(sys.argv[1:], json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if k not in ("opening", "gains")}))
