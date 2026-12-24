"""Why can more rollout data hurt? Residual of the BEST law in the basis (fitted on 2000 clean points), along a rollout; and the
error under noise models: iid (std .02), iid with larger std, and a correlated misfit  s^2 exp(-|x-x'|^2 / 2l^2). usage: SEED"""
import sys; SD = sys.argv[1]; sys.argv = ["x", SD, "150", "13000", "32"]
from active import *
def corr_post(X, Y, s2, l, e2):
    """Misfit treated as an unknown smooth function shared by nearby inputs."""
    F = m.feat(X).reshape(len(X), -1, 2, d).permute(0, 2, 1, 3); D = torch.cdist(X, X).pow(2); K = (s2 * torch.exp(-D / (2 * l * l)) + e2 * torch.eye(X.shape[1])).double()
    L = torch.linalg.cholesky(K); A = Si.double().expand(len(X), -1, -1).clone(); u = torch.zeros(len(X), d).double()
    for k in (0, 1):
        Fw = torch.linalg.solve_triangular(L, F[:, k].double(), upper=False); r = Y[..., k].double() - F[:, k].double() @ mu.double(); rw = torch.linalg.solve_triangular(L, r[..., None], upper=False)
        A += Fw.transpose(1, 2) @ Fw; u += (Fw.transpose(1, 2) @ rw)[..., 0]
    return mu + torch.linalg.solve(A, u[..., None])[..., 0].float()
if __name__ == "__main__":
    g = torch.Generator().manual_seed(ts); f = W.sample_laws(N, g); none = -torch.ones(N, 1, dtype=torch.long); xp, _, yp = W.observe(f, none, 1000, g); cb = post(m.feat(xp), yp.flatten(1))[0]
    q, _, y = W.observe(f, none, 200, g); y0 = y.pow(2).mean().sqrt(); X, Y = explore(f, none, 256, "random4", g); r = (pred(m, X, cb) - W.law(f, none, X)); print("seed", SD, "best-law residual on independent points", round((pred(m, xp, cb) - yp).pow(2).mean().sqrt().item(), 4))
    for a, b in ((0, 32), (32, 64), (64, 128), (128, 256)): print(f"  steps {a}-{b}: residual rms {r[:, a:b].pow(2).mean().sqrt():.4f}  median {r[:, a:b].pow(2).mean((1,2)).sqrt().median():.4f}  |v| {X[:, a:b, :2].norm(dim=-1).mean():.2f} |q| {X[:, a:b, 2:4].norm(dim=-1).mean():.2f}")
    print("  autocorrelation of residual at lag 1, 4, 16:", [round(((r[:, k:] * r[:, :-k]).mean() / r.pow(2).mean()).item(), 2) for k in (1, 4, 16)])
    E = lambda c: "%.3f" % ((pred(m, q, c) - y).pow(2).mean((1, 2)).sqrt() / y0).mean()
    print("  law error at T=        32     64     128    256")
    def row(nm, fn): print(f"  {nm:28s}", "  ".join(E(fn(X[:, :T], Y[:, :T])) for T in (32, 64, 128, 256)), flush=True)
    row("plain ridge", lambda a, b: fit(m, a, b))
    for s in (.02, .05, .1): row(f"iid noise {s}", lambda a, b: post(m.feat(a) * .02 / s, b.flatten(1) * .02 / s - m.feat(a) @ mu * .02 / s + m.feat(a) @ mu * .02 / s)[0])
    for l in (.3, .6, 1.): row(f"correlated misfit .02, l={l}", lambda a, b: corr_post(a, b, .02 ** 2, l, .01 ** 2))
