"""Function encoder: f(x) ~ sum_k c_k phi_k(x), c by ridge regression. Three ways to represent a change on top of the SAME kind of basis."""
import torch, torch.nn as nn
import world as W


def mlp(i, o, h=128, d=3):
    L = [nn.Linear(i, h), nn.GELU()]
    for _ in range(d - 1): L += [nn.Linear(h, h), nn.GELU()]
    return nn.Sequential(*L, nn.Linear(h, o))


class Gated(nn.Module):
    """Residual blocks with a multiplicative unit: rigid-body laws are products (inverse mass matrix times torque, speed times speed)."""
    def __init__(s, i, o, h, depth=3):
        super().__init__(); s.a = nn.Linear(i, h); s.b = nn.ModuleList(nn.ModuleList([nn.LayerNorm(h), nn.Linear(h, 2 * h), nn.Linear(h, h)]) for _ in range(depth)); s.o = nn.Linear(h, o)

    def forward(s, x):
        z = s.a(x)
        for n, a, c in s.b: u, v = a(n(z)).chunk(2, -1); z = z + c(u * nn.functional.silu(v))
        return s.o(z)


class Basis(nn.Module):
    def __init__(s, d=W.DIM):
        super().__init__(); s.d = d; s.net = Gated(W.DX, W.DY * d, W.HID) if W.NET == "gated" else mlp(W.DX, W.DY * d, W.HID, 3); s.lam = nn.Parameter(torch.tensor(-7.)); s.mean = nn.Parameter(torch.zeros(d))

    def feat(s, x):  # [n, 2m, d]
        return s.net(x).reshape(x.shape[0], -1, s.d) / s.d ** .5 * 2

    def fit(s, F, y):  # ridge around a learned prior mean; F [...,2m,d], y [...,2m]
        A = F.transpose(-1, -2) @ F / F.shape[-2] + s.lam.exp() * torch.eye(s.d, device=F.device)
        r = y - F @ s.mean
        return s.mean + torch.cholesky_solve(F.transpose(-1, -2) @ r[..., None] / F.shape[-2], torch.linalg.cholesky(A))[..., 0]


class Affine(Basis):
    """Theory-driven: every change is one affine map on law space; chains are matrix products."""
    def __init__(s, d=W.DIM):
        super().__init__(d); s.A = nn.Parameter(torch.zeros(W.K, d, d)); s.b = nn.Parameter(torch.zeros(W.K, d))

    def op(s, w, additive=False):
        I = torch.eye(s.d); A, b = I, torch.zeros(s.d)
        for i in w:
            if additive: A, b = A + s.A[i], b + s.b[i]
            else: A, b = A + s.A[i] @ A, b + s.A[i] @ b + s.b[i]
        return A, b

    def single(s, c, i):
        return c + (s.A[i] @ c[..., None])[..., 0] + s.b[i]


class NonlinearOp(Affine):
    """Same, but each change is a residual MLP on coefficients (no affine prior)."""
    def __init__(s, d=W.DIM):
        super().__init__(d); s.ops = nn.ModuleList(mlp(d, d, 128, 2) for _ in range(W.K))

    def single(s, c, i):
        out = torch.stack([o(c) for o in s.ops], 1)
        return c + out[torch.arange(len(c), device=c.device), i]


class PointOp(Basis):
    """Changes act on predictions, not on laws: y' = y + net_i(x, y). It cannot ask what the old law says at another input."""
    def __init__(s, d=W.DIM):
        super().__init__(d); s.ops = nn.ModuleList(mlp(W.DX + W.DY, W.DY, 128, 2) for _ in range(W.K))

    def act(s, x, y, i):
        z = torch.cat([x, y], -1); out = torch.zeros_like(y)
        for k, o in enumerate(s.ops):
            j = (i == k).nonzero()[:, 0]
            if len(j): out[j] = o(z[j])
        return y + out


class MonoLatent(Basis):
    """No explicit program: code = e(c_before, c_after) of the demo world, applied to the target world."""
    def __init__(s, d=W.DIM, code=32):
        super().__init__(d); s.enc = mlp(2 * d, code, 256, 3); s.dec = mlp(d + code, d, 256, 3)

    def transfer(s, cf, cfp, cg):
        return cg + s.dec(torch.cat([cg, s.enc(torch.cat([cf, cfp], -1))], -1))


class ICL(nn.Module):
    """In-context transformer: demo before/after + target before -> target after at query points."""
    def __init__(s, h=96, L=3):
        super().__init__(); s.inp = nn.Linear(W.DX + W.DY, h); s.seg = nn.Parameter(.02 * torch.randn(3, h)); s.q = nn.Linear(W.DX, h)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 2 * h, 0., "gelu", batch_first=True, norm_first=True), L, enable_nested_tensor=False)
        s.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(h, 4, 2 * h, 0., "gelu", batch_first=True, norm_first=True), 2)
        s.out = nn.Linear(h, W.DY)

    def forward(s, sets, xq):
        M = s.enc(torch.cat([s.inp(torch.cat([x, y], -1)) + s.seg[k] for k, (x, y) in enumerate(sets)], 1))
        q = s.q(xq)
        for l in s.dec.layers:  # query points do not see each other
            q = q + l.multihead_attn(l.norm2(q), M, M, need_weights=False)[0]
            q = q + l.linear2(l.activation(l.linear1(l.norm3(q))))
        return s.out(q)
