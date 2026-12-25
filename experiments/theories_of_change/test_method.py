"""python -m pytest test_method.py  (about 20 s)"""
import importlib.util, itertools, os, subprocess, sys, torch, pytest
import world as W
from method import Theory
from models import Affine, NonlinearOp, PointOp
torch.set_num_threads(2)


@pytest.fixture(autouse=True)
def nograd():
    with torch.no_grad(): yield


def make(cls):
    torch.manual_seed(0); m = cls(8)
    if cls is Affine: m.A.data.normal_(0, .1); m.b.data.normal_(0, .1)
    return m


def test_tree_of_chains_equals_matrix_products():
    m = make(Affine); T = Theory(m, N=300, iters=2); c = torch.randn(3, 8); H = T.images(c)
    for k in (0, 5, 40, 200): A, b = m.op(T.words[k]); assert torch.allclose(H[:, k], c @ A.T + b, atol=1e-5)


@pytest.mark.parametrize("cls", [NonlinearOp, PointOp])
def test_tree_of_chains_equals_step_by_step(cls):
    m = make(cls); T = Theory(m, N=300, iters=2); c = torch.randn(2, 8); x = torch.randn(2, 5, 6); Y = T.preds(x, c)
    for k in (3, 30, 150):
        z, y = c, (m.feat(x) @ c[..., None])[..., 0].reshape(2, 5, 2)
        for i in T.words[k]:
            i = torch.full((2,), i)
            if cls is PointOp: y = m.act(x, y, i)
            else: z = m.single(z, i); y = (m.feat(x) @ z[..., None])[..., 0].reshape(2, 5, 2)
        assert torch.allclose(Y[:, k], y.flatten(1), atol=1e-5)


def test_whitened_score_is_the_gaussian_quadratic_form():
    m = make(Affine); T = Theory(m, N=300, iters=2); F = torch.randn(2, 10, 8).double(); r = torch.randn(2, 10).double(); K = F @ T.D @ F.transpose(1, 2) + T.v * torch.eye(10)
    assert torch.allclose(T.score(F, r) * T.tau, (r[:, None] @ torch.linalg.solve(K, r[..., None]))[:, 0, 0], rtol=1e-5)


def test_suite_and_world_agree_on_folders(monkeypatch):
    import yaml
    seen = []
    for v in yaml.safe_load(open("suite.yaml", encoding="utf-8"))["scenarios"].values():
        if v["env"] in seen: continue
        seen.append(v["env"])
        e = v["env"]; [monkeypatch.delenv(k) for k in list(os.environ) if k.startswith("TOC_")]; [monkeypatch.setenv(k, str(x)) for k, x in e.items()]
        spec = importlib.util.spec_from_file_location("fresh_world", "world.py"); w = importlib.util.module_from_spec(spec); spec.loader.exec_module(w); out = w.OUT   # a fresh copy that reads the variables again
        src = open("suite.py").read(); ns = dict(os=os, HERE=os.getcwd(), P={}); exec(src[src.index("def folder"):src.index("jobs = {}")], ns); assert os.path.abspath(out) == os.path.abspath(ns["folder"](e))


@pytest.mark.parametrize("env", ["swimmer", "cheetah"])
def test_repeating_a_physics_change_is_the_same_map(env):
    """A world whose parameter already equals the changed value must react to the next change exactly like the changed world."""
    code = """
import torch, world as W
g = torch.Generator().manual_seed(0); f = W.sample_laws(4, g); x = W.points(4, 20, g); w = lambda *z: torch.tensor([z] * 4)
k, i, s = {"swimmer": ("fluid", 4, .36), "cheetah": ("damp", 4, 1.)}[W.ENV]; h = {**f, k: f[k] + s}
assert torch.allclose(W.law(f, w(i, i), x), W.law(h, w(i, -1), x), atol=1e-4); assert not torch.allclose(W.law(f, w(i, i), x), W.law(f, w(i, -1), x), atol=1e-3); print("same")"""
    r = subprocess.run([sys.executable, "-c", code], env={**os.environ, "TOC_ENV": env}, capture_output=True, text=True); assert r.stdout.strip().endswith("same"), r.stderr


def test_mujoco_laws_match_a_plain_simulation():
    """Batched law == mj_step loop, commands are rewired in program order, and nothing depends on batching."""
    code = """
import torch, numpy as np, mujoco, world as W
E = W._E; g = torch.Generator().manual_seed(3); p = W.sample_laws(3, g); x = W.points(3, 5, g); w = torch.tensor([[0, 1, 3], [1, 0, 5], [2, 4, -1]]); y = W.law(p, w, x)
for n in range(3):
    prog = [i for i in w[n].tolist() if i >= 0]; m = E.build({k: v[n, 0].double().numpy() for k, v in p.items()}, [prog.count(i) for i in (3, 4, 5)]); d = mujoco.MjData(m)
    for k in range(5):
        a = x[n, k, -E.nu:]
        for i in reversed([i for i in prog if i < 3]): a = E.wire(i, a)
        z = (x[n, k, :-E.nu] * E.scale).double().numpy(); mujoco.mj_resetData(m, d); d.qpos[E.SKIP:] = z[:E.nq - E.SKIP]; d.qvel[:] = z[E.nq - E.SKIP:]; v = d.qvel.copy(); d.ctrl[:] = a.double().numpy()
        for _ in range(E.FRAME): mujoco.mj_step(m, d)
        assert np.abs((d.qvel - v) / E.ys.numpy() - y[n, k].numpy()).max() < 1e-4
"""
    for e in ("swimmer", "cheetah"):
        r = subprocess.run([sys.executable, "-c", code], env={**os.environ, "TOC_ENV": e}, capture_output=True, text=True); assert r.returncode == 0, r.stderr[-800:]


def test_design_weights_keep_rare_directions():
    """Theorem 9: u'(M + L)u >= (u'x_i)^2 / d for every world i and direction u; repeating ordinary worlds does not matter."""
    from train import design
    g = torch.Generator().manual_seed(0); x = torch.randn(400, 8, generator=g).double() * torch.tensor([1.] * 5 + [0.] * 3).double(); x[:4, 5:] = torch.randn(4, 3, generator=g).double(); Z = 1e-3 * torch.eye(8).double()
    w = 2 * design(x, Z, it=3000) - 1 / 400; A = x.T @ (x * w[:, None]) + 10 * Z; U = torch.randn(200, 8, generator=g).double()
    assert ((U @ A * U).sum(1)[:, None] >= (U @ x.T) ** 2 / 8 * .99).all()
    q = torch.ones(400).double(); q[4:] = 1e4; v = 2 * design(x, Z, q, 3000) - q / q.sum(); B = x.T @ (x * v[:, None]) + 10 * Z; assert torch.allclose(A, B, atol=2e-2)
    q = q / q.sum(); C = x.T @ (x * q[:, None]); assert C[5:, 5:].diagonal().max() < 1e-4 < .05 < (B - 10 * Z)[5:, 5:].diagonal().min()


def test_equal_budget_baseline_pairs_the_same_chain():
    """monoN sees exactly N chain worlds, and a demo is always paired with a world that went through the same chain."""
    import world as W
    from train import budget_pairs, budget_words
    g = torch.Generator().manual_seed(0); w = budget_words(1000, 240, g); n = (w >= 0).sum(1); assert (n[:760] == 1).all() and (n[760:] >= 2).all()
    a, b = budget_pairs(1000, 240, 4000, g); assert (w[a] == w[b]).all() and .6 < (a != b).float().mean() < .85 and (a >= 760).float().mean() == .5
