"""Sanity of the MuJoCo laws: determinism, effect sizes, interacting pairs, speed, agreement with a plain mj_step loop."""
import sys, time, copy, torch, numpy as np, mujoco, world as W
E = W._E; g = torch.Generator().manual_seed(0); t = time.time(); n = 200; p = W.sample_laws(n, g); x = W.points(n, 64, g); none = W.pad([()] * n, 1); f0 = W.law(p, none, x); print(f"{W.ENV}: x {W.DX}, y {W.DY}, {n*64/(time.time()-t):.0f} samples/s")
assert torch.equal(f0, W.law(p, none, x)) and torch.isfinite(f0).all(); print("rms per output", f0.pow(2).mean((0, 1)).sqrt().numpy().round(2), "largest", f0.abs().max().item())
print("effect of each change (rms)", {W.NAMES[i]: round((W.law(p, W.pad([(i,)] * n, 1), x) - f0).pow(2).mean().sqrt().item(), 3) for i in range(W.K)})
I = [(round(W.interacts(i, j, g, 40, 40), 2), W.NAMES[i], W.NAMES[j]) for i in range(W.K) for j in range(W.K)]; print("interacting pairs", sum(a > .01 for a, *_ in I), "of 36; strongest", sorted(I, reverse=True)[:6])
f = lambda w: W.law(p, W.pad([w] * n, 2), x); print("order matters", {(W.NAMES[i], W.NAMES[j]): round((f((i, j)) - f((j, i))).pow(2).mean().sqrt().item(), 3) for i in range(3) for j in range(i)})
m = E.build({k: v[0, 0].double().numpy() for k, v in p.items()}, (1, 1, 1)); d = mujoco.MjData(m); z = (x[0, 0, :-W._E.nu] * E.scale).double().numpy(); d.qpos[E.SKIP:] = z[:E.nq - E.SKIP]; d.qvel[:] = z[E.nq - E.SKIP:]; v0 = d.qvel.copy(); d.ctrl[:] = x[0, 0, -E.nu:].double().numpy()
for _ in range(E.FRAME): mujoco.mj_step(m, d)
print("matches a plain simulation loop to", float(np.abs((d.qvel - v0) / E.ys.numpy() - W.law({k: v[:1] for k, v in p.items()}, torch.tensor([[3, 4, 5]]), x[:1])[0, 0].numpy()).max()))
