"""Run the paper's experiments. usage: suite.py plan|train|eval|report [--profile cpu|full] [--only M1_point,M2_arm] [--seeds 0,1]
train skips checkpoints that exist, so it can be stopped and restarted; budgets are in steps, so a sleeping machine is harmless."""
import argparse, concurrent.futures as cf, ctypes, glob, json, os, subprocess, sys, time, yaml
HERE = os.path.dirname(os.path.abspath(__file__)); C = yaml.safe_load(open(f"{HERE}/suite.yaml", encoding="utf-8"))
ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["plan", "train", "eval", "report"]); ap.add_argument("--profile", default="cpu"); ap.add_argument("--only", default=""); ap.add_argument("--seeds", default=""); ap.add_argument("--methods", default="", help="train only these"); ap.add_argument("--evals", default="", help="run only these evaluations")
a = ap.parse_args(); P = C["profiles"][a.profile]; seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else P["seeds"]
unknown = set(filter(None, a.only.split(","))) - set(C["scenarios"]); assert not unknown, f"unknown scenarios {unknown}"
S = {k: v for k, v in C["scenarios"].items() if not a.only or k in a.only.split(",")}


def free_gb():   # memory that can still be committed (Windows); other systems are not checked
    if os.name != "nt": return 1e9
    class M(ctypes.Structure): _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("tp", "ap", "tc", "ac", "tv", "av", "x")]
    m = M(); m.n = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.ac / 2 ** 30


def run(cmd, out, env, tries=6):
    """Wait for memory, run, and try again if it dies: other programs share this machine."""
    for k in range(tries):
        while free_gb() < P["free_gb"]: time.sleep(30)
        with open(out, "w", encoding="utf-8") as o: code = subprocess.run([sys.executable] + cmd, cwd=HERE, env=env, stdout=o, stderr=o).returncode
        if code == 0: return 0
        s = open(out, encoding="utf-8", errors="replace").read(); print("retry", k + 1, os.path.basename(out), s.strip()[-90:], flush=True)
        if not (s.strip() == "" or any(w in s for w in ("not enough memory", "Memory allocation", "MemoryError", "1450", "1455", "Errno 22"))): return code   # a real error: do not repeat it
        time.sleep(60)
    return code


def environment(e): return {**{k: v for k, v in os.environ.items() if not k.startswith("TOC_")}, **{k: str(v) for k, v in {**P.get("env", {}), **e}.items()}, "TOC_ROOT": P.get("root", "../../results"), "TOC_THREADS": str(P["threads"]), "PYTHONIOENCODING": "utf-8"}


def folder(e):   # same rule as world.py
    return os.path.normpath(f"{HERE}/{P.get('root', '../../results')}/toc" + ("_nonaffine" if e.get("TOC_EXTRA") else "") + ("_rollout" if e.get("TOC_TRAJ") else "") + (f"_{e['TOC_ENV']}" if "TOC_ENV" in e else "")
                            + (f"_w{e['TOC_WORLDS']}" if "TOC_WORLDS" in e else "") + (f"_h{e['TOC_H']}" if "TOC_H" in e else "") + (f"_d{e['TOC_D']}" if "TOC_D" in e else "") + (f"_hist{e['TOC_HIST']}" if "TOC_HIST" in e else "") + (f"_dirty{e['TOC_DIRTY']}" if "TOC_DIRTY" in e else ""))


jobs = {}
for s in seeds:
    for v in S.values():
        for m in v["methods"]:
            if not a.methods or m in a.methods.split(","): jobs.setdefault((folder(v["env"]), m, s), {**v["env"], "TOC_STEPS": max(v.get("steps", 0), P["icl_steps" if m.startswith("icl") else "steps"])})
todo = {k: e for k, e in jobs.items() if not os.path.exists(f"{k[0]}/{k[1]}_wide_{k[2]}.pt")}


def train(k):
    d, m, s = k; os.makedirs(d, exist_ok=True); env = environment(todo[k])
    r = run(["train.py", m, str(s), "0", "wide", str(P["threads"])], f"{d}/{m}.{s}.log", env)
    print("done" if r == 0 else "FAILED", os.path.basename(d), m, s, flush=True); return r


def evaluate(j):
    name, ev, s = j; v = S[name]; d = folder(v["env"]); os.makedirs(f"{d}/eval", exist_ok=True); cmd = C["evals"][ev].format(s=s, n=P["worlds"]).split()
    r = run(cmd, f"{d}/eval/{name}.{ev}.{s}.txt", environment(v["env"]))
    print("done" if r == 0 else "FAILED", name, ev, s, flush=True); return r


def pool(fn, items):
    with cf.ThreadPoolExecutor(P["jobs"]) as ex: bad = sum(c != 0 for c in ex.map(fn, items))
    sys.exit(f"{bad} jobs failed; see the logs" if bad else 0)


if a.cmd == "plan":
    for k, v in S.items(): print(f"{k:15s} {v['rq']:58s} missing checkpoints: {sum((folder(v['env']), m, s) in todo for m in v['methods'] for s in seeds)}/{len(v['methods'])*len(seeds)}")
    print(f"profile {a.profile}: {len(jobs)} trainings, {len(todo)} still to run")
elif a.cmd == "train": pool(train, list(todo))
elif a.cmd == "eval": pool(evaluate, list({(folder(v["env"]), e, s): (k, e, s) for k, v in S.items() for e in v["eval"] if not a.evals or e in a.evals.split(",") for s in seeds}.values()))
else:
    for d in dict.fromkeys(folder(v["env"]) for v in S.values()):
        R = [json.load(open(f)) for f in sorted(glob.glob(f"{d}/main_*.json"))]
        if not R: continue
        print(f"\n### {os.path.basename(d)} (seeds {', '.join(str(r['seed']) for r in R)}; {R[0]['worlds']} worlds)\n\n| Method | seeds | 1 | 2 | 3 | program accuracy at 3 |\n|---|---|---|---|---|---|")
        for m in dict.fromkeys(x["method"] for r in R for x in r["rows"]):
            Z = [[x for x in r["rows"] if x["method"] == m] for r in R]; Z = [z for z in Z if z]; e = [sum(z[l]["error"] for z in Z) / len(Z) for l in range(3)]
            print(f"| {m} | {len(Z)} | " + " | ".join(f"{x:.3f}" for x in e) + " | " + (f"{sum(z[2]['accuracy'] for z in Z)/len(Z):.2f}" if "accuracy" in Z[0][2] else "–") + " |")
        for f in sorted(glob.glob(f"{d}/refit_*.json")):   # the clean experiment paradox, pair by pair
            r = json.load(open(f)); n = r["names"]; o = max(range(len(n)), key=lambda j: r["opening"][j]); print(f"\nseed {r['seed']}: top opener {n[o]} (score {r['opening'][o]:.0f}); design of pasts " + ", ".join(f"{n[j]} {x:.2f}" for j, x in enumerate(r["design"]) if x > .01))
            if "pairs_clean" in r: q = sorted(((r["pairs_clean"][a][b] - r["pairs_dirty"][a][b], a, b) for a in range(len(n)) for b in range(len(n))), reverse=True)[:5]; print("largest gains: " + ", ".join(f"{n[a]}->{n[b]} {r['pairs_clean'][a][b]:.3f}->{r['pairs_dirty'][a][b]:.3f}" for _, a, b in q))
            if "chain" in r: print("unknown chain of length 3: " + ", ".join(f"{k} {v[0]:.3f}" for k, v in r["chain"].items()))
