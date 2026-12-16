"""RWARE の 2 倍(約 4000 万ステップ)の学習曲線を、3 手法 × 3 seed(平均 ±標準偏差)でまとめる。
タスク: large-4ag・large-4ag-hard(results/train/x2_rware)、large-8ag-hard(results/train/x2_other)。hard は q = agent 数の半分。
点線の縦線 = 1 倍の終点(2000 万ステップ)。large-4ag-hard には、Sable の 4 倍(results/train/x4_rware)を破線で重ねる。凡例の数字は最後 10 評価の平均。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_curves_x2.py [--num 125]"""
import argparse, glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=125); ap.add_argument("--outdir", default="figures/02_training_x2"); a = ap.parse_args()
COL = {"magpoold": "#2a78d6", "sable": "#008300", "mappo": "#e67e22"}; LAB = {"magpoold": "MAGPO", "sable": "Sable", "mappo": "MAPPO"}
TASKS = [("large-4ag", "x2_rware"), ("large-4ag-hard", "x2_rware"), ("large-8ag-hard", "x2_other")]

def info(task):
    t = open(f"mava/configs/env/scenario/{task}.yaml").read(); return int(re.search(r"num_agents:\s*(\d+)", t)[1]), int(re.search(r"request_queue_size:\s*(\d+)", t)[1])

def load(root, task, m):
    ys = []
    for sd in (1, 2, 3):
        fs = glob.glob(f"results/train/{root}/rware_{m}_{task}_s{sd}/json/**/metrics.json", recursive=True)
        if not fs: continue
        d = json.load(open(fs[0])); seed = next(iter(next(iter(next(iter(next(iter(d.values())).values())).values())).values()))
        ks = sorted((int(k.split("_")[1]), k) for k in seed if k.startswith("step_"))
        ys.append((np.array([seed[k]["step_count"] for _, k in ks]), np.array([np.mean(seed[k]["mean_episode_return"]) for _, k in ks])))
    return ys

fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")
for ax, (task, root) in zip(axs, TASKS):
    for m in ("magpoold", "sable", "mappo"):
        ys = load(root, task, m)
        n = min(len(y) for _, y in ys); x = ys[0][0][:n] / 1e6; Y = np.stack([y[:n] for _, y in ys]); mu, sd = Y.mean(0), Y.std(0)
        ax.fill_between(x, mu - sd, mu + sd, color=COL[m], alpha=.13, lw=0); ax.plot(x, mu, color=COL[m], lw=1.5, label=f"{LAB[m]} 2 倍  {mu[-10:].mean():.1f}")
        print(task, m, f"{len(ys)} seeds  最後10評価の平均 {mu[-10:].mean():.2f}  seed別", [round(float(v), 1) for v in Y[:, -10:].mean(1)])
    if task == "large-4ag-hard":
        ys = load("x4_rware", task, "sable"); n = min(len(y) for _, y in ys); x = ys[0][0][:n] / 1e6; Y = np.stack([y[:n] for _, y in ys]); mu = Y.mean(0)
        ax.plot(x, mu, color=COL["sable"], lw=1.3, ls="--", label=f"Sable 4 倍  {mu[-10:].mean():.1f}")
    ax.axvline(20, color="#888", lw=.9, ls=":"); ax.text(20.5, ax.get_ylim()[1] * .02, "1 倍の終点", fontsize=7.5, color="#666", rotation=90, va="bottom")
    n_ag, q = info(task); ns = len(load(root, task, "sable")); ax.set_title(f"agent {n_ag} / q={q}\n{task}(2 倍、{ns} seed)", loc="left", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left"); ax.grid(alpha=.25); ax.set_xlabel("環境ステップ(M)", fontsize=9)
axs[0].set_ylabel("評価 return")
fig.suptitle("RWARE: 2 倍学習の学習曲線(seed の平均と ±標準偏差。凡例の数字は最後 10 評価の平均)", fontsize=12)
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num}_rware_curves_x2.png"); fig.savefig(out, dpi=120); print(out)
