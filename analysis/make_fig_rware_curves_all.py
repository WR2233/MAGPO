"""RWARE の自前の学習曲線(3 手法 × 3 seed、平均 ±標準偏差)を、タスクごとにまとめて描く。
  A: 1 倍の元タスク(results/train/fault) / B: 密度・地図・agent 数の実験(results/train/density、統一ハイパーパラメータ) / C: 2 倍(x2_rware)と 4 倍の Sable(x4_rware)
凡例の数字は、最後の 10 評価の平均(3 seed の平均)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_curves_all.py [--num 120]"""
import argparse, glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=120); ap.add_argument("--outdir", default="figures/06_rware_scaling"); a = ap.parse_args()
COL = {"magpoold": "#2a78d6", "sable": "#008300", "mappo": "#e67e22"}; LAB = {"magpoold": "MAGPO", "sable": "Sable", "mappo": "MAPPO"}

def info(task):
    """シナリオの yaml から agent 数 N とリクエスト数 q を読む。"""
    t = open(f"mava/configs/env/scenario/{task}.yaml").read()
    return int(re.search(r"num_agents:\s*(\d+)", t)[1]), int(re.search(r"request_queue_size:\s*(\d+)", t)[1])

def tl(task, extra=""):
    n, q = info(task); return f"{task}{extra}  (agent {n}, q={q})"

def load(root, task, m):
    ys = []
    for sd in (1, 2, 3):
        fs = glob.glob(f"results/train/{root}/rware_{m}_{task}_s{sd}/json/**/metrics.json", recursive=True)
        if not fs: continue
        d = json.load(open(fs[0])); seed = next(iter(next(iter(next(iter(next(iter(d.values())).values())).values())).values()))
        ks = sorted((int(k.split("_")[1]), k) for k in seed if k.startswith("step_"))
        ys.append((np.array([seed[k]["step_count"] for _, k in ks]), np.array([np.mean(seed[k]["mean_episode_return"]) for _, k in ks])))
    return ys

def panel(ax, root, task, methods=("magpoold", "sable", "mappo"), ls="-", title=None):
    for m in methods:
        ys = load(root, task, m)
        if not ys: continue
        n = min(len(y) for _, y in ys); x = ys[0][0][:n] / 1e6; Y = np.stack([y[:n] for _, y in ys]); mu, sd = Y.mean(0), Y.std(0)
        ax.fill_between(x, mu - sd, mu + sd, color=COL[m], alpha=.13, lw=0); ax.plot(x, mu, color=COL[m], lw=1.5, ls=ls, label=f"{LAB[m]} {mu[-10:].mean():.1f}")
    ax.set_title(title or task, loc="left", fontsize=10, fontweight="bold"); ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.set_xlabel("環境ステップ(M)", fontsize=8); ax.grid(alpha=.25)

def grid(tasks, root, name, cols, extra=None):
    rows = -(-len(tasks) // cols); fig, axs = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.5 * rows), layout="constrained", squeeze=False)
    for i, t in enumerate(tasks): panel(axs[i // cols, i % cols], root, t, title=tl(t))
    for j in range(len(tasks), rows * cols): axs[j // cols, j % cols].axis("off")
    os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, name); fig.savefig(out, dpi=120); print(out)

grid(["tiny-2ag", "tiny-4ag", "small-4ag", "medium-4ag", "medium-6ag", "large-8ag"], "fault", f"{a.num}_rware_curves_1x_original_tasks.png", 3)
grid(["tiny-4ag-q1", "small-4ag-q2", "medium-2ag-q4", "medium-8ag-q4", "large-4ag-q1", "large-4ag-q4", "large-4ag-q6", "large-4ag-q16"], "density", f"{a.num + 1}_rware_curves_density_experiments.png", 4)
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
for ax, t in zip(axs, ["large-4ag", "large-4ag-hard"]):
    panel(ax, "x2_rware", t, title=tl(t, "(2 倍)"))
    if t == "large-4ag-hard":
        ys = load("x4_rware", t, "sable"); n = min(len(y) for _, y in ys); x = ys[0][0][:n] / 1e6; Y = np.stack([y[:n] for _, y in ys]); ax.plot(x, Y.mean(0), color=COL["sable"], ls="--", lw=1.3, label=f"Sable 4 倍 {Y.mean(0)[-10:].mean():.1f}"); ax.legend(frameon=False, fontsize=8, loc="upper left")
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num + 2}_rware_curves_x2_x4.png"); fig.savefig(out, dpi=120); print(out)
