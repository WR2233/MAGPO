"""各瞬間(状態)の行動確率を、平均せずに見る図。dump_action_probs.py の npz を使う。
  図A: 全状態について「一番高い行動の確率」の分布(1.0 に集中 = その瞬間は決めている)
  図B: 目標値を1つ固定し、その目標値が出た状態を1行ずつ並べた確率(行 = 状態。全手法で同じ状態の並び)
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_instant_probs.py results/action_probs/x1 --task 3x10-30 --target 14 [--num 51]"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--task", required=True); ap.add_argument("--target", type=int, required=True)
ap.add_argument("--rows", type=int, default=60); ap.add_argument("--seed", default="1"); ap.add_argument("--ckpt", default="best")
ap.add_argument("--outdir", default="figures/05_coordsum_policy"); ap.add_argument("--num", type=int, default=51)
a = ap.parse_args()
METHODS = [("magpo_student", "MAGPO student"), ("magpo_guider", "MAGPO guider"), ("sable", "Sable"), ("mappo", "MAPPO")]
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
CMAP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9dc8f7", "#338ced", "#0e3d7e"])
data = {m: np.load(os.path.join(a.dir, f"probs_{a.task}_{m}_s{a.seed}_{a.ckpt}.npz")) for m, _ in METHODS}
tag = a.task.replace("-", "_"); os.makedirs(a.outdir, exist_ok=True)
n_agents, A = data["sable"]["probs"].shape[2:]

def clean(ax):
    ax.tick_params(colors=INK2, labelsize=7, length=0)
    for s in ax.spines.values(): s.set_color("#d0d0d0")

fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True, layout="constrained")
bins = np.linspace(0, 1, 21)
print(f"[{a.task}] 全状態の集計")
for ax, (m, lab) in zip(axs, METHODS):
    mx = data[m]["probs"].reshape(-1, n_agents, A).max(-1)  # (状態, agent)
    clean(ax); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.hist(mx.reshape(-1), bins=bins, weights=np.full(mx.size, 100 / mx.size), color="#257de0", rwidth=0.9)
    ax.set_title(f"{lab}\n0.9 以上: {(mx >= 0.9).mean() * 100:.0f}%  / 0.99 以上: {(mx >= 0.99).mean() * 100:.0f}%", fontsize=9, color=INK, loc="left", fontweight="bold")
    ax.set_xlabel("その瞬間の、一番高い行動の確率", fontsize=8, color=INK2)
    print(f"  {lab:14s} agent-状態のうち 最大確率>=0.99: {(mx >= 0.99).mean():.2f}  >=0.9: {(mx >= 0.9).mean():.2f}  <0.6: {(mx < 0.6).mean():.2f}"
          f" | 3人とも>=0.9 の状態: {(mx >= 0.9).all(1).mean():.2f}")
axs[0].set_ylabel("割合(%)", fontsize=8, color=INK2)
fig.suptitle(f"CoordSum {a.task}: 各瞬間の分布はどれだけ1点に集中しているか(全状態 × 全 agent)", fontsize=11, color=INK)
out = os.path.join(a.outdir, f"{a.num}_coordsum_{tag}_instant_max_prob.png"); fig.savefig(out, dpi=140); print(out)

tg = data["sable"]["target"]
assert all(np.array_equal(data[m]["target"], tg) for m, _ in METHODS), "手法間で目標値の列が違う"
idx = np.argwhere(tg == a.target)[: a.rows]  # (時間, env)。全手法で同じ状態
fig, axs = plt.subplots(n_agents, 4, figsize=(15, 2.7 * n_agents + 0.8), squeeze=False, layout="constrained")
for j, (m, lab) in enumerate(METHODS):
    P = data[m]["probs"][idx[:, 0], idx[:, 1]]  # (状態, agent, 行動)
    for i in range(n_agents):
        ax = axs[i, j]; clean(ax)
        im = ax.imshow(P[:, i], aspect="auto", cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
        if i == 0: ax.set_title(lab, fontsize=10, color=INK, loc="left", fontweight="bold")
        if j == 0: ax.set_ylabel(f"agent {i}\n状態(1行 = 1瞬間)", fontsize=8, color=INK2)
        if i == n_agents - 1: ax.set_xlabel("行動", fontsize=8, color=INK2)
fig.colorbar(im, ax=axs, shrink=0.6, label="その瞬間の行動確率")
fig.suptitle(f"CoordSum {a.task}: 目標値 {a.target} が出た {len(idx)} 個の状態の行動確率(平均なし)", fontsize=11, color=INK)
out = os.path.join(a.outdir, f"{a.num + 1}_coordsum_{tag}_instant_target{a.target}.png"); fig.savefig(out, dpi=140); print(out)
