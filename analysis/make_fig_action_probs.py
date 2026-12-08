"""dump_action_probs.py の npz を図にする。
  図A: 時間 × 行動 のヒートマップ(1エピソード。列=手法、行=agent、最上段は目標値)
  図B: 目標値 × 行動 のヒートマップ(全エピソード・全ステップの平均。列=手法、行=agent)
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_action_probs.py <npz のディレクトリ> --task 3x10-30 [--num 26]"""
import argparse, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--task", required=True); ap.add_argument("--seed", default="1")
ap.add_argument("--ckpt", default="best"); ap.add_argument("--env-index", type=int, default=0)
ap.add_argument("--steps", type=int, default=50, help="図A で描くステップ数")
ap.add_argument("--outdir", default="figures/05_coordsum_policy"); ap.add_argument("--num", type=int, default=26)
a = ap.parse_args()

METHODS = [("magpo_student", "MAGPO student"), ("magpo_guider", "MAGPO guider"), ("sable", "Sable"), ("mappo", "MAPPO")]
INK, INK2 = "#1a1a1a", "#6b6b6b"
CMAP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9dc8f7", "#338ced", "#0e3d7e"])  # 1色相の連続量
data = {}
for m, _ in METHODS:
    f = os.path.join(a.dir, f"probs_{a.task}_{m}_s{a.seed}_{a.ckpt}.npz")
    if os.path.exists(f):
        data[m] = np.load(f)
if not data:
    raise SystemExit("npz が無い")
methods = [(m, l) for m, l in METHODS if m in data]
n_agents, n_act = data[methods[0][0]]["probs"].shape[2:]
tag = a.task.replace("-", "_")
os.makedirs(a.outdir, exist_ok=True)

def clean(ax):
    ax.tick_params(colors=INK2, labelsize=7, length=0)
    for s in ax.spines.values(): s.set_color("#d0d0d0")

# 図A
T = min(a.steps, data[methods[0][0]]["probs"].shape[0]); e = a.env_index
fig, axs = plt.subplots(n_agents + 1, len(methods), figsize=(4.6 * len(methods), 1.5 * (n_agents + 1) + 0.8), squeeze=False,
                        sharex=True, gridspec_kw={"height_ratios": [0.8] + [1] * n_agents}, layout="constrained")
for j, (m, lab) in enumerate(methods):
    d = data[m]; t = np.arange(T)
    ax = axs[0, j]; clean(ax)
    ax.step(t, d["target"][:T, e], where="mid", color=INK, lw=1.2, label="目標値")
    ax.step(t, d["action"][:T, e].sum(-1), where="mid", color="#f47230", lw=1, ls="--", label="実際の行動の和")
    ax.set_title(f"{lab}(return {d['reward'][:, e].sum():.0f})", fontsize=10, color=INK, loc="left", fontweight="bold")
    if j == 0: ax.set_ylabel("目標 / 和", fontsize=8, color=INK2); ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper left")
    for i in range(n_agents):
        ax = axs[i + 1, j]; clean(ax)
        im = ax.imshow(d["probs"][:T, e, i].T, origin="lower", aspect="auto", cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
        if j == 0: ax.set_ylabel(f"agent {i}\n行動", fontsize=8, color=INK2)
        if i == n_agents - 1: ax.set_xlabel("時間ステップ", fontsize=8, color=INK2)
fig.colorbar(im, ax=axs[1:, :], shrink=0.8, label="行動確率")
fig.suptitle(f"CoordSum {a.task}: 行動確率の時間変化(seed {a.seed}, {a.ckpt}, 1エピソードの先頭 {T} ステップ)", fontsize=11, color=INK)
outA = os.path.join(a.outdir, f"{a.num}_coordsum_{tag}_action_prob_time.png"); fig.savefig(outA, dpi=130); print(outA)

# 図B
fig, axs = plt.subplots(n_agents, len(methods), figsize=(3.4 * len(methods), 2.7 * n_agents + 0.8), squeeze=False, layout="constrained")
for j, (m, lab) in enumerate(methods):
    d = data[m]
    tg = d["target"].reshape(-1); pr = d["probs"].reshape(-1, n_agents, n_act)
    vals = np.unique(tg)
    P = np.stack([pr[tg == v].mean(0) for v in vals])  # (目標値, agent, 行動)
    for i in range(n_agents):
        ax = axs[i, j]; clean(ax)
        im = ax.imshow(P[:, i].T, origin="lower", aspect="auto", cmap=CMAP, vmin=0, vmax=1, interpolation="nearest",
                       extent=(vals[0] - 0.5, vals[-1] + 0.5, -0.5, n_act - 0.5))
        if i == 0: ax.set_title(lab, fontsize=10, color=INK, loc="left", fontweight="bold")
        if j == 0: ax.set_ylabel(f"agent {i}\n行動", fontsize=8, color=INK2)
        if i == n_agents - 1: ax.set_xlabel("目標値", fontsize=8, color=INK2)
fig.colorbar(im, ax=axs, shrink=0.7, label="行動確率(平均)")
fig.suptitle(f"CoordSum {a.task}: 目標値ごとの行動確率(seed {a.seed}, {a.ckpt}, 全エピソード平均)", fontsize=11, color=INK)
outB = os.path.join(a.outdir, f"{a.num + 1}_coordsum_{tag}_action_prob_by_target.png"); fig.savefig(outB, dpi=140); print(outB)
