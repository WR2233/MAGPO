"""dump_action_probs.py の npz(3 agent)から、同時確率の図を作る。
  図A: 目標値を固定した (a0, a1) の同時確率(a2 は周辺化)。破線の間が「a2 の選び方しだいで和を合わせられる」範囲
  図B: 和が目標値に一致する確率。実際の同時分布 と、各状態で3人が独立に選んだ場合(周辺確率の畳み込み)を目標値ごとに比較
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_joint_probs.py <npz のディレクトリ> --task 3x30-50 --targets 10 25 40 [--num 36]"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--task", required=True); ap.add_argument("--seed", default="1")
ap.add_argument("--ckpt", default="best"); ap.add_argument("--targets", type=int, nargs="+", required=True)
ap.add_argument("--outdir", default="figures/05_coordsum_policy"); ap.add_argument("--num", type=int, default=36)
a = ap.parse_args()

METHODS = [("magpo_student", "MAGPO student"), ("magpo_guider", "MAGPO guider"), ("sable", "Sable"), ("mappo", "MAPPO")]
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
CMAP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9dc8f7", "#338ced", "#0e3d7e"])
data = {m: np.load(os.path.join(a.dir, f"probs_{a.task}_{m}_s{a.seed}_{a.ckpt}.npz")) for m, _ in METHODS}
tag = a.task.replace("-", "_"); os.makedirs(a.outdir, exist_ok=True)

def clean(ax):
    ax.tick_params(colors=INK2, labelsize=7, length=0)
    for s in ax.spines.values(): s.set_color("#d0d0d0")

A = data["sable"]["joint"].shape[1]
fig, axs = plt.subplots(len(a.targets), 4, figsize=(15, 3.5 * len(a.targets) + 0.8), squeeze=False, layout="constrained")
for j, (m, lab) in enumerate(METHODS):
    J = data[m]["joint"]
    for i, tg in enumerate(a.targets):
        ax = axs[i, j]; clean(ax)
        P = J[tg].sum(-1).astype(float); P /= P.sum()
        im = ax.imshow(P.T, origin="lower", cmap=CMAP, norm=PowerNorm(0.4, 0, 1), interpolation="nearest")
        x = np.arange(A)
        for c in (tg, tg - (A - 1)):
            ax.plot(x, c - x, color=INK2, lw=0.7, ls="--")
        ax.set_xlim(-0.5, A - 0.5); ax.set_ylim(-0.5, A - 0.5)
        hit = sum(J[tg, i0, i1, tg - i0 - i1] for i0 in range(A) for i1 in range(A) if 0 <= tg - i0 - i1 < A) / J[tg].sum()
        ax.set_title((f"{lab}\n" if i == 0 else "") + f"目標値 {tg}(一致 {hit * 100:.0f}%)", fontsize=9, color=INK, loc="left", fontweight="bold")
        if j == 0: ax.set_ylabel("agent 1 の行動", fontsize=8, color=INK2)
        if i == len(a.targets) - 1: ax.set_xlabel("agent 0 の行動", fontsize=8, color=INK2)
fig.colorbar(im, ax=axs, shrink=0.6, label="同時確率(薄い値が見えるように色は非線形)")
fig.suptitle(f"CoordSum {a.task}: agent 0 と 1 の同時確率(seed {a.seed}, {a.ckpt}, 同じ目標値の状態の平均)", fontsize=11, color=INK)
out = os.path.join(a.outdir, f"{a.num}_coordsum_{tag}_joint_prob.png"); fig.savefig(out, dpi=140); print(out)

fig, axs = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True, layout="constrained")
for ax, (m, lab) in zip(axs, METHODS):
    d = data[m]; clean(ax); ax.grid(axis="y", color=GRID, lw=0.8)
    t = d["target"].reshape(-1).astype(int); pr = d["probs"].reshape(len(t), 3, -1); match = d["match"].reshape(-1)
    indep = np.zeros(len(t))
    for k in range(len(t)):
        c = np.convolve(np.convolve(pr[k, 0], pr[k, 1]), pr[k, 2])
        indep[k] = c[t[k]] if t[k] < len(c) else 0.0
    vals = np.unique(t)
    ax.plot(vals, [match[t == v].mean() for v in vals], color="#257de0", lw=2, label="実際(同時分布)")
    ax.plot(vals, [indep[t == v].mean() for v in vals], color="#f47230", lw=1.5, ls="--", label="独立に選んだ場合")
    ax.set_title(f"{lab}\n全体: 実際 {match.mean() * 100:.1f}% / 独立 {indep.mean() * 100:.1f}%", fontsize=9, color=INK, loc="left", fontweight="bold")
    ax.set_xlabel("目標値", fontsize=8, color=INK2); ax.set_ylim(0, 1.05)
    print(f"{lab:14s} 実際 {match.mean():.4f} 独立 {indep.mean():.4f}")
axs[0].set_ylabel("和が目標値に一致する確率", fontsize=8, color=INK2)
axs[0].legend(fontsize=8, frameon=False, loc="lower left")
fig.suptitle(f"CoordSum {a.task}: 同じステップ内の連携の効果(seed {a.seed}, {a.ckpt})", fontsize=11, color=INK)
out = os.path.join(a.outdir, f"{a.num + 1}_coordsum_{tag}_coordination.png"); fig.savefig(out, dpi=140); print(out)
