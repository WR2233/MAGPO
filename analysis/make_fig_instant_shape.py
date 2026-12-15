"""各瞬間の行動分布の形を、全状態の分布として比べる: 尖度 / 標準偏差(行動の値の単位)/ 実効的な行動数 exp(エントロピー)。
尖度は分散がほぼ 0 の分布では定義できない(0/0)ので、標準偏差が --min-std 未満の状態は「1点に集中」として別に数える。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_instant_shape.py results/action_probs/x1 --task 3x30-50 [--num 55]"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--task", required=True); ap.add_argument("--seed", default="1"); ap.add_argument("--ckpt", default="best")
ap.add_argument("--min-std", type=float, default=0.1); ap.add_argument("--outdir", default="figures/05_coordsum_policy"); ap.add_argument("--num", type=int, default=55)
a = ap.parse_args()
METHODS = [("magpo_student", "MAGPO student", "#257de0", "-"), ("magpo_guider", "MAGPO guider", "#257de0", (0, (4, 2))),
           ("sable", "Sable", "#f47230", "-"), ("mappo", "MAPPO", "#00b894", "-")]
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"

stats = {}
for m, lab, _, _ in METHODS:
    p = np.load(os.path.join(a.dir, f"probs_{a.task}_{m}_s{a.seed}_{a.ckpt}.npz"))["probs"].astype(float)
    p = p.reshape(-1, p.shape[-1]); p /= p.sum(-1, keepdims=True)
    x = np.arange(p.shape[-1]); mu = p @ x
    d = x[None] - mu[:, None]; var = (p * d**2).sum(-1); std = np.sqrt(var)
    spread = std >= a.min_std
    kurt = (p[spread] * d[spread]**4).sum(-1) / var[spread]**2
    eff = np.exp(-(p * np.log(p + 1e-12)).sum(-1))
    stats[m] = (kurt, std, eff, spread.mean())
    print(f"{lab:14s} 1点に集中(std<{a.min_std}) {1 - spread.mean():.2f} | 残りの尖度 中央値 {np.median(kurt) if len(kurt) else float('nan'):7.1f}"
          f" | std 平均 {std.mean():.2f} 90%点 {np.quantile(std, 0.9):.2f} | 実効行動数 平均 {eff.mean():.2f}")

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
panels = [(0, np.logspace(0, 4, 40), "尖度(分散がある状態のみ。対数軸)", True),
          (1, np.logspace(-2, 1.2, 40), "行動の標準偏差(対数軸)", True), (2, np.linspace(1, 6, 40), "実効的な行動数 exp(エントロピー)", False)]
for ax, (i, bins, xlabel, logx) in zip(axs, panels):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for m, lab, c, ls in METHODS:
        v = stats[m][i]
        # 累積分布: 横軸の値以下になる状態の割合。尖度は「分散がある状態」の中の割合
        xs = np.sort(np.clip(v, bins[0], bins[-1])); ax.step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", color=c, ls=ls, lw=1.8, label=lab)
    if logx: ax.set_xscale("log")
    ax.set_xlim(bins[0], bins[-1]); ax.set_ylim(0, 1.02); ax.set_xlabel(xlabel, fontsize=9, color=INK2)
axs[0].set_ylabel("累積割合(状態 × agent)", fontsize=9, color=INK2); axs[2].legend(fontsize=8, frameon=False, loc="lower right")
fig.suptitle(f"CoordSum {a.task}: 各瞬間の行動分布の形(全状態の累積分布)", fontsize=11, color=INK)
os.makedirs(a.outdir, exist_ok=True)
out = os.path.join(a.outdir, f"{a.num}_coordsum_{a.task.replace('-', '_')}_instant_shape.png"); fig.savefig(out, dpi=140); print(out)
