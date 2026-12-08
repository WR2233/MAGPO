"""dump_conditional_probs.py の npz から条件付き確率の図を作る。ファイル名: cond_<task>_<label>_<method>_s<seed>.npz
  図A: 状態を1つずつ。横軸 = 差し替えた a0、縦軸 = a2 の確率。破線が帳尻の合う値(右下がり)。横一直線の帯なら見ていない
  図B: 全状態を「実際の行動からのずれ」で重ねた平均。a2 が帳尻合わせをするなら破線(傾き -1)に乗る
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_conditional.py results_conditional --task 3x30-50 [--num 57]"""
import argparse, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--task", required=True); ap.add_argument("--seed", default="1")
ap.add_argument("--outdir", default="figures/05_coordsum_policy"); ap.add_argument("--num", type=int, default=57)
a = ap.parse_args()
INK, INK2 = "#1a1a1a", "#6b6b6b"
CMAP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9dc8f7", "#338ced", "#0e3d7e"])
NAME = {"sable": "Sable", "magpo_guider": "MAGPO guider", "shuffle": "シャッフルあり", "noshuffle": "シャッフル無し"}
rows = []
for method in ("sable", "magpo_guider"):
    for label in ("shuffle", "noshuffle"):
        f = os.path.join(a.dir, f"cond_{a.task}_{label}_{method}_s{a.seed}.npz")
        if os.path.exists(f):
            rows.append((f"{NAME[method]}\n{NAME[label]}", np.load(f)))
if not rows:
    raise SystemExit("npz が無い")
tag = a.task.replace("-", "_"); os.makedirs(a.outdir, exist_ok=True)

def clean(ax):
    ax.tick_params(colors=INK2, labelsize=7, length=0)
    for s in ax.spines.values(): s.set_color("#d0d0d0")

# 図A: 帳尻が可能な状態から、全行で同じ番号の 5 状態
d0 = rows[0][1]; A = d0["p2_a0"].shape[-1]
need = d0["target"] - d0["action"][:, 0] - d0["action"][:, 1]
cand = np.where((need >= 3) & (need <= A - 4) & (d0["target"] >= 10))[0]
pick = cand[np.linspace(0, len(cand) - 1, 5).astype(int)]
fig, axs = plt.subplots(len(rows), 5, figsize=(15, 2.9 * len(rows) + 0.8), squeeze=False, layout="constrained")
for i, (lab, d) in enumerate(rows):
    for j, s in enumerate(pick):
        ax = axs[i, j]; clean(ax)
        im = ax.imshow(d["p2_a0"][s].T, origin="lower", cmap=CMAP, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
        t, a1 = int(d["target"][s]), int(d["action"][s, 1])
        x = np.arange(A); y = t - x - a1; ok = (y >= 0) & (y < A)
        ax.plot(x[ok], y[ok], color="#f47230", lw=1, ls="--")
        ax.set_title(f"目標値 {t}、a1 = {a1}", fontsize=8, color=INK, loc="left")
        if j == 0: ax.set_ylabel(f"{lab}\nagent 2 の行動", fontsize=8, color=INK2)
        if i == len(rows) - 1: ax.set_xlabel("差し替えた agent 0 の行動", fontsize=8, color=INK2)
fig.colorbar(im, ax=axs, shrink=0.7, label="p(a2 | a0, a1)")
fig.suptitle(f"CoordSum {a.task}: agent 0 の行動を差し替えたときの agent 2 の分布(状態ごと。橙の破線 = 帳尻の合う値)", fontsize=11, color=INK)
out = os.path.join(a.outdir, f"{a.num}_coordsum_{tag}_conditional_states.png"); fig.savefig(out, dpi=140); print(out)

# 図B: ずれで重ねた平均
W = 6
def aligned(p, acts, who):  # p[状態, 差し替え値, 後続の行動] を (δ, Δ) の格子に
    G = np.zeros((2 * W + 1, 2 * W + 1)); n = np.zeros(2 * W + 1)
    for s in range(len(p)):
        x0 = int(acts[s, who]); base = int(p[s, x0].argmax())  # 差し替え前の後続の最頻値
        for i, dx in enumerate(range(-W, W + 1)):
            x = x0 + dx
            if not 0 <= x < p.shape[1] or base - W < 0 or base + W >= p.shape[2]: continue
            G[i] += p[s, x, base - W : base + W + 1]; n[i] += 1
    return G / n[:, None]

cols = [("p1_a0", 0, "agent 1 の変化(agent 0 をずらす)", False), ("p2_a0", 0, "agent 2 の変化(agent 0 をずらす)", True),
        ("p2_a1", 1, "agent 2 の変化(agent 1 をずらす)", True)]
fig, axs = plt.subplots(len(rows), 3, figsize=(11, 3.4 * len(rows) + 0.8), squeeze=False, layout="constrained")
for i, (lab, d) in enumerate(rows):
    for j, (key, who, title, ideal) in enumerate(cols):
        ax = axs[i, j]; clean(ax)
        G = aligned(d[key], d["action"], who)
        im = ax.imshow(G.T, origin="lower", cmap=CMAP, vmin=0, vmax=1, extent=(-W - .5, W + .5, -W - .5, W + .5), interpolation="nearest")
        if ideal: ax.plot([-W, W], [W, -W], color="#f47230", lw=1.2, ls="--")
        if i == 0: ax.set_title(title, fontsize=9, color=INK, loc="left", fontweight="bold")
        if j == 0: ax.set_ylabel(f"{lab}\n後続の行動のずれ", fontsize=8, color=INK2)
        if i == len(rows) - 1: ax.set_xlabel("先行する行動をずらした量", fontsize=8, color=INK2)
        # E[後続] の傾き
        mean = (G * np.arange(-W, W + 1)).sum(1) / G.sum(1)
        slope = np.polyfit(np.arange(-W, W + 1), mean, 1)[0]
        ax.text(0.03, 0.04, f"傾き {slope:+.2f}", transform=ax.transAxes, fontsize=8, color=INK, bbox=dict(fc="white", ec="none", alpha=0.8))
        print(f"{lab.replace(chr(10), ' ')} | {title}: 傾き {slope:+.3f}")
fig.colorbar(im, ax=axs, shrink=0.7, label="確率(状態の平均)")
fig.suptitle(f"CoordSum {a.task}: 先行する行動をずらしたときの後続の分布(帳尻合わせなら橙の破線)", fontsize=11, color=INK)
out = os.path.join(a.outdir, f"{a.num + 1}_coordsum_{tag}_conditional_aligned.png"); fig.savefig(out, dpi=140); print(out)
