"""学習時間 2 倍(2440 更新, 約 4×10^7 step)の MAGPO(旧版)・MAPPO を、1 倍・論文と重ねて描く。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_x2.py [--outdir figures]"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

out = sys.argv[sys.argv.index("--outdir") + 1] if "--outdir" in sys.argv else "figures/02_training_x2"
os.makedirs(out, exist_ok=True)
x2 = load_runs(os.path.join(DATA, "ours_x2_codedefault.csv"))
x1 = load_set("codedefault")
paper = load_paper()
fig, axs = plt.subplots(1, 4, figsize=(18, 4.6), facecolor=SURF)
for j, task in enumerate(TASKS):
    ax = axs[j]; style_ax(ax)
    for sysm in ["magpo", "mappo"]:
        for data, ls, lw, name in [(paper, "--", 1.2, "paper"), (x2, "-", 1.7, "ours 2x")]:
            st = stack(data, sysm, task)
            if st is None: continue
            steps, arr, _ = st
            col = COLOR[sysm]
            ax.plot(steps / 1e7, arr.mean(0), color=col, ls=ls, lw=lw, alpha=0.6 if ls == "--" else 1, label=f"{LABEL[sysm]} {name} (n={arr.shape[0]})")
            if data is x2: band(ax, steps, arr, col, lw=0, band_alpha=0.15)
    ax.set_title(task, fontsize=10, color=INK, loc="left", fontweight="bold")
    ax.set_xlabel("step (x1e7)", fontsize=8, color=INK2); ax.set_xlim(0, 4.0)
    if j == 0: ax.set_ylabel("mean episode return", fontsize=8, color=INK2)
    if j == 0: ax.legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(out, "09_x2_curves.png"), dpi=130, facecolor=SURF)
# 数値: 1倍終了時(122 点目)と 2倍終了時の平均
print("system task | x1 final | x2 @1x(122pt) | x2 final(last10) | paper final")
for sysm in ["magpo", "mappo"]:
    for task in TASKS:
        a = seed_metrics(x1, sysm, task, "final"); st = stack(x2, sysm, task)
        b = st[1][:, 121-LAST+1:122].mean(1); c = st[1][:, -LAST:].mean(1)
        p = paper_stats(paper, sysm, task, "final")[0]
        print(f"{sysm} {task} | {a.mean():.1f} | {b.mean():.1f} | {c.mean():.1f}±{c.std(ddof=1):.1f} | {p:.1f}")

# ---- 図 10: 04 と同じ定義(min-max 正規化 IQM + 95% ブートストラップ区間)で MAGPO と MAPPO を重ねる ----
import make_figures as MF
mm = MF._minmax(paper)
pc = MF._iqm_curves(paper, mm)
c2 = MF._iqm_curves(x2, mm)
fig2, ax = plt.subplots(figsize=(7.5, 4.8), facecolor=SURF); style_ax(ax, 9)
for s in ["magpo", "mappo"]:
    for cur, ls, lab, a in [(pc, "--", "paper", 0.0), (c2, "-", "ours 2x", 0.15)]:
        st, m, lo, hi, _ = cur[s]
        if a: ax.fill_between(st / 1e7, lo, hi, color=COLOR[s], alpha=a, lw=0)
        ax.plot(st / 1e7, m, color=COLOR[s] if ls == "-" else INK2, ls=ls, lw=1.8 if ls == "-" else 1.3, label=f"{LABEL[s]} {lab}")
ax.set_ylim(0, 1); ax.set_xlim(0, 4); ax.set_xlabel("timesteps (1e7)", fontsize=9, color=INK2)
ax.set_ylabel("normalized IQM", fontsize=9, color=INK2); ax.legend(frameon=False, fontsize=8, loc="lower right")
fig2.tight_layout(); fig2.savefig(os.path.join(out, "11_x2_normalized_overlay.png"), dpi=150, facecolor=SURF)
for s in ["magpo", "mappo"]:
    print(s, "paper@2e7 %.2f  ours2x@2e7 %.2f  ours2x@4e7 %.2f" % (pc[s][1][-1], c2[s][1][121], c2[s][1][-1]))
