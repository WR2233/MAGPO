"""k 台同時の停止(各自独立に確率 p)の評価を図にする。上段は return(絶対値)、下段は正規化 return。列は p。
各点は「止める組の平均」を seed ごとに取り、線は seed 平均、帯は seed の最小〜最大。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_fault_k.py <CSVディレクトリ> --env rware --task tiny-4ag [--num 43]"""
import argparse, csv, glob, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--env", required=True); ap.add_argument("--task", required=True)
ap.add_argument("--outdir", default="figures/04_with_fault"); ap.add_argument("--num", type=int, default=43)
a = ap.parse_args()
STYLE = {"magpo_student": ("MAGPO student", "#257de0", "-", "o"), "magpo_guider": ("MAGPO guider", "#257de0", (0, (4, 2)), "s"),
         "sable": ("Sable", "#f47230", "-", "^"), "mappo": ("MAPPO", "#00b894", "-", "D")}
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"

acc = defaultdict(list)  # (method, seed, k, p) -> 組ごとの return
for f in glob.glob(os.path.join(a.dir, "*.csv")):
    with open(f, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["env"] == a.env and r["task"] == a.task:
                acc[(r["method"], r["seed"], int(r["k"]), float(r["p"]))].append(float(r["mean"]))
val = {k: float(np.mean(v)) for k, v in acc.items()}
ks = sorted({k[2] for k in val}); ps = sorted({k[3] for k in val if k[3] > 0})

fig, axs = plt.subplots(2, len(ps), figsize=(4.8 * len(ps), 7.6), squeeze=False, layout="constrained")
top = max(val.values()) * 1.1
for j, p in enumerate(ps):
    for row, ratio in enumerate([False, True]):
        ax = axs[row, j]
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8, length=0); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for m, (lab, c, ls, mk) in STYLE.items():
            seeds = sorted({k[1] for k in val if k[0] == m})
            if not seeds: continue
            x = np.array([[val[(m, s, 0, 0.0)]] + [val[(m, s, k, p)] for k in ks if k > 0] for s in seeds])
            if ratio: x = x / x[:, :1]
            ax.fill_between(ks, x.min(0), x.max(0), color=c, alpha=0.10, lw=0)
            ax.plot(ks, x.mean(0), color=c, ls=ls, lw=1.8, marker=mk, ms=6, mec="white", mew=1, label=lab)
        ax.set_xticks(ks); ax.set_ylim(0, 1.12 if ratio else top)
        if row == 0: ax.set_title(f"停止の確率 p = {p:g}", fontsize=10, color=INK, loc="left", fontweight="bold")
        else: ax.set_xlabel("同時に故障させる台数 k", fontsize=9, color=INK2)
axs[0, 0].set_ylabel("episode return(絶対値)", fontsize=9, color=INK2); axs[1, 0].set_ylabel("正規化 return", fontsize=9, color=INK2)
axs[0, 0].legend(fontsize=8, frameon=False)
fig.suptitle(f"{a.env} {a.task}: k 台が各自独立に確率 p で停止(組の平均。帯 = seed の最小〜最大)", fontsize=12, color=INK)
os.makedirs(a.outdir, exist_ok=True)
out = os.path.join(a.outdir, f"{a.num}_fault_k_{a.env}_{a.task.replace('-', '_')}.png"); fig.savefig(out, dpi=140); print(out)
for p in ps:
    for m in STYLE:
        seeds = sorted({k[1] for k in val if k[0] == m})
        if seeds:
            print(f"p={p:g} {m:14s}", " ".join(f"k={k}:{np.mean([val[(m, s, k, p if k else 0.0)] for s in seeds]):.1f}" for k in ks), f"(seed {len(seeds)})")
