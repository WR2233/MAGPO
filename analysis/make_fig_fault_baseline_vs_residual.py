"""停止なしの性能が高いモデルほど、故障後も多く残るのか(それとも失う量が増えるだけか)を全タスクで調べる。
1点 = 1モデル(タスク × 手法 × seed)。x = 停止なし return、y = 故障時 return(agent 平均)。どちらもタスク内の停止なし最大値で割る。
点が右上がりなら「強いモデルは壊れても強い」、水平なら「残る量は強さによらない」。対角線は「故障の影響なし」。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_fault_baseline_vs_residual.py <CSVディレクトリ> [--num 50]"""
import argparse, csv, glob, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--outdir", default="figures/04_with_fault"); ap.add_argument("--num", type=int, default=50)
a = ap.parse_args()
STYLE = {"magpo_student": ("MAGPO student", "#257de0", "o"), "magpo_guider": ("MAGPO guider", "#257de0", "s"),
         "sable": ("Sable", "#f47230", "^"), "mappo": ("MAPPO", "#00b894", "D")}
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
acc = defaultdict(list)
for f in glob.glob(os.path.join(a.dir, "*.csv")):
    with open(f, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["ckpt"] == "best" and r["env"] in ("coordsum", "smax", "rware"):
                if r["env"] == "rware" and float(r["mean"]) < 0: continue
                acc[((r["env"], r["task"]), r["method"], r["seed"], float(r["p"]))].append(float(r["mean"]))
val = {k: float(np.mean(v)) for k, v in acc.items()}
tasks = sorted({k[0] for k in val})
best = {t: max(v for k, v in val.items() if k[0] == t and k[3] == 0) for t in tasks}

fig, axs = plt.subplots(1, 2, figsize=(11, 5.4), layout="constrained", sharex=True, sharey=True)
for ax, p in zip(axs, [0.5, 1.0]):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":")
    for m, (lab, c, mk) in STYLE.items():
        pts = [(val[(t, mm, s, 0.0)] / best[t], val[(t, mm, s, p)] / best[t]) for (t, mm, s, q) in val if mm == m and q == p]
        ax.scatter(*zip(*pts), color=c, marker=mk, s=26, alpha=0.65, facecolors="none" if m == "magpo_guider" else c, label=lab)
    ax.set_title(f"停止の確率 p = {p:g}", fontsize=10, color=INK, loc="left", fontweight="bold")
    ax.set_xlim(0, 1.04); ax.set_ylim(0, 1.04); ax.set_xlabel("停止なし return(タスク内の最大で割る)", fontsize=9, color=INK2)
axs[0].set_ylabel("故障時の return(同じ値で割る)", fontsize=9, color=INK2); axs[0].legend(fontsize=8, frameon=False, loc="upper left")
fig.suptitle("停止なしで強いモデルは、故障しても強いか(9タスク、1点 = 1モデル。点線 = 影響なし)", fontsize=12, color=INK)
os.makedirs(a.outdir, exist_ok=True)
out = os.path.join(a.outdir, f"{a.num}_fault_baseline_vs_residual.png"); fig.savefig(out, dpi=150); print(out)

# タスク内で、停止なしと故障時の順位が一致するか(タスクごとの相関)
print("タスクごとの相関(停止なし return と 故障時 return、モデル12個):")
for t in tasks:
    row = []
    for p in (0.5, 1.0):
        keys = [(m, s) for (tt, m, s, q) in val if tt == t and q == p]
        x = np.array([val[(t, m, s, 0.0)] for m, s in keys]); y = np.array([val[(t, m, s, p)] for m, s in keys])
        row.append(f"p={p:g}: r={np.corrcoef(x, y)[0, 1]:+.2f}")
    print(f"  {t[0]:8s} {t[1]:11s} n={len(keys):2d}  " + "  ".join(row))
