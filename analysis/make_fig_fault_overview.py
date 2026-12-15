"""単一故障の評価を、全タスクまとめて1枚で見比べる図。
  図A: 絶対値(return)vs p    図B: 正規化 return vs p    図C: p=1 の seed ごとの値(上: 絶対値、下: 比)
各点は「停止させる agent の平均」を seed ごとに取ったもの。線は seed 平均、帯は seed の最小〜最大。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_fault_overview.py <CSVディレクトリ> [--num 40]"""
import argparse, csv, glob, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--ckpt", default="best")
ap.add_argument("--outdir", default="figures/04_with_fault"); ap.add_argument("--num", type=int, default=40)
a = ap.parse_args()

TASKS = [("coordsum", "3x10-30"), ("coordsum", "3x30-50"), ("coordsum", "5x20-80"), ("coordsum", "8x15-100"), ("smax", "2s3z"),
         ("rware", "tiny-4ag"), ("rware", "small-4ag"), ("rware", "tiny-2ag"), ("rware", "medium-6ag")]
STYLE = {"magpo_student": ("MAGPO student", "#257de0", "-", "o"), "magpo_guider": ("MAGPO guider", "#257de0", (0, (4, 2)), "s"),
         "sable": ("Sable", "#f47230", "-", "^"), "mappo": ("MAPPO", "#00b894", "-", "D")}
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"

acc = defaultdict(list)  # (env, task, method, seed, p) -> agent ごとの return
for f in glob.glob(os.path.join(a.dir, "*.csv")):
    with open(f, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["ckpt"] == a.ckpt:
                acc[(r["env"], r["task"], r["method"], r["seed"], float(r["p"]))].append(float(r["mean"]))
val = {k: float(np.mean(v)) for k, v in acc.items()}
ps = sorted({k[4] for k in val})

def series(env, task, m, ratio):  # (seed 数, p) の配列
    seeds = sorted({k[3] for k in val if k[:3] == (env, task, m) and all((env, task, m, k[3], p) in val for p in ps)})
    if not seeds: return None
    x = np.array([[val[(env, task, m, s, p)] for p in ps] for s in seeds])
    return x / x[:, :1] if ratio else x

def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)

def title(env, task):
    n = {m: (0 if series(env, task, m, False) is None else len(series(env, task, m, False))) for m in STYLE}
    short = [f"{STYLE[m][0]} {k}" for m, k in n.items() if k < 3]
    return f"{env} {task}" + (f"\n(seed 不足: {', '.join(short)})" if short else "")

os.makedirs(a.outdir, exist_ok=True)
for k, (ratio, name, ylab) in enumerate([(False, "absolute", "episode return(絶対値)"), (True, "ratio", "正規化 return(停止あり / なし)")]):
    fig, axs = plt.subplots(3, 3, figsize=(14, 11), layout="constrained")
    for ax, (env, task) in zip(axs.flat, TASKS):
        clean(ax); top = 0
        for m, (lab, c, ls, mk) in STYLE.items():
            x = series(env, task, m, ratio)
            if x is None: continue
            ax.fill_between(ps, x.min(0), x.max(0), color=c, alpha=0.10, lw=0)
            ax.plot(ps, x.mean(0), color=c, ls=ls, lw=1.8, marker=mk, ms=5, mec="white", mew=1, label=lab)
            top = max(top, x.max())
        ax.set_title(title(env, task), fontsize=10, color=INK, loc="left", fontweight="bold")
        ax.set_xticks(ps); ax.set_xticklabels([f"{p:g}" if p != 0.1 else "" for p in ps])
        ax.set_ylim(0, 1.12 if ratio else (top * 1.1 if top else 1))
    for ax in axs[:, 0]: ax.set_ylabel(ylab, fontsize=9, color=INK2)
    for ax in axs[-1]: ax.set_xlabel("停止の確率 p", fontsize=9, color=INK2)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"1台停止の故障評価: {ylab}({a.ckpt}、線 = seed 平均、帯 = seed の最小〜最大)", fontsize=12, color=INK)
    out = os.path.join(a.outdir, f"{a.num + k}_fault_overview_{name}.png"); fig.savefig(out, dpi=140); print(out)

fig, axs = plt.subplots(2, 9, figsize=(20, 6.5), layout="constrained")
for j, (env, task) in enumerate(TASKS):
    for row, ratio in enumerate([False, True]):
        ax = axs[row, j]; clean(ax); top = 0
        for i, (m, (lab, c, ls, mk)) in enumerate(STYLE.items()):
            x = series(env, task, m, ratio)
            if x is None: continue
            y = x[:, ps.index(1.0)]; top = max(top, y.max())
            ax.scatter(np.full(len(y), i) + np.linspace(-0.15, 0.15, len(y)), y, color=c, marker=mk, s=22, alpha=0.9, label=lab)
            ax.hlines(y.mean(), i - 0.3, i + 0.3, color=c, lw=2)
        ax.set_xticks([]); ax.set_xlim(-0.6, 3.6); ax.set_ylim(0, (top * 1.2 if top else 1))
        if row == 0: ax.set_title(f"{env}\n{task}", fontsize=9, color=INK, fontweight="bold")
axs[0, 0].set_ylabel("p=1 の return(絶対値)", fontsize=9, color=INK2); axs[1, 0].set_ylabel("p=1 の正規化 return", fontsize=9, color=INK2)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
fig.suptitle("常時停止(p=1)のときの手法差: 点 = seed ごと、横線 = 平均。縦軸の範囲はタスクごとに違う", fontsize=12, color=INK)
out = os.path.join(a.outdir, f"{a.num + 2}_fault_overview_p1.png"); fig.savefig(out, dpi=140); print(out)
