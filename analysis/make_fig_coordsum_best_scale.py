"""CoordSum で、Sable 4 倍・MAGPO 2 倍・MAPPO 2 倍(各手法の最大の学習量)の学習曲線を重ねる。
データ: results/train/x4_coordsum(Sable 4 倍)、results/train/x2_coordsum(MAGPO・MAPPO 2 倍)。各線は 3 seed の平均、薄い帯は seed の範囲。凡例の数字は最後 10 評価の平均。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_coordsum_best_scale.py [--num 123]"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SURF, INK, INK2, GRID
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); NUM = int(sys.argv[sys.argv.index("--num") + 1]) if "--num" in sys.argv else 123
TASKS = ["3x10-30", "3x30-50", "5x20-80", "8x15-100"]
RUNS = [("Sable 4 倍", "x4_coordsum", "sable", "#008300"), ("MAGPO 2 倍", "x2_coordsum", "magpoold", "#2a78d6"), ("MAPPO 2 倍", "x2_coordsum", "mappo", "#e67e22")]

def curve(p):
    d = json.load(open(p)); a = next(iter(next(iter(next(iter(d.values())).values())).values()))
    sd = next(v for k, v in a.items() if k.startswith("seed_"))
    ks = sorted((int(k.split("_")[1]), k) for k in sd if k.startswith("step_"))
    return np.array([sd[k]["step_count"] for _, k in ks]), np.array([np.mean(sd[k]["mean_episode_return"]) for _, k in ks])

fig, axs = plt.subplots(2, 2, figsize=(12.5, 9.2), facecolor=SURF, layout="constrained", sharex=True)
for ax, t in zip(axs.ravel(), TASKS):
    ax.set_facecolor(SURF); ax.grid(color=GRID)
    for lab0, root, system, col in RUNS:
        lab = lab0
        files = sorted(glob.glob(os.path.join(ROOT, "results", "train", root, f"coordsum_{system}_{t}_s*", "json", "**", "metrics.json"), recursive=True))
        if not files and system == "sable":  # 4 倍が無いタスクは 2 倍で代用し、凡例で明示する
            files = sorted(glob.glob(os.path.join(ROOT, "results", "train", "x2_coordsum", f"coordsum_sable_{t}_s*", "json", "**", "metrics.json"), recursive=True)); lab = "Sable 2 倍(4 倍は未実施)"
        cs = [curve(p) for p in files]
        n = min(len(c[1]) for c in cs); x = cs[0][0][:n]; Y = np.stack([c[1][:n] for c in cs]); fin = Y[:, -10:].mean()
        ax.plot(x, Y.mean(0), color=col, lw=1.6, label=f"{lab}  {fin:.0f}"); ax.fill_between(x, Y.min(0), Y.max(0), color=col, alpha=.13, lw=0)
        print(t, lab, len(cs), "seeds, final(last10 mean)=", round(float(fin), 1), "per-seed", [round(float(v), 1) for v in Y[:, -10:].mean(1)])
    for lab1, system, col in (("Sable", "sable", "#008300"), ("MAGPO", "magpoold", "#2a78d6"), ("MAPPO", "mappo", "#e67e22")):   # 1 倍(results/train/fault)を細い点線で重ねる
        cs = [curve(p) for p in sorted(glob.glob(os.path.join(ROOT, "results", "train", "fault", f"coordsum_{system}_{t}_s*", "json", "**", "metrics.json"), recursive=True))]
        n = min(len(c[1]) for c in cs); x = cs[0][0][:n]; Y = np.stack([c[1][:n] for c in cs]); fin = Y[:, -10:].mean()
        ax.plot(x, Y.mean(0), color=col, lw=1.0, ls=":", alpha=.9, label=f"{lab1} 1 倍  {fin:.0f}")
    ax.set_xlim(0, 8.2e7)   # 全タスクで横軸を揃える(最長は Sable 4 倍の約 8000 万)
    ax.set_title(f"CoordSum {t}", loc="left", fontweight="bold", color=INK); ax.set_xlabel("環境ステップ", color=INK2) if ax in axs[1] else None
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
    if t in (TASKS[0], TASKS[2]): ax.set_ylabel("評価 return", color=INK2)
fig.suptitle("CoordSum: Sable 4 倍・MAGPO 2 倍・MAPPO 2 倍(実線)と 1 倍(点線)の学習曲線(3 seed の平均。凡例の数字は最後 10 評価の平均)", fontsize=12, color=INK)
out = os.path.join(ROOT, "figures", "02_training_x2", f"{NUM}_coordsum_sable_x4_magpo_mappo_x2.png"); fig.savefig(out, dpi=130, facecolor=SURF); print(out)
