"""Sable の CoordSum を 1 倍・2 倍・4 倍で並べ、「劣位は学習が足りないだけか」を見る。
データ: runs/results_fault(1 倍)、runs/results_x2_coordsum(2 倍)、runs/results_x4_coordsum(4 倍、Sable のみ)。参考に MAGPO 2 倍を細線で重ねる。
横軸は環境ステップ。各線は 3 seed の平均、薄い帯は seed の範囲。右端の数字は最後 10 評価の平均。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_sable_x4_coordsum.py [--num 96]"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SURF, INK, INK2, GRID
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); NUM = int(sys.argv[sys.argv.index("--num") + 1]) if "--num" in sys.argv else 96
TASKS = ["3x30-50", "5x20-80", "8x15-100"]

def curve(p):
    d = json.load(open(p)); a = next(iter(next(iter(next(iter(d.values())).values())).values()))
    sd = next(v for k, v in a.items() if k.startswith("seed_"))
    ks = sorted((int(k.split("_")[1]), k) for k in sd if k.startswith("step_"))
    return np.array([sd[k]["step_count"] for _, k in ks]), np.array([np.mean(sd[k]["mean_episode_return"]) for _, k in ks])

def load(root, system, task):
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", root, f"coordsum_{system}_{task}_s*", "json", "**", "metrics.json"), recursive=True)): out.append(curve(p))
    return out

def agg(cs):
    n = min(len(c[1]) for c in cs); x = cs[0][0][:n]; Y = np.stack([c[1][:n] for c in cs]); return x, Y

RUNS = [("1 倍", "results_fault", "sable", "#9bd39b", 1.4), ("2 倍", "results_x2_coordsum", "sable", "#2f9e44", 1.6), ("4 倍", "results_x4_coordsum", "sable", "#0b5d1e", 1.8)]
fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), facecolor=SURF, layout="constrained")
for ax, t in zip(axs, TASKS):
    ax.set_facecolor(SURF); ax.grid(color=GRID)
    for lab, root, sys_, col, lw in RUNS:
        cs = load(root, "sable", t)
        if not cs: continue
        x, Y = agg(cs); ax.plot(x, Y.mean(0), color=col, lw=lw, label=f"Sable {lab}"); ax.fill_between(x, Y.min(0), Y.max(0), color=col, alpha=.12)
        print(t, lab, len(cs), "seeds, final(last10 mean)=", round(float(Y[:, -10:].mean()), 1), "per-seed", [round(float(v), 1) for v in Y[:, -10:].mean(1)])
    cs = load("results_x2_coordsum", "magpoold", t) or load("results_x2_coordsum", "magpo", t)
    if cs: x, Y = agg(cs); ax.plot(x, Y.mean(0), color="#2a78d6", lw=1.2, ls="--", label="MAGPO 2 倍(参考)")
    ax.set_title(f"CoordSum {t}", loc="left", fontweight="bold", color=INK); ax.set_xlabel("環境ステップ", color=INK2)
    if t == TASKS[0]: ax.set_ylabel("評価 return", color=INK2); ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.suptitle("Sable の CoordSum: 学習量を 1/2/4 倍にしたときの学習曲線(3 seed の平均と範囲)", fontsize=12, color=INK)
out = os.path.join(ROOT, "figures", "02_training_x2", f"{NUM}_coordsum_sable_x1_x2_x4.png"); fig.savefig(out, dpi=130, facecolor=SURF); print(out)
