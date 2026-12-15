"""CoordSum 4 タスクの 2 倍学習(MAGPO・Sable・MAPPO、3 seed)の学習曲線。論文(1 倍、10 seed)と重ねる。
データ: results/train/x2_coordsum/*/json/**/metrics.json、experiment_data/experiment_data.json(論文)。
横軸は更新数と実行時間(時間)の 2 枚(--num, --num+1)。実行時間は評価回ごとの elapsed_time の seed 間中央値。
注意: ours は 1 GPU で 4 run 同時実行(MAXPAR=4)。論文の実行環境は不明。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_x2_coordsum.py [--num 68]"""
import glob, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import COLOR, LABEL, SURF, INK, INK2, style_ax

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NUM = int(sys.argv[sys.argv.index("--num") + 1]) if "--num" in sys.argv else 68
TASKS = ["3x10-30", "3x30-50", "5x20-80", "8x15-100"]; KEY = "mean_episode_return"; SPU = 16384
OUT = os.path.join(ROOT, "figures", "02_training_x2"); os.makedirs(OUT, exist_ok=True)

def curve(sd):
    ks = sorted((int(k.split("_")[1]), k) for k in sd if k.startswith("step_"))
    return (np.array([sd[k]["step_count"] for _, k in ks]), np.array([np.mean(sd[k][KEY]) for _, k in ks]),
            np.array([sd[k]["elapsed_time"] for _, k in ks]))

ours = {}
for p in glob.glob(os.path.join(ROOT, "results", "train", "x2_coordsum", "coordsum_*", "json", "**", "metrics.json"), recursive=True):
    m = re.search(r"coordsum_(\w+?)_(\d+x\d+-\d+)_s(\d+)/", p)
    d = json.load(open(p)); a = next(iter(next(iter(next(iter(d.values())).values())).values()))
    ours.setdefault((m[1].replace("magpoold", "magpo"), m[2]), {})[int(m[3])] = curve(next(v for k, v in a.items() if k.startswith("seed_")))
paper = json.load(open(os.path.join(ROOT, "experiment_data", "experiment_data.json")))["CoordSum"]
def paper_curve(s, task):
    ss = [curve(v) for k, v in paper[f"CoordSum-{task}"][s].items() if k.startswith("seed_")]
    n = min(len(x[1]) for x in ss); return (ss[0][0][:n], np.array([x[1][:n] for x in ss]).mean(0), np.median([x[2][:n] for x in ss], 0) / 3600)

print("task | system | final(last10) per seed (sorted by seed) | mean | paper final")
for k, xname in enumerate(("updates", "hours")):
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.4), facecolor=SURF)
    for ax, task in zip(axs, TASKS):
        style_ax(ax, 9)
        for s in ("magpo", "sable", "mappo"):
            d = ours[(s, task)]; seeds = sorted(d); n = min(len(d[i][1]) for i in seeds)
            Y = np.array([d[i][1][:n] for i in seeds]); m, sd = Y.mean(0), Y.std(0, ddof=1)
            x = d[seeds[0]][0][:n] / SPU if xname == "updates" else np.median([d[i][2][:n] for i in seeds], 0) / 3600
            ps, pm, pt = paper_curve(s, task); px = ps / SPU if xname == "updates" else pt
            ax.plot(x, m, color=COLOR[s], lw=1.6, label=f"{LABEL[s]} ours 2x (3 seeds)")
            ax.fill_between(x, m - sd, m + sd, color=COLOR[s], alpha=0.12, lw=0)
            ax.plot(px, pm, color=COLOR[s], ls="--", lw=1.1, alpha=0.8, label=f"{LABEL[s]} paper 1x (10 seeds)")
            if k == 0: print(task, s, [round(float(y[-10:].mean()), 1) for y in Y], round(float(Y[:, -10:].mean()), 1), "| paper", round(float(pm[-10:].mean()), 1))
        if xname == "updates": ax.axvline(1220, color=INK2, lw=0.8, ls=":")
        ax.set_title(f"CoordSum {task}", loc="left", fontsize=10, fontweight="bold", color=INK)
        ax.set_xlabel("number of updates" if xname == "updates" else "wall-clock time (hours)", fontsize=9, color=INK2)
        if task == TASKS[0]: ax.set_ylabel("episode return", fontsize=9, color=INK2); ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(); out = os.path.join(OUT, f"{NUM + k}_coordsum_x2_3methods_{xname}.png"); fig.savefig(out, dpi=130, facecolor=SURF); print(out)
