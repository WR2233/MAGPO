"""RWARE large-4ag-hard の 2 倍学習(3 seed)の学習曲線。論文(1 倍、10 seed)と重ねる。
データ: runs/results_x2_rware/*/json/**/metrics.json、experiment_data/experiment_data.json(論文)。
横軸: 更新数 と 実行時間(時間)の2種類の図(--num, --num+1)を出す。実行時間は評価回ごとの elapsed_time(seed 間の中央値)。
注意: ours は 1 GPU で 3 run 同時実行(MAXPAR=3)。論文の実行環境は不明。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_x2_rware.py [--num 64] [--task large-4ag-hard]"""
import glob, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import COLOR, LABEL, SURF, INK, INK2, style_ax

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
NUM, TASK = int(arg("--num", 64)), arg("--task", "large-4ag-hard")
ROOTDIR, LAB = arg("--root", "results_x2_rware"), arg("--label", "2x")  # 1 倍の run(results_fault)なら --root results_fault --label 1x
KEY = "mean_episode_return"
OUT = os.path.join(ROOT, "figures", "01_reproduction" if LAB == "1x" else "02_training_x2"); os.makedirs(OUT, exist_ok=True)  # 1 倍は再現、それ以外は学習時間を延ばした比較

def curve(sd):
    ks = sorted((int(k.split("_")[1]), k) for k in sd if k.startswith("step_"))
    return (np.array([sd[k]["step_count"] for _, k in ks]), np.array([np.mean(sd[k][KEY]) for _, k in ks]),
            np.array([sd[k]["elapsed_time"] for _, k in ks]))
STEPS_PER_UPDATE = 16384  # 64 env x 256 step。2440 更新 = 39976960 step

def load(root):
    out = {}
    for p in glob.glob(os.path.join(ROOT, "runs", root, f"rware_*_{TASK}_s*", "json", "**", "metrics.json"), recursive=True):
        m = re.search(r"rware_(\w+?)_" + re.escape(TASK) + r"_s(\d+)/", p)
        d = json.load(open(p)); a = next(iter(next(iter(next(iter(d.values())).values())).values()))
        sd = next(v for k, v in a.items() if k.startswith("seed_"))
        out.setdefault(m[1].replace("magpoold", "magpo"), {})[int(m[2])] = curve(sd)
    return out
ours = load(ROOTDIR)
ours4 = load("results_x4_rware")  # あれば(Sable 4 倍など)重ねる
paper = json.load(open(os.path.join(ROOT, "experiment_data", "experiment_data.json")))["RobotWarehouse"][TASK]
def paper_curve(s):
    ss = [curve(v) for k, v in paper[s].items() if k.startswith("seed_")]
    n = min(len(x[1]) for x in ss); y = np.array([x[1][:n] for x in ss]); t = np.array([x[2][:n] for x in ss])
    return ss[0][0][:n], y.mean(0), y.std(0, ddof=1), np.median(t, 0) / 3600

for k, (xname, xlab) in enumerate((("updates", "number of updates"), ("hours", "wall-clock time (hours)"))):
    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=SURF); style_ax(ax, 9)
    for s in ("magpo", "sable", "mappo"):
        n = min(len(v[1]) for v in ours[s].values()); st = next(iter(ours[s].values()))[0][:n]
        Y = np.array([v[1][:n] for v in ours[s].values()]); m, sd = Y.mean(0), Y.std(0, ddof=1)
        x = st / STEPS_PER_UPDATE if xname == "updates" else np.median([v[2][:n] for v in ours[s].values()], 0) / 3600
        ps, pm, psd, pt = paper_curve(s)
        px = ps / STEPS_PER_UPDATE if xname == "updates" else pt
        ax.plot(x, m, color=COLOR[s], lw=1.7, label=f"{LABEL[s]} ours {LAB} (3 seeds)")
        ax.fill_between(x, m - sd, m + sd, color=COLOR[s], alpha=0.12, lw=0)
        ax.plot(px, pm, color=COLOR[s], ls="--", lw=1.2, alpha=0.8, label=f"{LABEL[s]} paper 1x (10 seeds)")
        if s in ours4:
            n4 = min(len(v[1]) for v in ours4[s].values()); st4 = next(iter(ours4[s].values()))[0][:n4]
            Y4 = np.array([v[1][:n4] for v in ours4[s].values()]); m4, sd4 = Y4.mean(0), Y4.std(0, ddof=1)
            x4 = st4 / STEPS_PER_UPDATE if xname == "updates" else np.median([v[2][:n4] for v in ours4[s].values()], 0) / 3600
            ax.plot(x4, m4, color=COLOR[s], lw=1.7, ls=":", label=f"{LABEL[s]} ours 4x ({len(Y4)} seeds)")
            ax.fill_between(x4, m4 - sd4, m4 + sd4, color=COLOR[s], alpha=0.08, lw=0)
            print(f"{s} 4x: final(last10) per seed", [round(float(y[-10:].mean()), 2) for y in Y4], "mean", round(float(Y4[:, -10:].mean()), 2), "| at 2x:", round(float(Y4[:, 243 - 9:244].mean()), 2))
        if xname == "hours": print(f"{s}: ours {x[-1]:.2f} h (2x), at 1x {x[n // 2 - 1]:.2f} h; paper {px[-1]:.2f} h")
    if xname == "updates": ax.axvline(1220, color=INK2, lw=0.8, ls=":")
    if ours4: ax.axvline(2440, color=INK2, lw=0.8, ls=":") if xname == "updates" else None
    ax.set_xlabel(xlab, fontsize=9, color=INK2); ax.set_ylabel("episode return", fontsize=9, color=INK2)
    ax.set_title(f"RWARE {TASK}: ours {LAB}" + (" / 4x" if ours4 else "") + " vs paper 1x (mean, band = ±std)", loc="left", fontsize=9.5, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); out = os.path.join(OUT, f"{NUM + k}_rware_{TASK.replace('-', '_')}_{LAB}_{xname}.png")
    fig.savefig(out, dpi=140, facecolor=SURF); print(out)
