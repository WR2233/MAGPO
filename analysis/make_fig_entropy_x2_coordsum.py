"""CoordSum 2 倍学習の学習ログ(TRAINER 行の Entropy)から、方策のエントロピーの推移を手法ごとに描く。
データ: results/logs/x2_coordsum/coordsum_<手法>_<タスク>_s<seed>_<ジョブ>.out(Wisteria の logs/ から rsync)。
TRAINER 行は評価ごとに 1 行(244 行)。MAGPO の Entropy は、その行に Guider loss があるので、学習側(student か guider か)の
どちらかは未確認。手法間の絶対値の比較には注意(Sable は Sable の方策、MAPPO は actor の方策)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_entropy_x2_coordsum.py [--num 89]"""
import glob, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import COLOR, LABEL, SURF, INK, INK2, style_ax
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NUM = int(sys.argv[sys.argv.index("--num") + 1]) if "--num" in sys.argv else 89
TASKS = [("3x10-30", 10), ("3x30-50", 30), ("5x20-80", 20), ("8x15-100", 15)]   # (タスク, 行動数 = 一様なときのエントロピーは ln 行動数)
ansi = re.compile(r"\x1b\[[0-9;]*m")
D = {}
for p in glob.glob(os.path.join(ROOT, "results", "logs", "x2_coordsum", "coordsum_*.out")):
    m = re.search(r"coordsum_(\w+?)_(\d+x\d+-\d+)_s(\d)_", p)
    ent = [float(x) for x in re.findall(r"Entropy: ([-\d.]+)", ansi.sub("", open(p, errors="ignore").read())) if True]
    D.setdefault((m[1].replace("magpoold", "magpo"), m[2]), []).append(np.array(ent))
fig, axs = plt.subplots(1, 4, figsize=(19, 4.4), facecolor=SURF)
print("task | method | entropy: start / 1x(1220) / end(2440) | 1x→2x の変化率(終盤 100 点の傾き / 平均)")
for ax, (task, A) in zip(axs, TASKS):
    style_ax(ax, 9)
    for s in ("magpo", "sable", "mappo"):
        L = min(len(e) for e in D[(s, task)]); Y = np.array([e[:L] for e in D[(s, task)]]); u = np.arange(1, L + 1) * 10
        m, sd = Y.mean(0), Y.std(0, ddof=1)
        ax.plot(u, m, color=COLOR[s], lw=1.6, label=LABEL[s]); ax.fill_between(u, m - sd, m + sd, color=COLOR[s], alpha=0.12, lw=0)
        late = np.polyfit(u[-100:], m[-100:], 1)[0] * 1000 / m[-100:].mean()
        print(f"{task:9s} {s:6s} {m[0]:.2f} / {m[min(121, L - 1)]:.2f} / {m[-1]:.2f}   終盤 1000 更新あたり {late:+.1%}")
    ax.axhline(np.log(A), color=INK2, lw=0.8, ls=":"); ax.axvline(1220, color=INK2, lw=0.8, ls=":")
    ax.set_title(f"CoordSum {task}(点線の横線 = 一様のとき ln {A})", loc="left", fontsize=9.5, fontweight="bold", color=INK)
    ax.set_xlabel("number of updates", fontsize=9, color=INK2)
    if task == TASKS[0][0]: ax.set_ylabel("policy entropy(学習ログの Entropy)", fontsize=9, color=INK2); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); out = os.path.join(ROOT, "figures", "05_coordsum_policy"); f = os.path.join(out, f"{NUM}_coordsum_x2_entropy.png"); fig.savefig(f, dpi=130, facecolor=SURF); print(f)
