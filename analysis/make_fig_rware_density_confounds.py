"""図 85 の交絡の確認: 同じ散布図を、地図の大きさ(色)と agent 数(形)で色分けする。右は agent 数を横軸にした同じデータ。
自分の実験(大きい印・縁あり)と論文(小さい印・薄い)を重ねる。
自分: results/train/fault(1 倍)と results/train/x2_rware(large-4ag 系は 2 倍の run の 2000 万ステップ時点)。
論文: experiment_data.json。縦軸 = (MAGPO − Sable) ÷ そのタスクの最良手法(MAGPO・Sable・MAPPO のうち)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_density_own_vs_paper.py [--num 109]"""
import glob, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SURF, INK, INK2
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NUM = int(sys.argv[sys.argv.index("--num") + 1]) if "--num" in sys.argv else 109
SYS = ["magpo", "sable", "mappo"]; END = 19988480
SH = {"tiny": 32, "small": 80, "medium": 144, "large": 224, "xlarge": 304}    # 棚の数
def qsize(t):
    txt = open(os.path.join(ROOT, "mava", "configs", "env", "scenario", t + ".yaml")).read()
    return int(re.search(r"request_queue_size:\s*(\d+)", txt)[1]), int(re.search(r"num_agents:\s*(\d+)", txt)[1])

def curve_final(sd, upto=None):
    ks = sorted((int(k[5:]), k) for k in sd if k.startswith("step_"))
    st = np.array([sd[k]["step_count"] for _, k in ks]); y = np.array([np.mean(sd[k]["mean_episode_return"]) for _, k in ks])
    return (y[st <= upto] if upto else y)[-10:].mean()

paper = json.load(open(os.path.join(ROOT, "experiment_data", "experiment_data.json")))["RobotWarehouse"]
P = {t: {s: np.mean([curve_final(sv) for k, sv in paper[t][s].items() if k.startswith("seed_")]) for s in SYS} for t in paper if t != "tiny-4ag-easy"}
O = {}
for root in ("fault", "x2_rware"):
    for p in glob.glob(os.path.join(ROOT, "results", "train", root, "rware_*_s*", "json", "**", "metrics.json"), recursive=True):
        m = re.search(r"rware_(\w+?)_((?:tiny|small|medium|large)-\dag(?:-hard)?)_s\d/", p)
        if not m or (root == "x2_rware") != (m[2] in ("large-4ag", "large-4ag-hard")): continue
        d = json.load(open(p)); a = next(iter(next(iter(next(iter(d.values())).values())).values()))
        O.setdefault(m[2], {}).setdefault(m[1].replace("magpoold", "magpo"), []).append(curve_final(next(v for k, v in a.items() if k.startswith("seed_")), END))
O = {t: {s: np.mean(v) for s, v in d.items()} for t, d in O.items() if len(d) == 3}
dens = lambda t: qsize(t)[0] / SH[t.split("-")[0]]
diff = lambda R, t: (R[t]["magpo"] - R[t]["sable"]) / max(R[t][s] for s in SYS)


COL = {"tiny": "#d95f02", "small": "#7570b3", "medium": "#1b9e77", "large": "#1f78b4", "xlarge": "#444444"}; MK = {2: "s", 4: "o", 6: "^", 8: "D"}
fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), facecolor=SURF, gridspec_kw={"width_ratios": [1.35, 1]}, layout="constrained")
for ax in axs: ax.axhline(0, color=INK2, lw=0.8); ax.set_ylim(-0.5, 0.65); ax.tick_params(colors=INK2); [ax.spines[k].set_visible(False) for k in ("top", "right")]
def put(ax, x, t, y, own):
    size = t.split("-")[0]; ag = qsize(t)[1]
    ax.scatter(x, y, s=150 if own else 60, marker=MK[ag], color=COL[size], edgecolor="black" if own else "white", lw=1.2 if own else 0.6, alpha=1 if own else 0.55, zorder=4 if own else 2)
    if own: ax.annotate(t, (x, y), fontsize=7.5, color=INK, xytext=(7, 5), textcoords="offset points")
rng = np.random.default_rng(0)
for t in P:
    if t == "xlarge-4ag-hard": continue
    put(axs[0], dens(t), t, diff(P, t), False); put(axs[1], qsize(t)[1] + rng.uniform(-.12, .12), t, diff(P, t), False)
for t in O: put(axs[0], dens(t), t, diff(O, t), True); put(axs[1], qsize(t)[1] + rng.uniform(-.12, .12), t, diff(O, t), True)
axs[0].set_xscale("log"); axs[0].set_xticks([0.01, 0.02, 0.05, 0.1]); axs[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}")); axs[0].xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
axs[0].set_xlabel("リクエストの密度(リクエスト数 ÷ 棚の数)", fontsize=9, color=INK2); axs[0].set_ylabel("(MAGPO − Sable) ÷ 最良手法(上 = MAGPO が上)", fontsize=9, color=INK2)
axs[1].set_xticks([2, 4, 6, 8]); axs[1].set_xlabel("agent 数(横にずらして描画)", fontsize=9, color=INK2)
axs[0].set_title("密度 vs 差(色 = 地図の大きさ、形 = agent 数)", loc="left", fontsize=10, fontweight="bold", color=INK); axs[1].set_title("agent 数 vs 差(同じデータ)", loc="left", fontsize=10, fontweight="bold", color=INK)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=c, label=k, ms=8) for k, c in COL.items() if k != "xlarge"] + [Line2D([], [], marker=m, ls="", color="#888", label=f"{a} agent", ms=8) for a, m in MK.items()] + \
    [Line2D([], [], marker="o", ls="", color="#888", markeredgecolor="black", ms=11, label="自分(3 seed)"), Line2D([], [], marker="o", ls="", color="#bbb", ms=7, label="論文(10 seed)")]
axs[0].legend(handles=h, frameon=False, fontsize=8, loc="upper right", ncol=2)
out = os.path.join(ROOT, "figures", "06_rware_scaling"); f = os.path.join(out, f"{NUM}_rware_density_confounds.png"); fig.savefig(f, dpi=130, facecolor=SURF); print(f)
print("タスク: 密度 / agent 数 / 自分 / 論文")
for t in sorted(set(O) | set(P), key=lambda t: -dens(t)):
    if t == "xlarge-4ag-hard": continue
    print(f"{t:16s} {dens(t):5.1%} {qsize(t)[1]}ag  自分 {diff(O, t):+.2f}" if t in O else f"{t:16s} {dens(t):5.1%} {qsize(t)[1]}ag  自分  -   ", f"論文 {diff(P, t):+.2f}")
