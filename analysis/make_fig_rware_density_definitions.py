"""密度の定義を変えたときに、MAGPO − Sable の差との関係がどう変わるかを比べる。
候補: Q/S(従来。要求数 ÷ 棚の数)、Q/(N·A)(要求数 ÷ (agent 数 × 面積))、A(面積だけ)、N/A(agent の密度)、Q/N(agent あたりの要求数)。
面積 A = 地図のマス数。自分の実験(大きい印)と論文(小さい印)を、色 = 地図の大きさ、形 = agent 数で描く。順位相関(Spearman)も出す。
自分: results/train/fault(1 倍)と results/train/x2_rware(large-4ag 系は 2 倍の run の 2000 万ステップ時点)。
論文: experiment_data.json。縦軸 = (MAGPO − Sable) ÷ そのタスクの最良手法(MAGPO・Sable・MAPPO のうち)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_density_own_vs_paper.py [--num 110]"""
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
NUM = int(sys.argv[sys.argv.index("--num") + 1]) if "--num" in sys.argv else 110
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


RC = {"tiny": (1, 3), "small": (2, 3), "medium": (2, 5), "large": (3, 5), "xlarge": (4, 5)}
def area(t): r, c = RC[t.split("-")[0]]; return (9 * r + 2) * (3 * c + 1)
VARS = [("Q/S  要求数 ÷ 棚の数(従来)", lambda t: qsize(t)[0] / SH[t.split("-")[0]]), ("Q/(N·A)  要求数 ÷ (agent 数 × 面積)", lambda t: qsize(t)[0] / (qsize(t)[1] * area(t))),
        ("A  面積(マス数)", area), ("N/A  agent の密度(agent 数 ÷ 面積)", lambda t: qsize(t)[1] / area(t)), ("Q/N  agent あたりの要求数", lambda t: qsize(t)[0] / qsize(t)[1])]
COL = {"tiny": "#d95f02", "small": "#7570b3", "medium": "#1b9e77", "large": "#1f78b4", "xlarge": "#444444"}; MK = {2: "s", 4: "o", 6: "^", 8: "D"}
rank = lambda v: np.argsort(np.argsort(v)).astype(float)
def spear(x, y): return float(np.corrcoef(rank(np.array(x)), rank(np.array(y)))[0, 1]) if len(x) > 2 else float("nan")
tp = [t for t in P if t != "xlarge-4ag-hard"]; to = list(O)
fig, axs = plt.subplots(2, 3, figsize=(17, 9.4), facecolor=SURF, layout="constrained"); axs = axs.ravel()
for ax, (name, f) in zip(axs, VARS):
    ax.axhline(0, color=INK2, lw=0.8); ax.set_ylim(-0.5, 0.65); ax.tick_params(colors=INK2); [ax.spines[k].set_visible(False) for k in ("top", "right")]
    for t in tp: ax.scatter(f(t), diff(P, t), s=55, marker=MK[qsize(t)[1]], color=COL[t.split("-")[0]], edgecolor="white", lw=.6, alpha=.55, zorder=2)
    for t in to:
        ax.scatter(f(t), diff(O, t), s=140, marker=MK[qsize(t)[1]], color=COL[t.split("-")[0]], edgecolor="black", lw=1.2, zorder=4); ax.annotate(t, (f(t), diff(O, t)), fontsize=7, xytext=(6, 4), textcoords="offset points")
    if name.startswith(("Q/S", "Q/(N", "A  ", "N/A")): ax.set_xscale("log")
    ro, rp, ra = spear([f(t) for t in to], [diff(O, t) for t in to]), spear([f(t) for t in tp], [diff(P, t) for t in tp]), spear([f(t) for t in to + tp], [diff(O, t) for t in to] + [diff(P, t) for t in tp])
    ax.set_title(f"{name}\nSpearman: 自分 {ro:+.2f}(n={len(to)}) / 論文 {rp:+.2f}(n={len(tp)}) / 合わせ {ra:+.2f}", loc="left", fontsize=9, fontweight="bold", color=INK); ax.set_ylabel("(MAGPO − Sable) ÷ 最良手法" if ax in axs[[0, 3]] else "", fontsize=8, color=INK2)
    print(f"{name:42s} 自分 {ro:+.2f}  論文 {rp:+.2f}  合わせ {ra:+.2f}")
ax = axs[5]; ax.axis("off")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=c, label=k, ms=8) for k, c in COL.items() if k != "xlarge"] + [Line2D([], [], marker=m, ls="", color="#888", label=f"{a} agent", ms=8) for a, m in MK.items()] + \
    [Line2D([], [], marker="o", ls="", color="#888", markeredgecolor="black", ms=11, label="自分(3 seed)"), Line2D([], [], marker="o", ls="", color="#bbb", ms=7, label="論文(10 seed)")]
ax.legend(handles=h, frameon=False, fontsize=10, loc="center left", ncol=2)
fig.suptitle("密度の定義を変えて、MAGPO − Sable の差との関係を比べる(色 = 地図の大きさ、形 = agent 数。自分は大きい印)", fontsize=11)
out = os.path.join(ROOT, "figures", "06_rware_scaling"); f = os.path.join(out, f"{NUM}_rware_density_definitions.png"); fig.savefig(f, dpi=125, facecolor=SURF); print(f)
print("Q/N(agent あたりの要求数)と Q/(N·A) の関係: 通常のタスクは Q = N なので Q/(N·A) = 1/A(面積だけ)。-hard は Q = N/2、-easy は Q = 8。")
for t in sorted(set(to) | set(tp), key=area): print(f"  {t:16s} A={area(t):4d} N={qsize(t)[1]} Q={qsize(t)[0]:2d}  Q/(N·A)={qsize(t)[0] / (qsize(t)[1] * area(t)):.5f}  (1/A={1 / area(t):.5f})")
