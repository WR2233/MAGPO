"""報酬の密度(リクエスト数 ÷ 棚の数)と、MAGPO − Sable の差。自分の実験(1 倍・3 seed)を論文(10 seed)に重ねる。
自分: runs/results_fault(1 倍)と runs/results_x2_rware(large-4ag 系は 2 倍の run の 2000 万ステップ時点)。
論文: experiment_data.json。縦軸 = (MAGPO − Sable) ÷ そのタスクの最良手法(MAGPO・Sable・MAPPO のうち)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_density_own_vs_paper.py [--num 85]"""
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
NUM = int(sys.argv[sys.argv.index("--num") + 1]) if "--num" in sys.argv else 85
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
for root in ("results_fault", "results_x2_rware"):
    for p in glob.glob(os.path.join(ROOT, "runs", root, "rware_*_s*", "json", "**", "metrics.json"), recursive=True):
        m = re.search(r"rware_(\w+?)_((?:tiny|small|medium|large)-\dag(?:-hard)?)_s\d/", p)
        if not m or (root == "results_x2_rware") != (m[2] in ("large-4ag", "large-4ag-hard")): continue
        d = json.load(open(p)); a = next(iter(next(iter(next(iter(d.values())).values())).values()))
        O.setdefault(m[2], {}).setdefault(m[1].replace("magpoold", "magpo"), []).append(curve_final(next(v for k, v in a.items() if k.startswith("seed_")), END))
O = {t: {s: np.mean(v) for s, v in d.items()} for t, d in O.items() if len(d) == 3}
dens = lambda t: qsize(t)[0] / SH[t.split("-")[0]]
diff = lambda R, t: (R[t]["magpo"] - R[t]["sable"]) / max(R[t][s] for s in SYS)

fig, ax = plt.subplots(figsize=(9.8, 5.8), facecolor=SURF)
ax.axhline(0, color=INK2, lw=0.8)
for t in P:
    if t == "xlarge-4ag-hard": continue   # 値が 0 付近で比が極端
    ax.scatter(dens(t), diff(P, t), s=70, marker="o", color="#b0b0b0", edgecolor="white", lw=0.8, zorder=2, label="論文(10 seed)" if t == "tiny-2ag" else None)
for t in O:
    ax.scatter(dens(t), diff(O, t), s=130, marker="D", color="#0e3d7e", edgecolor="white", lw=1, zorder=4, label="自分の実験(3 seed)" if t == "tiny-2ag" else None)
    ax.annotate(t, (dens(t), diff(O, t)), fontsize=7.5, color="#0e3d7e", xytext=(6, 5), textcoords="offset points")
xs = np.array([dens(t) for t in O]); ys = np.array([diff(O, t) for t in O]); b, a0 = np.polyfit(np.log(xs), ys, 1)
g = np.geomspace(xs.min(), xs.max(), 50); ax.plot(g, a0 + b * np.log(g), color="#0e3d7e", lw=1, ls="--", alpha=0.6, label="自分の実験の近似直線")
ax.set_xscale("log"); ax.set_xticks([0.01, 0.02, 0.05, 0.1]); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: "")); ax.set_ylim(-0.5, 0.6)
ax.set_xlabel("リクエストの密度(リクエスト数 ÷ 棚の数。右ほど報酬が出やすい)", fontsize=9, color=INK2)
ax.set_ylabel("(MAGPO − Sable) ÷ 最良手法(上 = MAGPO が上)", fontsize=9, color=INK2)
ax.tick_params(colors=INK2); [ax.spines[s].set_visible(False) for s in ("top", "right")]; ax.legend(frameon=False, fontsize=8.5, loc="upper right")
ax.set_title("RWARE: 報酬の密度と MAGPO − Sable。自分の実験(1 倍、3 seed)と論文(10 seed)", loc="left", fontsize=9.5, fontweight="bold", color=INK)
fig.tight_layout(); out = os.path.join(ROOT, "figures", "06_rware_scaling"); f = os.path.join(out, f"{NUM}_rware_density_own_vs_paper.png"); fig.savefig(f, dpi=140, facecolor=SURF); print(f)
for t in sorted(O, key=dens, reverse=True): print(f"{t:16s} 密度 {dens(t):5.1%}  自分 {diff(O, t):+.2f}  論文 {diff(P, t):+.2f}")
