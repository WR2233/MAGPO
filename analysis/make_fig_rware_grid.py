"""RWARE の地図の大きさ × agent 数の格子で、手法ごとの最終 return を比べる。
データ: runs/results_fault(1 倍)、runs/results_x2_rware(large-4ag は 2 倍の run の 2000 万ステップ時点を 1 倍の代わりに使う)。
指標: 学習中の評価 return の最後 10 点(1 倍の終点まで)の平均を seed ごとに出し、seed 平均と標準偏差。
上段: 絶対値。下段: 各マスで最良手法を 1 とした比(マスごとに桁が違うため)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_grid.py [--num 78]"""
import glob, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LABEL, SURF, INK, INK2
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NUM = int(sys.argv[sys.argv.index("--num") + 1]) if "--num" in sys.argv else 78
SIZES = [("tiny", "1×3"), ("small", "2×3"), ("medium", "2×5"), ("large", "3×5")]   # 棚の 行×列
AGENTS = [2, 4, 6, 8]; SYS = ["magpo", "sable", "mappo"]; END = 19988480  # 1 倍の終点(2000 万ステップ)

def final(p):
    d = json.load(open(p)); a = next(iter(next(iter(next(iter(d.values())).values())).values()))
    sd = next(v for k, v in a.items() if k.startswith("seed_"))
    ks = sorted((int(k.split("_")[1]), k) for k in sd if k.startswith("step_"))
    st = np.array([sd[k]["step_count"] for _, k in ks]); y = np.array([np.mean(sd[k]["mean_episode_return"]) for _, k in ks])
    return y[st <= END][-10:].mean()

val = {}; src = {}  # (size, agents, system) -> [seed ごとの値]
for root in ("results_fault", "results_x2_rware"):
    for p in glob.glob(os.path.join(ROOT, "runs", root, "rware_*_s*", "json", "**", "metrics.json"), recursive=True):
        m = re.search(r"rware_(\w+?)_(tiny|small|medium|large)-(\d)ag_s(\d+)/", p)   # -hard / -easy は除く
        if not m: continue
        s, size, ag, seed = m[1].replace("magpoold", "magpo"), m[2], int(m[3]), int(m[4])
        if root == "results_x2_rware" and (size, ag) != ("large", 4): continue
        if root == "results_fault" and (size, ag) == ("large", 4): continue
        val.setdefault((size, ag, s), []).append(final(p)); src[(size, ag)] = "2x" if root == "results_x2_rware" else "1x"

CM = LinearSegmentedColormap.from_list("b", ["#ffffff", "#9dc8f7", "#338ced", "#0e3d7e"])
fig, axs = plt.subplots(2, 3, figsize=(15, 8.6), facecolor=SURF, layout="constrained")
best = {}
for i, (size, _) in enumerate(SIZES):
    for j, ag in enumerate(AGENTS):
        ms = [np.mean(val[(size, ag, s)]) for s in SYS if (size, ag, s) in val]
        if ms: best[(i, j)] = max(ms)
for r in range(2):
    for c, s in enumerate(SYS):
        ax = axs[r, c]; G = np.full((len(SIZES), len(AGENTS)), np.nan)
        for i, (size, _) in enumerate(SIZES):
            for j, ag in enumerate(AGENTS):
                if (size, ag, s) in val:
                    v = np.array(val[(size, ag, s)]); G[i, j] = v.mean() if r == 0 else v.mean() / best[(i, j)]
        vmax = np.nanmax(G) if r == 0 else 1.0
        im = ax.imshow(np.ma.masked_invalid(G), cmap=CM, vmin=0, vmax=vmax, aspect="auto")
        for i, (size, _) in enumerate(SIZES):
            for j, ag in enumerate(AGENTS):
                if np.isnan(G[i, j]):
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="///", ec="#d0d0d0", lw=0)); continue
                v = np.array(val[(size, ag, s)]); txt = f"{v.mean():.1f}\n±{v.std(ddof=1):.1f}" if r == 0 else f"{G[i, j]:.2f}"
                ax.text(j, i, txt + ("*" if src[(size, ag)] == "2x" else ""), ha="center", va="center", fontsize=9,
                        color="white" if G[i, j] / vmax > 0.55 else INK)
        ax.set_xticks(range(len(AGENTS))); ax.set_xticklabels([f"{a}" for a in AGENTS]); ax.set_yticks(range(len(SIZES)))
        ax.set_yticklabels([f"{n}\n({d})" for n, d in SIZES], fontsize=8)
        ax.tick_params(colors=INK2, length=0)
        if r == 1: ax.set_xlabel("agent 数", fontsize=9, color=INK2)
        if c == 0: ax.set_ylabel("地図の大きさ(棚の 行×列)", fontsize=9, color=INK2)
        ax.set_title(f"{LABEL[s]}" + ("  最終 return" if r == 0 else "  最良手法に対する比"), loc="left", fontsize=10, fontweight="bold", color=INK)
        for sp in ax.spines.values(): sp.set_color("#d0d0d0")
fig.suptitle("RWARE: 地図の大きさ × agent 数(1 倍学習の最後 10 評価の平均。斜線 = 未実施。* = 2 倍の run の 2000 万ステップ時点)", fontsize=11, color=INK)
out = os.path.join(ROOT, "figures", "06_rware_scaling"); os.makedirs(out, exist_ok=True)
f = os.path.join(out, f"{NUM}_rware_grid_size_x_agents.png"); fig.savefig(f, dpi=140); print(f)
for (size, ag, s), v in sorted(val.items()): print(size, ag, s, len(v), [round(x, 1) for x in v])

# ---- 手法間の差のヒートマップ(赤 = 左の手法が上、青 = 右の手法が上) ----
from matplotlib.colors import TwoSlopeNorm
PAIRS = [("magpo", "mappo"), ("sable", "mappo"), ("magpo", "sable")]
RB = LinearSegmentedColormap.from_list("rb", ["#2c6fbb", "#ffffff", "#d9534f"])
fig, axs = plt.subplots(2, 3, figsize=(15, 8.6), facecolor=SURF, layout="constrained")
for r in range(2):
    for c, (a, b) in enumerate(PAIRS):
        ax = axs[r, c]; G = np.full((len(SIZES), len(AGENTS)), np.nan)
        for i, (size, _) in enumerate(SIZES):
            for j, ag in enumerate(AGENTS):
                if (size, ag, a) in val and (size, ag, b) in val:
                    d = np.mean(val[(size, ag, a)]) - np.mean(val[(size, ag, b)])
                    G[i, j] = d if r == 0 else d / best[(i, j)]   # 下段は最良手法で割った差
        lim = np.nanmax(np.abs(G)) if np.isfinite(G).any() else 1
        ax.imshow(np.ma.masked_invalid(G), cmap=RB, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
        for i, (size, _) in enumerate(SIZES):
            for j, ag in enumerate(AGENTS):
                if np.isnan(G[i, j]):
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="///", ec="#d0d0d0", lw=0)); continue
                ax.text(j, i, (f"{G[i, j]:+.1f}" if r == 0 else f"{G[i, j]:+.2f}") + ("*" if src[(size, ag)] == "2x" else ""),
                        ha="center", va="center", fontsize=10, color=INK)
        ax.set_xticks(range(len(AGENTS))); ax.set_xticklabels([f"{x}" for x in AGENTS]); ax.set_yticks(range(len(SIZES)))
        ax.set_yticklabels([f"{n}\n({d})" for n, d in SIZES], fontsize=8); ax.tick_params(colors=INK2, length=0)
        if r == 1: ax.set_xlabel("agent 数", fontsize=9, color=INK2)
        if c == 0: ax.set_ylabel("地図の大きさ(棚の 行×列)", fontsize=9, color=INK2)
        ax.set_title(f"{LABEL[a]} − {LABEL[b]}" + ("(return の差)" if r == 0 else("(差 ÷ そのマスの最良手法)")), loc="left", fontsize=10, fontweight="bold", color=INK)
        for sp in ax.spines.values(): sp.set_color("#d0d0d0")
fig.suptitle("RWARE: 手法間の差(赤 = 左の手法が上、青 = 右の手法が上。斜線 = 未実施、* = 2 倍の run の 2000 万ステップ時点)", fontsize=11, color=INK)
f = os.path.join(out, f"{NUM + 1}_rware_grid_method_differences.png"); fig.savefig(f, dpi=140); print(f)
