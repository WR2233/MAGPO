"""密度・地図・agent 数の実験(RWARE、3 手法 × seed 1-3、1 倍、全タスク medium-4ag のハイパーパラメータ行)の結果を図にする。
実験 1: large(3×5)・4 agent で要求数 1/4/6/16。実験 2: 要求の密度をほぼ一定(2.5〜3%)にして地図の大きさを変える。実験 3: medium・要求 4 で agent 数 2/4/8。
指標: 学習中の評価 return の最後 10 点(1 倍の終点まで)の平均を seed ごとに出す。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_density_exp.py [--num 95]"""
import glob, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LABEL, COLOR, SURF, INK, INK2, GRID
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); END = 19988480
NUM = int(sys.argv[sys.argv.index("--num") + 1]) if "--num" in sys.argv else 95
SHELVES = {"tiny": 32, "small": 80, "medium": 144, "large": 224}
SYS = ["magpo", "sable", "mappo"]

def final(p):
    d = json.load(open(p)); a = next(iter(next(iter(next(iter(d.values())).values())).values()))
    sd = next(v for k, v in a.items() if k.startswith("seed_"))
    ks = sorted((int(k.split("_")[1]), k) for k in sd if k.startswith("step_"))
    st = np.array([sd[k]["step_count"] for _, k in ks]); y = np.array([np.mean(sd[k]["mean_episode_return"]) for _, k in ks])
    return y[st <= END][-10:].mean()

val = {}   # (size, agents, q, system) -> [seed ごとの値]
for root in ("results_density", "results_fault"):
    for p in glob.glob(os.path.join(ROOT, "runs", root, "rware_*_s*", "json", "**", "metrics.json"), recursive=True):
        m = re.search(r"rware_(\w+?)_(tiny|small|medium|large)-(\d)ag(?:-q(\d+))?_s(\d+)/", p)
        if not m: continue
        s, size, ag, q, seed = m[1].replace("magpoold", "magpo"), m[2], int(m[3]), m[4], int(m[5])
        if q is None:
            if (size, ag) != ("medium", 4): continue          # medium-4ag(要求 4)だけ、統一行の run として使う
            q = "4"
        val.setdefault((size, ag, int(q), s), []).append(final(p))

def series(keys):   # keys: [(size, ag, q)] -> {system: [(mean, vals)]}
    return {s: [(np.mean(val[k + (s,)]), np.array(val[k + (s,)])) if k + (s,) in val else (np.nan, np.array([])) for k in keys] for s in SYS}

EXPS = [
    ("実験 1: 要求数(large 3×5、4 agent、棚 224)", [("large", 4, q) for q in (1, 4, 6, 16)], [f"{q}\n({q / 224:.1%})" for q in (1, 4, 6, 16)], "要求数(密度)"),
    ("実験 2: 密度を約 2.5〜3% にして地図を変える(4 agent)", [("tiny", 4, 1), ("small", 4, 2), ("medium", 4, 4), ("large", 4, 6)],
     [f"tiny\n{1 / 32:.1%}", f"small\n{2 / 80:.1%}", f"medium\n{4 / 144:.1%}", f"large\n{6 / 224:.1%}"], "地図の大きさ(要求の密度)"),
    ("実験 3: agent 数(medium 2×5、要求 4)", [("medium", 2, 4), ("medium", 4, 4), ("medium", 8, 4)], ["2", "4", "8"], "agent 数"),
]
fig, axs = plt.subplots(2, 3, figsize=(16, 8.4), facecolor=SURF, layout="constrained", gridspec_kw={"height_ratios": [1.3, 1]})
for c, (title, keys, xl, xlab) in enumerate(EXPS):
    S = series(keys); x = np.arange(len(keys)); ax = axs[0, c]; ax.set_facecolor(SURF)
    for si, s in enumerate(SYS):
        off = (si - 1) * 0.13; m = np.array([v[0] for v in S[s]])
        ax.plot(x + off, m, "-o", color=COLOR[s], lw=1.8, ms=6, label=LABEL[s])
        for i, (_, v) in enumerate(S[s]): ax.scatter(np.full(len(v), i + off), v, s=14, color=COLOR[s], alpha=.35, zorder=1)
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=9); ax.set_xlabel(xlab, color=INK2); ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.grid(axis="y", color=GRID); ax.set_ylabel("最終 return(最後 10 評価の平均、点は seed)" if c == 0 else "", color=INK2)
    if c == 0: ax.legend(frameon=False)
    ax = axs[1, c]; ax.set_facecolor(SURF); d = []
    for i in range(len(keys)):
        a, b = S["magpo"][i][0], S["sable"][i][0]; best = np.nanmax([S[s][i][0] for s in SYS]); d.append((a - b) / best if best > 0 else np.nan)
    ax.bar(x, d, color=["#2a78d6" if v >= 0 else "#008300" for v in d], width=.55)
    for i, v in enumerate(d): ax.text(i, v + (0.02 if v >= 0 else -0.02), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=10, color=INK)
    ax.axhline(0, color=INK2, lw=.8); ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=9); ax.grid(axis="y", color=GRID)
    ax.set_ylim(-1.05, 0.7); ax.set_ylabel("(MAGPO − Sable) / 最良手法" if c == 0 else "", color=INK2); ax.set_xlabel(xlab, color=INK2)
    for k in range(len(keys)):
        print(title[:6], keys[k], {s: (round(S[s][k][0], 1), len(S[s][k][1])) for s in SYS})
fig.suptitle("RWARE 密度・地図・agent 数の実験(1 倍、全タスク medium-4ag のハイパーパラメータ行、3 seed)。下段: 青 = MAGPO が上、緑 = Sable が上", fontsize=12, color=INK)
out = os.path.join(ROOT, "figures", "06_rware_scaling", f"{NUM}_rware_density_experiments.png"); fig.savefig(out, dpi=130, facecolor=SURF); print(out)
