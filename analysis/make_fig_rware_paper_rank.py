"""論文(experiment_data.json)の RWARE 15 タスクで、MAGPO・Sable・MAPPO の順位を可視化する。
指標: 各 seed の学習曲線の最後 10 評価の平均 → 10 seed の平均と標準偏差(論文の 1 倍学習)。
図1: タスク × 手法の順位のヒートマップ(色 = 順位、文字 = 値±標準偏差、* = 上位2手法の差が標準誤差の 2 倍未満 = 差が不確か)。
図2: 地図の大きさ × タスクの種類で、MAGPO と Sable の差(赤 = MAGPO が上、青 = Sable が上)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_paper_rank.py [--num 80]"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LABEL, SURF, INK, INK2
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NUM = int(sys.argv[sys.argv.index("--num") + 1]) if "--num" in sys.argv else 80
SYS = ["sable", "magpo", "mappo"]
D = json.load(open(os.path.join(ROOT, "experiment_data", "experiment_data.json")))["RobotWarehouse"]

def final(v):
    vals = []
    for k, sv in v.items():
        if k.startswith("seed_"):
            ks = sorted((int(x[5:]), x) for x in sv if x.startswith("step_"))
            vals.append(np.mean([np.mean(sv[x]["mean_episode_return"]) for _, x in ks][-10:]))
    return np.mean(vals), np.std(vals, ddof=1), len(vals)

SIZE = {"tiny": (1, 3), "small": (2, 3), "medium": (2, 5), "large": (3, 5), "xlarge": (4, 5)}
def key(t):  # 大きさ → agent 数 → 通常/hard の順
    size, rest = t.split("-", 1); ag = int(rest[0]); return (list(SIZE).index(size), ag, "hard" in t)
tasks = sorted((t for t in D if t != "tiny-4ag-easy"), key=key)
R = {t: {s: final(D[t][s]) for s in SYS} for t in tasks}
n = {R[t][s][2] for t in tasks for s in SYS}; print("seed 数:", n)

RC = LinearSegmentedColormap.from_list("rank", ["#0e3d7e", "#6aa8e8", "#e8f0fa"])
fig, ax = plt.subplots(figsize=(8.2, 9.5), facecolor=SURF)
for i, t in enumerate(tasks):
    order = sorted(SYS, key=lambda s: -R[t][s][0]); rank = {s: order.index(s) for s in SYS}
    (m1, s1, n1), (m2, s2, n2) = R[t][order[0]], R[t][order[1]]
    unsure = (m1 - m2) < 2 * np.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)   # 1 位と 2 位の差が標準誤差の 2 倍未満
    for j, s in enumerate(SYS):
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc=RC(rank[s] / 2), ec="white", lw=2))
        m, sd, _ = R[t][s]
        ax.text(j, i, f"{m:.1f}\n±{sd:.1f}" + ("*" if (rank[s] == 0 and unsure) else ""), ha="center", va="center", fontsize=8.5,
                color="white" if rank[s] == 0 else INK)
ax.set_xlim(-.5, 2.5); ax.set_ylim(len(tasks) - .5, -.5)
ax.set_xticks(range(3)); ax.set_xticklabels([LABEL[s] for s in SYS], fontsize=10, fontweight="bold"); ax.xaxis.tick_top()
ax.set_yticks(range(len(tasks))); ax.set_yticklabels([f"{t}  ({SIZE[t.split('-')[0]][0]}×{SIZE[t.split('-')[0]][1]})" for t in tasks], fontsize=8.5)
ax.tick_params(length=0, colors=INK)
for sp in ax.spines.values(): sp.set_visible(False)
prev = None
for i, t in enumerate(tasks):   # 大きさの区切り線
    sz = t.split("-")[0]
    if prev and sz != prev: ax.axhline(i - .5, color=INK2, lw=1.2)
    prev = sz
wins = {s: sum(1 for t in tasks if max(SYS, key=lambda x: R[t][x][0]) == s) for s in SYS}
fig.suptitle("RWARE(論文、1 倍学習、10 seed): 順位(濃い = 1 位)\n" + " / ".join(f"{LABEL[s]} 1位 {wins[s]}/{len(tasks)}" for s in SYS) + "   * = 1 位と 2 位の差が不確か",
             fontsize=10.5, color=INK, y=0.985)
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = os.path.join(ROOT, "figures", "06_rware_scaling"); os.makedirs(out, exist_ok=True)
f = os.path.join(out, f"{NUM}_rware_paper_rank_by_task.png"); fig.savefig(f, dpi=140, facecolor=SURF); print(f)

# 図2: 大きさ × タスクの種類で MAGPO − Sable
VAR = ["2ag", "2ag-hard", "4ag", "4ag-hard", "6ag", "8ag", "8ag-hard"]
RB = LinearSegmentedColormap.from_list("rb", ["#2c6fbb", "#ffffff", "#d9534f"])
sizes = list(SIZE); G = np.full((len(sizes), len(VAR)), np.nan)
for i, sz in enumerate(sizes):
    for j, v in enumerate(VAR):
        t = f"{sz}-{v}"
        if t in R: best = max(R[t][s][0] for s in SYS); G[i, j] = (R[t]["magpo"][0] - R[t]["sable"][0]) / best
fig, ax = plt.subplots(figsize=(10.5, 4.6), facecolor=SURF)
lim = np.nanmax(np.abs(G)); ax.imshow(np.ma.masked_invalid(G), cmap=RB, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
for i, sz in enumerate(sizes):
    for j, v in enumerate(VAR):
        t = f"{sz}-{v}"
        if t not in R:
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="///", ec="#d0d0d0", lw=0)); continue
        ax.text(j, i, f"{G[i, j]:+.2f}\n({R[t]['magpo'][0]:.1f} / {R[t]['sable'][0]:.1f})", ha="center", va="center", fontsize=8.5, color=INK)
ax.set_xticks(range(len(VAR))); ax.set_xticklabels(["agent 2", "agent 2\nhard", "agent 4", "agent 4\nhard", "agent 6", "agent 8", "agent 8\nhard"], fontsize=9)
ax.set_yticks(range(len(sizes))); ax.set_yticklabels([f"{s}\n({SIZE[s][0]}×{SIZE[s][1]})" for s in sizes], fontsize=9); ax.tick_params(colors=INK2, length=0)
for sp in ax.spines.values(): sp.set_color("#d0d0d0")
ax.set_title("RWARE(論文): MAGPO − Sable(差 ÷ そのタスクの最良手法)\n赤 = MAGPO が上、青 = Sable が上。括弧内は MAGPO / Sable の return。斜線 = 論文に無い",
             loc="left", fontsize=9.5, fontweight="bold", color=INK)
fig.tight_layout(); f = os.path.join(out, f"{NUM + 1}_rware_paper_magpo_minus_sable.png"); fig.savefig(f, dpi=140, facecolor=SURF); print(f)

# ---- 報酬の密度の軸を取った図 ----
# タスクごとの agent 数と request_queue_size(configs/env/scenario/*.yaml)。hard は無印の半分(2ag-hard=1, 4ag-hard=2, 8ag-hard=4)
import re
SC = os.path.join(ROOT, "mava", "configs", "env", "scenario")
def cfg(t):
    txt = open(os.path.join(SC, t + ".yaml")).read()
    return int(re.search(r"num_agents:\s*(\d+)", txt)[1]), int(re.search(r"request_queue_size:\s*(\d+)", txt)[1])
SHELVES = {"tiny": 32, "small": 80, "medium": 144, "large": 224, "xlarge": 304}   # 棚の数(Jumanji の生成器で計算)
info = {t: (*cfg(t), SHELVES[t.split("-")[0]]) for t in R}   # (agent 数, リクエスト数, 棚の数)
diff = {t: (R[t]["magpo"][0] - R[t]["sable"][0]) / max(R[t][s][0] for s in SYS) for t in R}

# 図3: agent 数ごとのパネル × (行 = 地図の大きさ、列 = リクエスト数 = agent/2 (hard) か agent (無印))
AGS = [2, 4, 6, 8]
fig, axs = plt.subplots(1, 4, figsize=(15, 4.4), facecolor=SURF, layout="constrained")
for ax, ag in zip(axs, AGS):
    cols = [("hard", f"リクエスト {ag // 2}\n(= agent の半分、hard)"), ("", f"リクエスト {ag}\n(= agent 数、無印)")]
    G = np.full((len(sizes), 2), np.nan)
    for i, sz in enumerate(sizes):
        for j, (suf, _) in enumerate(cols):
            t = f"{sz}-{ag}ag" + ("-hard" if suf else "")
            if t in R: G[i, j] = diff[t]
    ax.imshow(np.ma.masked_invalid(G), cmap=RB, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i, sz in enumerate(sizes):
        for j, (suf, _) in enumerate(cols):
            t = f"{sz}-{ag}ag" + ("-hard" if suf else "")
            if t not in R: ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="///", ec="#d0d0d0", lw=0)); continue
            ax.text(j, i, f"{G[i, j]:+.2f}\n({info[t][1] / info[t][2]:.1%})", ha="center", va="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(2)); ax.set_xticklabels([c[1] for c in cols], fontsize=8); ax.set_yticks(range(len(sizes)))
    ax.set_yticklabels([f"{s}" for s in sizes] if ag == 2 else [], fontsize=9); ax.tick_params(colors=INK2, length=0)
    ax.set_title(f"agent {ag}", loc="left", fontsize=10, fontweight="bold", color=INK)
    for sp in ax.spines.values(): sp.set_color("#d0d0d0")
fig.suptitle("RWARE(論文): MAGPO − Sable(赤 = MAGPO が上、青 = Sable が上)。agent 数 × リクエスト数 × 地図の大きさ。括弧内 = リクエストが棚に占める割合", fontsize=10.5, color=INK)
f = os.path.join(out, f"{NUM + 2}_rware_paper_by_agents_and_requests.png"); fig.savefig(f, dpi=140, facecolor=SURF); print(f)

# 図4: 横軸 = リクエストの密度(リクエスト数 ÷ 棚の数)、縦軸 = MAGPO − Sable
colors = {"tiny": "#6aa8e8", "small": "#338ced", "medium": "#0e3d7e", "large": "#f47230", "xlarge": "#b5451b"}
mk = {2: "o", 4: "s", 6: "^", 8: "D"}
fig, ax = plt.subplots(figsize=(9.5, 5.6), facecolor=SURF)
ax.axhline(0, color=INK2, lw=0.8)
for t in R:
    ag, q, sh = info[t]; sz = t.split("-")[0]
    ax.scatter(q / sh, diff[t], s=80, marker=mk[ag], color=colors[sz], edgecolor="white", lw=0.8, zorder=3)
    if abs(diff[t]) > 0.15 and t != "xlarge-4ag-hard": ax.annotate(t, (q / sh, diff[t]), fontsize=7.5, color=INK2, xytext=(5, 4), textcoords="offset points")
ax.set_xscale("log"); ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2]); ax.set_xticklabels(["1%", "2%", "5%", "10%", "20%"])
ax.set_xlabel("リクエストの密度(リクエスト数 ÷ 棚の数。右ほど報酬が出やすい)", fontsize=9, color=INK2)
ax.set_ylabel("(MAGPO − Sable) ÷ 最良手法(上 = MAGPO が上)", fontsize=9, color=INK2)
ax.tick_params(colors=INK2); [ax.spines[s].set_visible(False) for s in ("top", "right")]
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=c, label=s) for s, c in colors.items()] + [Line2D([], [], marker=mk[a_], ls="", color=INK2, label=f"agent {a_}") for a_ in AGS]
ax.legend(handles=h, frameon=False, fontsize=8, ncol=2, loc="upper right")
ax.set_title("RWARE(論文): リクエストの密度と、MAGPO − Sable の差(xlarge-4ag-hard は値が 0 付近のため省略)", loc="left", fontsize=9.5, fontweight="bold", color=INK)
ax.set_ylim(-0.4, 0.4)
fig.tight_layout(); f = os.path.join(out, f"{NUM + 3}_rware_paper_density_vs_difference.png"); fig.savefig(f, dpi=140, facecolor=SURF); print(f)
print("task: agent, queue, shelves, density, diff"); [print(t, info[t], f"{info[t][1] / info[t][2]:.1%}", f"{diff[t]:+.2f}") for t in sorted(R, key=lambda x: info[x][1] / info[x][2])]

# 図5: 横軸 = リクエストの密度、縦軸 = agent 数、色 = MAGPO − Sable(密度と agent 数の両方を見る)
from matplotlib.ticker import FuncFormatter
fig, axs = plt.subplots(1, 2, figsize=(15, 5.4), facecolor=SURF, layout="constrained")
for ax, (xl, xf) in zip(axs, [("リクエストの密度(リクエスト数 ÷ 棚の数)", lambda t: info[t][1] / info[t][2]),
                              ("agent 1 台あたりのリクエストの密度(リクエスト数 ÷ 棚の数 ÷ agent 数)", lambda t: info[t][1] / info[t][2] / info[t][0])]):
    order = sorted((t for t in R if t != "xlarge-4ag-hard"), key=xf)   # 値が 0 付近で比が極端になる xlarge-4ag-hard は外す
    for k, t in enumerate(order):
        ag, q, sh = info[t]; sz = t.split("-")[0]
        ax.scatter(xf(t), ag, s=230, marker="s", color=RB(TwoSlopeNorm(0, -0.4, 0.4)(np.clip(diff[t], -0.4, 0.4))), edgecolor=colors[sz], lw=2.0, zorder=3)
        ax.annotate(f"{t.replace('-hard', '-h')}\n{diff[t]:+.2f}", (xf(t), ag), fontsize=6.5, color=INK, xytext=(0, 14 if k % 2 == 0 else -22), textcoords="offset points", ha="center", zorder=4)
    ax.set_xscale("log"); ax.set_yticks(AGS); ax.set_ylim(1, 9.3)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1%}")); ax.set_xticks([0.005, 0.01, 0.02, 0.05, 0.1] if ax is axs[0] else [0.002, 0.005, 0.01, 0.02, 0.03])
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_xlabel(xl, fontsize=9, color=INK2); ax.set_ylabel("agent 数", fontsize=9, color=INK2); ax.tick_params(colors=INK2)
    [ax.spines[s_].set_visible(False) for s_ in ("top", "right")]; ax.grid(alpha=0.25); ax.margins(x=0.1)
h = [Line2D([], [], marker="s", ls="", mfc="white", mec=c, mew=2, ms=9, label=s) for s, c in colors.items()]
fig.legend(handles=h, frameon=False, fontsize=8, title="枠の色 = 地図の大きさ", title_fontsize=8, loc="outside lower center", ncol=5)
fig.suptitle("RWARE(論文): MAGPO − Sable(赤 = MAGPO が上、青 = Sable が上)。左: 棚あたりの密度 × agent 数、右: agent 1 台あたりの密度 × agent 数", fontsize=10.5, color=INK)
f = os.path.join(out, f"{NUM + 4}_rware_paper_density_x_agents.png"); fig.savefig(f, dpi=140, facecolor=SURF); print(f)
