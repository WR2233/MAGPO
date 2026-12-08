"""単一 agent 停止の評価(eval_fault.py の CSV)を図にする。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_fault.py <CSVディレクトリ> --env rware --task tiny-4ag [--outdir figures]
上段は絶対値(episode return)、下段は正規化 return(停止なしで割った比)。比だけだと停止なしが強い手法ほど悪く見えるので、必ず並べて読む。
列: 最良点の return vs p / 最終点の return vs p(agent 平均。帯は seed 間の最小〜最大)/ p=1 で停止させる agent ごとの値(最良点)"""
import argparse, csv, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]  # 日本語ラベル用(macOS)

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--env", required=True); ap.add_argument("--task", required=True)
ap.add_argument("--outdir", default="figures/04_with_fault"); ap.add_argument("--num", default="20", help="図の通し番号(figures/ の命名規則 NN_名前.png)")
a = ap.parse_args()

# 手法ごとの見た目: 色は同じ手法族に同じ色、guider は破線 + 別マーカー(色だけに頼らない)
STYLE = {
    "magpo_student": ("MAGPO student", "#257de0", "-", "o"),
    "magpo_guider": ("MAGPO guider", "#257de0", (0, (4, 2)), "s"),
    "sable": ("Sable", "#f47230", "-", "^"),
    "mappo": ("MAPPO", "#00b894", "-", "D"),
}
INK, INK2, GRID, SURF = "#1a1a1a", "#6b6b6b", "#e6e6e6", "#ffffff"

rows = []
for f in glob.glob(os.path.join(a.dir, "*.csv")):
    with open(f, newline="") as fh:
        rows += [r for r in csv.DictReader(fh) if r["env"] == a.env and r["task"] == a.task]
base = {(r["method"], r["ckpt"], r["seed"]): float(r["mean"]) for r in rows if r["agent"] == ""}
# (method, ckpt, seed, agent, p) -> (絶対値, 比)。p=0 は停止なし(全 agent 共通)
agents = sorted({int(r["agent"]) for r in rows if r["agent"] != ""})
val = {}
for r in rows:
    b = base.get((r["method"], r["ckpt"], r["seed"]))
    if not b or b <= 0:
        continue
    for ag in (agents if r["agent"] == "" else [int(r["agent"])]):
        val[(r["method"], r["ckpt"], r["seed"], ag, float(r["p"]))] = (float(r["mean"]), float(r["mean"]) / b)
ps = sorted({k[4] for k in val})

def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)

fig, axs = plt.subplots(2, 3, figsize=(15, 8.4), facecolor=SURF, gridspec_kw={"width_ratios": [1, 1, 1.15]})
ms = [m for m in STYLE if any(k[0] == m for k in val)]
w = 0.8 / len(ms)
top = max(v[0] for v in val.values()) * 1.12
for row, (idx, ylabel, ymax) in enumerate([(0, "episode return(絶対値)", top), (1, "正規化 return(停止あり / 停止なし)", 1.12)]):
    for col, (ckpt, title) in enumerate([("best", "最良点のモデル"), ("final", "最終点のモデル")]):
        ax = axs[row, col]; style(ax)
        for m in ms:
            lab, c, ls, mk = STYLE[m]
            seeds = sorted({k[2] for k in val if k[0] == m and k[1] == ckpt})
            if not seeds: continue
            per_seed = np.array([[np.mean([val[(m, ckpt, s, ag, p)][idx] for ag in agents]) for p in ps] for s in seeds])
            ax.fill_between(ps, per_seed.min(0), per_seed.max(0), color=c, alpha=0.10, lw=0)
            ax.plot(ps, per_seed.mean(0), color=c, ls=ls, lw=2, marker=mk, ms=6, mfc=c, mec=SURF, mew=1.5, label=lab)
        ax.set_title(title, fontsize=10, color=INK, loc="left", fontweight="bold")
        ax.set_xticks(ps); ax.set_xticklabels([f"{p:g}" for p in ps]); ax.set_ylim(0, ymax)
        if row == 1:
            ax.axhline(1, color=INK2, lw=0.8, ls=":")
            ax.set_xlabel("停止の確率 p(1 agent が固定で停止)", fontsize=8, color=INK2)
    axs[row, 0].set_ylabel(ylabel, fontsize=9, color=INK2)
    ax = axs[row, 2]; style(ax)
    for i, m in enumerate(ms):
        lab, c, ls, mk = STYLE[m]
        seeds = sorted({k[2] for k in val if k[0] == m and k[1] == "best"})
        vals = [[val[(m, "best", s, ag, 1.0)][idx] for s in seeds] for ag in agents]
        mu = [np.mean(v) for v in vals]; sd = [np.std(v, ddof=1) if len(v) > 1 else 0 for v in vals]
        x = np.arange(len(agents)) + (i - (len(ms) - 1) / 2) * w
        hatch = "////" if m == "magpo_guider" else None
        ax.bar(x, mu, w * 0.88, color=c, alpha=0.9 if hatch is None else 0.55, hatch=hatch, edgecolor=SURF if hatch is None else c, lw=0.8)
        ax.errorbar(x, mu, yerr=sd, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5)
    ax.set_xticks(np.arange(len(agents))); ax.set_xticklabels([f"agent {g}" for g in agents], fontsize=7 if len(agents) > 5 else 8)
    ax.set_ylim(0, ymax); ax.set_title("p=1 で停止させる agent 別(最良点)", fontsize=10, color=INK, loc="left", fontweight="bold")
axs[0, 0].legend(fontsize=8, frameon=False, loc="lower left")
fig.suptitle(f"{a.env} {a.task}: 単一 agent 停止への頑健性(上: 絶対値、下: 比。seed 平均、帯・誤差棒は seed 間のばらつき)", fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.96))
os.makedirs(a.outdir, exist_ok=True)
out = os.path.join(a.outdir, f"{a.num}_fault_{a.env}_{a.task.replace('-', '_')}_robustness.png")
fig.savefig(out, dpi=160, facecolor=SURF); print(out)
