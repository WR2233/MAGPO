"""KL の向きを論文の式(Eq.10: D_KL(learner||guider))に直した MAGPO と、元の向きの MAGPO(旧版)、論文を重ねる。
データ: runs/results_klrev(修正版)、runs/results_old(CoordSum 元の向き 4 seed)、runs/results_deltadef(RWARE 元の向き)、experiment_data.json(論文)。
出力: figures/15_klrev_curves.png, 16_klrev_final.png
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_klrev.py"""
import glob, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SURF, INK, INK2, style_ax

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "figures", "03_ablation"); os.makedirs(OUT, exist_ok=True)
C_ORIG, C_REV = "#2a78d6", "#eb6834"
CS = ["3x10-30", "3x30-50", "5x20-80", "8x15-100"]
PANELS = [("coordsum", t) for t in CS] + [("rware", "tiny-4ag")]


def curve(sd):
    ks = sorted((int(k.split("_")[1]), k) for k in sd if k.startswith("step_"))
    return np.array([sd[k]["step_count"] for _, k in ks]), np.array([np.mean(sd[k]["mean_episode_return"]) for _, k in ks])


def load(root, system):
    out = {}
    for p in glob.glob(os.path.join(ROOT, "runs", root, "*", "json", "**", "metrics.json"), recursive=True):
        m = re.search(rf"/(rware|coordsum)_{system}_(.+)_s(\d+)/json", p)
        if not m: continue
        d = json.load(open(p)); a = next(iter(next(iter(next(iter(d.values())).values())).values()))
        sd = next(v for k, v in a.items() if k.startswith("seed_"))
        out.setdefault((m[1], m[2]), []).append(curve(sd))
    return {k: (v[0][0], np.array([y for _, y in v])) for k, v in out.items()}


pj = json.load(open(os.path.join(ROOT, "experiment_data", "experiment_data.json")))
def paper(env, task):
    d = pj["RobotWarehouse" if env == "rware" else "CoordSum"][task if env == "rware" else "CoordSum-" + task]["magpo"]
    ss = [curve(v) for k, v in d.items() if k.startswith("seed_")]
    n = min(len(s[1]) for s in ss); return ss[0][0][:n], np.array([s[1][:n] for s in ss])

rev = load("results_klrev", "magpoklrev")
orig = load("results_old", "magpoold"); orig.update({k: v for k, v in load("results_deltadef", "magpoold").items() if k[0] == "rware"})
fin = lambda y: y[..., -10:].mean(-1)

# ---- 図 15: 学習曲線 ----
fig, axs = plt.subplots(2, 3, figsize=(13, 7), facecolor=SURF)
for ax, (env, t) in zip(axs.flat, PANELS):
    style_ax(ax, 9); ax.set_title(f"{env} {t}", fontsize=11, color=INK, loc="left")
    ps, py = paper(env, t); ax.plot(ps / 1e7, py.mean(0), color=INK, lw=1.4, ls="--", label="paper (10 seeds)")
    s, y = orig[(env, t)]; x = s / 1e7
    ax.plot(x, y.mean(0), color=C_ORIG, lw=1.8, label=f"original KL (n={len(y)})")
    if len(y) > 1: ax.fill_between(x, y.mean(0) - y.std(0, ddof=1), y.mean(0) + y.std(0, ddof=1), color=C_ORIG, alpha=0.14, lw=0)
    s, y = rev[(env, t)]; x = s / 1e7
    for yy in y: ax.plot(x, yy, color=C_REV, lw=0.7, alpha=0.4)
    ax.plot(x, y.mean(0), color=C_REV, lw=1.8, label=f"paper-style KL (n={len(y)})")
    ax.set_xlabel("steps (×1e7)", fontsize=9, color=INK2); ax.set_ylabel("episode return", fontsize=9, color=INK2)
h, l = axs.flat[0].get_legend_handles_labels()
axs.flat[5].axis("off"); axs.flat[5].legend(h, ["paper (10 seeds)", "original KL: mean ± std (CoordSum n=4, RWARE n=1)", "paper-style KL: mean + each seed (n=2)"], loc="center", frameon=False, fontsize=10, labelcolor=INK)
fig.suptitle("MAGPO learner KL direction: original D_KL(guider‖learner) vs paper Eq.10 D_KL(learner‖guider)", fontsize=12, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "15_klrev_curves.png"), dpi=150, facecolor=SURF); plt.close(fig)

# ---- 図 16: 学習終了時のスコア(各 seed を点、棒=平均) ----
fig, axs = plt.subplots(1, 5, figsize=(14, 3.8), facecolor=SURF)
for ax, (env, t) in zip(axs, PANELS):
    style_ax(ax, 9); ax.set_title(f"{env} {t}", fontsize=10, color=INK, loc="left")
    pm = fin(paper(env, t)[1]); ax.axhspan(pm.mean() - pm.std(ddof=1), pm.mean() + pm.std(ddof=1), color=INK, alpha=0.1, lw=0)
    ax.axhline(pm.mean(), color=INK, lw=1, ls="--")
    for i, (d, c, nm) in enumerate([(orig, C_ORIG, "original"), (rev, C_REV, "paper-style")]):
        v = fin(d[(env, t)][1]); ax.bar(i, v.mean(), color=c, alpha=0.35, width=0.6)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)) * (len(v) > 1), v, color=c, s=22, zorder=3, edgecolor=SURF, lw=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["original", "paper-style"], fontsize=9)
    ax.set_ylim(0, max(pm.max(), fin(orig[(env, t)][1]).max(), fin(rev[(env, t)][1]).max()) * 1.12)
axs[0].set_ylabel("final return (last 10 evals)", fontsize=9, color=INK2)
fig.suptitle("Final score: dots = seeds, bar = mean, dashed line / band = paper mean ± std", fontsize=11, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "16_klrev_final.png"), dpi=150, facecolor=SURF)

# ---- 図 17: learner(実線)と guider(点線)を重ねる。guider = 学習中ロールアウトの return(ログの ACTOR 行、確率的サンプル) ----
G = {}
for line in open(os.path.join(ROOT, "analysis", "data", "guider_actor_returns.txt")):
    p = line.split()
    m = re.match(r"(rware|coordsum)_(magpoold|magpoklrev)_(.+)_s(\d+)_\d+\.out", p[0])
    G.setdefault((m[2], m[1], m[3]), []).append([float(v) for v in p[1:]])
G = {k: np.array(v) for k, v in G.items()}
fig, axs = plt.subplots(2, 3, figsize=(13, 7), facecolor=SURF)
for ax, (env, t) in zip(axs.flat, PANELS):
    style_ax(ax, 9); ax.set_title(f"{env} {t}", fontsize=11, color=INK, loc="left")
    ps, py = paper(env, t); ax.plot(ps / 1e7, py.mean(0), color=INK, lw=1.2, ls="--")
    for d, sysn, c in [(orig, "magpoold", C_ORIG), (rev, "magpoklrev", C_REV)]:
        s, y = d[(env, t)]; x = s / 1e7
        ax.plot(x, y.mean(0), color=c, lw=1.8)
        g = G[(sysn, env, t)].mean(0); ax.plot(np.linspace(x[0], x[-1], len(g)), g, color=c, lw=1.3, ls=":")
    ax.set_xlabel("steps (×1e7)", fontsize=9, color=INK2); ax.set_ylabel("episode return", fontsize=9, color=INK2)
from matplotlib.lines import Line2D
axs.flat[5].axis("off")
axs.flat[5].legend([Line2D([], [], color=C_ORIG, lw=1.8), Line2D([], [], color=C_ORIG, lw=1.3, ls=":"), Line2D([], [], color=C_REV, lw=1.8), Line2D([], [], color=C_REV, lw=1.3, ls=":"), Line2D([], [], color=INK, lw=1.2, ls="--")],
                   ["original KL: learner (eval, greedy)", "original KL: guider (rollout, sampled)", "paper-style KL: learner (eval, greedy)", "paper-style KL: guider (rollout, sampled)", "paper learner (10 seeds)"],
                   loc="center", frameon=False, fontsize=10, labelcolor=INK)
fig.suptitle("Learner (solid) vs guider (dotted), mean over seeds (CoordSum original n=4, others n=2; RWARE original n=1)", fontsize=11, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "17_klrev_guider_learner.png"), dpi=150, facecolor=SURF)
