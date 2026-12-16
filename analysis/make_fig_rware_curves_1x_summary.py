"""RWARE の 1 倍(2000 万ステップ)の学習曲線を、地図の大きさ(行)× タスクで 1 枚にまとめる。
3 手法 × 3 seed の平均と ±標準偏差の帯。凡例の数字は最後 10 評価の平均。タイトルは「agent 数 / q(リクエスト数)」、右上の印は実験の種類:
  [元] 元のタスクの行(results/train/fault) / [統一] 密度実験のハイパーパラメータ(medium-4ag の行に統一、results/train/density) / [2倍の前半] 2 倍の run の 2000 万ステップまで(large-4ag と hard)
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_curves_1x_summary.py [--num 124]"""
import argparse, glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=124); ap.add_argument("--outdir", default="figures/06_rware_scaling"); a = ap.parse_args()
COL = {"magpoold": "#2a78d6", "sable": "#008300", "mappo": "#e67e22"}; LAB = {"magpoold": "MAGPO", "sable": "Sable", "mappo": "MAPPO"}; END = 20_000_000
# 行 = 地図の大きさ。(タスク, 結果の場所, 印)
ROWS = [
    ("tiny (1×3)  面積 110", [("tiny-2ag", "fault", "元"), ("tiny-4ag", "fault", "元"), ("tiny-4ag-q1", "density", "統一")]),
    ("small (2×3)  面積 200", [("small-4ag", "fault", "元"), ("small-4ag-q2", "density", "統一")]),
    ("medium (2×5)  面積 320", [("medium-2ag-q4", "density", "統一"), ("medium-4ag", "fault", "元・統一"), ("medium-6ag", "fault", "元"), ("medium-8ag-q4", "density", "統一")]),
    ("large (3×5)  面積 464", [("large-4ag", "x2_rware", "2倍の前半"), ("large-4ag-hard", "x2_rware", "2倍の前半"), ("large-8ag", "fault", "元"),
                     ("large-4ag-q1", "density", "統一"), ("large-4ag-q4", "density", "統一"), ("large-4ag-q6", "density", "統一"), ("large-4ag-q16", "density", "統一")]),
]

def info(task):
    t = open(f"mava/configs/env/scenario/{task}.yaml").read()
    return int(re.search(r"num_agents:\s*(\d+)", t)[1]), int(re.search(r"request_queue_size:\s*(\d+)", t)[1])

def load(root, task, m):
    ys = []
    for sd in (1, 2, 3):
        fs = glob.glob(f"results/train/{root}/rware_{m}_{task}_s{sd}/json/**/metrics.json", recursive=True)
        if not fs: continue
        d = json.load(open(fs[0])); seed = next(iter(next(iter(next(iter(next(iter(d.values())).values())).values())).values()))
        ks = sorted((int(k.split("_")[1]), k) for k in seed if k.startswith("step_"))
        st = np.array([seed[k]["step_count"] for _, k in ks]); y = np.array([np.mean(seed[k]["mean_episode_return"]) for _, k in ks]); keep = st <= END
        ys.append((st[keep], y[keep]))
    return ys

def panel(ax, task, root, tag):
    for m in ("magpoold", "sable", "mappo"):
        ys = load(root, task, m)
        if not ys: continue
        n = min(len(y) for _, y in ys); x = ys[0][0][:n] / 1e6; Y = np.stack([y[:n] for _, y in ys]); mu, sd = Y.mean(0), Y.std(0)
        ax.fill_between(x, mu - sd, mu + sd, color=COL[m], alpha=.13, lw=0); ax.plot(x, mu, color=COL[m], lw=1.4, label=f"{LAB[m]} {mu[-10:].mean():.1f}")
    n_ag, q = info(task)
    ax.set_title(f"agent {n_ag} / q={q}\n{task}", loc="left", fontsize=9.5, fontweight="bold"); ax.text(1, 1.02, f"[{tag}]", transform=ax.transAxes, ha="right", fontsize=8, color="#666")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", handlelength=1.2, borderaxespad=.2); ax.grid(alpha=.25); ax.set_xlim(0, 20); ax.tick_params(labelsize=7)

NC = 4; nrow = sum(-(-len(items) // NC) for _, items in ROWS)   # 行 = 面積(地図の大きさ)。行内は agent 数 → q の昇順
fig, axs = plt.subplots(nrow, NC, figsize=(15, 2.9 * nrow), layout="constrained", squeeze=False)
r = 0
for name, items in ROWS:
    items = sorted(items, key=lambda it: (info(it[0]), it[2]))   # 行内は agent 数 → q の順
    k = -(-len(items) // NC)
    for j in range(k * NC): axs[r + j // NC, j % NC].axis("off")
    axs[r, 0].set_ylabel(name, fontsize=11, fontweight="bold", rotation=90, labelpad=10, wrap=True)
    for j, (task, root, tag) in enumerate(items): ax = axs[r + j // NC, j % NC]; ax.axis("on"); panel(ax, task, root, tag)
    r += k
for ax in axs[-1]: ax.set_xlabel("環境ステップ(M)", fontsize=8)
fig.suptitle("RWARE: 1 倍(2000 万ステップ)の学習曲線。行 = 面積(地図の大きさ)、行内は agent 数 → q の昇順", fontsize=12)
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num}_rware_curves_1x_summary.png"); fig.savefig(out, dpi=120); print(out)
