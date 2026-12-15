"""RWARE / SMAX / CoordSum の追加実験(2 倍学習の MAGPO・MAPPO・SABLE、delta=1 の MAGPO)を論文と重ねて描く。
データ: results/train/x2_other, results/train/delta1(metrics.json を直接読む)と experiment_data/experiment_data.json(論文)。
指標: RWARE・CoordSum は mean_episode_return、SMAX は win_rate。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_other.py [--outdir figures]"""
import csv, glob, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import COLOR, LABEL, SURF, INK, INK2, style_ax

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
out = sys.argv[sys.argv.index("--outdir") + 1] if "--outdir" in sys.argv else os.path.join(ROOT, "figures")
for _d in ("02_training_x2", "03_ablation"): os.makedirs(os.path.join(out, _d), exist_ok=True)
os.makedirs(out, exist_ok=True)
PAPER_ENV = {"rware": "RobotWarehouse", "smax": "Smax", "coordsum": "CoordSum"}
KEY = {"rware": "mean_episode_return", "smax": "win_rate", "coordsum": "mean_episode_return"}
YL = {"rware": "episode return", "smax": "win rate", "coordsum": "episode return"}
mean = lambda x: float(np.mean(x))


def curve(seed_dict, key):
    ks = sorted((int(k.split("_")[1]), k) for k in seed_dict if k.startswith("step_"))
    return np.array([seed_dict[k]["step_count"] for _, k in ks]), np.array([mean(seed_dict[k][key]) for _, k in ks])


def load_ours(root, only_seed=None):
    out_ = {}
    for p in glob.glob(os.path.join(root, "*", "json", "**", "metrics.json"), recursive=True):
        m = re.search(r"/(rware|smax|coordsum)_(\w+?)_(.+)_s(\d+)/json", p)
        env, system, task, seed = m[1], m[2].replace("magpoold", "magpo"), m[3], int(m[4])
        if only_seed is not None and seed != only_seed:
            continue
        d = json.load(open(p))
        e = next(iter(d.values())); t = next(iter(e.values())); a = next(iter(t.values()))
        sd = next(v for k, v in a.items() if k.startswith("seed_"))
        st_, y_ = curve(sd, KEY[env])
        out_[(env, system, task)] = (st_, y_ / 100 if env == "smax" else y_)  # 自分の win_rate は %、論文は 0-1
    return out_


paper_json = json.load(open(os.path.join(ROOT, "experiment_data", "experiment_data.json")))


def paper(env, system, task):
    """論文: (steps, mean[T], std[T])(10 seed)。"""
    key = task if env != "coordsum" else "CoordSum-" + task
    ss = [curve(v, KEY[env]) for k, v in paper_json[PAPER_ENV[env]][key][system].items() if k.startswith("seed_")]
    n = min(len(s[1]) for s in ss)
    y = np.array([s[1][:n] for s in ss])
    return ss[0][0][:n], y.mean(0), y.std(0, ddof=1), y


x2 = load_ours(os.path.join(ROOT, "results", "train", "x2_other"))
d1 = load_ours(os.path.join(ROOT, "results", "train", "delta1"))
# 対照: params.csv の delta(seed 1)。CoordSum は既存の旧版の実行結果の seed 1 を使う
dd = load_ours(os.path.join(ROOT, "results", "train", "deltadef"))
dd.update({k: v for k, v in load_ours(os.path.join(ROOT, "results", "train", "old"), only_seed=1).items() if k[0] == "coordsum"})

# ---- 図 12: 2 倍学習(MAGPO / MAPPO / SABLE) ----
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURF)
for ax, (env, task) in zip(axs, [("rware", "large-8ag-hard"), ("smax", "10m_vs_11m")]):
    style_ax(ax, 9)
    for s in ["magpo", "mappo", "sable"]:
        st, m, sd, _ = paper(env, s, task)
        ax.plot(st / 1e7, m, color=COLOR[s], ls="--", lw=1.2, alpha=0.6)
        ax.fill_between(st / 1e7, m - sd, m + sd, color=COLOR[s], alpha=0.08, lw=0)
        st2, y2 = x2[(env, s, task)]
        ax.plot(st2 / 1e7, y2, color=COLOR[s], lw=1.6, label=f"{LABEL[s]} ours 2x (seed 1)")
    ax.set_title(f"{env.upper()} {task}  (dashed = paper mean, band = ±std, 10 seeds)", loc="left", fontsize=9.5, fontweight="bold", color=INK)
    ax.set_xlabel("timesteps (1e7)", fontsize=9, color=INK2); ax.set_ylabel(YL[env], fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(out, "02_training_x2", "12_other_x2.png"), dpi=140, facecolor=SURF)

# ---- 図 13: MAGPO の delta=1 と params.csv の delta(どちらも 1 倍、seed 1)を論文の MAGPO と重ねる ----
CTRL = "#d6336c"
CSVT = {"3x10-30": "3x10", "3x30-50": "3x30", "5x20-80": "5x20", "8x15-100": "8x15"}
_rows = list(csv.DictReader(open(os.path.join(ROOT, "experiment_data", "params.csv"))))


def delta_of(env, task):
    return next(r["delta"] for r in _rows if r["system_name"] == "magpo" and r["env_name"] == env and r["task"] == CSVT.get(task, task))

tasks = sorted(d1, key=lambda k: ({"coordsum": 0, "rware": 1, "smax": 2}[k[0]], k[2]))
n = len(tasks); cols = 6; rows = int(np.ceil(n / cols))
fig, axs = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), facecolor=SURF)
axs = axs.ravel()
rowsum = []
for ax, (env, _, task) in zip(axs, tasks):
    style_ax(ax, 7)
    st, m, sd, ally = paper(env, "magpo", task)
    ax.fill_between(st / 1e7, m - sd, m + sd, color="#888888", alpha=0.25, lw=0)
    ax.plot(st / 1e7, m, color="#555555", ls="--", lw=1.1)
    st1, y1 = d1[(env, "magpo", task)]
    st0, y0 = dd[(env, "magpo", task)]
    ax.plot(st0 / 1e7, y0, color=CTRL, lw=1.1)
    ax.plot(st1 / 1e7, y1, color=COLOR["magpo"], lw=1.3)
    ax.set_title(f"{env} {task}  (params delta={delta_of(env, task)})", loc="left", fontsize=8, fontweight="bold", color=INK)
    pf = ally[:, -10:].mean(1); of = y1[-10:].mean()
    z = (of - pf.mean()) / (pf.std(ddof=1) or np.nan)
    rowsum.append((env, task, pf.mean(), pf.std(ddof=1), of, z, y0[-10:].mean(), delta_of(env, task)))
for ax in axs[n:]: ax.axis("off")
fig.suptitle("MAGPO 1x, seed 1: delta=1 (blue) vs params.csv delta (pink); paper MAGPO dashed mean, band ±std (10 seeds)", fontsize=10, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(out, "03_ablation", "13_delta1_curves.png"), dpi=130, facecolor=SURF)

# ---- 図 14: 最終値(最後の 10 評価の平均)の比較 ----
fig, ax = plt.subplots(figsize=(13, 4.6), facecolor=SURF); style_ax(ax, 8)
xs = np.arange(len(rowsum))
ax.bar(xs - 0.27, [r[2] for r in rowsum], 0.26, yerr=[r[3] for r in rowsum], color="#999999", label="paper MAGPO (mean±std)", capsize=2)
ax.bar(xs, [r[6] for r in rowsum], 0.26, color=CTRL, label="ours params.csv delta (seed 1)")
ax.bar(xs + 0.27, [r[4] for r in rowsum], 0.26, color=COLOR["magpo"], label="ours delta=1 (seed 1)")
# 単位がタスクで大きく違うので、CoordSum / RWARE / SMAX の順に別の軸に分ける
plt.close(fig)
fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=SURF, gridspec_kw={"width_ratios": [4, 15, 10]})
for ax, env in zip(axs, ["coordsum", "rware", "smax"]):
    style_ax(ax, 8)
    rs = [r for r in rowsum if r[0] == env]; xs = np.arange(len(rs))
    ax.bar(xs - 0.27, [r[2] for r in rs], 0.26, yerr=[r[3] for r in rs], color="#999999", label="paper MAGPO (mean±std)", capsize=2)
    ax.bar(xs, [r[6] for r in rs], 0.26, color=CTRL, label="ours params.csv delta (seed 1)")
    ax.bar(xs + 0.27, [r[4] for r in rs], 0.26, color=COLOR["magpo"], label="ours delta=1 (seed 1)")
    ax.set_xticks(xs); ax.set_xticklabels([r[1] for r in rs], rotation=75, fontsize=7)
    ax.set_title(f"{env}: {YL[env]}", loc="left", fontsize=9, fontweight="bold", color=INK)
axs[1].legend(frameon=False, fontsize=8)
fig.suptitle("final score (mean of last 10 evals)", fontsize=10, color=INK, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(os.path.join(out, "03_ablation", "14_delta1_final.png"), dpi=140, facecolor=SURF)
print("2x final(last10): ours vs paper(last10 mean)")
for env, task in [("rware", "large-8ag-hard"), ("smax", "10m_vs_11m")]:
    for s in ["magpo", "mappo", "sable"]:
        _, _, _, y = paper(env, s, task)
        print(f"  {env} {task} {s}: ours2x {x2[(env, s, task)][1][-10:].mean():.3f}  paper {y[:, -10:].mean():.3f}±{y[:, -10:].mean(1).std(ddof=1):.3f}")
print("env task | delta | paper mean±std | params-delta | delta=1")
for r in rowsum: print(f"  {r[0]} {r[1]} | {r[7]} | {r[2]:.3f}±{r[3]:.3f} | {r[6]:.3f} | {r[4]:.3f}")
for env in ("coordsum", "rware", "smax"):
    rs = [r for r in rowsum if r[0] == env]
    for name, i in (("params-delta", 6), ("delta=1", 4)):
        within = sum(r[i] >= r[2] - 2 * r[3] for r in rs)
        print(f"{env} {name}: >= paper-2std {within}/{len(rs)}; mean ratio to paper {np.mean([r[i] / r[2] for r in rs]):.2f}")
    print(f"{env} params>delta1: {sum(r[6] > r[4] for r in rs)}/{len(rs)}")
