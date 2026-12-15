"""図 04(min-max 正規化 IQM)の横軸を、timesteps から実行時間(elapsed_time、時間)に替えた版。
各 run の metrics.json の elapsed_time を使う。手法ごとに、評価回ごとの elapsed_time の中央値(全 task×seed)を横軸にする。
注意: 自分の run は 1 GPU に最大 4 run 同時に載せている(MAXPAR=4)。論文の時間は実行環境が不明。
出力: figures/18_normalized_by_time.png
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_time.py"""
import glob, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import make_figures as M

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SYS_OK = {"magpoold": "magpo", "mappo": "mappo", "happo": "happo", "sable": "sable", "mat": "mat", "ctds": "ctds"}


def read(sd):
    ks = sorted((int(k.split("_")[1]), k) for k in sd if k.startswith("step_"))
    return (np.array([sd[k]["step_count"] for _, k in ks]), np.array([np.mean(sd[k]["mean_episode_return"]) for _, k in ks]),
            np.array([sd[k]["elapsed_time"] for _, k in ks]))


ours, ours_t = {}, {}
for root in ["results", "results_old", "results_ctds", "results_ctds2"]:
    for p in glob.glob(os.path.join(ROOT, "runs", root, "coordsum_*", "json", "**", "metrics.json"), recursive=True):
        m = re.search(r"/coordsum_(\w+?)_(\d+x\d+-\d+)_s(\d+)/json", p)
        if m[1] not in SYS_OK: continue
        d = json.load(open(p)); a = next(iter(next(iter(next(iter(d.values())).values())).values()))
        st, y, t = read(next(v for k, v in a.items() if k.startswith("seed_")))
        if len(y) < C.N_POINTS: continue
        k = (SYS_OK[m[1]], m[2], int(m[3])); ours[k] = (st, y); ours_t[k] = t

pj = json.load(open(os.path.join(ROOT, "experiment_data", "experiment_data.json")))["CoordSum"]
paper, paper_t = {}, {}
for task in C.TASKS:
    for s in M.FIG_SYSTEMS:
        for sk, v in pj[f"CoordSum-{task}"].get(s, {}).items():
            if sk.startswith("seed_"):
                st, y, t = read(v); paper[(s, task, int(sk.split("_")[1]))] = (st, y); paper_t[(s, task, int(sk.split("_")[1]))] = t

mm = M._minmax(C.load_paper())
oc, pc = M._iqm_curves(ours, mm), M._iqm_curves(paper, mm)


def tmed(tdict, s, T):
    ks = [k for k in tdict if k[0] == s]
    return np.median(np.array([tdict[k][:T] for k in ks]), axis=0) / 3600  # 時間


fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=C.SURF)
print("終了までの時間(全 122 評価、中央値、時間) 手法: 論文 / 自分")
for ax, (name, cur, td, title) in zip(axes, [("paper", pc, paper_t, "論文(10 seed)"), ("ours", oc, ours_t, "自分(n=4 seed)")]):
    C.style_ax(ax, 9)
    for s in M.FIG_SYSTEMS:
        if s not in cur: continue
        st, m, lo, hi, _ = cur[s]; x = tmed(td, s, len(m))
        ax.fill_between(x, lo, hi, color=C.COLOR[s], alpha=0.15, lw=0)
        ax.plot(x, m, color=C.COLOR[s], ls=M.LS[s], lw=1.8, label=C.LABEL[s])
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=C.INK)
    ax.set_xlabel("wall-clock time (hours)", fontsize=9, color=C.INK2); ax.set_ylim(0, 1.0)
axes[0].set_ylabel("Mean episode return\n(min-max 正規化 IQM。min/max は論文のデータ)", color=C.INK2, fontsize=9)
h, lb = axes[0].get_legend_handles_labels()
fig.legend(h, lb, loc="upper center", ncol=len(h), frameon=False, fontsize=9, labelcolor=C.INK)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(os.path.join(ROOT, "figures", "01_reproduction", "18_normalized_by_time.png"), dpi=150, facecolor=C.SURF)
for s in M.FIG_SYSTEMS:
    if s in pc and s in oc:
        print(f"  {C.LABEL[s]:6s} {tmed(paper_t, s, 122)[-1]:.2f} / {tmed(ours_t, s, 122)[-1]:.2f}  (n_runs ours={sum(1 for k in ours_t if k[0]==s)})")
