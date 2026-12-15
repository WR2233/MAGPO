"""図 11(2 倍学習 MAGPO・MAPPO の正規化 IQM、論文と重ね)の横軸を実行時間(時間)にした版。
自分: results/train/x2(40M steps)。論文: experiment_data.json(20M steps)。elapsed_time は手法ごとに評価回ごとの中央値。
注意: 自分の run は 1 GPU に最大 4 run 同時(MAXPAR=4)。論文の実行環境は不明。
出力: figures/19_x2_normalized_by_time.png"""
import glob, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import make_figures as M

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SYSN = {"magpoold": "magpo", "mappo": "mappo"}


def read(sd):
    ks = sorted((int(k.split("_")[1]), k) for k in sd if k.startswith("step_"))
    return (np.array([sd[k]["step_count"] for _, k in ks]), np.array([np.mean(sd[k]["mean_episode_return"]) for _, k in ks]),
            np.array([sd[k]["elapsed_time"] for _, k in ks]))


ours, ours_t = {}, {}
for p in glob.glob(os.path.join(ROOT, "results", "train", "x2", "coordsum_*", "json", "**", "metrics.json"), recursive=True):
    m = re.search(r"/coordsum_(\w+?)_(\d+x\d+-\d+)_s(\d+)/json", p)
    d = json.load(open(p)); a = next(iter(next(iter(next(iter(d.values())).values())).values()))
    st, y, t = read(next(v for k, v in a.items() if k.startswith("seed_")))
    k = (SYSN[m[1]], m[2], int(m[3])); ours[k] = (st, y); ours_t[k] = t
pj = json.load(open(os.path.join(ROOT, "experiment_data", "experiment_data.json")))["CoordSum"]
paper, paper_t = {}, {}
for task in C.TASKS:
    for s in ["magpo", "mappo"]:
        for sk, v in pj[f"CoordSum-{task}"][s].items():
            if sk.startswith("seed_"):
                st, y, t = read(v); kk = (s, task, int(sk.split("_")[1])); paper[kk] = (st, y); paper_t[kk] = t
mm = M._minmax(C.load_paper())
M.FIG_SYSTEMS = ["magpo", "mappo"]
pc, oc = M._iqm_curves(paper, mm), M._iqm_curves(ours, mm)
tmed = lambda td, s, T: np.median(np.array([td[k][:T] for k in td if k[0] == s]), axis=0) / 3600

fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor=C.SURF); C.style_ax(ax, 9)
for s in ["magpo", "mappo"]:
    for cur, td, ls, lab, al in [(pc, paper_t, "--", "paper (20M steps)", 0.0), (oc, ours_t, "-", "ours 2x (40M steps)", 0.15)]:
        st, m, lo, hi, _ = cur[s]; x = tmed(td, s, len(m))
        if al: ax.fill_between(x, lo, hi, color=C.COLOR[s], alpha=al, lw=0)
        ax.plot(x, m, color=C.COLOR[s] if ls == "-" else C.INK2, ls=ls, lw=1.8 if ls == "-" else 1.3, label=f"{C.LABEL[s]} {lab}")
        print(f"{C.LABEL[s]} {lab}: total {x[-1]:.2f} h, final IQM {m[-10:].mean():.3f}")
ax.set_ylim(0, 1); ax.set_xlabel("wall-clock time (hours)", fontsize=9, color=C.INK2)
ax.set_ylabel("normalized IQM", fontsize=9, color=C.INK2); ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", "02_training_x2", "19_x2_normalized_by_time.png"), dpi=150, facecolor=C.SURF)
