"""RWARE の行動を、「目標(割り当てた要求棚)が見えているか」と、目標との相対位置(距離の細かい区分)で分けて比べる。
距離 2 は、斜め(行 1・列 1 の差)なら自分の 3×3 の観測に入るが、直線(行 2 または列 2 の差)なら入らない。そこで距離 2 を斜め / 直線に分ける。
距離の区分: 0 / 1 / 2 斜め / 2 直線 / 3-4 / 5-8 / 9 以上。
見え方(荷なしの agent。目標 = --mode の要求棚):
  A: 目標が自分の 3×3 に入る(単体 agent でも参照可)  B: 自分には見えず、他 agent の 3×3 にだけ入る(CTCE だけが参照可)  C: 誰にも見えない
  D: 荷あり(目標 = 荷降ろし場。観測に入らない)。
指標: 接近する前進 / 離れる前進 / 荷の積み降ろし の確率(区分ごとの平均)。--seeds に複数 seed を渡すと、標本をまとめて集計する(npz が無い seed は飛ばす)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_action_by_target_visibility_rware.py results/policy_trace --task large-4ag [--seeds "1 2 3"] [--mode assigned] [--num 107]"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rware_trace_common import METHODS, categories, sensor_range
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--task", required=True); ap.add_argument("--seeds", default="1"); ap.add_argument("--ckpt", default="best")
ap.add_argument("--mode", default="assigned", choices=["nearest", "assigned", "any"]); ap.add_argument("--num", type=int, default=107); ap.add_argument("--outdir", default="figures/05_policy_general"); a = ap.parse_args()
CL = ["0", "1", "2\n斜め\n(見える)", "2\n直線\n(見えない)", "3-4", "5-8", "9+"]
COL = {"magpo_student": "#2a78d6", "magpo_guider": "#7fb2ee", "sable": "#008300", "mappo": "#e67e22"}
SCEN = ["A: 目標が自分に見える\n(単体 agent も参照可)", "B: 他 agent にだけ見える\n(CTCE だけが参照可)", "C: 誰にも見えない", "D: 荷を持っている\n(目標 = 荷降ろし場)"]
METR = [(0, "接近する前進"), (1, "離れる前進"), (5, "荷の積み降ろし")]

def klass(dr, dc):
    d = np.abs(dr) + np.abs(dc); k = np.full(d.shape, 6)
    k = np.where(d <= 8, 5, k); k = np.where(d <= 4, 4, k); k = np.where((d == 2) & (np.abs(dr) == 2) | (d == 2) & (np.abs(dc) == 2), 3, k)
    k = np.where((d == 2) & (np.abs(dr) == 1), 2, k); k = np.where(d == 1, 1, k); k = np.where(d == 0, 0, k); return k

acc = {m: [[[] for _ in range(7)] for _ in range(4)] for m, _ in METHODS}   # acc[method][scenario][class] = [C の行列]
for m, _ in METHODS:
    for sd in a.seeds.split():
        f = os.path.join(a.dir, f"probs_rware_{a.task}_{m}_s{sd}_{a.ckpt}.npz")
        if not os.path.exists(f): print("skip", f); continue
        d = np.load(f); C, dist, carry, tr, tc = categories(d, a.task, a.mode, return_target=True)
        ar, ac = d["tr_agent_x"].astype(int), d["tr_agent_y"].astype(int); dr, dc = tr - ar, tc - ac
        done = d["tr_done"]; T, E = done.shape; first = np.where(done.any(0), done.argmax(0), T); valid = (np.arange(T)[:, None] <= first[None, :])[:, :, None]
        rng = sensor_range(a.task)
        own = np.maximum(np.abs(dr), np.abs(dc)) <= rng
        cheb = np.maximum(np.abs(tr[..., :, None] - ar[..., None, :]), np.abs(tc[..., :, None] - ac[..., None, :]))        # (T,E,i,j) 目標 i から見た agent j との距離
        N = ar.shape[-1]; eye = np.eye(N, dtype=bool); oth = ((cheb <= rng) & ~eye).any(-1)
        kl = klass(dr, dc); base = [(carry == 0) & own, (carry == 0) & ~own & oth, (carry == 0) & ~own & ~oth, carry == 1]
        for s, bm in enumerate(base):
            for k in range(7):
                mk = bm & valid & (kl == k)
                if mk.sum(): acc[m][s][k].append(C[mk])
fig, axs = plt.subplots(3, 4, figsize=(17, 10.5), layout="constrained", sharex=True)
for r, (ci, name) in enumerate(METR):
    for s in range(4):
        ax = axs[r, s]
        for m, lab in METHODS:
            ys, ns = [], []
            for k in range(7):
                X = np.concatenate(acc[m][s][k]) if acc[m][s][k] else np.zeros((0, 7)); ns.append(len(X)); ys.append(X[:, ci].mean() if len(X) >= 30 else np.nan)
            ax.plot(range(7), ys, "-o", color=COL[m], lw=1.6, ms=4, label=lab)
        ax.set_ylim(0, 1); ax.grid(color="#e6e5e1"); ax.axvspan(1.5, 2.5, color="#f5a623", alpha=.12, lw=0)
        if r == 0: ax.set_title(SCEN[s], loc="left", fontsize=10, fontweight="bold")
        if s == 0: ax.set_ylabel(name + " の確率", fontsize=10)
        if r == 2: ax.set_xticks(range(7)); ax.set_xticklabels(CL, fontsize=8); ax.set_xlabel("目標との距離の区分(橙の帯 = 距離 2 の斜め。3×3 に入る)", fontsize=8)
axs[0, 0].legend(frameon=False, fontsize=8)
n_all = {m: sum(len(x) for s in range(4) for k in range(7) for x in acc[m][s][k]) for m, _ in METHODS}
fig.suptitle(f"RWARE {a.task}: 目標が見えているか × 目標との相対位置(近づく = {a.mode}、seed {a.seeds}、{a.ckpt}、終了までの全環境・全時刻・全 agent)", fontsize=11)
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num}_rware_{a.task.replace('-', '_')}_target_visibility_{a.mode}.png"); fig.savefig(out, dpi=125); print(out)
print("標本数(接近・離れる・積み降ろし以外も含む agent-step、手法別):", n_all)
print("距離 2 の内訳(荷なし、斜め / 直線)標本数:")
for m, lab in METHODS:
    dg = sum(len(x) for s in range(3) for x in acc[m][s][2]); st = sum(len(x) for s in range(3) for x in acc[m][s][3]); print(f"  {lab}: 斜め {dg}  直線 {st}")
print("接近する前進の確率 [場合 A,B,C,D × 区分 0,1,2斜,2直,3-4,5-8,9+]:")
for m, lab in METHODS:
    print(" ", lab, [[round(float(np.concatenate(acc[m][s][k])[:, 0].mean()), 2) if acc[m][s][k] and len(np.concatenate(acc[m][s][k])) >= 30 else None for k in range(7)] for s in range(4)])
