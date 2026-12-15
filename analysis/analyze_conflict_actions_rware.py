"""RWARE の「衝突コース」の状態で、各手法がどう動いたかを数える(Sable はどう回避しているか)。
衝突コース: 2 体の前進先のマスが同じで、2 体のいる場所は違う(= 距離 2 の位置から、同時に前進すると同じマスに入る)。
実際に選ばれた行動(action)を数える。前進が無効(荷を持って棚へ進む等)なら noop として扱う。
結果の分類: 両方が前進(衝突) / 片方だけ前進(もう一方が譲った) / どちらも前進しない。
譲った側の行動(noop・左回転・右回転・積み降ろし)と、譲った側の agent 番号(小さい側か大きい側か)も数える。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/analyze_conflict_actions_rware.py results/policy_trace --tasks "tiny-2ag large-4ag" [--num 114]"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rware_trace_common import METHODS, geometry, DR, DC
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--tasks", default="tiny-2ag large-4ag"); ap.add_argument("--seeds", default="1 2 3"); ap.add_argument("--ckpt", default="best")
ap.add_argument("--num", type=int, default=114); ap.add_argument("--outdir", default="figures/05_policy_general"); a = ap.parse_args()
COL = {"magpo_student": "#2a78d6", "magpo_guider": "#7fb2ee", "sable": "#008300", "mappo": "#e67e22"}; AN = ["noop", "左回転", "右回転", "積み降ろし"]

def run(task, m):
    H, W, _ = geometry(task); c = dict(n=0, both=0, one=0, none=0, yield_act=np.zeros(4), yield_low=0, yield_hi=0, fwd_low=0, n_states_pairs=0)
    for sd in a.seeds.split():
        d = np.load(os.path.join(a.dir, f"probs_rware_{task}_{m}_s{sd}_{a.ckpt}.npz"))
        ar, ac, dr_ = d["tr_agent_x"].astype(int), d["tr_agent_y"].astype(int), d["tr_agent_dir"].astype(int); act = d["action"]; fmask = d["tr_mask"][..., 1] == 1; done = d["tr_done"]; T, E, N = ar.shape
        first = np.where(done.any(0), done.argmax(0), T); valid = np.arange(T)[:, None] <= first[None, :]
        tr_ = np.clip(ar + DR[dr_], 0, H - 1); tc_ = np.clip(ac + DC[dr_], 0, W - 1); fwd = (act == 1) & fmask                # 実際に前進する(有効な前進)
        for i in range(N):
            for j in range(i + 1, N):
                cs = (tr_[..., i] == tr_[..., j]) & (tc_[..., i] == tc_[..., j]) & ((ar[..., i] != ar[..., j]) | (ac[..., i] != ac[..., j])) & valid
                cs &= ~((tr_[..., i] == ar[..., i]) & (tc_[..., i] == ac[..., i]))                                          # 壁際で動けない前進は除く
                cs &= ~((tr_[..., j] == ar[..., j]) & (tc_[..., j] == ac[..., j]))
                fi, fj = fwd[..., i][cs], fwd[..., j][cs]; c["n"] += cs.sum(); c["both"] += (fi & fj).sum(); c["none"] += (~fi & ~fj).sum()
                oi, oj = fi & ~fj, ~fi & fj; c["one"] += (oi | oj).sum(); c["yield_low"] += oj.sum(); c["yield_hi"] += oi.sum()        # 譲ったのが i(小)か j(大)か
                ai, aj = act[..., i][cs], act[..., j][cs]
                for k, code in enumerate((0, 2, 3, 4)): c["yield_act"][k] += ((oi & (aj == code)) | (oj & (ai == code))).sum() if False else ((oi & (aj[:] == code)).sum() + (oj & (ai[:] == code)).sum())
    return c

tasks = a.tasks.split(); fig, axs = plt.subplots(len(tasks), 2, figsize=(13, 4.6 * len(tasks)), layout="constrained", squeeze=False)
for r, t in enumerate(tasks):
    print(f"== {t}  (seed {a.seeds})  衝突コースの状態: 2 体の前進先が同じマス")
    res = {m: run(t, m) for m, _ in METHODS}
    ax = axs[r, 0]; x = np.arange(4)
    for k, (lab, key, al) in enumerate((("両方が前進(衝突)", "both", 1), ("片方だけ前進(譲った)", "one", .6), ("どちらも前進しない", "none", .3))):
        bottom = np.zeros(4) if k == 0 else sum(np.array([res[m][kk] / max(res[m]["n"], 1) for m, _ in METHODS]) for kk in ("both", "one", "none")[:k])
        ax.bar(x, [res[m][key] / max(res[m]["n"], 1) for m, _ in METHODS], .7, bottom=bottom, color=[COL[m] for m, _ in METHODS], alpha=al, edgecolor="white", label=lab)
    ax.set_xticks(x); ax.set_xticklabels([l.replace(" ", "\n", 1) for _, l in METHODS], fontsize=8); ax.set_ylim(0, 1); ax.set_ylabel("衝突コースの状態の割合")
    ax.set_title(f"{t}: 衝突コースでの結果(濃 = 衝突、中 = 一方が譲る、薄 = 両方止まる)", loc="left", fontsize=9, fontweight="bold")
    for i, (m, _) in enumerate(METHODS): ax.text(i, 1.01, f"n={res[m]['n']}", ha="center", fontsize=8)
    ax = axs[r, 1]
    for i, (m, l) in enumerate(METHODS):
        y = res[m]["yield_act"] / max(res[m]["yield_act"].sum(), 1); ax.bar(np.arange(4) + (i - 1.5) * .2, y, .2, color=COL[m], label=l)
    ax.set_xticks(range(4)); ax.set_xticklabels(AN); ax.set_ylabel("譲った側の行動の割合"); ax.set_title("譲った(前進しなかった)側は何をしたか", loc="left", fontsize=9, fontweight="bold")
    if r == 0: ax.legend(frameon=False, fontsize=8)
    for m, l in METHODS:
        q = res[m]; n = max(q["n"], 1); ya = q["yield_act"]; ys = max(ya.sum(), 1); yl = q["yield_low"] / max(q["one"], 1)
        print(f"  {l:14s} n={q['n']:5d}  衝突 {q['both'] / n:5.1%}  一方が譲る {q['one'] / n:5.1%}  両方止まる {q['none'] / n:5.1%} | 譲る側の行動 noop {ya[0] / ys:.0%} 左 {ya[1] / ys:.0%} 右 {ya[2] / ys:.0%} 積降 {ya[3] / ys:.0%} | 譲ったのが番号の小さい側 {yl:.0%}")
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num}_rware_conflict_actions.png"); fig.savefig(out, dpi=125); print(out)
