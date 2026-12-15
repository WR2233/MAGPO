"""RWARE の衝突(エピソードが時間制限より前に終わる原因)を分析する。状態つきダンプ(--trace)の npz を使う。
衝突の特定: tr_done が 500 ステップ未満で立った環境。その 1 ステップ後の位置で、同じマスにいる agent の組が衝突した 2 体(複数あれば番号の小さい組)。
(ダンプは終了後も環境を進めるので、終了の次のステップに衝突後の位置が残っている。)
分類(衝突の直前の状態で):
  隣接(見えていた): 2 体の間のチェビシェフ距離が 1 以下 → 動いたほうの 3×3 の観測に相手が入っていた
  距離 2(見えていなかった): チェビシェフ距離 2 → 2 体が同時に同じマスへ動いた。どちらの観測にも相手は入っていない(全体を見る CTCE なら避けられる)
さらに、衝突の場所(最寄りの荷降ろし場までの距離)と、荷を持っていたかを数える。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_collisions_rware.py results/policy_trace --tasks "tiny-2ag large-4ag" [--seeds "1 2 3"] [--num 113]"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rware_trace_common import METHODS, geometry
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--tasks", default="tiny-2ag large-4ag"); ap.add_argument("--seeds", default="1 2 3"); ap.add_argument("--ckpt", default="best")
ap.add_argument("--num", type=int, default=113); ap.add_argument("--outdir", default="figures/05_policy_general"); a = ap.parse_args()
COL = {"magpo_student": "#2a78d6", "magpo_guider": "#7fb2ee", "sable": "#008300", "mappo": "#e67e22"}
GB = [(0, 2), (3, 5), (6, 10), (11, 999)]; GL = ["荷降ろし場から\n0-2", "3-5", "6-10", "11 以上"]

def analyze(task, m):
    H, W, GOALS = geometry(task); rec = dict(n_env=0, n_coll=0, adj=0, blind=0, unk=0, carry=0, gdist=[], tcol=[], moved_both=0)
    for sd in a.seeds.split():
        f = os.path.join(a.dir, f"probs_rware_{task}_{m}_s{sd}_{a.ckpt}.npz")
        if not os.path.exists(f): continue
        d = np.load(f); ar, ac, carry = d["tr_agent_x"].astype(int), d["tr_agent_y"].astype(int), d["tr_agent_carry"].astype(int); done = d["tr_done"]; T, E = done.shape; N = ar.shape[-1]
        first = np.where(done.any(0), done.argmax(0), T); rec["n_env"] += E
        for e in range(E):
            t = first[e]
            if t >= T - 1: continue                      # 時間制限で終わった(衝突ではない)
            rec["n_coll"] += 1; rec["tcol"].append(t)
            if t + 1 >= T: rec["unk"] += 1; continue
            pos = list(zip(ar[t + 1, e], ac[t + 1, e])); pair = None
            for i in range(N):
                for j in range(i + 1, N):
                    if pos[i] == pos[j]: pair = (i, j); break
                if pair: break
            if pair is None: rec["unk"] += 1; continue
            i, j = pair; cheb = max(abs(ar[t, e, i] - ar[t, e, j]), abs(ac[t, e, i] - ac[t, e, j]))
            mi = (ar[t + 1, e, i], ac[t + 1, e, i]) != (ar[t, e, i], ac[t, e, i]); mj = (ar[t + 1, e, j], ac[t + 1, e, j]) != (ar[t, e, j], ac[t, e, j])
            rec["adj" if cheb <= 1 else "blind"] += 1; rec["moved_both"] += int(mi and mj)
            rec["carry"] += int(carry[t, e, i] == 1 or carry[t, e, j] == 1)
            rec["gdist"].append(min(abs(ar[t + 1, e, i] - g[0]) + abs(ac[t + 1, e, i] - g[1]) for g in GOALS))
    return rec

tasks = a.tasks.split(); R = {t: {m: analyze(t, m) for m, _ in METHODS} for t in tasks}
fig, axs = plt.subplots(len(tasks), 3, figsize=(16, 4.6 * len(tasks)), layout="constrained", squeeze=False)
for r, t in enumerate(tasks):
    ax = axs[r, 0]; x = np.arange(4); w = .8
    adj = [R[t][m]["adj"] / max(R[t][m]["n_env"], 1) for m, _ in METHODS]; bl = [R[t][m]["blind"] / max(R[t][m]["n_env"], 1) for m, _ in METHODS]; un = [R[t][m]["unk"] / max(R[t][m]["n_env"], 1) for m, _ in METHODS]
    ax.bar(x, adj, w, color=[COL[m] for m, _ in METHODS], label="隣接(相手が見えていた)"); ax.bar(x, bl, w, bottom=adj, color=[COL[m] for m, _ in METHODS], alpha=.45, hatch="//", edgecolor="white", label="距離 2(見えていなかった)")
    ax.bar(x, un, w, bottom=np.array(adj) + np.array(bl), color="#bbb", label="特定できず")
    for i, m in enumerate([m for m, _ in METHODS]): ax.text(i, adj[i] + bl[i] + un[i] + 0.01, f"{R[t][m]['n_coll']}/{R[t][m]['n_env']}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([l.replace(" ", "\n", 1) for _, l in METHODS], fontsize=8); ax.set_ylabel("衝突で終わったエピソードの割合"); ax.set_ylim(0, 1)
    ax.set_title(f"{t}: 衝突の割合(seed {a.seeds}。棒の上は 衝突数/環境数)", loc="left", fontsize=10, fontweight="bold")
    if r == 0: ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axs[r, 1]
    for i, (m, l) in enumerate(METHODS):
        g = np.array(R[t][m]["gdist"]); h = [((g >= lo) & (g <= hi)).sum() / max(len(g), 1) for lo, hi in GB]; ax.bar(np.arange(4) + (i - 1.5) * .2, h, .2, color=COL[m], label=l)
    ax.set_xticks(range(4)); ax.set_xticklabels(GL, fontsize=8); ax.set_ylabel("衝突のうちの割合"); ax.set_title("衝突の場所(最寄りの荷降ろし場までの距離)", loc="left", fontsize=10, fontweight="bold")
    if r == 0: ax.legend(frameon=False, fontsize=8)
    ax = axs[r, 2]
    for i, (m, l) in enumerate(METHODS):
        tc = np.array(R[t][m]["tcol"]); ax.hist(tc, bins=np.linspace(0, 500, 11), histtype="step", color=COL[m], lw=1.8, label=l)
    ax.set_xlabel("衝突したステップ"); ax.set_ylabel("衝突数"); ax.set_title("衝突の時刻の分布", loc="left", fontsize=10, fontweight="bold")
    print(f"== {t}  (seed {a.seeds})")
    for m, l in METHODS:
        q = R[t][m]; tot = max(q["adj"] + q["blind"], 1); g = np.array(q["gdist"])
        print(f"  {l:14s} 衝突 {q['n_coll']:3d}/{q['n_env']}  隣接 {q['adj']:3d} ({q['adj'] / tot:.0%})  距離2 {q['blind']:3d} ({q['blind'] / tot:.0%})  荷あり {q['carry'] / tot:.0%}  荷降ろし場から 0-2: {((g <= 2).mean() if len(g) else float('nan')):.0%}  衝突の時刻 中央値 {np.median(q['tcol']) if q['tcol'] else float('nan'):.0f}")
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num}_rware_collisions.png"); fig.savefig(out, dpi=125); print(out)
