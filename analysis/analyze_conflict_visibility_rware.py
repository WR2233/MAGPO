"""衝突コース(2 体の前進先が同じマス、位置は違う)を、2 体が互いに見えるか(チェビシェフ距離 1 = 斜めの位置)/ 見えないか(距離 2 = 前進先を挟んで反対側)で分け、
その状態での行動の確率分布(モデルの p(a))と、実際の結果(衝突 / 一方が譲る / 両方止まる)を比べる。
前進が無効な agent(壁際、荷を持って棚へ)を含む組は除く。終了したステップまでの状態だけを使う。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/analyze_conflict_visibility_rware.py results/policy_trace --tasks "tiny-2ag large-4ag" [--num 115]"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rware_trace_common import METHODS, geometry, DR, DC
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--tasks", default="tiny-2ag large-4ag"); ap.add_argument("--seeds", default="1 2 3"); ap.add_argument("--ckpt", default="best")
ap.add_argument("--num", type=int, default=115); ap.add_argument("--outdir", default="figures/05_policy_general"); a = ap.parse_args()
AN = ["noop", "前進", "左回転", "右回転", "積み降ろし"]; ACOL = ["#bbbbbb", "#2a78d6", "#f5a623", "#7570b3", "#d95f02"]
CLS = [("互いに見える\n(斜めの位置)", 1), ("互いに見えない\n(前進先を挟んで反対側)", 2)]

def run(task, m):
    H, W, _ = geometry(task); out = {k: dict(n=0, p=np.zeros(5), both=0, one=0, none=0, prod=0.0) for k in (1, 2)}
    for sd in a.seeds.split():
        d = np.load(os.path.join(a.dir, f"probs_rware_{task}_{m}_s{sd}_{a.ckpt}.npz"))
        ar, ac, dr_ = d["tr_agent_x"].astype(int), d["tr_agent_y"].astype(int), d["tr_agent_dir"].astype(int); act = d["action"]; fm = d["tr_mask"][..., 1] == 1; P = d["probs"]; done = d["tr_done"]; T, E, N = ar.shape
        first = np.where(done.any(0), done.argmax(0), T); valid = np.arange(T)[:, None] <= first[None, :]
        tr_ = np.clip(ar + DR[dr_], 0, H - 1); tc_ = np.clip(ac + DC[dr_], 0, W - 1); fwd = (act == 1) & fm; moves = (tr_ != ar) | (tc_ != ac)
        for i in range(N):
            for j in range(i + 1, N):
                base = (tr_[..., i] == tr_[..., j]) & (tc_[..., i] == tc_[..., j]) & ((ar[..., i] != ar[..., j]) | (ac[..., i] != ac[..., j])) & valid & moves[..., i] & moves[..., j] & fm[..., i] & fm[..., j]
                cheb = np.maximum(abs(ar[..., i] - ar[..., j]), abs(ac[..., i] - ac[..., j]))
                for k in (1, 2):
                    cs = base & (cheb == k); o = out[k]; n = cs.sum()
                    if n == 0: continue
                    fi, fj = fwd[..., i][cs], fwd[..., j][cs]; o["n"] += n; o["p"] += P[..., i, :][cs].sum(0) + P[..., j, :][cs].sum(0)
                    o["both"] += (fi & fj).sum(); o["none"] += (~fi & ~fj).sum(); o["one"] += (fi ^ fj).sum(); o["prod"] += (P[..., i, 1][cs] * P[..., j, 1][cs]).sum()
    return out

tasks = a.tasks.split(); fig, axs = plt.subplots(len(tasks), 4, figsize=(18, 4.6 * len(tasks)), layout="constrained", squeeze=False)
for r, t in enumerate(tasks):
    res = {m: run(t, m) for m, _ in METHODS}; print(f"== {t} (seed {a.seeds})")
    for c, (cl, k) in enumerate(CLS):
        ax = axs[r, c * 2]; x = np.arange(4); bottom = np.zeros(4)
        for ai in range(5):
            h = np.array([res[m][k]["p"][ai] / max(2 * res[m][k]["n"], 1) for m, _ in METHODS]); ax.bar(x, h, .7, bottom=bottom, color=ACOL[ai], label=AN[ai], edgecolor="white"); bottom += h
        ax.set_xticks(x); ax.set_xticklabels([f"{l.replace(' ', chr(10), 1)}\n(n={res[m][k]['n']})" for m, l in METHODS], fontsize=7); ax.set_ylim(0, 1); ax.set_title(f"{t}: {cl.replace(chr(10), '')}\n2 体の行動確率 p(a) の平均", loc="left", fontsize=9, fontweight="bold")
        if r == 0 and c == 0: ax.legend(frameon=False, fontsize=7, ncol=3)
        ax = axs[r, c * 2 + 1]; bottom = np.zeros(4)
        for lab, key, col in (("両方前進(衝突)", "both", "#c0392b"), ("一方だけ前進", "one", "#f5a623"), ("両方止まる", "none", "#bbbbbb")):
            h = np.array([res[m][k][key] / max(res[m][k]["n"], 1) for m, _ in METHODS]); ax.bar(x, h, .7, bottom=bottom, color=col, label=lab, edgecolor="white"); bottom += h
        for i, (m, _) in enumerate(METHODS):
            q = res[m][k]; ax.plot([i - .35, i + .35], [q["prod"] / max(q["n"], 1)] * 2, color="black", lw=2)
        ax.set_xticks(x); ax.set_xticklabels([l.replace(" ", "\n", 1) for _, l in METHODS], fontsize=7); ax.set_ylim(0, 1); ax.set_title("実際の結果(黒線 = 前進確率の積から見た衝突の期待値)", loc="left", fontsize=9, fontweight="bold")
        if r == 0 and c == 0: ax.legend(frameon=False, fontsize=7)
        for m, l in METHODS:
            q = res[m][k]; n = max(q["n"], 1); pp = q["p"] / (2 * n)
            print(f"  [{cl.replace(chr(10), '')[:12]:12s}] {l:14s} n={q['n']:4d}  p(a)= noop {pp[0]:.2f} 前進 {pp[1]:.2f} 左 {pp[2]:.2f} 右 {pp[3]:.2f} 積降 {pp[4]:.2f} | 衝突 {q['both'] / n:5.1%} (積から {q['prod'] / n:5.1%})  一方 {q['one'] / n:5.1%}  両方止まる {q['none'] / n:5.1%}")
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num}_rware_conflict_visibility.png"); fig.savefig(out, dpi=120); print(out)
