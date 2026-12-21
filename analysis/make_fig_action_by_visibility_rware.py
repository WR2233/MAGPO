"""RWARE の行動を「要求された棚を誰が見ているか」で場合分けして、目標に近づく動きか(7 分類)を 4 手法で比べる。
場合分け(荷を持っていない状態。目標 = 最寄りの要求棚):
  A: 自分の 3×3 の観測に要求棚が入っている(単体 agent でも参照できる)
  B: 自分には見えないが、他の agent の 3×3 の観測には入っている(全 agent の観測をまとめて見る CTCE だけが参照できる)
  C: 誰にも見えていない
  D: 荷を持っている(目標 = 荷降ろし場。位置は固定で、観測には入らない)
読み方: B で Sable(CTCE)の「接近する前進」が MAGPO student・MAPPO(局所観測)より多ければ、他 agent の観測を使って動いている手がかりになる。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_action_by_visibility_rware.py results/policy_trace --task large-4ag [--num 102]"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rware_trace_common import CATS, CM, METHODS, categories, sensor_range, visibility
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--task", required=True); ap.add_argument("--seed", default="1"); ap.add_argument("--ckpt", default="best")
ap.add_argument("--num", type=int, default=102); ap.add_argument("--outdir", default="figures/05_policy_general"); a = ap.parse_args()
SCEN = [("A: 自分に見える\n(単体 agent も参照可)", "#b36b00"), ("B: 他 agent にだけ見える\n(CTCE だけが参照可)", "#1f6fd1"), ("C: 誰にも見えない", "#555"), ("D: 荷を持っている\n(目標 = 荷降ろし場)", "#2f9e5a")]
G = np.full((4, 7, 4), np.nan); N = np.zeros((4, 4), int); ret = []
for m, (key, lab) in enumerate(METHODS):
    d = np.load(os.path.join(a.dir, f"probs_rware_{a.task}_{key}_s{a.seed}_{a.ckpt}.npz")); C, dist, carry = categories(d, a.task); sees, others = visibility(d, sensor_range(a.task))
    done = d["tr_done"]; T, E = done.shape; first = np.where(done.any(0), done.argmax(0), T); valid = (np.arange(T)[:, None] <= first[None, :])[:, :, None]
    masks = [(carry == 0) & sees & valid, (carry == 0) & ~sees & others & valid, (carry == 0) & ~sees & ~others & valid, (carry == 1) & valid]
    for s, mk in enumerate(masks):
        N[s, m] = mk.sum()
        if mk.sum() >= 30: G[s, :, m] = C[mk].mean(0)
fig, axs = plt.subplots(1, 4, figsize=(17, 5.6), layout="constrained")
for s, (title, col) in enumerate(SCEN):
    ax = axs[s]; ax.imshow(np.ma.masked_invalid(G[s]), origin="lower", aspect="auto", cmap=CM, vmin=0, vmax=1, interpolation="nearest")
    for k in range(7):
        for m in range(4):
            if not np.isnan(G[s, k, m]) and G[s, k, m] >= 0.05: ax.text(m, k, f"{G[s, k, m]:.2f}", ha="center", va="center", fontsize=8, color="white" if G[s, k, m] > .5 else "#222")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{lab.replace(' ', chr(10), 1)}\n(n={N[s, m]})" for m, (_, lab) in enumerate(METHODS)], fontsize=8)
    ax.set_yticks(range(7)); ax.set_yticklabels(CATS if s == 0 else [], fontsize=8); ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=col)
fig.suptitle(f"RWARE {a.task}: 要求棚を誰が見ているかで分けた、目標に近づく動き(seed {a.seed}、{a.ckpt}、終了までの全環境・全時刻・全 agent)", fontsize=11)
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num}_rware_{a.task.replace('-', '_')}_by_visibility.png"); fig.savefig(out, dpi=130); print(out)
print("approach fwd share (rows A,B,C,D; cols student,guider,sable,mappo):\n", np.round(G[:, 0, :], 2)); print("n:\n", N)
