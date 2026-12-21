"""RWARE の行動を「要求棚を誰が見ているか × 目標までの距離」で場合分けして、目標に近づく動きか(7 分類)を 4 手法で比べる。
列(見え方。荷を持っていない状態は目標 = 要求棚):
  A: 自分の 3×3 の観測に要求棚が入っている(単体 agent でも参照可)  B: 自分には見えず、他 agent の観測にだけ入っている(CTCE だけが参照可)
  C: 誰にも見えていない  D: 荷を持っている(目標 = 荷降ろし場。観測には入らないが位置は固定)
行(目標までのマンハッタン距離。A は定義上ほぼ 0〜2): 近 0-2 / 中 3-8 / 遠 9 以上。
「近づく」の定義(--mode): nearest = 最寄りの要求棚 / assigned = agent ごとに要求棚を貪欲に割り当てた棚(分担を反映。既定) / any = どれか 1 つの要求棚に近づけば接近(緩い定義)。
荷を持っているときの目標は、どの mode でも最寄りの荷降ろし場。運ばれている棚は目標から除く。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_action_by_visibility_distance_rware.py results/policy_trace --task large-4ag [--mode assigned] [--num 104]"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rware_trace_common import CATS, CM, METHODS, categories, sensor_range, visibility
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--task", required=True); ap.add_argument("--seed", default="1"); ap.add_argument("--ckpt", default="best")
ap.add_argument("--mode", default="assigned", choices=["nearest", "assigned", "any"]); ap.add_argument("--num", type=int, default=104); ap.add_argument("--outdir", default="figures/05_policy_general"); a = ap.parse_args()
SCEN = [("A: 自分に見える\n(単体 agent も参照可)", "#b36b00"), ("B: 他 agent にだけ見える\n(CTCE だけが参照可)", "#1f6fd1"), ("C: 誰にも見えない", "#555"), ("D: 荷を持っている\n(目標 = 荷降ろし場)", "#2f9e5a")]
DIST = [("近 (距離 0-2)", 0, 2), ("中 (距離 3-8)", 3, 8), ("遠 (距離 9 以上)", 9, 999)]
G = np.full((3, 4, 7, 4), np.nan); N = np.zeros((3, 4, 4), int)
for m, (key, lab) in enumerate(METHODS):
    d = np.load(os.path.join(a.dir, f"probs_rware_{a.task}_{key}_s{a.seed}_{a.ckpt}.npz")); C, dist, carry = categories(d, a.task, a.mode); sees, others = visibility(d, sensor_range(a.task))
    done = d["tr_done"]; T, E = done.shape; first = np.where(done.any(0), done.argmax(0), T); valid = (np.arange(T)[:, None] <= first[None, :])[:, :, None]
    base = [(carry == 0) & sees, (carry == 0) & ~sees & others, (carry == 0) & ~sees & ~others, (carry == 1)]
    for r, (_, lo, hi) in enumerate(DIST):
        for s, bm in enumerate(base):
            mk = bm & valid & (dist >= lo) & (dist <= hi); N[r, s, m] = mk.sum()
            if mk.sum() >= 30: G[r, s, :, m] = C[mk].mean(0)
fig, axs = plt.subplots(3, 4, figsize=(17, 11.5), layout="constrained")
for r, (dl, _, _) in enumerate(DIST):
    for s, (title, col) in enumerate(SCEN):
        ax = axs[r, s]; ax.imshow(np.ma.masked_invalid(G[r, s]), origin="lower", aspect="auto", cmap=CM, vmin=0, vmax=1, interpolation="nearest")
        for k in range(7):
            for m in range(4):
                if not np.isnan(G[r, s, k, m]) and G[r, s, k, m] >= 0.05: ax.text(m, k, f"{G[r, s, k, m]:.2f}", ha="center", va="center", fontsize=8, color="white" if G[r, s, k, m] > .5 else "#222")
        if np.all(np.isnan(G[r, s])): ax.text(1.5, 3, "該当なし\n(標本 30 未満)", ha="center", va="center", fontsize=9, color="#888")
        ax.set_xticks(range(4)); ax.set_xticklabels([f"{lab.replace(' ', chr(10), 1)}\n(n={N[r, s, m]})" for m, (_, lab) in enumerate(METHODS)], fontsize=7)
        ax.set_yticks(range(7)); ax.set_yticklabels(CATS if s == 0 else [], fontsize=8)
        if r == 0: ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=col)
        if s == 0: ax.set_ylabel(dl, fontsize=11, fontweight="bold")
ML = {"nearest": "最寄りの要求棚", "assigned": "割り当てた要求棚", "any": "どれか 1 つの要求棚"}[a.mode]
fig.suptitle(f"RWARE {a.task}: 要求棚を誰が見ているか × 目標までの距離(近づく = {ML}に近づく。seed {a.seed}、{a.ckpt}、終了までの全環境・全時刻・全 agent)", fontsize=11)
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num}_rware_{a.task.replace('-', '_')}_by_visibility_distance_{a.mode}.png"); fig.savefig(out, dpi=125); print(out)
print("接近する前進の確率 [行=距離(近,中,遠) × 列=見え方(A,B,C,D)] / 各行の手法順 student guider sable mappo")
for r in range(3): print(DIST[r][0], [list(np.round(G[r, s, 0, :], 2)) for s in range(4)])
