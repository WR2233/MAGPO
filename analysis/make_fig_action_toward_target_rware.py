"""RWARE の行動確率を「目標に近づく動きか」で分類して、荷の有無 × 目標までの距離ごとに 4 手法を並べる。
横軸: 荷なし = 最寄りの要求棚までの距離、荷あり = 最寄りの荷降ろし場までの距離(マンハッタン距離。棚や通路の迂回は考えない)。
縦軸(確率を足し合わせた 7 分類):
  接近する前進 / 離れる前進(位置が変わらない前進も含む) / 向きを合わせる回転(目標に近づく向きになる) / 向きを外す回転 /
  向きが変わらない回転(どちらも近づく向き、またはどちらも違う) / 荷の積み降ろし / noop
「近づく向き」= 目標の方向(行・列が違えば 2 方向)。向き 0=上(行-1)、1=右(列+1)、2=下(行+1)、3=左(列-1)。左回転は向き-1、右回転は向き+1。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_action_toward_target_rware.py results_policy_trace --task tiny-2ag [--num 100]"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--task", required=True); ap.add_argument("--seed", default="1"); ap.add_argument("--ckpt", default="best")
ap.add_argument("--num", type=int, default=100); ap.add_argument("--outdir", default="figures/05_policy_general"); a = ap.parse_args()
ROWS = {"tiny": 1, "small": 2, "medium": 2, "large": 3}; COLS = {"tiny": 3, "small": 3, "medium": 5, "large": 5}
size = a.task.split("-")[0]; H = 9 * ROWS[size] + 2; W = 3 * COLS[size] + 1; GOALS = np.array([[H - 1, W // 2 - 1], [H - 1, W // 2]])
BINS = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 99)]; BL = ["0", "1", "2", "3-4", "5-8", "9-16", "17+"]
CATS = ["接近する前進", "離れる前進\n(動けない前進も)", "向きを合わせる回転", "向きを外す回転", "向きが変わらない回転", "荷の積み降ろし", "noop"]
DR, DC = np.array([-1, 0, 1, 0]), np.array([0, 1, 0, -1])
CM = LinearSegmentedColormap.from_list("b", ["#ffffff", "#9dc8f7", "#338ced", "#0e3d7e"])
METHODS = [("magpo_student", "MAGPO student"), ("magpo_guider", "MAGPO guider"), ("sable", "Sable"), ("mappo", "MAPPO")]

def categories(d):
    P = d["probs"]; ar, ac, dr_ = d["tr_agent_x"].astype(int), d["tr_agent_y"].astype(int), d["tr_agent_dir"].astype(int); carry = d["tr_agent_carry"].astype(int)
    sx, sy, sr = d["tr_shelf_x"].astype(int), d["tr_shelf_y"].astype(int), d["tr_shelf_req"].astype(bool)
    dg = np.abs(ar[..., None] - GOALS[:, 0]) + np.abs(ac[..., None] - GOALS[:, 1]); ig = dg.argmin(-1)
    dsh = np.abs(ar[..., None] - sx[:, :, None, :]) + np.abs(ac[..., None] - sy[:, :, None, :]); dsh = np.where(sr[:, :, None, :], dsh, 999); isb = dsh.argmin(-1)
    tr_s = np.take_along_axis(np.broadcast_to(sx[:, :, None, :], dsh.shape), isb[..., None], -1)[..., 0]; tc_s = np.take_along_axis(np.broadcast_to(sy[:, :, None, :], dsh.shape), isb[..., None], -1)[..., 0]
    tr = np.where(carry == 1, GOALS[ig, 0], tr_s); tc = np.where(carry == 1, GOALS[ig, 1], tc_s)
    dist = np.abs(ar - tr) + np.abs(ac - tc)
    good = np.stack([tr < ar, tc > ac, tr > ar, tc < ac], -1)                                        # (T,E,N,4) 近づく向き
    def isgood(dirs): return np.take_along_axis(good, dirs[..., None], -1)[..., 0]
    nr_ = np.clip(ar + DR[dr_], 0, H - 1); nc_ = np.clip(ac + DC[dr_], 0, W - 1); appr = (np.abs(nr_ - tr) + np.abs(nc_ - tc)) < dist
    cur = isgood(dr_); out = []
    for a_, sgn in ((2, -1), (3, 1)):
        nd = (dr_ + sgn) % 4; ng = isgood(nd); out.append((ng & ~cur, ~ng & cur, ~((ng & ~cur) | (~ng & cur))))
    C = np.zeros(P.shape[:-1] + (7,))
    C[..., 0] = P[..., 1] * appr; C[..., 1] = P[..., 1] * ~appr
    C[..., 2] = P[..., 2] * out[0][0] + P[..., 3] * out[1][0]; C[..., 3] = P[..., 2] * out[0][1] + P[..., 3] * out[1][1]; C[..., 4] = P[..., 2] * out[0][2] + P[..., 3] * out[1][2]
    C[..., 5] = P[..., 4]; C[..., 6] = P[..., 0]
    return C, dist, carry

fig, axs = plt.subplots(2, 4, figsize=(18, 7.8), layout="constrained", squeeze=False)
for c, (m, lab) in enumerate(METHODS):
    d = np.load(os.path.join(a.dir, f"probs_rware_{a.task}_{m}_s{a.seed}_{a.ckpt}.npz")); C, dist, carry = categories(d)
    done = d["tr_done"]; T, E = done.shape; first = np.where(done.any(0), done.argmax(0), T); early = int((first < T - 1).sum())
    valid = (np.arange(T)[:, None] <= first[None, :])[:, :, None]
    for r, cv in enumerate((0, 1)):
        ax = axs[r, c]; G = np.full((7, len(BINS)), np.nan); cnt = np.zeros(len(BINS), int)
        for b, (lo, hi) in enumerate(BINS):
            sel = (carry == cv) & (dist >= lo) & (dist <= hi) & valid; cnt[b] = sel.sum()
            if sel.sum() >= 30: G[:, b] = C[sel].mean(0)
        ax.imshow(np.ma.masked_invalid(G), origin="lower", aspect="auto", cmap=CM, vmin=0, vmax=1, interpolation="nearest")
        for b in range(len(BINS)):
            for k in range(7):
                if not np.isnan(G[k, b]) and G[k, b] >= 0.1: ax.text(b, k, f"{G[k, b]:.2f}", ha="center", va="center", fontsize=7, color="white" if G[k, b] > .5 else "#222")
        ax.set_xticks(range(len(BINS))); ax.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(BL, cnt)], fontsize=7); ax.set_yticks(range(7)); ax.set_yticklabels(CATS if c == 0 else [], fontsize=8)
        if r == 0: ax.set_title(f"{lab}(途中終了 {early}/{E})", loc="left", fontsize=10, fontweight="bold")
        if c == 0: ax.set_ylabel("荷を持っていない" if cv == 0 else "荷を持っている")
        ax.set_xlabel("要求棚までの距離" if cv == 0 else "荷降ろし場までの距離")
fig.suptitle(f"RWARE {a.task}: 目標に近づく動きか(seed {a.seed}、{a.ckpt}、終了までの全環境・全時刻・全 agent。荷なし = 要求棚、荷あり = 荷降ろし場が目標)", fontsize=11)
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num}_rware_{a.task.replace('-', '_')}_toward_target.png"); fig.savefig(out, dpi=130); print(out)
