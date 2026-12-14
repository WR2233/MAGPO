"""dump_action_probs.py の npz(任意の env・agent 数)から、「時刻 × 行動」の平均確率を、行=agent、列=手法のヒートマップにする。
CoordSum の by_target 図の RWARE 版(RWARE には目標値が無いので、横軸を時刻にする)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_action_probs_time_general.py results_policy --env rware --task tiny-2ag [--seed 1] [--num 92]"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--env", default="rware"); ap.add_argument("--task", required=True)
ap.add_argument("--seed", default="1"); ap.add_argument("--ckpt", default="best"); ap.add_argument("--num", type=int, default=92); ap.add_argument("--outdir", default="figures/05_policy_general")
a = ap.parse_args()
NAMES = {"rware": ["noop", "前進", "左回転", "右回転", "荷の積み降ろし"]}
CM = LinearSegmentedColormap.from_list("b", ["#ffffff", "#9dc8f7", "#338ced", "#0e3d7e"])
cols = []
for m, lab in (("magpo_student", "MAGPO student"), ("magpo_guider", "MAGPO guider"), ("sable", "Sable"), ("mappo", "MAPPO")):
    f = os.path.join(a.dir, f"probs_{a.env}_{a.task}_{m}_s{a.seed}_{a.ckpt}.npz")
    if os.path.exists(f): cols.append((lab, np.load(f)["probs"]))   # (T, envs, N, A)。先頭の軸が時間
if not cols: raise SystemExit("npz が無い")
N, A = cols[0][1].shape[2], cols[0][1].shape[3]
names = NAMES.get(a.env, [str(i) for i in range(A)])
fig, axs = plt.subplots(N, len(cols), figsize=(4.2 * len(cols) + 1.2, 2.6 * N + 1), squeeze=False, layout="constrained")
for c, (lab, P) in enumerate(cols):
    M = P.mean(1)                                                    # 環境(エピソード)で平均 → (T, N, A)
    for i in range(N):
        ax = axs[i, c]; im = ax.imshow(M[:, i, :].T, origin="lower", aspect="auto", cmap=CM, vmin=0, vmax=1, interpolation="nearest")
        ax.set_yticks(range(A)); ax.set_yticklabels(names if c == 0 else [], fontsize=8)
        if i == 0: ax.set_title(lab, loc="left", fontweight="bold")
        if c == 0: ax.set_ylabel(f"agent {i}", fontsize=10)
        if i == N - 1: ax.set_xlabel("時刻(ステップ)")
fig.colorbar(im, ax=axs, shrink=0.6, label="行動確率(環境平均)")
fig.suptitle(f"{a.env} {a.task}: 時刻ごとの行動確率(seed {a.seed}, {a.ckpt}, 全環境平均)")
os.makedirs(a.outdir, exist_ok=True)
out = os.path.join(a.outdir, f"{a.num}_{a.env}_{a.task.replace('-', '_')}_action_prob_time.png"); fig.savefig(out, dpi=130); print(out)
