"""MAGPO(旧版)の学習ログ(logs/*.out の TRAINER 行・EVALUATOR 行)から、guider と student の間の KL 損失の推移を描く。
上段: KL 損失(guider → student。ログは小数 3 桁なので、0.0005 未満は 0.000 に丸められている)。下段: 評価の return。横軸は学習の進み具合(0〜1)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_magpo_kl_curve.py <ログの置き場> --tasks "tiny-2ag large-4ag medium-8ag-q4 tiny-4ag" [--num 119]"""
import argparse, glob, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--tasks", default="tiny-2ag large-4ag medium-8ag-q4 tiny-4ag"); ap.add_argument("--seeds", default="1 2 3")
ap.add_argument("--num", type=int, default=119); ap.add_argument("--outdir", default="figures/05_policy_general"); a = ap.parse_args()
SC = ["#2a78d6", "#e67e22", "#008300"]
def read(task, sd):
    f = sorted(glob.glob(os.path.join(a.dir, f"rware_magpoold_{task}_s{sd}_*.out")))[-1]; txt = open(f, errors="ignore").read()
    kl = [float(x) for x in re.findall(r"TRAINER.*?Kl loss: ([-\d.e]+)", txt)]; ret = [float(x) for x in re.findall(r"EVALUATOR.*?Episode return mean: ([-\d.e]+)", txt)]
    return np.array(kl), np.array(ret)
tasks = a.tasks.split(); fig, axs = plt.subplots(2, len(tasks), figsize=(4.4 * len(tasks), 6.6), layout="constrained", squeeze=False)
for c, t in enumerate(tasks):
    for k, sd in enumerate(a.seeds.split()):
        kl, ret = read(t, sd); n = len(kl)
        axs[0, c].plot(np.linspace(0, 1, n), kl, color=SC[k], lw=1.3, label=f"seed {sd}")
        axs[1, c].plot(np.linspace(0, 1, len(ret)), ret, color=SC[k], lw=1.3)
        print(f"{t} s{sd}: KL 初期10%平均 {kl[:n // 10].mean():.4f}  中盤 {kl[n // 2 - n // 20:n // 2 + n // 20].mean():.4f}  後半10%平均 {kl[-n // 10:].mean():.4f}  最大 {kl.max():.3f}@{kl.argmax() / n:.2f}  (n={n})")
    axs[0, c].set_title(t, loc="left", fontsize=11, fontweight="bold"); axs[0, c].set_yscale("symlog", linthresh=1e-3); axs[0, c].set_ylim(bottom=0); axs[1, c].set_xlabel("学習の進み具合")
    if c == 0: axs[0, c].set_ylabel("KL 損失(guider → student)"); axs[1, c].set_ylabel("評価 return"); axs[0, c].legend(frameon=False, fontsize=8)
os.makedirs(a.outdir, exist_ok=True); out = os.path.join(a.outdir, f"{a.num}_magpo_kl_curve.png"); fig.savefig(out, dpi=120); print(out)
