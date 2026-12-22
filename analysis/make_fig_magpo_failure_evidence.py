"""MAGPO が学習できない seed の根拠: guider と student の return、価値関数の loss、KL の loss、方策のエントロピーを時系列で並べる。
左: medium-8ag-q4 観測 5×5(seed 1-6)、右: xlarge-4ag-q4(seed 1-3)。色: 成功(橙)、遅れて立ち上がり(紫)、失敗(赤)。
データ: analysis/extract_trainer_logs.py の出力(results/trainer_logs_magpo.json。ログの数値は小数 3 桁)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_magpo_failure_evidence.py [--num 176]"""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=176); ap.add_argument("--outdir", default="figures/06_rware_scaling"); a = ap.parse_args()
D = json.load(open("results/trainer_logs_magpo.json"))
sm = lambda v, w=5: np.convolve(v, np.ones(w) / w, mode="valid")
COLS = [("medium-8ag-q4-s2", "medium-8ag-q4 観測 5×5(seed 1-6)"), ("xlarge-4ag-q4", "xlarge-4ag-q4(seed 1-3)")]
ROWS = [("ret", "return\n実線=guider、破線=student"), ("value_loss", "価値関数の loss"), ("kl_loss", "KL の loss\n(ログは小数3桁)"), ("entropy", "方策のエントロピー")]
def runs(task):
    return {int(k.split("|")[2]): v for k, v in D.items() if k.split("|")[:2] == ["magpoold", task] and len(v["TRAINER"]["kl_loss"]) == 122}
def kind(v):
    g = np.array(v["ACT"]); n = len(g)
    if g[-10:].mean() < 1: return "失敗", "#c0392b"
    onset = int(np.argmax(g > 1)); return ("遅れて立ち上がり", "#7d3c98") if onset > 0.6 * n else ("成功", "#e08a3c")
fig, axs = plt.subplots(4, 2, figsize=(15, 14), sharex=True)
for c, (task, ttl) in enumerate(COLS):
    R = runs(task)
    for r, (key, lab) in enumerate(ROWS):
        ax = axs[r, c]
        for s, v in sorted(R.items()):
            kd, col = kind(v); x = np.arange(1, 123) * 20 / 122; lw = 1.8 if kd == "失敗" else 1.3
            if key == "ret":
                ax.plot(x[4:], sm(v["ACT"]), c=col, lw=lw, label=f"seed {s}: {kd}"); ax.plot(x[4:], sm(v["EVAL"]), c=col, lw=1, ls="--")
            else:
                ax.plot(x[4:], sm(v["TRAINER"][key]), c=col, lw=lw, label=f"seed {s}: {kd}")
        ax.grid(alpha=.3); ax.set_ylabel(lab, fontsize=9)
        if r == 0: ax.set_title(ttl, fontsize=12, fontweight="bold", loc="left"); ax.legend(fontsize=8.5, loc="upper left")
        if r == 3: ax.set_xlabel("環境ステップ (M)")
for j in (0, 1):
    axs[2, j].set_ylim(-0.0005, 0.004); axs[2, j].text(0.99, 0.93, "0.001 刻みで丸められており、成功・失敗の差は判定できない(どちらも 0.001 以下)", transform=axs[2, j].transAxes, ha="right", va="top", fontsize=9, color="#444")
fig.suptitle("MAGPO が学習できない seed: guider も return が 0、価値関数の loss が 0(報酬を一度も見ていない)", fontsize=13, fontweight="bold")
plt.tight_layout(rect=(0, 0, 1, 0.97)); out = os.path.join(a.outdir, f"{a.num}_magpo_failure_evidence.png"); fig.savefig(out, dpi=130); print(out)
for task, _ in COLS:
    for s, v in sorted(runs(task).items()):
        t = v["TRAINER"]; print(task, s, kind(v)[0], "value_loss max %.3f" % max(t["value_loss"]), "kl mean %.4f" % np.mean(t["kl_loss"]), "kl max %.4f" % max(t["kl_loss"]), "ent end %.2f" % t["entropy"][-1])
