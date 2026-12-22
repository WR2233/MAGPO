"""学習序盤に MAPPO・Sable・MAGPO で何が違うか: 学習中の return、エピソード長、方策のエントロピー、価値関数の loss(seed 1-3 の平均、帯 = 最小〜最大)。
列: medium-8ag-q4 観測 5×5 / 3×3、xlarge-4ag-q4。データは analysis/extract_trainer_logs.py の出力(results/trainer_logs_all.json)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_early_phase.py [--num 177]"""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
ap = argparse.ArgumentParser(); ap.add_argument("--num", type=int, default=177); ap.add_argument("--outdir", default="figures/06_rware_scaling"); a = ap.parse_args()
D = json.load(open("results/trainer_logs_all.json"))
sm = lambda v, w=5: np.convolve(v, np.ones(w) / w, mode="valid")
COLS = [("medium-8ag-q4-s2", "medium-8ag-q4 観測 5×5"), ("medium-8ag-q4", "medium-8ag-q4 観測 3×3"), ("xlarge-4ag-q4", "xlarge-4ag-q4 観測 3×3")]
M = [("magpoold", "MAGPO", "#d2742c"), ("sable", "Sable", "#4f86b8"), ("mappo", "MAPPO", "#7a7a7a")]
ROWS = [("ACT_ret", "学習中の return"), ("ACT_len", "エピソード長(衝突で短くなる)"), ("entropy", "方策のエントロピー"), ("value_loss", "価値関数の loss")]
def runs(system, task, key):
    out = []
    for k, v in D.items():
        sy, tk, sd, _ = k.split("|")
        if sy != system or tk != task or int(sd) > 3 or len(v["TRAINER"]["entropy"]) != 122: continue
        out.append(v["ACT_ret"] if False else (v["ACT"] if key == "ACT_ret" else v["TRAINER"][key]))
    return np.array(out)
# 学習中の episode length は extract_trainer_logs に無いので rware_logs_new.json から読む
L = json.load(open("results/rware_logs_new.json"))
def lens(system, task):
    return np.array([d["ACT"]["len"] for k, d in L.items() if k.split("|")[:2] == [system, task] and int(k.split("|")[2]) <= 3 and len(d["ACT"]["len"]) == 122])
fig, axs = plt.subplots(4, 3, figsize=(16, 14), sharex=True)
x = np.arange(1, 123) * 20 / 122
for c, (task, ttl) in enumerate(COLS):
    for r, (key, lab) in enumerate(ROWS):
        ax = axs[r, c]
        for m, ml, col in M:
            y = lens(m, task) if key == "ACT_len" else runs(m, task, key)
            if not len(y): continue
            mu = y.mean(0); ax.plot(x[4:], sm(mu), c=col, lw=2, label=ml); ax.fill_between(x[4:], sm(y.min(0)), sm(y.max(0)), color=col, alpha=.13)
        ax.grid(alpha=.3)
        if r == 0: ax.set_title(ttl, fontsize=12, fontweight="bold", loc="left"); ax.legend(fontsize=9, loc="upper left")
        if c == 0: ax.set_ylabel(lab)
        if r == 3: ax.set_xlabel("環境ステップ (M)")
        if key in ("ACT_ret", "ACT_len"): ax.axvspan(0, 4, color="#f2e8c9", alpha=.35)
fig.suptitle("学習序盤の違い(seed 1-3 平均、帯 = 最小〜最大)。黄色の帯 = 序盤 4M", fontsize=13, fontweight="bold")
plt.tight_layout(rect=(0, 0, 1, 0.97)); out = os.path.join(a.outdir, f"{a.num}_rware_early_phase.png"); fig.savefig(out, dpi=130); print(out)
