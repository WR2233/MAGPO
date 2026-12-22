"""MAGPO の guider(学習中のロールアウト)と student(評価)の return の差を、観測範囲ごとに比べる(1 倍学習、seed 1-3)。
guider の値 = ログの ACTOR 行(学習中データの平均 return)、student の値 = EVALUATOR 行。最後の 10 点の平均を使う。
A: 条件ごとの guider と student の最終 return(棒 = 3 seed 平均、点 = seed ごと)。 B: 差 guider − student(seed ごとの点、平均)。 C: 差の時間変化(移動平均 8、帯 = 最小〜最大)。
使い方: uv run --no-project --with numpy --with matplotlib python analysis/make_fig_rware_guider_student_gap.py"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
D = json.load(open("results/rware_logs_new.json"))
CONDS = [("tiny-4ag", "tiny 3×3"), ("tiny-4ag-s2", "tiny 5×5"), ("tiny-4ag-s3", "tiny 7×7"), ("medium-8ag-q4", "medium 3×3"), ("medium-8ag-q4-s2", "medium 5×5"), ("medium-8ag-q4-s3", "medium 7×7")]
def runs(task):
    out = {}
    for k, d in D.items():
        sy, tk, sd, _ = k.split("|")
        if sy == "magpoold" and tk == task and int(sd) <= 3 and len(d["EVAL"]["ret"]) == 122 and len(d["ACT"]["ret"]) == 122:
            out[int(sd)] = (np.array(d["EVAL"]["ret"]), np.array(d["ACT"]["ret"]))
    return out
R = {t: runs(t) for t, _ in CONDS}
sm = lambda v, w=8: np.convolve(v, np.ones(w) / w, mode="valid")
fig, axs = plt.subplots(1, 3, figsize=(20, 5.4))
x = np.arange(len(CONDS)); w = 0.36
print("条件: student 最終 / guider 最終 / 差(guider − student)の平均±標準偏差 [seed ごとの差]")
for i, (t, lab) in enumerate(CONDS):
    r = R[t]; st = [np.mean(e[-10:]) for e, a in r.values()]; gu = [np.mean(a[-10:]) for e, a in r.values()]; df = np.array(gu) - np.array(st)
    axs[0].bar(i - w / 2, np.mean(st), w, color="#d2742c", ec="k", label="student(評価)" if i == 0 else None); axs[0].bar(i + w / 2, np.mean(gu), w, color="#7a3b0c", ec="k", label="guider(学習中のデータ)" if i == 0 else None)
    axs[0].scatter([i - w / 2] * len(st), st, c="k", s=10, zorder=3); axs[0].scatter([i + w / 2] * len(gu), gu, c="k", s=10, zorder=3)
    axs[1].bar(i, df.mean(), 0.6, color="#999999", ec="k"); axs[1].scatter([i] * len(df), df, c="k", s=14, zorder=3)
    print(f"  {lab:11s} {np.mean(st):5.1f} / {np.mean(gu):5.1f} / {df.mean():+5.2f}±{df.std(ddof=1):4.2f}  [{', '.join(f'{v:+.2f}' for v in df)}]")
for ax in axs[:2]:
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in CONDS], fontsize=9); ax.grid(axis="y", alpha=.25)
axs[0].set_ylabel("最後 10 点の平均 return"); axs[0].legend(fontsize=9); axs[0].set_title("A: student と guider の最終 return", loc="left", fontsize=11, fontweight="bold")
axs[1].axhline(0, c="k", lw=.8); axs[1].set_ylabel("guider − student(正 = guider が上)"); axs[1].set_title("B: 差(点 = seed ごと、棒 = 3 seed 平均)", loc="left", fontsize=11, fontweight="bold")
cols = {"tiny": "#2a78d6", "medium": "#d62728"}; ls = {"3×3": ":", "5×5": "--", "7×7": "-"}
xx = np.arange(1, 123) / 122
for t, lab in CONDS:
    r = R[t]; g = np.array([a - e for e, a in r.values()]); b, o = lab.split(" ")
    axs[2].plot(xx[7:], sm(g.mean(0)), c=cols[b], ls=ls[o], lw=1.8, label=lab)
axs[2].axhline(0, c="k", lw=.8); axs[2].set_xlabel("training length (x1 = 20M steps)"); axs[2].set_ylabel("guider − student(移動平均、3 seed 平均)"); axs[2].legend(fontsize=8.5, ncol=2); axs[2].grid(alpha=.3)
axs[2].set_title("C: 差の時間変化", loc="left", fontsize=11, fontweight="bold")
fig.suptitle("MAGPO の guider と student の return の差(観測範囲ごと。guider は学習中のロールアウト、student は評価。1 倍学習・seed 1-3)", fontsize=12, fontweight="bold")
plt.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig("figures/06_rware_scaling/182_rware_guider_student_gap.png", dpi=130); print("saved")
