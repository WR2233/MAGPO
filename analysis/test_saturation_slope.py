"""学習が飽和しているかの目安: 最後の 20%(24 評価点)の評価 return に直線を当てはめ、seed ごとの傾きを出す。
seed 間の t 区間(95%、seed 3 本)の下限が 0 より大きければ「まだ伸びている」。表示は「その窓の間の増加量 / 窓の平均」(相対増加)。
1 倍の run(122 点)・seed 1〜3 だけ。使い方: python3 analysis/test_saturation_slope.py(numpy が要る場合は .venv/bin/python)"""
import json, numpy as np
D = json.load(open("results/rware_logs_new.json"))
SYS = [("magpoold", "MAGPO"), ("sable", "Sable"), ("mappo", "MAPPO")]
W = 24; T95 = 4.303  # 自由度 2 の t 値
runs = {}
for k, d in D.items():
    a, t, s, j = k.split("|")
    if int(s) > 3 or len(d["EVAL"]["ret"]) != 122: continue
    key = (a, t, int(s))
    if key not in runs or int(j) > runs[key][0]: runs[key] = (int(j), d)
tasks = sorted({t for (_, t, _) in runs if all(len([s for s in (1, 2, 3) if (a, t, s) in runs]) == 3 for a, _ in SYS)})
def stat(a, t):
    rel, level = [], []
    for s in (1, 2, 3):
        y = np.array(runs[(a, t, s)][1]["EVAL"]["ret"][-W:]); x = np.arange(W)
        sl = np.polyfit(x, y, 1)[0]; rel.append(sl * (W - 1)); level.append(y.mean())
    rel = np.array(rel); m = rel.mean(); se = rel.std(ddof=1) / np.sqrt(3)
    return m, m - T95 * se, m + T95 * se, np.mean(level)
print(f"{'task':18s}" + "".join(f"{n:>34s}" for _, n in SYS)); print(f"{'':18s}" + "".join(f"{'窓内の増加量 [95%区間] / 平均':>34s}" for _ in SYS))
rising = 0; tot = 0
for t in tasks:
    row = f"{t:18s}"
    for a, _ in SYS:
        m, lo, hi, lv = stat(a, t); flag = "↑" if lo > 0 else ("↓" if hi < 0 else " ")
        row += f"{m:7.2f} [{lo:6.2f},{hi:6.2f}] /{lv:6.1f} {flag}".rjust(34); tot += 1; rising += lo > 0
    print(row)
print(f"まだ伸びている(↑)= {rising} / {tot}")
