"""3 手法(MAGPO・Sable・MAPPO)すべてに 2 倍学習(244 評価点)の run があるタスクの最終指標・飽和・差の有意性。
最終 = 最後の 10 評価の平均。飽和 = 最後の 20%(48 点)の傾きの 95% t 区間(seed 間)の下限が 0 を超えるか。使い方: .venv/bin/python analysis/eval_2x_tasks.py"""
import json, numpy as np
D = json.load(open("results/rware_logs_new.json")); SYS = ["magpoold", "sable", "mappo"]; W = 48
runs = {}
for k, d in D.items():
    a, t, s, j = k.split("|")
    if len(d["EVAL"]["ret"]) != 244: continue
    key = (a, t, int(s))
    if key not in runs or int(j) > runs[key][0]: runs[key] = (int(j), d)
tasks = sorted({t for (_, t, _) in runs if all(any(k[0] == a and k[1] == t for k in runs) for a in SYS)})
def seeds(a, t): return sorted(s for (aa, tt, s) in runs if aa == a and tt == t)
tq = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}
for t in tasks:
    print(f"\n=== {t}  seeds: " + "  ".join(f"{a}={seeds(a,t)}" for a in SYS))
    F, S = {}, {}
    for a in SYS:
        ss = seeds(a, t); y = np.array([runs[(a, t, s)][1]["EVAL"]["ret"] for s in ss])
        F[a] = y[:, -10:].mean(1); first = y[:, 111:122].mean()
        inc = np.array([np.polyfit(np.arange(W), v[-W:], 1)[0] * (W - 1) for v in y]); n = len(ss)
        lo = inc.mean() - tq.get(n, 2.0) * inc.std(ddof=1) / np.sqrt(n)
        S[a] = (inc.mean(), lo > 0)
        print(f"  {a:9s} 1倍末 {first:5.1f}  2倍末 {F[a].mean():5.1f} ± {F[a].std(ddof=1):4.1f}  seed別 {np.round(F[a],1)}  最後20%の増加 {inc.mean():5.2f} {'↑まだ伸びている' if lo>0 else '·'}")
    se = lambda x, y: np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y)) + 1e-9
    for (a, b) in (("magpoold", "sable"), ("magpoold", "mappo"), ("sable", "mappo")):
        d = F[a].mean() - F[b].mean(); print(f"  {a} − {b}: {d:6.1f} (標準誤差比 {d/se(F[a],F[b]):5.1f})")
