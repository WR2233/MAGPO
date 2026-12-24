"""荷の上げ下ろし(TOGGLE_LOAD)が実際に役に立っているかを、ダンプの状態から分類して数える。
各 agent・各ステップ t で行動が toggle のとき、carry(荷を持っているか)の変化で分ける(carry[t] は行動の直前、carry[t+1] は直後):
  取る(0→1): その位置の棚が「要求されていた」(配送につながる)か、そうでないか
  下ろす(1→0): 荷を空いた場所に置く(次の棚を取れるようになる)
  無効(carry が変わらない): 荷を持ったまま toggle(下ろせない場所)/ 持たずに toggle(取る棚がない)
注意: 報酬(配送)は、要求された棚を持った agent がゴールのマスに入ると、toggle なしで出る(ダンプで確認。報酬が出たステップで荷を持って前進していた agent が大半)。
配送後も agent は荷を持ったままなので、次の棚を取るには、空いた場所で下ろす toggle が必要。したがって配送 1 回あたり、取る 1 + 下ろす 1 = 有効な toggle が最小 2 回。
有効ステップ(各環境の最初の done まで)だけを数える。使い方: .venv/bin/python analysis/analyze_toggle_effect.py"""
import numpy as np
def run(f):
    z = np.load(f, allow_pickle=True); a = z["action"]; done = z["tr_done"]; T, E, A = a.shape
    first = np.array([np.where(done[:, e])[0][0] if done[:, e].any() else T - 1 for e in range(E)])
    valid = np.arange(T - 1)[:, None] <= first[None, :]
    carry = z["tr_agent_carry"].astype(int); x = z["tr_agent_x"].astype(int); y = z["tr_agent_y"].astype(int)
    sx, sy, sr = z["tr_shelf_x"].astype(int), z["tr_shelf_y"].astype(int), z["tr_shelf_req"].astype(int); rew = z["reward"]
    tog = (a[:-1] == 4) & valid[:, :, None]
    pick = tog & (carry[:-1] == 0) & (carry[1:] == 1); drop = tog & (carry[:-1] == 1) & (carry[1:] == 0); none = tog & (carry[:-1] == carry[1:])
    # 取った棚が要求されていたか: 取る直前、agent と同じ位置にある棚の要求フラグ
    req_pick = np.zeros_like(pick)
    ts, es, ags = np.where(pick)
    for t, e, g in zip(ts, es, ags):
        m = (sx[t, e] == x[t, e, g]) & (sy[t, e] == y[t, e, g]); req_pick[t, e, g] = bool(m.any() and sr[t, e][m].max() > 0)
    V = valid.sum() * A
    none_c = none & (carry[:-1] == 1); none_e = none & (carry[:-1] == 0)   # 荷を持ったまま toggle(下ろせない)/ 荷なしで toggle(取る棚がない)
    return dict(tog=tog.sum() / V, pick_req=req_pick.sum(), pick_other=pick.sum() - req_pick.sum(), drop=drop.sum(), none_c=none_c.sum(), none_e=none_e.sum(), n_tog=tog.sum(), V=V, reward=(rew[:-1] * valid).sum())
def agg(files):
    rs = [run(f) for f in files]; s = {k: sum(r[k] for r in rs) for k in rs[0]}; return s
if __name__ == "__main__":
    SETS = [("tiny-4ag 3×3(1 倍、seed 1〜3)", [f"results/policy_trace/probs_rware_tiny-4ag_{{m}}_s{s}_best.npz" for s in (1, 2, 3)]),
            ("medium-8ag-q4 3×3(1 倍、seed 1〜3)", [f"results/policy_trace/probs_rware_medium-8ag-q4_{{m}}_s{s}_best.npz" for s in (1, 2, 3)]),
            ("medium-8ag-q4 3×3(2 倍、seed 1)", ["results/policy_trace_mv_x2/probs_rware_medium-8ag-q4_{m}_s1_best.npz"])]
    for ttl, fs in SETS:
        print(f"\n== {ttl}   [toggle の内訳(割合)と、配送 1 回あたりの toggle 回数]")
        print(f"{'':16s}{'toggle/agent-step':>18s}{'取る(要求棚)':>12s}{'取る(他)':>9s}{'下ろす':>8s}{'無効(荷あり)':>12s}{'無効(荷なし)':>12s}{'有効 toggle/配送':>16s}{'無効 toggle/配送':>16s}")
        for m in ["magpo_student", "sable", "mappo"]:
            s = agg([f.format(m=m) for f in fs]); n = s["n_tog"]; r = max(s["reward"], 1)
            eff = s["pick_req"] + s["pick_other"] + s["drop"]; inv = s["none_c"] + s["none_e"]
            print(f"{m:16s}{s['tog']:18.3f}{s['pick_req']/n:12.2f}{s['pick_other']/n:9.2f}{s['drop']/n:8.2f}{s['none_c']/n:12.2f}{s['none_e']/n:12.2f}{eff/r:16.2f}{inv/r:16.2f}")
