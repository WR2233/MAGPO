"""最良点の方策の「動き」の量: 行動の割合(NOOP/前進/左/右/荷の上げ下ろし)・実際に位置が変わった割合・荷を持っている割合・return。
入力は results/policy_trace(3×3)・policy_trace_obs2(5×5)・policy_trace_obs3(7×7)の probs_*.npz(最良点で 64 環境 × 500 ステップ)。
重要: ダンプは、エピソードが終わった(衝突した)あとも環境をリセットせずに進める(done が立ち続け、step_count も戻らない)。
そのため、各環境で「最初の done が立つステップまで」だけを有効として数える(終了後のステップは無効。2026-12-24 に修正。それ以前の版は終了後を含んでいた)。
衝突 = 最初の done のステップ数が 500 未満(500 ちょうどは時間切れ)。衝突率 = 衝突した環境 ÷ 環境数(各環境のエピソードは 1 回)。
使い方: .venv/bin/python analysis/measure_movement_best.py"""
import numpy as np
DIRS = {"3×3": ("policy_trace", ""), "5×5": ("policy_trace_obs2", "-s2"), "7×7": ("policy_trace_obs3", "-s3")}
TASK = {"tiny": "tiny-4ag", "medium": "medium-8ag-q4"}
METH = [("magpo_student", "MAGPO"), ("sable", "Sable"), ("mappo", "MAPPO")]
def metrics(f):
    z = np.load(f, allow_pickle=True); a = z["action"]; done = z["tr_done"]; sc = z["tr_step_count"]; T, E = done.shape; A = a.shape[-1]
    first = np.array([np.where(done[:, e])[0][0] if done[:, e].any() else T - 1 for e in range(E)])
    coll = np.array([done[:, e].any() and (sc[first[e], e] + 1) < 500 for e in range(E)])
    valid = np.arange(T)[:, None] <= first[None, :]; V = valid.sum()
    freq = np.array([((a == k) * valid[:, :, None]).sum() / (V * A) for k in range(5)])
    x = z["tr_agent_x"].astype(int); y = z["tr_agent_y"].astype(int)
    mv = (x[1:] != x[:-1]) | (y[1:] != y[:-1]); vm = np.broadcast_to(valid[:-1, :, None], mv.shape); moved = (mv & vm).sum() / vm.sum()
    carry = (z["tr_agent_carry"] * valid[:, :, None]).sum() / (V * A)
    ret = (z["reward"] * valid).sum() / E
    return np.concatenate([freq, [moved, carry, ret, coll.mean(), (first[coll] + 1).mean() if coll.any() else np.nan, V / (T * E)]])
names = ["NOOP", "前進", "左", "右", "荷", "位置変化", "荷を持つ", "return(有効)", "衝突率", "衝突 ep 長", "有効割合"]
if __name__ == "__main__":
    for tk, task in TASK.items():
        for obs, (d, suf) in DIRS.items():
            tname = task + suf
            print(f"\n== {tk} {obs} ({tname})  各 3 seed 平均(有効ステップのみ)")
            print(f"{'':8s}" + "".join(f"{n:>11s}" for n in names))
            for m, lab in METH:
                vs = []
                for s in (1, 2, 3):
                    try: vs.append(metrics(f"results/{d}/probs_rware_{tname}_{m}_s{s}_best.npz"))
                    except FileNotFoundError: pass
                if vs: print(f"{lab:8s}" + "".join(f"{v:11.3f}" for v in np.nanmean(vs, 0)) + f"  (n={len(vs)})")
