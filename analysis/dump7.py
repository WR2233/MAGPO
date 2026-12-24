"""動き分析のダンプ(7 タスク × 4 手法 × seed 1〜3)を読む共通部品。make_figs_dump7.py・make_fig_agent_territory.py が使う。
重要: ダンプは episode の終了(衝突)後も環境をリセットせずに進める。各環境の最初の done までを有効なステップとして数える。
衝突 = 最初の done のステップ数が 500 未満。"""
import numpy as np
TASKS7 = [("medium-8ag-q4(2 倍)", "medium-8ag-q4", "results/policy_trace_mv_x2"), ("tiny-4ag", "tiny-4ag", "results/policy_trace_mv"), ("small-4ag-q4", "small-4ag-q4", "results/policy_trace_mv"),
          ("large-4ag-q16", "large-4ag-q16", "results/policy_trace_mv"), ("small-4ag-q2", "small-4ag-q2", "results/policy_trace_mv"), ("small-4ag", "small-4ag", "results/policy_trace_mv"), ("tiny-2ag", "tiny-2ag", "results/policy_trace")]
METHODS = [("magpo_student", "MAGPO(student)", "#d2742c"), ("magpo_guider", "MAGPO(guider)", "#e8b07a"), ("sable", "Sable", "#000000"), ("mappo", "MAPPO", "#999999")]
SEEDS = (1, 2, 3)
ACT = ["NOOP", "前進", "左", "右", "荷の上げ下ろし"]; ACOL = ["#cccccc", "#2a9d8f", "#e9c46a", "#f4a261", "#9b5de5"]
def path(d, task, m, s): return f"{d}/probs_rware_{task}_{m}_s{s}_best.npz"
def load(d, task, m, s):
    z = np.load(path(d, task, m, s), allow_pickle=True); done = z["tr_done"]; T, E = done.shape; sc = z["tr_step_count"]
    first = np.array([np.where(done[:, e])[0][0] if done[:, e].any() else T - 1 for e in range(E)])
    coll = np.array([bool(done[:, e].any() and (sc[first[e], e] + 1) < 500) for e in range(E)])
    valid = np.arange(T)[:, None] <= first[None, :]
    out = dict(a=z["action"], x=z["tr_agent_x"].astype(int), y=z["tr_agent_y"].astype(int), carry=z["tr_agent_carry"].astype(int), rew=z["reward"], first=first, coll=coll, valid=valid,
               shelf0=set(zip(z["tr_shelf_x"][0, 0].astype(int), z["tr_shelf_y"][0, 0].astype(int))), T=T, E=E, A=z["action"].shape[-1], step=int(z["step"]),
               shape=(int(max(z["tr_agent_x"].max(), z["tr_shelf_x"].max())) + 1, int(max(z["tr_agent_y"].max(), z["tr_shelf_y"].max())) + 1))
    return out
def goals_of(d, task):
    z = load(d, task, "sable", 1); x, y, c, r, first = z["x"], z["y"], z["carry"], z["rew"], z["first"]; T, E, A = c.shape; cnt = {}; n = 0
    for e in range(E):
        for t in range(min(first[e], T - 2) + 1):
            if r[t, e] > 0:
                n += 1
                for g in range(A):
                    if c[t, e, g] == 1 and (x[t + 1, e, g] != x[t, e, g] or y[t + 1, e, g] != y[t, e, g]): k = (x[t + 1, e, g], y[t + 1, e, g]); cnt[k] = cnt.get(k, 0) + 1
    return [k for k, v in cnt.items() if v >= 0.15 * n]
