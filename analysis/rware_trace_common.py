"""RWARE の状態つきダンプ(--trace)を読む共通部品: 分類(目標に近づく動きか)と、観測の範囲(自分 / 他 agent)の判定。"""
import re
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
ROWS = {"tiny": 1, "small": 2, "medium": 2, "large": 3}; COLS = {"tiny": 3, "small": 3, "medium": 5, "large": 5}
BINS = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 99)]; BL = ["0", "1", "2", "3-4", "5-8", "9-16", "17+"]
CATS = ["接近する前進", "離れる前進\n(動けない前進も)", "向きを合わせる回転", "向きを外す回転", "向きが変わらない回転", "荷の積み降ろし", "noop"]
DR, DC = np.array([-1, 0, 1, 0]), np.array([0, 1, 0, -1])
CM = LinearSegmentedColormap.from_list("b", ["#ffffff", "#9dc8f7", "#338ced", "#0e3d7e"])
METHODS = [("magpo_student", "MAGPO student"), ("magpo_guider", "MAGPO guider"), ("sable", "Sable"), ("mappo", "MAPPO")]

def geometry(task):
    size = task.split("-")[0]; H = 9 * ROWS[size] + 2; W = 3 * COLS[size] + 1; return H, W, np.array([[H - 1, W // 2 - 1], [H - 1, W // 2]])

def requested(d):
    """要求された棚だけを (T, E, Q) に詰めて返す(Q = 要求数)。carried は、荷として運ばれている棚(持っている agent の位置にある棚)。"""
    sx, sy, sr = d["tr_shelf_x"].astype(int), d["tr_shelf_y"].astype(int), d["tr_shelf_req"].astype(bool)
    Q = int(sr.sum(-1).max()); idx = np.argsort(~sr, axis=-1, kind="stable")[..., :Q]
    rx, ry = np.take_along_axis(sx, idx, -1), np.take_along_axis(sy, idx, -1)
    ar, ac, carry = d["tr_agent_x"].astype(int), d["tr_agent_y"].astype(int), d["tr_agent_carry"].astype(int)
    carried = ((ar[..., None] == rx[:, :, None, :]) & (ac[..., None] == ry[:, :, None, :]) & (carry[..., None] == 1)).any(2)      # (T,E,Q)
    return rx, ry, carried

def assign(dsh, carry):
    """荷を持っていない agent に、要求棚を貪欲に 1 つずつ割り当てる(距離の小さい組から確定)。割り当てが無ければ -1。dsh は (T,E,N,Q)、使えない棚は 999 以上。"""
    T, E, N, Q = dsh.shape; D = np.where(carry[..., None] == 1, 1000, dsh).reshape(-1, N, Q); res = np.full((D.shape[0], N), -1)
    for k in range(D.shape[0]):
        m = D[k].copy()
        for _ in range(min(N, Q)):
            i, j = np.unravel_index(m.argmin(), m.shape)
            if m[i, j] >= 999: break
            res[k, i] = j; m[i, :] = 1000; m[:, j] = 1000
    return res.reshape(T, E, N)

def categories(d, task, mode="nearest", return_target=False):
    """行動確率を 7 分類に足し合わせる。mode: nearest = 最寄りの要求棚 / assigned = agent ごとに割り当てた要求棚 / any = どれか 1 つの要求棚に近づけば接近。
    荷を持っている agent の目標は、どの mode でも最寄りの荷降ろし場。戻り値は (C, dist, carry)。dist は最寄りの目標(any も最寄り)までの距離。"""
    H, W, GOALS = geometry(task)
    P = d["probs"]; ar, ac, dr_ = d["tr_agent_x"].astype(int), d["tr_agent_y"].astype(int), d["tr_agent_dir"].astype(int); carry = d["tr_agent_carry"].astype(int)
    rx, ry, carried = requested(d)
    dg = np.abs(ar[..., None] - GOALS[:, 0]) + np.abs(ac[..., None] - GOALS[:, 1]); ig = dg.argmin(-1); gr, gc = GOALS[ig, 0], GOALS[ig, 1]
    dsh = np.abs(ar[..., None] - rx[:, :, None, :]) + np.abs(ac[..., None] - ry[:, :, None, :]); avail = ~carried[:, :, None, :] & np.ones_like(dsh, bool)
    dsh = np.where(avail, dsh, 999); near = dsh.argmin(-1); dn = dsh.min(-1)
    sel = near
    if mode == "assigned":
        asg = assign(dsh, carry); sel = np.where(asg >= 0, asg, near)
    tr_s = np.take_along_axis(np.broadcast_to(rx[:, :, None, :], dsh.shape), sel[..., None], -1)[..., 0]; tc_s = np.take_along_axis(np.broadcast_to(ry[:, :, None, :], dsh.shape), sel[..., None], -1)[..., 0]
    tr = np.where(carry == 1, gr, tr_s); tc = np.where(carry == 1, gc, tc_s)
    dist = np.where(carry == 1, np.abs(ar - gr) + np.abs(ac - gc), dn)
    nr_ = np.clip(ar + DR[dr_], 0, H - 1); nc_ = np.clip(ac + DC[dr_], 0, W - 1)
    if mode == "any":
        ok = avail & (dsh < 999)
        good = np.stack([((rx[:, :, None, :] < ar[..., None]) & ok).any(-1), ((ry[:, :, None, :] > ac[..., None]) & ok).any(-1),
                         ((rx[:, :, None, :] > ar[..., None]) & ok).any(-1), ((ry[:, :, None, :] < ac[..., None]) & ok).any(-1)], -1)
        appr = ((np.abs(nr_[..., None] - rx[:, :, None, :]) + np.abs(nc_[..., None] - ry[:, :, None, :]) < dsh) & ok).any(-1)
        gG = np.stack([gr < ar, gc > ac, gr > ar, gc < ac], -1); good = np.where(carry[..., None] == 1, gG, good)
        appr = np.where(carry == 1, (np.abs(nr_ - gr) + np.abs(nc_ - gc)) < dist, appr)
    else:
        good = np.stack([tr < ar, tc > ac, tr > ar, tc < ac], -1)
        appr = (np.abs(nr_ - tr) + np.abs(nc_ - tc)) < (np.abs(ar - tr) + np.abs(ac - tc))
    def isgood(dirs): return np.take_along_axis(good, dirs[..., None], -1)[..., 0]
    cur = isgood(dr_); out = []
    for a_, sgn in ((2, -1), (3, 1)):
        nd = (dr_ + sgn) % 4; ng = isgood(nd); out.append((ng & ~cur, ~ng & cur, ~((ng & ~cur) | (~ng & cur))))
    C = np.zeros(P.shape[:-1] + (7,))
    C[..., 0] = P[..., 1] * appr; C[..., 1] = P[..., 1] * ~appr
    C[..., 2] = P[..., 2] * out[0][0] + P[..., 3] * out[1][0]; C[..., 3] = P[..., 2] * out[0][1] + P[..., 3] * out[1][1]; C[..., 4] = P[..., 2] * out[0][2] + P[..., 3] * out[1][2]
    C[..., 5] = P[..., 4]; C[..., 6] = P[..., 0]
    if return_target: return C, dist, carry, tr, tc
    return C, dist, carry


def sensor_range(task):
    """タスク名の末尾 -s2 / -s3 から観測範囲(半径)を返す。無ければ 1(3×3)。"""
    m = re.search(r"-s(\d)$", task); return int(m.group(1)) if m else 1


def visibility(d, rng=1):
    """各 (時刻, 環境, agent) について、要求された棚が 自分の 観測範囲(半径 rng。3×3 なら 1)に入るか / 他の agent の観測範囲に入るか を返す。"""
    ar, ac = d["tr_agent_x"].astype(int), d["tr_agent_y"].astype(int); sx, sy, sr = d["tr_shelf_x"].astype(int), d["tr_shelf_y"].astype(int), d["tr_shelf_req"].astype(bool)
    cheb = np.maximum(np.abs(ar[..., None] - sx[:, :, None, :]), np.abs(ac[..., None] - sy[:, :, None, :]))     # (T,E,N,S)
    sees = ((cheb <= rng) & sr[:, :, None, :]).any(-1)                                                          # (T,E,N) その agent が要求棚を見ているか
    N = sees.shape[-1]; others = np.stack([np.delete(sees, i, axis=-1).any(-1) for i in range(N)], -1) if N > 1 else np.zeros_like(sees)
    return sees, others
