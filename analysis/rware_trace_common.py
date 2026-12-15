"""RWARE の状態つきダンプ(--trace)を読む共通部品: 分類(目標に近づく動きか)と、観測の範囲(自分 / 他 agent)の判定。"""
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

def categories(d, task):
    H, W, GOALS = geometry(task)
    P = d["probs"]; ar, ac, dr_ = d["tr_agent_x"].astype(int), d["tr_agent_y"].astype(int), d["tr_agent_dir"].astype(int); carry = d["tr_agent_carry"].astype(int)
    sx, sy, sr = d["tr_shelf_x"].astype(int), d["tr_shelf_y"].astype(int), d["tr_shelf_req"].astype(bool)
    dg = np.abs(ar[..., None] - GOALS[:, 0]) + np.abs(ac[..., None] - GOALS[:, 1]); ig = dg.argmin(-1)
    dsh = np.abs(ar[..., None] - sx[:, :, None, :]) + np.abs(ac[..., None] - sy[:, :, None, :]); dsh = np.where(sr[:, :, None, :], dsh, 999); isb = dsh.argmin(-1)
    tr_s = np.take_along_axis(np.broadcast_to(sx[:, :, None, :], dsh.shape), isb[..., None], -1)[..., 0]; tc_s = np.take_along_axis(np.broadcast_to(sy[:, :, None, :], dsh.shape), isb[..., None], -1)[..., 0]
    tr = np.where(carry == 1, GOALS[ig, 0], tr_s); tc = np.where(carry == 1, GOALS[ig, 1], tc_s)
    dist = np.abs(ar - tr) + np.abs(ac - tc)
    good = np.stack([tr < ar, tc > ac, tr > ar, tc < ac], -1)                                        # (T,E,N,4) 近づく向き
    def isgood(dirs): return np.take_along_axis(good, dirs[..., None], -1)[..., 0]
    nr_ = np.clip(ar + DR[dr_], 0, H - 1); nc_ = np.clip(ac + DC[dr_], 0, W - 1); appr = (np.abs(nr_ - tr) + np.abs(nc_ - tc)) < dist
    cur = isgood(dr_); out = []
    for a_, sgn in ((2, -1), (3, 1)):
        nd = (dr_ + sgn) % 4; ng = isgood(nd); out.append((ng & ~cur, ~ng & cur, ~((ng & ~cur) | (~ng & cur))))
    C = np.zeros(P.shape[:-1] + (7,))
    C[..., 0] = P[..., 1] * appr; C[..., 1] = P[..., 1] * ~appr
    C[..., 2] = P[..., 2] * out[0][0] + P[..., 3] * out[1][0]; C[..., 3] = P[..., 2] * out[0][1] + P[..., 3] * out[1][1]; C[..., 4] = P[..., 2] * out[0][2] + P[..., 3] * out[1][2]
    C[..., 5] = P[..., 4]; C[..., 6] = P[..., 0]
    return C, dist, carry


def visibility(d):
    """各 (時刻, 環境, agent) について、要求された棚が 自分の 3×3 の観測に入るか / 他の agent の 3×3 の観測に入るか を返す。"""
    ar, ac = d["tr_agent_x"].astype(int), d["tr_agent_y"].astype(int); sx, sy, sr = d["tr_shelf_x"].astype(int), d["tr_shelf_y"].astype(int), d["tr_shelf_req"].astype(bool)
    cheb = np.maximum(np.abs(ar[..., None] - sx[:, :, None, :]), np.abs(ac[..., None] - sy[:, :, None, :]))     # (T,E,N,S)
    sees = ((cheb <= 1) & sr[:, :, None, :]).any(-1)                                                          # (T,E,N) その agent が要求棚を見ているか
    N = sees.shape[-1]; others = np.stack([np.delete(sees, i, axis=-1).any(-1) for i in range(N)], -1) if N > 1 else np.zeros_like(sees)
    return sees, others
