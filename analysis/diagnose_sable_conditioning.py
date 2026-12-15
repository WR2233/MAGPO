"""Sable / MAGPO guider が「前の agent の行動」を使っているかを、CoordSum の学習済みモデルで調べる(GPU ノードで実行)。

(1) 照合: 学習中と同じ手順で rollout(推論の関数 get_actions)し、同じ列を学習の順伝播に入れて、行動の対数確率が一致するか。
    一致しなければ、学習と推論で行動の伝わり方が違う(実装の問題)。
(2) 差し替え: ある1ステップの agent 0(または 1)の行動だけを δ ずらし、agent 2 の確率分布がどう動くかを見る。
    帳尻合わせをしているなら E[a2] の傾きは -1、見ていなければ 0。
使い方: .venv/bin/python analysis/diagnose_sable_conditioning.py --method sable --task 3x30-50 --seed 1 --run-root results/train/fault
"""
import argparse
import os

import jax
import jax.numpy as jnp
import numpy as np

from eval_fault import METHODS, build_act_fn, make_config
from mava.utils import make_env as environments


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["sable", "magpo_guider"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--run-root", default="results/train/fault")
    ap.add_argument("--ckpt", default="best", choices=["best", "final"])
    a = ap.parse_args()

    m = METHODS[a.method]
    config = make_config(m, "coordsum", a.task, 320)
    ckpt_dir = os.path.abspath(os.path.join(a.run_root, f"coordsum_{m.train_system}_{a.task}_s{a.seed}", "checkpoints"))
    if not os.path.isdir(os.path.join(ckpt_dir, m.model_name, "ckpt")):
        raise SystemExit(f"チェックポイントが無い: {ckpt_dir}")
    act_fn, params, state, _, _ = build_act_fn(m, config, ckpt_dir, a.ckpt)
    params, state = jax.tree.map(lambda x: x[0], (params, state))
    env, _ = environments.make(config=config)  # 学習用(エピソード終了で自動リセット)
    n_envs = jax.tree.leaves(state)[0].shape[0]
    n_agents, n_act = int(env.num_agents), int(env.action_dim)
    T = int(config.system.rollout_length)
    chunk = config.network.memory_config.chunk_size
    print(f"== {a.method} {a.task}: envs={n_envs} rollout_length={T} chunk_size={chunk}")
    assert chunk == T * n_agents, "学習の順伝播は chunk の長さの列を前提にする"

    get_actions = jax.jit(act_fn.get_actions)
    train_apply = jax.jit(act_fn.train_apply)
    step = jax.jit(jax.vmap(env.step))
    key = jax.random.PRNGKey(0)
    key, rk = jax.random.split(key)
    env_state, ts = jax.vmap(env.reset)(jax.random.split(rk, n_envs))
    hs = state["hidden_state"]
    seq = lambda xs: jax.tree.map(lambda *x: jnp.stack(x, 1).reshape((n_envs, T * n_agents) + x[0].shape[2:]), *xs)

    slopes = {0: [], 1: []}
    tv_random, hit_orig, hit_swap = [], [], []
    for c in range(3):  # 2 本目以降は、持ち越した隠れ状態から始まる
        prev_hs = hs
        obs_l, act_l, logp_l, done_l = [], [], [], []
        for _ in range(T):
            key, k = jax.random.split(key)
            action, logp, _, hs = get_actions(params, ts.observation, hs, k)
            prev_done = jnp.repeat(ts.last()[:, None], n_agents, 1)
            obs_l.append(ts.observation); act_l.append(action); logp_l.append(logp); done_l.append(prev_done)
            env_state, ts = step(env_state, action)
            hs = jax.tree.map(lambda h: jnp.where(ts.last().reshape((-1,) + (1,) * (h.ndim - 1)), 0, h), hs)
        obs, act, logp, done = seq(obs_l), seq(act_l), seq(logp_l), seq(done_l)

        _, logp_train, _, _ = train_apply(params, obs, act, prev_hs, done, key)
        diff = np.abs(np.asarray(logp_train - logp)).reshape(n_envs, T, n_agents)
        pdiff = np.abs(np.exp(np.asarray(logp_train)) - np.exp(np.asarray(logp))).reshape(n_envs, T, n_agents)
        print(f"[照合] chunk {c}: 確率の差 平均 {pdiff.mean():.2e} 最大 {pdiff.max():.3f} / agent別平均 {pdiff.mean((0, 1)).round(5)}"
              f" / 対数確率の差の中央値 {np.median(diff):.2e}")

        target = np.asarray(obs.agents_view[:, :, -1]).reshape(n_envs, T, n_agents)[:, :, 0]
        for t in sorted({3, T // 3, 2 * T // 3, T - 1}):
            base = t * n_agents
            a_now = np.asarray(act[:, base:base + n_agents])

            def p_a2(new_a0, new_a1):
                mod = act.at[:, base].set(new_a0).at[:, base + 1].set(new_a1)
                _, _, _, dist = train_apply(params, obs, mod, prev_hs, done, key)
                return np.asarray(jax.nn.softmax(dist.logits[:, base + 2], -1))

            p0 = p_a2(a_now[:, 0], a_now[:, 1])
            e0 = p0 @ np.arange(n_act)
            for who in (0, 1):
                for d in (-3, -1, 1, 3):
                    new = a_now.copy()
                    new[:, who] = np.clip(new[:, who] + d, 0, n_act - 1)
                    real_d = new[:, who] - a_now[:, who]
                    e = p_a2(new[:, 0], new[:, 1]) @ np.arange(n_act)
                    ok = real_d != 0
                    slopes[who].append((e - e0)[ok] / real_d[ok])
                    need = target[:, t] - new[:, 0] - new[:, 1]
                    feas = ok & (need >= 0) & (need < n_act)
                    p = p_a2(new[:, 0], new[:, 1])
                    hit_swap.append(p[feas, need[feas]])
            need = target[:, t] - a_now[:, 0] - a_now[:, 1]
            feas = (need >= 0) & (need < n_act)
            hit_orig.append(p0[feas, need[feas]])
            rnd = np.random.default_rng(t).integers(0, n_act, (n_envs, 2))
            tv_random.append(0.5 * np.abs(p_a2(rnd[:, 0], rnd[:, 1]) - p0).sum(-1))

    for who in (0, 1):
        s = np.concatenate(slopes[who])
        print(f"[差し替え] agent {who} をずらしたときの E[a2] の傾き(帳尻合わせなら -1): 平均 {s.mean():+.3f} 中央値 {np.median(s):+.3f}")
    print(f"[差し替え] agent 0,1 を乱数に置き換えたときの a2 の分布の変化(全変動距離 0〜1): 平均 {np.concatenate(tv_random).mean():.3f}")
    print(f"[差し替え] a2 が帳尻の値を出す確率: 差し替え前 {np.concatenate(hit_orig).mean():.3f} / 差し替え後 {np.concatenate(hit_swap).mean():.3f}")


if __name__ == "__main__":
    main()
