"""1 つの agent の入力だけを変えたとき、各 agent に対応するエンコーダの埋め込み(obs_rep)がどれだけ変わるかを測る(Sable / MAGPO の guider)。
- 各ステップ(--every ごと)・各環境で、agent j の観測だけを「別の環境の同じ時刻の agent j の観測」に差し替える(分布の内側の入力)。
  隠れ状態は本来の履歴のまま、現在の 1 ステップの入力だけを変える。
- 差し替えたあとの agent i の埋め込みとの距離 dz[i, j] = ‖z_i' − z_i‖₂ を、すべての (i, j) について保存する(i = j は自分の入力の効果)。
- 基準: 全 agent の観測を別の環境のものに差し替えたときの変化 dfull[i](これを 1 とした比 dz/dfull で読む)。
- ここで測るのは埋め込みの変化だけ(行動への効きは別の測定)。
- 位置(pos)も保存するので、距離別・見える/見えないの集計ができる。
使い方: .venv/bin/python analysis/measure_embedding_sensitivity.py --method sable --env rware --task tiny-4ag --seed 1 --run-root results/train/fault --out x.npz
"""
import argparse, os
import jax, jax.numpy as jnp, numpy as np
from eval_fault import ENVS, METHODS, build_act_fn, make_config


def enc_rep(model, observation, hstates):
    """get_actions のエンコーダ部分だけ(推論と同じ手順)。agent ごとの埋め込み (E, N, D) を返す。"""
    decayed = jax.tree.map(lambda x: x * model.decay_kappas, hstates)
    _, obs_rep, _ = model.act_encoder_fn(
        encoder=model.encoder, obs=observation.agents_view, decayed_hstate=decayed[0], step_count=observation.step_count
    )
    return obs_rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["sable", "magpo_guider"]); ap.add_argument("--env", default="rware", choices=sorted(ENVS))
    ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-root", required=True); ap.add_argument("--ckpt", default="best", choices=["best", "final"])
    ap.add_argument("--episodes", type=int, default=64); ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--every", type=int, default=10); ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = METHODS[a.method]; config = make_config(m, a.env, a.task, a.episodes)
    ckpt_dir = os.path.abspath(os.path.join(a.run_root, f"{a.env}_{m.train_system}_{a.task}_s{a.seed}", "checkpoints"))
    act_fn, params, state, env, step = build_act_fn(m, config, ckpt_dir, a.ckpt)
    params, state = jax.tree.map(lambda x: x[0], (params, state))
    n_envs = jax.tree.leaves(state)[0].shape[0]; N = int(config.system.num_agents)
    key, rk = jax.random.split(jax.random.PRNGKey(a.eval_seed))
    env_state, ts = jax.vmap(env.reset)(jax.random.split(rk, n_envs))
    apply_fn = act_fn.train_apply   # flax の apply(method を指定して使う)

    def rep(obs_ts, hs):
        return apply_fn(params, obs_ts, hs, method=enc_rep)

    @jax.jit
    def advance(env_state, ts, state, key):
        key, act_key = jax.random.split(key)
        action, state = act_fn(params, ts, act_key, state)
        env_state, ts = jax.vmap(env.step)(env_state, action)
        return env_state, ts, state, key

    @jax.jit
    def measure(ts, state, key):
        obs = ts.observation; hs = state["hidden_state"]
        z = rep(obs, hs)                                                    # (E, N, D)
        perm = jax.random.permutation(key, n_envs)                          # 別の環境の同じ時刻の観測
        other = obs.agents_view[perm]                                       # (E, N, obs_dim)
        dz = []
        for j in range(N):                                                  # agent j の入力だけ差し替える
            v = obs.agents_view.at[:, j].set(other[:, j])
            zj = rep(obs._replace(agents_view=v), hs)
            dz.append(jnp.linalg.norm(zj - z, axis=-1))                     # (E, N): 各 agent i の変化
        dz = jnp.stack(dz, -1)                                              # (E, N_i, N_j)
        zf = rep(obs._replace(agents_view=other), hs)
        dfull = jnp.linalg.norm(zf - z, axis=-1)                            # (E, N)
        return dz, dfull, jnp.linalg.norm(z, axis=-1)

    def core_state(st):
        while hasattr(st, "env_state"):
            st = st.env_state
        return st
    DZ, DF, ZN, POS, T = [], [], [], [], []
    for t in range(a.steps or env.time_limit):
        if t % a.every == 0:
            key, mk = jax.random.split(key)
            dz, df, zn = jax.device_get(measure(ts, state, mk)); DZ.append(dz); DF.append(df); ZN.append(zn); T.append(t)
            ag = core_state(env_state).agents; POS.append(np.stack([np.asarray(ag.position.x), np.asarray(ag.position.y)], -1))
        env_state, ts, state, key = advance(env_state, ts, state, key)
    DZ, DF, ZN = np.stack(DZ), np.stack(DF), np.stack(ZN)                   # (T, E, N, N), (T, E, N), (T, E, N)
    ratio = DZ / np.maximum(DF[..., None], 1e-9)                            # 全差し替えに対する比
    self_r = np.stack([ratio[..., i, i] for i in range(N)], -1).mean(); off = ~np.eye(N, dtype=bool)
    print(f"{a.method} {a.task} s{a.seed}: 自分の入力の効果 {self_r:.3f}  他の agent の入力の効果(平均) {ratio[..., off].mean():.3f}  (全差し替えを 1 とした比)")
    np.savez_compressed(a.out, dz=DZ.astype(np.float32), dfull=DF.astype(np.float32), znorm=ZN.astype(np.float32), pos=np.stack(POS).astype(np.int16),
                        t=np.array(T), method=a.method, task=a.task, seed=a.seed)
if __name__ == "__main__":
    main()
