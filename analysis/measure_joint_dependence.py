"""同じ状態で方策から joint action を繰り返しサンプルし、agent 同士の行動の依存(相互情報量 MI)を測る。
- 各ステップ(--every ごと)・各環境で、同じ状態・同じ隠れ状態に対して乱数だけを変え --samples 回、全 agent の行動をサンプルする。
- 全 agent の組 (i, j) について、行動の同時頻度 p(a_i, a_j) から MI = Σ p log(p / (p_i p_j)) を計算する(nats)。
- 基準(shuffle): 各 agent の列を、サンプルの添字で独立に並べ替えて同じ MI を計算する。周辺分布は同じで、依存だけが消える。
  有限サンプルの偏り(約 (A-1)^2/(2S))は、基準にも同じだけ乗るので、MI - 基準 が依存の大きさ。
- 独立な方策(MAPPO・MAGPO の student)では、MI - 基準 ≈ 0 になるはず(確認用)。Sable・guider は自己回帰なので、依存があれば > 0。
軌道は、各手法が自分の方策から1回サンプルした行動で進める(評価と同じ)。
使い方: .venv/bin/python analysis/measure_joint_dependence.py --method sable --env rware --task medium-8ag-q4-s2 --seed 1 --run-root results/train/obs2 --out x.npz
"""
import argparse, os
import jax, jax.numpy as jnp, numpy as np
from eval_fault import ENVS, METHODS, build_act_fn, make_config

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=sorted(METHODS)); ap.add_argument("--env", default="rware", choices=sorted(ENVS))
    ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-root", required=True); ap.add_argument("--ckpt", default="best", choices=["best", "final"])
    ap.add_argument("--samples", type=int, default=100); ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--steps", type=int, default=None); ap.add_argument("--every", type=int, default=5); ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = METHODS[a.method]; config = make_config(m, a.env, a.task, a.episodes)
    ckpt_dir = os.path.abspath(os.path.join(a.run_root, f"{a.env}_{m.train_system}_{a.task}_s{a.seed}", "checkpoints"))
    act_fn, params, state, env, step = build_act_fn(m, config, ckpt_dir, a.ckpt)
    params, state = jax.tree.map(lambda x: x[0], (params, state))
    n_envs = jax.tree.leaves(state)[0].shape[0]; A = int(env.action_dim); N = int(config.system.num_agents)
    key, rk = jax.random.split(jax.random.PRNGKey(a.eval_seed))
    env_state, ts = jax.vmap(env.reset)(jax.random.split(rk, n_envs))

    def mi_pairs(samples):   # samples: (S, envs, N) -> (envs, N, N)
        oh = jax.nn.one_hot(samples, A)                      # (S, E, N, A)
        pij = jnp.einsum("seia,sejb->eijab", oh, oh) / samples.shape[0]
        pi = pij.sum(-1)[:, :, 0] if False else oh.mean(0)   # (E, N, A)
        ind = jnp.einsum("eia,ejb->eijab", pi, pi)
        return jnp.where(pij > 0, pij * jnp.log(jnp.where(pij > 0, pij, 1.0) / jnp.where(ind > 0, ind, 1.0)), 0.0).sum((-1, -2))
    def entropy(samples):
        p = jax.nn.one_hot(samples, A).mean(0); return -jnp.where(p > 0, p * jnp.log(jnp.where(p > 0, p, 1.0)), 0.0).sum(-1)  # (E, N)

    @jax.jit
    def advance(env_state, ts, state, key):
        key, act_key = jax.random.split(key)
        action, state = act_fn(params, ts, act_key, state)
        env_state, ts = jax.vmap(env.step)(env_state, action)
        return env_state, ts, state, key

    @jax.jit
    def measure(ts, state, key):   # 状態・隠れ状態は進めず、乱数だけ変えてサンプルする
        key, sample_key, perm_key = jax.random.split(key, 3)
        samples = jax.lax.map(lambda k: act_fn(params, ts, k, state)[0], jax.random.split(sample_key, a.samples), batch_size=50)  # (S, E, N)
        perms = jnp.argsort(jax.random.uniform(perm_key, (a.samples, N)), axis=0)             # agent ごとに独立な並べ替え
        shuf = jnp.take_along_axis(samples, perms[:, None, :], axis=0)
        return mi_pairs(samples), mi_pairs(shuf), entropy(samples)

    def core_state(st):  # ラッパーの状態を剥がして Jumanji の State にする
        while hasattr(st, "env_state"):
            st = st.env_state
        return st
    MI, MI0, H, T, POS = [], [], [], [], []
    for t in range(a.steps or env.time_limit):
        if t % a.every == 0:
            key, mk = jax.random.split(key)
            mi, mi0, h = jax.device_get(measure(ts, state, mk)); MI.append(mi); MI0.append(mi0); H.append(h); T.append(t)
            ag = core_state(env_state).agents; POS.append(np.stack([np.asarray(ag.position.x), np.asarray(ag.position.y)], -1))  # (E, N, 2)
        env_state, ts, state, key = advance(env_state, ts, state, key)
    MI, MI0, H = np.stack(MI), np.stack(MI0), np.stack(H)     # (T, E, N, N), (T, E, N, N), (T, E, N)
    off = ~np.eye(N, dtype=bool)
    d = (MI - MI0)[..., off].mean(-1); hm = H.mean(-1)        # (T, E): 組の平均 MI - 基準、agent 平均のエントロピー
    print(f"{a.method} {a.task} s{a.seed}: MI {MI[..., off].mean():.4f}  基準 {MI0[..., off].mean():.4f}  差 {d.mean():+.4f} nats  平均エントロピー {hm.mean():.3f}")
    np.savez_compressed(a.out, pair_diff=(MI - MI0).astype(np.float32), pos=np.stack(POS).astype(np.int16), diff=d.astype(np.float32), ent=hm.astype(np.float32), mi=MI[..., off].mean(-1).astype(np.float32), mi_shuffle=MI0[..., off].mean(-1).astype(np.float32),
                        t=np.array(T), method=a.method, task=a.task, seed=a.seed, samples=a.samples)
if __name__ == "__main__":
    main()
