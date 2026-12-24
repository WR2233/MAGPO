"""CTDS 的な要素分解の実験用(rec_ctds.py = 論文実装の CTDS とは別物)。MAGPO の損失の各要素を切り替えられる版。
既定の設定では rec_magpo_prefix.py(採用している旧版 MAGPO)と同じ動作。論文実装の CTDS は rec_ctds.py。

切り替え(すべて `+system.<名前>=値` で渡す。渡さなければ既定 = MAGPO):
  guider_coupling (既定 True): True なら guider が student に縛られる(二重クリップ clip_gpo と、マスク付き KL)。
                               False なら guider は縛られず普通の PPO(= Sable と同じ)。CTDS(rec_ctds.py)と同じ guider。
  alpha (既定は params.csv の値): student の PPO(強化学習)の項の重み。0 で student は報酬を使わない。
  learner_extra_updates (既定 0): データ取得の直後・通常の更新の前に、student だけを KL で追加更新する回数 K(1 回 = 全 minibatch を 1 周)。通常の更新の guider の束縛は、追いついた student が基準。0 で元と同じ。
  kl_coef (既定 1.0): student の KL(guider‖student)の項の重み。0 で student は guider を真似ない。

設定の例:
  MAGPO(従来)        : 何も渡さない
  CTDS 相当(論文実装 rec_ctds.py と同じ損失): +system.guider_coupling=False system.alpha=0  (student は KL だけ)
  MAPPO 相当(guider のデータで PPO のみ): +system.guider_coupling=False +system.kl_coef=0  (student は PPO だけ。guider は Sable)
"""
# Copyright 2022 InstaDeep Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import copy
import time
from functools import partial
from typing import Any, Tuple

import chex
import flax
import hydra
import jax
import numpy as np
import jax.lax as lax
import jax.numpy as jnp
import optax
import tensorflow_probability.substrates.jax.distributions as tfd
from colorama import Fore, Style
from flax.core.frozen_dict import FrozenDict as Param
from jax import tree
from omegaconf import DictConfig, OmegaConf

from mava.evaluator import get_eval_fn, get_num_eval_envs, make_rec_eval_act_fn
from mava.networks import RecurrentActor as Actor
from mava.networks import SableNetwork, ScannedRNN
from mava.networks.distributions import IdentityTransformation
from mava.networks.utils.sable import get_init_hidden_state
from mava.systems.gpo.types import (
    ActorApply,
    HiddenStates,
    LearnerApply,
    OptStates,
    Params,
    SableApply,
    SableHiddenStates,
)
from mava.systems.gpo.types import GPOLearnerState as LearnerState
from mava.systems.gpo.types import GPOTransition as Transition
from mava.types import ExperimentOutput, LearnerFn, MarlEnv, Metrics
from mava.utils import make_env as environments
from mava.utils.checkpointing import Checkpointer, PartialBestCheckpointers
from mava.utils.config import check_total_timesteps
from mava.utils.jax_utils import concat_time_and_agents, unreplicate_batch_dim, unreplicate_n_dims
from mava.utils.logger import LogEvent, MavaLogger
from mava.utils.multistep import calculate_gae
from mava.utils.network_utils import get_action_head
from mava.utils.training import make_learning_rate
from mava.wrappers.episode_metrics import get_final_step_metrics


def forward_reshape(
    batch_tree: Any,  # PyTree of arrays
    num_agents: int,
) -> Any:
    def reshape(x: chex.Array) -> chex.Array:
        """
        Convert (N, T*A, ...) → (T, N, A, ...)
        """
        n, ta, *rest = x.shape
        assert ta % num_agents == 0, "Second dim must be divisible by num_agents"
        t = ta // num_agents
        x = x.reshape(n, t, num_agents, *rest)  # (N, T, A, ...)
        x = jnp.transpose(x, (1, 0, 2, *range(3, x.ndim)))  # (T, N, A, ...)
        return x

    return tree.map(reshape, batch_tree)


def backward_reshape(batch_tree: Any) -> Any:
    def reshape(x: chex.Array) -> chex.Array:
        """
        Convert (T, N, A, ...) → (N, T*A, ...)
        """
        t, n, a, *rest = x.shape
        x = jnp.transpose(x, (1, 0, 2, *range(3, x.ndim)))  # (N, T, A, ...)
        x = x.reshape(n, t * a, *rest)  # (N, T*A, ...)
        return x

    return tree.map(reshape, batch_tree)


def get_learner_fn(
    env: MarlEnv,
    apply_fns: Tuple[ActorApply, SableApply, LearnerApply],
    update_fn: Tuple[optax.TransformUpdateFn, optax.TransformUpdateFn],
    config: DictConfig,
) -> LearnerFn[LearnerState]:
    """Get the learner function."""

    # Get apply functions for executing and training the network.
    sable_action_select_fn, sable_apply_fn, actor_apply_fn = apply_fns
    sable_update_fn, actor_update_fn = update_fn
    num_envs = config.arch.num_envs
    alpha = config.system.alpha
    n_agents = env.num_agents

    def _update_step(learner_state: LearnerState, _: Any) -> Tuple[LearnerState, Tuple]:
        """A single update of the network.

        This function steps the environment and records the trajectory batch for
        training. It then calculates advantages and targets based on the recorded
        trajectory and updates the actor and critic networks based on the calculated
        losses.

        Args:
        ----
            learner_state (NamedTuple):
                - params (FrozenDict): The current model parameters.
                - opt_states (OptState): The current optimizer states.
                - key (PRNGKey): The random number generator state.
                - env_state (State): The environment state.
                - last_timestep (TimeStep): The last timestep in the current trajectory.
                - hstates (HiddenStates): The hidden state of the network.
            _ (Any): The current metrics info.
        """

        def _env_step(
            learner_state: LearnerState, _: Any
        ) -> Tuple[LearnerState, Tuple[Transition, Metrics]]:
            """Step the environment."""
            params, opt_states, key, env_state, last_timestep, last_done, last_hstates = (
                learner_state
            )

            # Select action
            key, policy_key = jax.random.split(key)

            # Apply the actor network to get the action, log_prob, value and updated hstates.
            last_obs = last_timestep.observation
            action, log_prob, value, sable_hstates = sable_action_select_fn(  # type: ignore
                params.guider_params,
                last_obs,
                last_hstates.sable_hidden_state,
                policy_key,
            )

            # Step environment
            env_state, timestep = jax.vmap(env.step, in_axes=(0, 0))(env_state, action)

            # Reset hidden state if done.
            done = timestep.last()
            done = jnp.expand_dims(done, (1, 2, 3, 4))
            sable_hstates = tree.map(
                lambda hs: jnp.where(done, jnp.zeros_like(hs), hs), sable_hstates
            )

            curr_done = done.repeat(env.num_agents).reshape(config.arch.num_envs, -1)
            prev_done = last_timestep.last().repeat(env.num_agents).reshape(num_envs, -1)
            transition = Transition(
                prev_done,
                action,
                value,
                timestep.reward,
                log_prob,
                last_timestep.observation,
                last_hstates,
            )
            hstates = HiddenStates(sable_hstates, last_hstates.policy_hidden_state)
            learner_state = LearnerState(
                params, opt_states, key, env_state, timestep, curr_done, hstates
            )
            metrics = timestep.extras["episode_metrics"] | timestep.extras["env_metrics"]
            # 衝突で終わったか(RWARE の衝突回数の記録用)。Jumanji の RWARE は衝突も時間切れも discount=0 で終わるので、
            # discount では区別できない。エピソード長が time_limit 未満なら衝突とみなす(ちょうど最終ステップでの衝突は時間切れ扱いになる)
            metrics = metrics | {
                "collided": metrics["is_terminal_step"] & (metrics["episode_length"] < env.time_limit)
            }
            return learner_state, (transition, metrics)

        # Copy old hidden states: to be used in the training loop
        prev_sable_hstates = tree.map(
            lambda x: jnp.copy(x), learner_state.hstates.sable_hidden_state
        )

        # Step environment for rollout length
        learner_state, (traj_batch, episode_metrics) = jax.lax.scan(
            _env_step, learner_state, length=config.system.rollout_length
        )
        # Calculate advantage
        params, opt_states, key, env_state, last_timestep, last_done, updated_hstates = (
            learner_state
        )
        key, last_val_key = jax.random.split(key)
        _, _, last_val, _ = sable_action_select_fn(  # type: ignore
            params.guider_params,
            last_timestep.observation,
            updated_hstates.sable_hidden_state,
            last_val_key,
        )

        advantages, targets = calculate_gae(
            traj_batch, last_val, last_done, config.system.gamma, config.system.gae_lambda
        )

        # student だけの追加更新(system.learner_extra_updates = K。既定 0 で何もしない=元の MAGPO と同じ)。
        # データを集めた直後、通常の更新(guider と student の同時更新)の前に、集めた guider のデータの上で、
        # guider を固定して KL(guider‖student) だけで student を K 回(1 回 = 全 minibatch を 1 周)更新する。RL の補助損失(alpha の項)は入れない。
        # 続く通常の更新での guider の束縛(二重クリップ・マスク付き KL)は、この追加更新で追いついた student を基準に計算される。
        extra_info: dict = {}
        extra_updates = int(config.system.get("learner_extra_updates", 0))
        if extra_updates > 0:

            def _extra_minibatch(train_state: Tuple, batch_info: Tuple) -> Tuple:
                params, opt_states, key = train_state
                tb, _adv, _tgt, prev_hs = batch_info
                key, sable_key = jax.random.split(key)
                _, _, _, guider_policy = sable_apply_fn(  # type: ignore
                    params.guider_params, tb.obs, tb.action, prev_hs, tb.done, sable_key
                )

                def _kl_fn(actor_params: Param) -> chex.Array:
                    obs, done, hidden = forward_reshape(
                        (tb.obs, tb.done, tb.hstates.policy_hidden_state), n_agents
                    )
                    _, actor_policy = actor_apply_fn(actor_params, hidden[0], (obs, done))
                    actor_policy = backward_reshape(actor_policy)
                    if isinstance(actor_policy, IdentityTransformation):
                        return tfd.kl_divergence(
                            lax.stop_gradient(guider_policy), actor_policy.distribution
                        ).mean()
                    return tfd.kl_divergence(lax.stop_gradient(guider_policy), actor_policy).mean()

                kl, grads = jax.value_and_grad(_kl_fn)(params.actor_params)
                grads, kl = jax.lax.pmean((grads, kl), axis_name="batch")
                grads, kl = jax.lax.pmean((grads, kl), axis_name="device")
                updates, new_actor_opt = actor_update_fn(grads, opt_states.actor_opt_state)
                new_actor = optax.apply_updates(params.actor_params, updates)
                return (
                    Params(params.guider_params, new_actor),
                    OptStates(opt_states.guider_opt_state, new_actor_opt),
                    key,
                ), kl

            def _extra_epoch(carry: Tuple, _: Any) -> Tuple:
                params, opt_states, key = carry
                key, batch_key, agent_key, loop_key = jax.random.split(key, 4)
                perm = jax.random.permutation(batch_key, config.arch.num_envs)
                batch = tree.map(lambda x: jnp.take(x, perm, axis=1), (traj_batch, advantages, targets))
                prev_hs = tree.map(lambda x: jnp.take(x, perm, axis=0), prev_sable_hstates)
                if config.system.get("shuffle_agents", True):
                    a_perm = jax.random.permutation(agent_key, config.system.num_agents)
                    batch = tree.map(lambda x: jnp.take(x, a_perm, axis=2), batch)
                batch = tree.map(concat_time_and_agents, batch)
                mbs = tree.map(
                    lambda x: jnp.reshape(x, (config.system.num_minibatches, -1, *x.shape[1:])), batch
                )
                prev_hs_mb = tree.map(
                    lambda x: jnp.reshape(x, (config.system.num_minibatches, -1, *x.shape[1:])), prev_hs
                )
                (params, opt_states, _), kls = jax.lax.scan(
                    _extra_minibatch, (params, opt_states, loop_key), (*mbs, prev_hs_mb)
                )
                return (params, opt_states, key), kls

            (params, opt_states, key), extra_kls = jax.lax.scan(
                _extra_epoch, (params, opt_states, key), None, extra_updates
            )
            # 追加更新の最初と最後の KL(guider‖student)(下がっていれば追加更新が効いている)
            extra_info = {"extra_kl_first": extra_kls[0].mean(), "extra_kl_last": extra_kls[-1].mean()}


        def _update_epoch(update_state: Tuple, _: Any) -> Tuple:
            """Update the network for a single epoch."""

            def _update_minibatch(train_state: Tuple, batch_info: Tuple) -> Tuple:
                """Update the network for a single minibatch."""
                params, opt_states, key = train_state
                traj_batch, advantages, targets, prev_hstates = batch_info

                def _guider_loss_fn(
                    guider_params: Param,
                    actor_params: Param,
                    traj_batch: Transition,
                    gae: chex.Array,
                    value_targets: chex.Array,
                    prev_hstates: SableHiddenStates,
                    rng_key: chex.PRNGKey,
                ) -> Tuple:
                    """Calculate Sable loss."""
                    # Rerun network
                    value, guider_log_prob, guider_entropy, guider_policy = sable_apply_fn(  # type: ignore
                        guider_params,
                        traj_batch.obs,
                        traj_batch.action,
                        prev_hstates,
                        traj_batch.done,
                        rng_key,
                    )

                    # Reshape inputs
                    obs, done, hidden = forward_reshape(
                        (traj_batch.obs, traj_batch.done, traj_batch.hstates.policy_hidden_state),
                        n_agents,
                    )
                    obs_and_done = (obs, done)
                    _, actor_policy = actor_apply_fn(actor_params, hidden[0], obs_and_done)
                    # Reshape the policy distribution (not just the logits)
                    actor_policy = backward_reshape(actor_policy)
                    # Calculate kl loss
                    # Use .distribution since tfd.kl_divergence can't handle IdentityTransformation
                    if isinstance(actor_policy, IdentityTransformation):
                        kl_loss = tfd.kl_divergence(
                            guider_policy, lax.stop_gradient(actor_policy.distribution)
                        )
                    else:
                        kl_loss = tfd.kl_divergence(guider_policy, lax.stop_gradient(actor_policy))
                    actor_log_prob = actor_policy.log_prob(traj_batch.action)

                    ratio = jnp.exp(guider_log_prob - traj_batch.log_prob)
                    if config.system.get("guider_coupling", True):
                        # Double clip function
                        clipped_ratio = jnp.exp(
                            jnp.clip(
                                guider_log_prob - actor_log_prob,
                                jnp.log(1 / config.system.clip_gpo),
                                jnp.log(config.system.clip_gpo),
                            )
                            + actor_log_prob
                            - traj_batch.log_prob
                        )
                        # Mask the kl loss
                        mask = jnp.select(
                            [
                                guider_log_prob - actor_log_prob < jnp.log(1 / config.system.clip_gpo),
                                guider_log_prob - actor_log_prob > jnp.log(config.system.clip_gpo),
                            ],
                            [1, 1],
                            0,
                        )
                        kl_loss = (kl_loss * mask).mean()
                    else:
                        # guider は student に縛られない(CTDS と同じ。普通の PPO)
                        clipped_ratio = ratio
                        kl_loss = jnp.zeros(())
                    # Nomalise advantage at minibatch level
                    gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                    guider_loss1 = ratio * gae
                    guider_loss2 = (
                        jnp.clip(
                            clipped_ratio,
                            1.0 - config.system.clip_eps,
                            1.0 + config.system.clip_eps,
                        )
                        * gae
                    )
                    guider_loss = -jnp.minimum(guider_loss1, guider_loss2)
                    guider_loss = guider_loss.mean()
                    guider_entropy = guider_entropy.mean()

                    # Clipped MSE loss
                    value_pred_clipped = traj_batch.value + (value - traj_batch.value).clip(
                        -config.system.clip_eps, config.system.clip_eps
                    )
                    value_losses = jnp.square(value - value_targets)
                    value_losses_clipped = jnp.square(value_pred_clipped - value_targets)
                    value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()

                    total_loss = (
                        guider_loss
                        + kl_loss
                        - config.system.ent_coef * guider_entropy
                        + config.system.vf_coef * value_loss
                    )
                    return total_loss, (guider_loss, guider_entropy, value_loss, kl_loss)

                def _actor_loss_fn(
                    actor_params: Param,
                    guider_params: Param,
                    traj_batch: Transition,
                    gae: chex.Array,
                    rng_key: chex.PRNGKey,
                ) -> Tuple:
                    """Calculate Sable loss."""
                    # Rerun network
                    _, _, _, guider_policy = sable_apply_fn(  # type: ignore
                        guider_params,
                        traj_batch.obs,
                        traj_batch.action,
                        prev_hstates,
                        traj_batch.done,
                        rng_key,
                    )
                    # Reshape inputs
                    obs, done, hidden = forward_reshape(
                        (traj_batch.obs, traj_batch.done, traj_batch.hstates.policy_hidden_state),
                        n_agents,
                    )
                    obs_and_done = (obs, done)

                    _, actor_policy = actor_apply_fn(actor_params, hidden[0], obs_and_done)
                    # Reshape the policy distribution (not just the logits)
                    actor_policy = backward_reshape(actor_policy)
                    actor_log_prob = actor_policy.log_prob(traj_batch.action)

                    # Calculate kl loss
                    # Use .distribution since tfd.kl_divergence can't handle IdentityTransformation
                    if isinstance(actor_policy, IdentityTransformation):
                        kl_loss = tfd.kl_divergence(
                            lax.stop_gradient(guider_policy), actor_policy.distribution
                        ).mean()
                    else:
                        kl_loss = tfd.kl_divergence(
                            lax.stop_gradient(guider_policy), actor_policy
                        ).mean()

                    # Calculate actor loss
                    ratio = jnp.exp(actor_log_prob - traj_batch.log_prob)
                    # Nomalise advantage at minibatch level
                    gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                    actor_loss1 = ratio * gae
                    actor_loss2 = (
                        jnp.clip(
                            ratio,
                            1.0 - config.system.clip_eps,
                            1.0 + config.system.clip_eps,
                        )
                        * gae
                    )
                    actor_loss = -jnp.minimum(actor_loss1, actor_loss2)
                    actor_loss = actor_loss.mean()

                    total_loss = actor_loss * alpha + config.system.get("kl_coef", 1.0) * kl_loss
                    return total_loss, (actor_loss, kl_loss)

                # Calculate loss
                key, entropy_key = jax.random.split(key)
                guider_grad_fn = jax.value_and_grad(_guider_loss_fn, has_aux=True)
                actor_grad_fn = jax.value_and_grad(_actor_loss_fn, has_aux=True)
                guider_loss_info, guider_grads = guider_grad_fn(
                    params.guider_params,
                    params.actor_params,
                    traj_batch,
                    advantages,
                    targets,
                    prev_hstates,
                    entropy_key,
                )
                actor_loss_info, actor_grads = actor_grad_fn(
                    params.actor_params,
                    params.guider_params,
                    traj_batch,
                    advantages,
                    entropy_key,
                )

                # Compute the parallel mean (pmean) over the batch.
                # This pmean could be a regular mean as the batch axis is on the same device.
                guider_grads, guider_loss_info = jax.lax.pmean(
                    (guider_grads, guider_loss_info), axis_name="batch"
                )
                # pmean over devices.
                guider_grads, guider_loss_info = jax.lax.pmean(
                    (guider_grads, guider_loss_info), axis_name="device"
                )

                actor_grads, actor_loss_info = jax.lax.pmean(
                    (actor_grads, actor_loss_info), axis_name="batch"
                )
                # pmean over devices.
                actor_grads, actor_loss_info = jax.lax.pmean(
                    (actor_grads, actor_loss_info), axis_name="device"
                )

                # Update params and optimiser state
                guider_updates, guider_new_opt_state = sable_update_fn(
                    guider_grads, opt_states.guider_opt_state
                )
                guider_new_params = optax.apply_updates(params.guider_params, guider_updates)
                # Update params and optimiser state
                actor_updates, actor_new_opt_state = actor_update_fn(
                    actor_grads, opt_states.actor_opt_state
                )
                actor_new_params = optax.apply_updates(params.actor_params, actor_updates)

                new_params = Params(guider_new_params, actor_new_params)
                new_opt_state = OptStates(guider_new_opt_state, actor_new_opt_state)

                total_loss1, (guider_loss, entropy, value_loss, kl_loss) = guider_loss_info
                total_loss2, (actor_loss, _) = actor_loss_info
                loss_info = {
                    "total_loss": total_loss1 + total_loss2,
                    "value_loss": value_loss,
                    "actor_loss": actor_loss,
                    "guider_loss": guider_loss,
                    "kl_loss": kl_loss,
                    "entropy": entropy,
                }
                return (new_params, new_opt_state, key), loss_info

            (params, opt_states, traj_batch, advantages, targets, key, prev_hstates) = update_state
            # Shuffle minibatches
            key, batch_shuffle_key, agent_shuffle_key, entropy_key = jax.random.split(key, 4)

            # Shuffle batch
            batch_size = config.arch.num_envs
            batch_perm = jax.random.permutation(batch_shuffle_key, batch_size)
            batch = (traj_batch, advantages, targets)
            batch = tree.map(lambda x: jnp.take(x, batch_perm, axis=1), batch)
            # Shuffle hidden states
            prev_hstates = tree.map(lambda x: jnp.take(x, batch_perm, axis=0), prev_hstates)

            # Shuffle agents
            # system.shuffle_agents=False(`+system.shuffle_agents=False`)で、収集時と同じ agent 順のまま学習する
            if config.system.get("shuffle_agents", True):
                agent_perm = jax.random.permutation(agent_shuffle_key, config.system.num_agents)
                batch = tree.map(lambda x: jnp.take(x, agent_perm, axis=2), batch)
            # Concatenate time and agents
            batch = tree.map(concat_time_and_agents, batch)
            # Split into minibatches
            minibatches = tree.map(
                lambda x: jnp.reshape(x, (config.system.num_minibatches, -1, *x.shape[1:])),
                batch,
            )
            prev_hs_minibatch = tree.map(
                lambda x: jnp.reshape(x, (config.system.num_minibatches, -1, *x.shape[1:])),
                prev_hstates,
            )

            # UPDATE MINIBATCHES
            (params, opt_states, entropy_key), loss_info = jax.lax.scan(
                _update_minibatch,
                (params, opt_states, entropy_key),
                (*minibatches, prev_hs_minibatch),
            )

            update_state = (params, opt_states, traj_batch, advantages, targets, key, prev_hstates)
            return update_state, loss_info

        update_state = (
            params,
            opt_states,
            traj_batch,
            advantages,
            targets,
            key,
            prev_sable_hstates,
        )

        # Update epochs
        update_state, loss_info = jax.lax.scan(
            _update_epoch, update_state, None, config.system.ppo_epochs
        )
        params, opt_states, traj_batch, advantages, targets, key, _ = update_state
        loss_info = {**loss_info, **extra_info}  # 追加更新の KL(K=0 のときは空)

        learner_state = LearnerState(
            params,
            opt_states,
            key,
            env_state,
            last_timestep,
            last_done,
            updated_hstates,
        )

        return learner_state, (episode_metrics, loss_info)

    def learner_fn(learner_state: LearnerState) -> ExperimentOutput[LearnerState]:
        """Learner function.

        This function represents the learner, it updates the network parameters
        by iteratively applying the `_update_step` function for a fixed number of
        updates. The `_update_step` function is vectorized over a batch of inputs.

        Args:
        ----
            learner_state (NamedTuple):
                - params (FrozenDict): The initial model parameters.
                - opt_state (OptState): The initial optimizer state.
                - key (chex.PRNGKey): The random number generator state.
                - env_state (LogEnvState): The environment state.
                - timesteps (TimeStep): The initial timestep in the initial trajectory.
                - hstates (HiddenStates): The initial hidden states of the network.

        """
        batched_update_step = jax.vmap(_update_step, in_axes=(0, None), axis_name="batch")
        learner_state, (episode_info, loss_info) = jax.lax.scan(
            batched_update_step, learner_state, None, config.system.num_updates_per_eval
        )

        return ExperimentOutput(
            learner_state=learner_state,
            episode_metrics=episode_info,
            train_metrics=loss_info,
        )

    return learner_fn


def learner_setup(
    env: MarlEnv, keys: chex.Array, config: DictConfig, return_guider_fn: bool = False
) -> Tuple[Any, ...]:
    """Initialise learner_fn, network, optimiser, environment and states.

    return_guider_fn=True のときは、末尾に guider(Sable)の行動選択関数も返す(推論時の評価用)。
    既定(False)の戻り値は従来どおり (learn, actor_network, init_learner_state)。
    """
    # Get available TPU cores.
    n_devices = len(jax.devices())

    # Get number of agents.
    config.system.num_agents = env.num_agents

    # PRNG keys.
    key, actor_net_key, net_key = keys

    # Get number of agents and actions.
    action_dim = env.action_dim
    n_agents = env.num_agents
    config.system.num_agents = n_agents

    # Setting the chunksize - smaller chunks save memory at the cost of speed
    if config.network.memory_config.timestep_chunk_size:
        config.network.memory_config.chunk_size = (
            config.network.memory_config.timestep_chunk_size * n_agents
        )
    else:
        config.network.memory_config.chunk_size = config.system.rollout_length * n_agents

    action_head, action_space_type = get_action_head(env.action_spec)
    # Define network.
    sable_network = SableNetwork(
        n_agents=n_agents,
        n_agents_per_chunk=n_agents,
        action_dim=action_dim,
        net_config=config.network.net_config,
        memory_config=config.network.memory_config,
        action_space_type=action_space_type,
    )
    # Define network
    actor_pre_torso = hydra.utils.instantiate(config.network.actor_network.pre_torso)
    actor_post_torso = hydra.utils.instantiate(config.network.actor_network.post_torso)
    actor_action_head = hydra.utils.instantiate(action_head, action_dim=env.action_dim)
    actor_network = Actor(
        pre_torso=actor_pre_torso,
        post_torso=actor_post_torso,
        action_head=actor_action_head,
        hidden_state_dim=config.network.hidden_state_dim,
    )

    # Define optimiser.
    lr = make_learning_rate(config.system.actor_lr, config)
    guider_optim = optax.chain(
        optax.clip_by_global_norm(config.system.max_grad_norm),
        optax.adam(lr, eps=1e-5),
    )
    actor_optim = optax.chain(
        optax.clip_by_global_norm(config.system.max_grad_norm),
        optax.adam(lr, eps=1e-5),
    )

    # Get mock inputs to initialise network.
    init_obs0 = env.observation_spec.generate_value()
    init_obs = tree.map(lambda x: x[jnp.newaxis, ...], init_obs0)  # Add batch dim
    init_hs = get_init_hidden_state(config.network.net_config, config.arch.num_envs)
    init_hs = tree.map(lambda x: x[0, jnp.newaxis], init_hs)

    # Initialise params and optimiser state.
    guider_params = sable_network.init(
        net_key,
        init_obs,
        init_hs,
        net_key,
        method="get_actions",
    )
    guider_opt_state = guider_optim.init(guider_params)

    # Initialise observation with obs of all agents.
    init_obs = tree.map(
        lambda x: jnp.repeat(x[jnp.newaxis, ...], config.arch.num_envs, axis=0),
        init_obs0,
    )
    init_obs = tree.map(lambda x: x[jnp.newaxis, ...], init_obs)
    init_done = jnp.zeros((1, config.arch.num_envs, n_agents), dtype=bool)
    init_obs_done = (init_obs, init_done)

    # Initialise hidden state.
    init_hstates = get_init_hidden_state(config.network.net_config, config.arch.num_envs)
    init_policy_hstate = ScannedRNN.initialize_carry(
        (config.arch.num_envs, n_agents), config.network.hidden_state_dim
    )

    # initialise params and optimiser state.
    actor_params = actor_network.init(actor_net_key, init_policy_hstate, init_obs_done)
    actor_opt_state = actor_optim.init(actor_params)

    # Pack apply and update functions.
    apply_fns = (
        partial(sable_network.apply, method="get_actions"),  # Execution function
        sable_network.apply,  # Training function
        actor_network.apply,  # Training function
    )
    update_fns = (guider_optim.update, actor_optim.update)

    # Get batched iterated update and replicate it to pmap it over cores.
    learn = get_learner_fn(env, apply_fns, update_fns, config)
    learn = jax.pmap(learn, axis_name="device")

    # Pack params and initial states.
    params = Params(guider_params, actor_params)

    # Initialise environment states and timesteps: across devices and batches.
    key, *env_keys = jax.random.split(
        key, n_devices * config.system.update_batch_size * config.arch.num_envs + 1
    )
    env_states, timesteps = jax.vmap(env.reset, in_axes=(0))(
        jnp.stack(env_keys),
    )
    reshape_states = lambda x: x.reshape(
        (n_devices, config.system.update_batch_size, config.arch.num_envs) + x.shape[1:]
    )
    # (devices, update batch size, num_envs, ...)
    env_states = tree.map(reshape_states, env_states)
    timesteps = tree.map(reshape_states, timesteps)

    # Define params to be replicated across devices and batches.
    dones = jnp.zeros(
        (config.arch.num_envs, n_agents),
        dtype=bool,
    )
    key, step_keys = jax.random.split(key)
    opt_states = OptStates(guider_opt_state, actor_opt_state)
    replicate_learner = (params, opt_states, step_keys, init_policy_hstate, dones)

    # Duplicate learner for update_batch_size.
    broadcast = lambda x: jnp.broadcast_to(x, (config.system.update_batch_size, *x.shape))
    replicate_learner = tree.map(broadcast, replicate_learner)
    init_hstates = tree.map(broadcast, init_hstates)

    # Duplicate learner across devices.
    replicate_learner = flax.jax_utils.replicate(replicate_learner, devices=jax.devices())
    init_hstates = flax.jax_utils.replicate(init_hstates, devices=jax.devices())
    # Initialise learner state.
    params, opt_states, step_keys, init_policy_hstate, dones = replicate_learner
    hstates = HiddenStates(init_hstates, init_policy_hstate)
    init_learner_state = LearnerState(
        params=params,
        opt_states=opt_states,
        key=step_keys,
        env_state=env_states,
        timestep=timesteps,
        dones=dones,
        hstates=hstates,
    )

    if return_guider_fn:
        return learn, actor_network, init_learner_state, apply_fns[0]
    return learn, actor_network, init_learner_state


def run_experiment(_config: DictConfig) -> float:
    """Runs experiment."""
    _config.logger.system_name = "rec_magpo"
    config = copy.deepcopy(_config)

    n_devices = len(jax.devices())

    # Create the enviroments for train and eval.
    env, eval_env = environments.make(config)

    # PRNG keys.
    key, key_e, actor_net_key, net_key = jax.random.split(
        jax.random.PRNGKey(config.system.seed), num=4
    )

    # Setup learner.
    learn, actor_network, learner_state = learner_setup(env, (key, actor_net_key, net_key), config)

    # Setup evaluator.
    # One key per device for evaluation.
    eval_keys = jax.random.split(key_e, n_devices)
    eval_act_fn = make_rec_eval_act_fn(actor_network.apply, config)
    evaluator = get_eval_fn(eval_env, eval_act_fn, config, absolute_metric=False)

    # Calculate total timesteps.
    config = check_total_timesteps(config)
    assert (
        config.system.num_updates > config.arch.num_evaluation
    ), "Number of updates per evaluation must be less than total number of updates."

    # Calculate number of updates per evaluation.
    config.system.num_updates_per_eval = config.system.num_updates // config.arch.num_evaluation
    steps_per_rollout = (
        n_devices
        * config.system.num_updates_per_eval
        * config.system.rollout_length
        * config.system.update_batch_size
        * config.arch.num_envs
    )

    # Logger setup
    logger = MavaLogger(config)
    logger.log_config(OmegaConf.to_container(config, resolve=True))

    # Set up checkpointer
    save_checkpoint = config.logger.checkpointing.save_model
    if save_checkpoint:
        checkpointer = Checkpointer(
            metadata=config,  # Save all config as metadata in the checkpoint
            model_name=config.logger.system_name,
            **config.logger.checkpointing.save_args,  # Checkpoint args
        )
        # 長く学習するとき、途中の倍率(1 倍など)の時点までの最良点も残す(任意。+logger.checkpointing.partial_bests=N)
        n_partial = OmegaConf.select(config, "logger.checkpointing.partial_bests", default=0)
        partial_checkpointers = (
            PartialBestCheckpointers(
                config,
                config.logger.system_name,
                OmegaConf.to_container(config.logger.checkpointing.save_args, resolve=True),
                int(n_partial),
                int(config.arch.num_evaluation),
            )
            if n_partial
            else None
        )

    # Create an initial hidden state used for resetting memory for evaluation
    eval_batch_size = get_num_eval_envs(config, absolute_metric=False)
    eval_hs = ScannedRNN.initialize_carry(
        (n_devices, eval_batch_size, config.system.num_agents),
        config.network.hidden_state_dim,
    )

    # Run experiment for a total number of evaluations.
    max_episode_return = -jnp.inf
    best_params = None
    for eval_step in range(config.arch.num_evaluation):
        # Train.
        start_time = time.time()
        learner_output = learn(learner_state)
        jax.block_until_ready(learner_output)

        # Log the results of the training.
        elapsed_time = time.time() - start_time
        t = int(steps_per_rollout * (eval_step + 1))
        # 学習中に終わったエピソード数と、そのうち衝突で終わった数(get_final_step_metrics の前に数える)
        _term = np.asarray(learner_output.episode_metrics["is_terminal_step"])
        _n_ep = int(_term.sum())
        _n_coll = int((_term & np.asarray(learner_output.episode_metrics["collided"])).sum())
        episode_metrics, ep_completed = get_final_step_metrics(learner_output.episode_metrics)
        episode_metrics["steps_per_second"] = steps_per_rollout / elapsed_time

        # Separately log timesteps, actoring metrics and training metrics.
        logger.log({"timestep": t, "num_episodes": _n_ep, "num_collisions": _n_coll}, t, eval_step, LogEvent.MISC)
        if ep_completed:  # only log episode metrics if an episode was completed in the rollout.
            logger.log(episode_metrics, t, eval_step, LogEvent.ACT)
        logger.log(learner_output.train_metrics, t, eval_step, LogEvent.TRAIN)

        # Prepare for evaluation.
        trained_params = unreplicate_batch_dim(learner_state.params.actor_params)
        key_e, *eval_keys = jax.random.split(key_e, n_devices + 1)
        eval_keys = jnp.stack(eval_keys)
        eval_keys = eval_keys.reshape(n_devices, -1)
        # Evaluate.
        eval_metrics = evaluator(trained_params, eval_keys, {"hidden_state": eval_hs})
        logger.log(eval_metrics, t, eval_step, LogEvent.EVAL)
        episode_return = jnp.mean(eval_metrics["episode_return"])

        if save_checkpoint:
            # Save checkpoint of learner state
            checkpointer.save(
                timestep=steps_per_rollout * (eval_step + 1),
                unreplicated_learner_state=unreplicate_n_dims(learner_output.learner_state),
                episode_return=episode_return,
            )
            if partial_checkpointers is not None:
                partial_checkpointers.save(
                    eval_step,
                    steps_per_rollout * (eval_step + 1),
                    unreplicate_n_dims(learner_output.learner_state),
                    episode_return,
                )

        if config.arch.absolute_metric and max_episode_return <= episode_return:
            best_params = copy.deepcopy(trained_params)
            max_episode_return = episode_return

        # Update runner state to continue training.
        learner_state = learner_output.learner_state

    # Record the performance for the final evaluation run.
    eval_performance = float(jnp.mean(eval_metrics[config.env.eval_metric]))

    # Measure absolute metric.
    if config.arch.absolute_metric:
        eval_batch_size = get_num_eval_envs(config, absolute_metric=True)
        eval_hs = ScannedRNN.initialize_carry(
            (n_devices, eval_batch_size, config.system.num_agents),
            config.network.hidden_state_dim,
        )
        abs_metric_evaluator = get_eval_fn(eval_env, eval_act_fn, config, absolute_metric=True)
        eval_keys = jax.random.split(key, n_devices)

        eval_metrics = abs_metric_evaluator(best_params, eval_keys, {"hidden_state": eval_hs})

        t = int(steps_per_rollout * (eval_step + 1))
        logger.log(eval_metrics, t, eval_step, LogEvent.ABSOLUTE)

    # Stop the logger.
    logger.stop()

    return eval_performance


@hydra.main(
    config_path="../../../configs/default",
    config_name="rec_magpo.yaml",
    version_base="1.2",
)
def hydra_entry_point(cfg: DictConfig) -> float:
    """Experiment entry point."""
    # Allow dynamic attributes.
    OmegaConf.set_struct(cfg, False)

    # Run experiment.
    eval_performance = run_experiment(cfg)
    print(f"{Fore.CYAN}{Style.BRIGHT}CTDS-ablation experiment completed{Style.RESET_ALL}")
    return eval_performance


if __name__ == "__main__":
    hydra_entry_point()
