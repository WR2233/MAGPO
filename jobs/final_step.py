"""学習の最終評価のステップ数(= チェックポイントの最終 step)を、設定から計算して出力する。

使い方: python jobs/final_step.py SCRIPT [Hydra override ...]
  SCRIPT: 学習スクリプトのパス(例 mava/systems/gpo/anakin/rec_magpo_prefix.py)。設定名を決めるのに使う。
学習コードの steps_per_rollout * num_evaluation と同じ式:
  n_devices * (num_updates // num_evaluation) * rollout_length * update_batch_size * num_envs * num_evaluation
jobs/wisteria_coordsum.sh が logger.checkpointing.save_args.keep_period に渡し、最良点に加えて最終点も残す。
"""
import os
import sys

import jax
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIG_OF = {"rec_magpo_prefix": "rec_magpo", "rec_magpo": "rec_magpo", "rec_ctds": "rec_magpo", "rec_ctds_abl": "rec_magpo",
             "rec_sable": "rec_sable", "rec_mappo": "rec_mappo", "rec_happo": "rec_happo", "mat": "mat"}

script, overrides = sys.argv[1], sys.argv[2:]
name = CONFIG_OF[os.path.splitext(os.path.basename(script))[0]]
with initialize_config_dir(config_dir=os.path.join(ROOT, "mava", "configs", "default"), version_base="1.2"):
    c = compose(config_name=f"{name}.yaml", overrides=overrides)
OmegaConf.set_struct(c, False)
per_eval = c.system.num_updates // c.arch.num_evaluation
steps_per_eval = (jax.device_count() * per_eval * c.system.rollout_length
                  * c.system.update_batch_size * c.arch.num_envs)
print(int(steps_per_eval * c.arch.num_evaluation))
