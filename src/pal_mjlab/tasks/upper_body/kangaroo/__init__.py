"""Kangaroo upper-body goal tracking: task registration."""

from mjlab.tasks.registry import register_mjlab_task

from pal_mjlab.tasks.manipulation.rl_cfg import manipulation_ppo_runner_cfg
from pal_mjlab.tasks.manipulation.runner import ManipulationRunner

from .env_cfg import kangaroo_upper_body_tracking_env_cfg


def _ppo():
  cfg = manipulation_ppo_runner_cfg(
    "kangaroo_upper_body_tracking", max_iterations=10_000
  )
  # Initial exploration std 0.5 instead of the manipulation default 1.0. Untested choice. The
  # delta action (mdp.DeltaJointPositionAction) clips each action to [-1, 1] and moves the target
  # by at most one rate-limited step, so the std cannot throw joints into their limits. What it
  # changes: with std 1.0 about a third of sampled actions fall outside [-1, 1] and are clipped
  # (the robot then executes something other than what PPO's log-probability assumes); with 0.5
  # about 5 %. Less noise also means less jitter and a smaller action-rate penalty early on, at
  # the cost of slower exploration of large motions.
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.5,
    "std_type": "scalar",
  }
  cfg.save_interval = 500
  return cfg


# ManipulationRunner: exports the ONNX with the metadata pal_policy_inferer reads, and writes
# deployment_start_config.json and start_observation_distribution.json beside it.
register_mjlab_task(
  task_id="Mjlab-UpperBody-Tracking-Pal-Kangaroo-Grippers",
  env_cfg=kangaroo_upper_body_tracking_env_cfg(),
  play_env_cfg=kangaroo_upper_body_tracking_env_cfg(play=True),
  rl_cfg=_ppo(),
  runner_cls=ManipulationRunner,
)
