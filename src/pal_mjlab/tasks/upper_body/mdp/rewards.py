"""Reward terms of the upper-body goal tracker."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from pal_mjlab.tasks.upper_body.mdp.commands import UpperBodyGoalCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

#: The error keys of `UpperBodyGoalCommand.errors`.
ERROR_KEYS = ("left_pos", "right_pos", "left_ori", "right_ori", "torso_ori")


def tracking_exp(
  env: ManagerBasedRlEnv, command_name: str, error_key: str, std: float
) -> torch.Tensor:
  """``exp(-(e / std)^2)`` of one tracking error: 1 on target, ~0.37 at ``std``. (B,)

  Two of these per hand at different ``std`` give a coarse pull from far away and a sharp
  gradient close in, which a single kernel cannot do at once.
  """
  if error_key not in ERROR_KEYS:
    raise ValueError(f"unknown error key {error_key!r}; have {ERROR_KEYS}")
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, UpperBodyGoalCommand)
  e = term.errors()[error_key]
  return torch.exp(-torch.square(e / std))


class effort_hinge:
  """``sum(max(|tau| / tau_max - threshold, 0)^2)`` over the named joints. Positive. (B,)

  ``tau`` is the actuator torque on the joint (``qfrc_actuator``), ``tau_max`` its effort limit
  from ``effort_limits`` (joint regex -> N.m). Zero below ``threshold`` of the limit, where
  holding the arms against gravity lives.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    robot = env.scene[asset_cfg.name]
    _, names = robot.find_joints(asset_cfg.joint_names, preserve_order=True)
    limits = []
    for name in names:
      match = [
        v for p, v in cfg.params["effort_limits"].items() if re.fullmatch(p, name)
      ]
      if len(match) != 1:
        raise ValueError(f"{name} matches {len(match)} effort_limits patterns")
      limits.append(match[0])
    self._limits = torch.tensor(limits, device=env.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    effort_limits: dict[str, float],
    threshold: float = 0.8,
  ) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    tau = robot.data.qfrc_actuator[:, asset_cfg.joint_ids]
    excess = (tau.abs() / self._limits - threshold).clamp_min(0.0)
    return torch.sum(torch.square(excess), dim=-1)


def action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Squared change of the action. With a delta action that is the target's acceleration. (B,)"""
  am = env.action_manager
  return torch.sum(torch.square(am.action - am.prev_action), dim=-1)
