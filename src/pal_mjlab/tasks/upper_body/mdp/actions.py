"""The delta joint action the deployer runs as ``action_mode: delta_joint_position``.

``target_t = clip(target_{t-1} + scale * clip(a, -1, 1), soft_lower, soft_upper)``

* ``scale`` is the largest change per control step, rad: the joint's speed limit times the
  control period. ``pal_policy_inferer`` reads it from ``params/env.yaml``
  (``actions.joint_pos.scale`` times ``scale_multiplier``, which this term leaves at 1), so the
  checkpoint and the deployer cannot disagree on it.
* The clip is the entity's soft joint range (0.9 of the MJCF range about its centre). The
  deployer's robot config carries the same numbers as ``target_lower`` / ``target_upper``.
* The target starts at the default pose at every reset. On the robot the deployer seeds it with
  the measured position plus ``target_preload`` (the gravity sag at the start pose, read off
  ``start_observation_distribution.json``), which is the same state.

A delta action makes the policy a velocity command with a hard speed limit, so even an untrained
or confused policy cannot command a jump. The integrated target is policy state, so the policy
observes it (`joint_target_rel`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class DeltaJointPositionAction(JointPositionAction):
  cfg: DeltaJointPositionActionCfg

  def __init__(self, cfg: DeltaJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    limits = self._entity.data.soft_joint_pos_limits[:, self._target_ids]
    self._lower = limits[..., 0].clone()
    self._upper = limits[..., 1].clone()
    self._target = self._default().clone()
    self._processed_actions = self._target.clone()

  def _default(self) -> torch.Tensor:
    return self._entity.data.default_joint_pos[:, self._target_ids]

  @property
  def commanded_target(self) -> torch.Tensor:
    """The joint targets sent to the actuators at the last step. (B, A)"""
    return self._target

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions
    step = self._raw_actions.clamp(-1.0, 1.0) * self._scale
    self._target = torch.clamp(self._target + step, self._lower, self._upper)
    self._processed_actions = self._target

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    self._target[env_ids] = self._default()[env_ids]
    self._processed_actions = self._target


@dataclass(kw_only=True)
class DeltaJointPositionActionCfg(JointPositionActionCfg):
  """``scale``: rad per control step, per actuator regex (the speed limit times the period)."""

  def __post_init__(self) -> None:
    super().__post_init__()
    if self.clip is not None:
      raise ValueError(
        "the delta action clips to the soft joint range; leave clip None"
      )
    if self.offset != 0.0:
      raise ValueError("the delta action has no offset")

  def build(self, env: ManagerBasedRlEnv) -> DeltaJointPositionAction:
    return DeltaJointPositionAction(self, env)
