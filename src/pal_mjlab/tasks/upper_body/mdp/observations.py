"""Observation terms of the upper-body goal tracker. Everything is in ``base_link``'s frame.

The names and layouts are the deployment contract: ``pal_policy_inferer`` must compute the same
quantities in the same order. Rotations are given as "rot6d", the first two columns of the
rotation matrix, ``[R[:, 0], R[:, 1]]`` (x axis then y axis, 6 values): continuous, unlike a
quaternion, which flips sign. Orientation errors are axis-angle vectors (3 values per frame) of
``R_goal R_current^T``, in ``base_link``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  matrix_from_quat,
  quat_conjugate,
  quat_mul,
)

from pal_mjlab.tasks.upper_body.mdp.commands import (
  LEFT_POS,
  LEFT_QUAT,
  RIGHT_POS,
  RIGHT_QUAT,
  TORSO_QUAT,
  UpperBodyGoalCommand,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _command(env: ManagerBasedRlEnv, name: str) -> UpperBodyGoalCommand:
  term = env.command_manager.get_term(name)
  assert isinstance(term, UpperBodyGoalCommand)
  return term


def rot6d(quat: torch.Tensor) -> torch.Tensor:
  """(..., 4) quaternion -> (..., 6): the rotation matrix's x and y axes."""
  m = matrix_from_quat(quat)
  return torch.cat((m[..., :, 0], m[..., :, 1]), dim=-1)


def _rot_error(goal: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
  """Axis-angle of ``goal * current^-1``: the rotation still to go, in the common frame."""
  return axis_angle_from_quat(quat_mul(goal, quat_conjugate(current)))


def goal_tcp_pos_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Goal positions of the left and right TCP. (B, 6)"""
  g = _command(env, command_name).goal
  return torch.cat((g[:, LEFT_POS], g[:, RIGHT_POS]), dim=-1)


def goal_tcp_rot6d_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Goal orientations of the left and right TCP as rot6d. (B, 12)"""
  g = _command(env, command_name).goal
  return torch.cat((rot6d(g[:, LEFT_QUAT]), rot6d(g[:, RIGHT_QUAT])), dim=-1)


def goal_torso_rot6d_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Goal orientation of the torso (``pelvis_2_link``) as rot6d. (B, 6)"""
  return rot6d(_command(env, command_name).goal[:, TORSO_QUAT])


def tcp_pos_error_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Goal minus current TCP position, left then right. (B, 6)"""
  cmd = _command(env, command_name)
  cur = cmd.current_poses_b()
  g = cmd.goal
  return torch.cat(
    (g[:, LEFT_POS] - cur["left_pos"], g[:, RIGHT_POS] - cur["right_pos"]), dim=-1
  )


def tcp_rot_error_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Orientation still to go of each TCP, axis-angle, left then right. (B, 6)"""
  cmd = _command(env, command_name)
  cur = cmd.current_poses_b()
  g = cmd.goal
  return torch.cat(
    (
      _rot_error(g[:, LEFT_QUAT], cur["left_quat"]),
      _rot_error(g[:, RIGHT_QUAT], cur["right_quat"]),
    ),
    dim=-1,
  )


def torso_rot_error_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Orientation still to go of the torso, axis-angle. (B, 3)"""
  cmd = _command(env, command_name)
  return _rot_error(cmd.goal[:, TORSO_QUAT], cmd.current_poses_b()["torso_quat"])


def tcp_pos_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Current left and right TCP positions. (B, 6)"""
  cur = _command(env, command_name).current_poses_b()
  return torch.cat((cur["left_pos"], cur["right_pos"]), dim=-1)


def joint_target_rel(
  env: ManagerBasedRlEnv, action_name: str = "joint_pos"
) -> torch.Tensor:
  """The delta action's commanded target minus the default pose. (B, A)

  The deployer's ``joint_target_rel``: the integrator state the policy has to know.
  """
  term = env.action_manager.get_term(action_name)
  robot = env.scene[term.cfg.entity_name]
  return term.commanded_target - robot.data.default_joint_pos[:, term.target_ids]
