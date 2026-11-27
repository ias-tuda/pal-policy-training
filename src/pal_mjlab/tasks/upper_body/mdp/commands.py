"""The upper-body goal: a pose for each hand and an orientation for the torso, in ``base_link``.

Goals come from a `GoalBank` (reachable, collision-free, balanced; see ``goal_bank.py``). An
episode starts with the goal at the default pose, then moves through a sequence of segments.
Each segment draws a new bank sample and gets there in one of two ways:

* **step**: the goal jumps to the new sample at once. This is what a planner or another policy
  sends (a waypoint), and it trains fast, direct reaching.
* **move**: the goal travels from where it is to the new sample along a minimum-jerk profile, at
  a random speed. This is what teleoperation or a streaming high-level policy sends, and it
  trains following a moving target without lagging behind.

After arriving, the goal holds still for a random time, which trains holding a pose quietly.

The command (`UpperBodyGoalCommand.command`) is 18-D: left TCP position (3) and quaternion (4),
right TCP position (3) and quaternion (4), torso quaternion (4); quaternions (w, x, y, z).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_conjugate,
  quat_error_magnitude,
  quat_mul,
)

from pal_mjlab.tasks.upper_body.mdp.goal_bank import (
  GoalBank,
  GoalBankCfg,
  build_goal_bank,
)

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

#: Slices of the 18-D command.
LEFT_POS = slice(0, 3)
LEFT_QUAT = slice(3, 7)
RIGHT_POS = slice(7, 10)
RIGHT_QUAT = slice(10, 14)
TORSO_QUAT = slice(14, 18)
COMMAND_DIM = 18


def quat_slerp_batch(
  q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
  """Batched slerp along the shortest arc. q0, q1: (..., 4); t: (...) in [0, 1]."""
  dot = (q0 * q1).sum(-1, keepdim=True)
  q1 = torch.where(dot < 0, -q1, q1)
  dot = dot.abs().clamp(max=1.0)
  theta = torch.acos(dot)
  sin = torch.sin(theta)
  t = t.unsqueeze(-1)
  small = sin < 1e-4
  w0 = torch.where(small, 1 - t, torch.sin((1 - t) * theta) / sin.clamp(min=1e-4))
  w1 = torch.where(small, t, torch.sin(t * theta) / sin.clamp(min=1e-4))
  q = w0 * q0 + w1 * q1
  return q / q.norm(dim=-1, keepdim=True)


def min_jerk(p: torch.Tensor) -> torch.Tensor:
  """Minimum-jerk phase: 0 -> 1 with zero velocity and acceleration at both ends."""
  p = p.clamp(0.0, 1.0)
  return p**3 * (10 - 15 * p + 6 * p**2)


def _w_positive(q: torch.Tensor) -> torch.Tensor:
  return torch.where(q[..., :1] < 0, -q, q)


class UpperBodyGoalCommand(CommandTerm):
  cfg: UpperBodyGoalCommandCfg

  def __init__(self, cfg: UpperBodyGoalCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self._step_dt = env.step_dt
    self.left_site = self.robot.site_names.index(cfg.left_site)
    self.right_site = self.robot.site_names.index(cfg.right_site)
    self.torso_body = self.robot.body_names.index(cfg.torso_body)
    self.bank = self._build_bank(env).to(self.device)
    if not torch.allclose(
      self.bank.joint_pos[0],
      self.robot.data.default_joint_pos[0, self._bank_joint_ids],
      atol=1e-5,
    ):
      raise RuntimeError("goal bank sample 0 must be the default pose")

    n = self.num_envs
    self.goal = torch.zeros(n, COMMAND_DIM, device=self.device)
    self._start = torch.zeros_like(self.goal)
    self._end = torch.zeros_like(self.goal)
    self._elapsed = torch.zeros(n, device=self.device)
    self._duration = torch.zeros(n, device=self.device)
    #: Bank index of the segment's target, for analysis and joint-space goals later.
    self.target_index = torch.zeros(n, dtype=torch.long, device=self.device)

    for name in (
      "left_pos_error",
      "right_pos_error",
      "left_ori_error",
      "right_ori_error",
      "torso_ori_error",
    ):
      self.metrics[name] = torch.zeros(n, device=self.device)

  # -- bank -------------------------------------------------------------------------------

  def _build_bank(self, env: ManagerBasedRlEnv) -> GoalBank:
    robot = self.robot
    ids, names = robot.find_joints(self.cfg.joint_names, preserve_order=True)
    self._bank_joint_ids = torch.tensor(ids, device=self.device)
    model = env.sim.mj_model
    qpos = model.qpos0.copy()
    root = robot.data.default_root_state[0].cpu().numpy()
    free = robot.indexing.free_joint_q_adr.cpu().numpy()
    if len(free):
      qpos[free] = root[:7]
    qpos[robot.indexing.joint_q_adr.cpu().numpy()] = (
      robot.data.default_joint_pos[0].cpu().numpy()
    )
    soft = robot.data.soft_joint_pos_limits[0, ids].cpu().numpy()
    prefix = f"{self.cfg.entity_name}/"
    return build_goal_bank(
      model,
      qpos,
      names,
      soft,
      self.cfg.bank,
      base_body=self.cfg.base_body,
      torso_body=self.cfg.torso_body,
      left_site=self.cfg.left_site,
      right_site=self.cfg.right_site,
      prefix=prefix,
    )

  def _bank_goal(self, idx: torch.Tensor) -> torch.Tensor:
    b = self.bank
    return torch.cat(
      (
        b.left_pos[idx],
        b.left_quat[idx],
        b.right_pos[idx],
        b.right_quat[idx],
        b.torso_quat[idx],
      ),
      dim=-1,
    )

  # -- CommandTerm ------------------------------------------------------------------------

  @property
  def command(self) -> torch.Tensor:
    """(B, 18): left pos, left quat, right pos, right quat, torso quat; ``base_link`` frame."""
    return self.goal

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    first = self.command_counter[env_ids] == 0
    hold = torch.empty(n, device=self.device).uniform_(*self.cfg.hold_time_range)

    # Episode start: hold the default pose for a while (a deployment also starts there).
    first_ids = env_ids[first]
    if len(first_ids):
      zero = torch.zeros(len(first_ids), dtype=torch.long, device=self.device)
      g = self._bank_goal(zero)
      self.goal[first_ids] = g
      self._start[first_ids] = g
      self._end[first_ids] = g
      self._duration[first_ids] = 0.0
      self._elapsed[first_ids] = 0.0
      self.target_index[first_ids] = 0

    ids = env_ids[~first]
    if len(ids):
      m = len(ids)
      idx = torch.randint(0, len(self.bank), (m,), device=self.device)
      end = self._bank_goal(idx)
      start = self.goal[ids].clone()
      step = torch.rand(m, device=self.device) < self.cfg.step_probability
      lin = torch.empty(m, device=self.device).uniform_(*self.cfg.move_speed_range)
      ang = torch.empty(m, device=self.device).uniform_(
        *self.cfg.move_angular_speed_range
      )
      dist = torch.maximum(
        (end[:, LEFT_POS] - start[:, LEFT_POS]).norm(dim=-1),
        (end[:, RIGHT_POS] - start[:, RIGHT_POS]).norm(dim=-1),
      )
      angle = torch.stack(
        [
          quat_error_magnitude(start[:, s], end[:, s])
          for s in (LEFT_QUAT, RIGHT_QUAT, TORSO_QUAT)
        ],
        dim=-1,
      ).amax(dim=-1)
      # Min-jerk peaks at 1.875x its mean speed; size the duration on the mean.
      duration = torch.maximum(dist / lin, angle / ang).clamp(
        min=self.cfg.min_move_time
      )
      duration = torch.where(step, torch.zeros_like(duration), duration)
      self._start[ids] = start
      self._end[ids] = end
      self._duration[ids] = duration
      self._elapsed[ids] = 0.0
      self.target_index[ids] = idx
      hold[~first] = hold[~first] + duration

    # The segment lasts the move plus the hold; the base class counts it down.
    self.time_left[env_ids] = hold

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is None:
      self._elapsed += self._step_dt
      env_ids = slice(None)
    duration = self._duration[env_ids]
    phase = torch.where(
      duration > 0,
      self._elapsed[env_ids] / duration.clamp(min=1e-6),
      torch.ones_like(duration),
    )
    s = min_jerk(phase)
    start, end = self._start[env_ids], self._end[env_ids]
    goal = start.clone()
    for p in (LEFT_POS, RIGHT_POS):
      goal[:, p] = start[:, p] + s.unsqueeze(-1) * (end[:, p] - start[:, p])
    for q in (LEFT_QUAT, RIGHT_QUAT, TORSO_QUAT):
      goal[:, q] = _w_positive(quat_slerp_batch(start[:, q], end[:, q], s))
    self.goal[env_ids] = goal

  # -- current poses, all in base_link -------------------------------------------------------

  def current_poses_b(self) -> dict[str, torch.Tensor]:
    """The robot's current left/right TCP poses and torso orientation in ``base_link``."""
    data = self.robot.data
    base_pos, base_quat = data.root_link_pos_w, data.root_link_quat_w

    def pos_b(p_w: torch.Tensor) -> torch.Tensor:
      return quat_apply_inverse(base_quat, p_w - base_pos)

    def quat_b(q_w: torch.Tensor) -> torch.Tensor:
      return _w_positive(quat_mul(quat_conjugate(base_quat), q_w))

    return {
      "left_pos": pos_b(data.site_pos_w[:, self.left_site]),
      "left_quat": quat_b(data.site_quat_w[:, self.left_site]),
      "right_pos": pos_b(data.site_pos_w[:, self.right_site]),
      "right_quat": quat_b(data.site_quat_w[:, self.right_site]),
      "torso_quat": quat_b(data.body_link_quat_w[:, self.torso_body]),
    }

  def errors(self) -> dict[str, torch.Tensor]:
    """Per-env tracking errors: position (m) and orientation (rad)."""
    cur = self.current_poses_b()
    g = self.goal
    return {
      "left_pos": (g[:, LEFT_POS] - cur["left_pos"]).norm(dim=-1),
      "right_pos": (g[:, RIGHT_POS] - cur["right_pos"]).norm(dim=-1),
      "left_ori": quat_error_magnitude(g[:, LEFT_QUAT], cur["left_quat"]),
      "right_ori": quat_error_magnitude(g[:, RIGHT_QUAT], cur["right_quat"]),
      "torso_ori": quat_error_magnitude(g[:, TORSO_QUAT], cur["torso_quat"]),
    }

  def _update_metrics(self) -> None:
    e = self.errors()
    # Running mean over the episode (reset by the base class).
    steps = self._env.episode_length_buf.float().clamp(min=1.0)
    for key, metric in (
      ("left_pos", "left_pos_error"),
      ("right_pos", "right_pos_error"),
      ("left_ori", "left_ori_error"),
      ("right_ori", "right_ori_error"),
      ("torso_ori", "torso_ori_error"),
    ):
      self.metrics[metric] += (e[key] - self.metrics[metric]) / steps

  # -- visualisation -----------------------------------------------------------------------

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    i = visualizer.env_idx
    data = self.robot.data
    base_pos, base_quat = (
      data.root_link_pos_w[i : i + 1],
      data.root_link_quat_w[i : i + 1],
    )
    g = self.goal[i : i + 1]
    for p, q, label in (
      (LEFT_POS, LEFT_QUAT, "left"),
      (RIGHT_POS, RIGHT_QUAT, "right"),
    ):
      pos_w = base_pos + quat_apply(base_quat, g[:, p])
      rot_w = matrix_from_quat(quat_mul(base_quat, g[:, q]))
      visualizer.add_frame(
        position=pos_w[0].cpu().numpy(),
        rotation_matrix=rot_w[0].cpu().numpy(),
        scale=0.12,
        label=f"goal_{label}",
      )
    torso_pos = data.body_link_pos_w[i, self.torso_body]
    rot_w = matrix_from_quat(quat_mul(base_quat, g[:, TORSO_QUAT]))
    visualizer.add_frame(
      position=torso_pos.cpu().numpy(),
      rotation_matrix=rot_w[0].cpu().numpy(),
      scale=0.25,
      label="goal_torso",
    )


@dataclass(kw_only=True)
class UpperBodyGoalCommandCfg(CommandTermCfg):
  """Configuration of `UpperBodyGoalCommand`."""

  entity_name: str = "robot"
  joint_names: tuple[str, ...] = (
    r"pelvis_[12]_joint",
    r"arm_left_[1-7]_joint",
    r"arm_right_[1-7]_joint",
  )
  """The joints the goal bank samples (the policy's joints)."""
  base_body: str = "base_link"
  torso_body: str = "pelvis_2_link"
  left_site: str = "tcp_left"
  right_site: str = "tcp_right"

  bank: GoalBankCfg = field(default_factory=GoalBankCfg)

  step_probability: float = 0.4
  """Probability that a segment jumps (step) instead of moving (move)."""
  move_speed_range: tuple[float, float] = (0.1, 0.5)
  """Mean TCP speed of a move, m/s."""
  move_angular_speed_range: tuple[float, float] = (0.3, 1.2)
  """Mean angular speed of a move, rad/s."""
  min_move_time: float = 0.3
  hold_time_range: tuple[float, float] = (0.5, 3.0)
  """How long the goal stays put after arriving, s."""

  # The base class's timer is overwritten per segment (move + hold); this range is unused.
  resampling_time_range: tuple[float, float] = (1.0, 1.0)

  def build(self, env: ManagerBasedRlEnv) -> UpperBodyGoalCommand:
    return UpperBodyGoalCommand(self, env)


__all__ = [
  "COMMAND_DIM",
  "LEFT_POS",
  "LEFT_QUAT",
  "RIGHT_POS",
  "RIGHT_QUAT",
  "TORSO_QUAT",
  "UpperBodyGoalCommand",
  "UpperBodyGoalCommandCfg",
  "min_jerk",
  "quat_slerp_batch",
]
