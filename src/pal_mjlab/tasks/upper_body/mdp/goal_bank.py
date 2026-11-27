"""A bank of reachable, collision-free, statically stable upper-body goals.

Uniformly sampled Cartesian goals are mostly unreachable for a 7-DoF arm (most orientations
at most positions have no IK solution), and a policy trained on them learns to give up. So
goals are sampled in joint space instead and mapped through forward kinematics: every goal in
the bank is a pose the robot can actually take. Each sample is checked on the CPU model for

* clearance: the robot is split into three groups -- left arm with gripper, right arm with
  gripper, and the rest (trunk, legs). Bodies of *different* groups must stay at least
  ``clearance`` apart (hand-hand, arm-torso, arm-leg); bodies of the *same* group must only not
  penetrate, since inside one arm the joint limits already decide how close links come (the wrist
  links sit 27 mm apart, the fingers 11-16 mm, at the default pose). Contacts the default pose
  already has (structural, e.g. inside the leg four-bar) are ignored. And
* static balance: the robot's centre of mass stays over the feet, shrunk by a margin. The legs
  are held stiff, so a pose whose CoM leaves the support area tips the whole robot over.

All three goals of a sample (left hand, right hand, torso) come from the same joint
configuration, so they are jointly feasible as well as individually. The joint configuration is
kept too, for joint-space goals later.
"""

from __future__ import annotations

import copy
import dataclasses
import re
from collections.abc import Sequence

import mujoco
import numpy as np
import torch


@dataclasses.dataclass(frozen=True)
class GoalBankCfg:
  """How the bank is sampled and filtered."""

  num_samples: int = 20_000
  """Number of accepted samples to collect."""

  max_attempts_factor: int = 20
  """Give up after ``num_samples * max_attempts_factor`` draws."""

  seed: int = 0

  joint_range_fraction: dict[str, float] = dataclasses.field(
    default_factory=lambda: {r"pelvis_.*": 1.0, r"arm_.*": 1.0}
  )
  """Per joint regex, the fraction of the soft joint range (about its centre) to sample from."""

  default_mix: float = 0.3
  """Fraction of samples drawn around the default pose (Gaussian, ``default_std``) instead of
  uniformly over the range. Keeps the bank dense near the poses the robot is used in."""

  default_std: float = 0.5
  """Std of the Gaussian around the default pose, rad."""

  com_margin: float = 0.03
  """How far inside the feet's bounding box the CoM must stay, m."""

  clearance: float = 0.02
  """Smallest distance between bodies of different groups (left arm, right arm, rest), m: a
  margin for the gap between the collision meshes and the real robot. Small enough that the
  hands can still come close, e.g. to hand an object over."""

  arm_roots: tuple[str, ...] = ("arm_left_1_link", "arm_right_1_link")
  """The first body of each arm group (without prefix); its subtree is the group."""

  behind_x: float = 0.0
  """A sample with either TCP behind this x in ``base_link`` (m) counts as "hands behind"."""

  behind_keep_prob: float = 0.25
  """Probability of keeping a "hands behind" sample. Uniform joint sampling puts about half of all
  goals behind the robot, where it rarely works; this keeps them in the bank, but rarer."""


@dataclasses.dataclass
class GoalBank:
  """Accepted samples, all in ``base_link``'s frame. Quaternions are (w, x, y, z), w >= 0."""

  joint_names: tuple[str, ...]
  joint_pos: torch.Tensor  # (N, J)
  left_pos: torch.Tensor  # (N, 3)
  left_quat: torch.Tensor  # (N, 4)
  right_pos: torch.Tensor  # (N, 3)
  right_quat: torch.Tensor  # (N, 4)
  torso_quat: torch.Tensor  # (N, 4)
  acceptance_rate: float
  rejections: dict[str, int]

  def __len__(self) -> int:
    return self.joint_pos.shape[0]

  def to(self, device: torch.device | str) -> GoalBank:
    return dataclasses.replace(
      self,
      **{
        f.name: getattr(self, f.name).to(device)
        for f in dataclasses.fields(self)
        if isinstance(getattr(self, f.name), torch.Tensor)
      },
    )


def _quat_w_positive(q: np.ndarray) -> np.ndarray:
  return q if q[0] >= 0 else -q


def _pose_in_base(
  rb: np.ndarray, pb: np.ndarray, pos: np.ndarray, mat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  quat = np.empty(4)
  mujoco.mju_mat2Quat(quat, (rb.T @ mat.reshape(3, 3)).flatten())
  return rb.T @ (pos - pb), _quat_w_positive(quat)


def build_goal_bank(
  model: mujoco.MjModel,
  default_qpos: np.ndarray,
  joint_names: Sequence[str],
  soft_limits: np.ndarray,
  cfg: GoalBankCfg,
  base_body: str,
  torso_body: str,
  left_site: str,
  right_site: str,
  foot_geom_regex: str = r".*_foot\d+_collision",
  prefix: str = "robot/",
) -> GoalBank:
  """Sample ``cfg.num_samples`` feasible upper-body configurations and their goals.

  Args:
    model: the compiled scene (one world), robot included under ``prefix``.
    default_qpos: the full qpos of the default pose (root, legs, arms).
    joint_names: the joints to sample, without prefix.
    soft_limits: (J, 2) soft limits of ``joint_names``.
    cfg: sampling and filtering settings.
    base_body, torso_body, left_site, right_site: names without prefix.
  """
  rng = np.random.default_rng(cfg.seed)
  # A copy whose robot geoms carry ``clearance`` as contact margin, so collision detection also
  # reports pairs that are closer than the clearance (with their distance) and not only touching
  # ones. Kinematics are the same as the original's.
  model = copy.copy(model)
  data = mujoco.MjData(model)

  def jid(name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + name)

  qadr = np.array([model.jnt_qposadr[jid(n)] for n in joint_names])
  base = model.body(prefix + base_body).id
  torso = model.body(prefix + torso_body).id
  sites = (model.site(prefix + left_site).id, model.site(prefix + right_site).id)
  robot_bodies = {
    b for b in range(model.nbody) if model.body_rootid[b] == model.body_rootid[base]
  }

  def subtree(root: int) -> set[int]:
    out = set()
    for b in robot_bodies:
      a = b
      while a != 0:
        if a == root:
          out.add(b)
          break
        a = model.body_parentid[a]
    return out

  # Group of each robot body: 1.. for the arms, 0 for the rest.
  group = dict.fromkeys(robot_bodies, 0)
  for i, root in enumerate(cfg.arm_roots, start=1):
    for b in subtree(model.body(prefix + root).id):
      group[b] = i
  # The margin goes on the arms' geoms only: a pair's margin is the larger of its two geoms', so
  # every pair with an arm in it gets it, and the many leg-leg pairs (which never move relative
  # to each other) stay cheap. Building the bank took 37 s with the margin on every robot geom.
  for g in range(model.ngeom):
    if group.get(model.geom_bodyid[g], 0) > 0:
      model.geom_margin[g] = cfg.clearance
  feet = [
    g
    for g in range(model.ngeom)
    if re.fullmatch(prefix + foot_geom_regex, model.geom(g).name or "")
  ]
  if not feet:
    raise ValueError(f"no foot geoms match {foot_geom_regex!r}")

  # Range to sample per joint: a fraction of the soft range about its centre.
  frac = np.ones(len(joint_names))
  for i, name in enumerate(joint_names):
    for pattern, f in cfg.joint_range_fraction.items():
      if re.fullmatch(pattern, name):
        frac[i] = f
  lo_soft, hi_soft = soft_limits[:, 0], soft_limits[:, 1]
  centre, half = (lo_soft + hi_soft) / 2, (hi_soft - lo_soft) / 2 * frac
  lo, hi = centre - half, centre + half

  def violations() -> set[tuple[int, int]]:
    """Robot geom pairs that penetrate (same group) or are closer than the clearance (across)."""
    pairs = set()
    for k in range(data.ncon):
      c = data.contact[k]
      b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
      if b1 not in robot_bodies or b2 not in robot_bodies:
        continue
      limit = 0.0 if group[b1] == group[b2] else cfg.clearance
      if c.dist < limit:
        pairs.add((min(c.geom1, c.geom2), max(c.geom1, c.geom2)))
    return pairs

  data.qpos[:] = default_qpos
  mujoco.mj_fwdPosition(model, data)
  structural = violations()
  across = {
    (g1, g2)
    for g1, g2 in structural
    if group[model.geom_bodyid[g1]] != group[model.geom_bodyid[g2]]
  }
  if across:
    names = [(model.geom(a).name, model.geom(b).name) for a, b in across]
    raise ValueError(
      f"the default pose violates the {cfg.clearance} m clearance between groups: {names}"
    )
  # Support area: the feet's bounding box in base xy (the feet do not move with the upper body).
  rb0, pb0 = data.xmat[base].reshape(3, 3).copy(), data.xpos[base].copy()
  foot_xy = np.array([(rb0.T @ (data.geom_xpos[g] - pb0))[:2] for g in feet])
  # The foot capsules lie along x: extend by their half-length.
  half_len = max(float(model.geom_size[g][1]) for g in feet)
  support_lo = foot_xy.min(0) - [half_len, 0.0] + cfg.com_margin
  support_hi = foot_xy.max(0) + [half_len, 0.0] - cfg.com_margin

  rejections = {"clearance": 0, "com": 0, "behind": 0}
  out: dict[str, list[np.ndarray]] = {
    k: [] for k in ("q", "lp", "lq", "rp", "rq", "tq")
  }
  default_joints = default_qpos[qadr]
  attempts = 0
  max_attempts = cfg.num_samples * cfg.max_attempts_factor
  # Sample 0 is the default pose itself: the goal an episode starts with.
  candidates = [default_joints.copy()]
  while len(out["q"]) < cfg.num_samples and attempts < max_attempts:
    if not candidates:
      batch = 1024
      uniform = rng.uniform(lo, hi, size=(batch, len(joint_names)))
      gauss = np.clip(
        default_joints + rng.normal(0.0, cfg.default_std, size=uniform.shape), lo, hi
      )
      pick = rng.random(batch) < cfg.default_mix
      candidates = list(np.where(pick[:, None], gauss, uniform))
    q = candidates.pop()
    attempts += 1
    data.qpos[:] = default_qpos
    data.qpos[qadr] = q
    # The cheap filters first (kinematics and CoM only); the collision search with a margin
    # costs ~0.5 ms per sample and runs only on the samples that survive them.
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    rb, pb = data.xmat[base].reshape(3, 3), data.xpos[base]
    com_b = rb.T @ (data.subtree_com[base] - pb)
    if np.any(com_b[:2] < support_lo) or np.any(com_b[:2] > support_hi):
      rejections["com"] += 1
      continue
    lp, lq = _pose_in_base(rb, pb, data.site_xpos[sites[0]], data.site_xmat[sites[0]])
    rp, rq = _pose_in_base(rb, pb, data.site_xpos[sites[1]], data.site_xmat[sites[1]])
    if min(lp[0], rp[0]) < cfg.behind_x and rng.random() > cfg.behind_keep_prob:
      rejections["behind"] += 1
      continue
    mujoco.mj_collision(model, data)
    if violations() - structural:
      rejections["clearance"] += 1
      continue
    _, tq = _pose_in_base(rb, pb, data.xpos[torso], data.xmat[torso])
    for k, v in zip(out, (q, lp, lq, rp, rq, tq), strict=True):
      out[k].append(np.asarray(v, dtype=np.float32))

  if len(out["q"]) < cfg.num_samples:
    raise RuntimeError(
      f"goal bank: only {len(out['q'])} of {cfg.num_samples} samples accepted after "
      f"{attempts} draws; rejections {rejections}. Loosen GoalBankCfg."
    )
  t = {k: torch.from_numpy(np.stack(v)) for k, v in out.items()}
  return GoalBank(
    joint_names=tuple(joint_names),
    joint_pos=t["q"],
    left_pos=t["lp"],
    left_quat=t["lq"],
    right_pos=t["rp"],
    right_quat=t["rq"],
    torso_quat=t["tq"],
    acceptance_rate=len(out["q"]) / attempts,
    rejections=rejections,
  )
