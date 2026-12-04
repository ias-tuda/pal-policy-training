"""The upper-body goal tracker: goal bank, goal motion, delta action and observation contract."""

import math

import mujoco
import numpy as np
import pytest
import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from mjlab.scene import Scene, SceneCfg
from mjlab.terrains import TerrainEntityCfg
from pal_mjlab.tasks.upper_body import mdp
from pal_mjlab.tasks.upper_body.kangaroo.env_cfg import (
  ACTOR_TERMS,
  COMMAND,
  CONTROL_DT,
  POLICY_JOINTS,
  kangaroo_standing_upper_body_robot_cfg,
  kangaroo_upper_body_tracking_env_cfg,
)

# -- pure math ---------------------------------------------------------------------------------


def test_min_jerk_starts_and_ends_at_rest():
  p = torch.tensor([0.0, 1.0, -0.5, 2.0])
  assert torch.allclose(mdp.min_jerk(p), torch.tensor([0.0, 1.0, 0.0, 1.0]))
  # Zero slope at both ends.
  eps = 1e-3
  for x in (0.0, 1.0 - eps):
    d = (mdp.min_jerk(torch.tensor(x + eps)) - mdp.min_jerk(torch.tensor(x))) / eps
    assert abs(d.item()) < 0.01


def test_slerp_endpoints_and_shortest_arc():
  q0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
  half = math.sqrt(0.5)
  q1 = torch.tensor([[half, 0.0, 0.0, half]])  # 90 deg about z
  assert torch.allclose(mdp.quat_slerp_batch(q0, q1, torch.tensor([0.0])), q0)
  assert torch.allclose(
    mdp.quat_slerp_batch(q0, q1, torch.tensor([1.0])), q1, atol=1e-6
  )
  mid = mdp.quat_slerp_batch(q0, q1, torch.tensor([0.5]))
  assert torch.allclose(mid.norm(dim=-1), torch.ones(1))
  angle = 2 * torch.acos(mid[0, 0])
  assert abs(angle.item() - math.pi / 4) < 1e-5
  # -q1 is the same rotation: slerp must not take the long way round.
  mid_neg = mdp.quat_slerp_batch(q0, -q1, torch.tensor([0.5]))
  assert torch.allclose(mid_neg.abs(), mid.abs(), atol=1e-6)


def test_rot6d_is_the_first_two_matrix_columns():
  half = math.sqrt(0.5)
  q = torch.tensor([[half, 0.0, 0.0, half]])  # x -> y, y -> -x
  r = mdp.rot6d(q)[0]
  assert torch.allclose(r, torch.tensor([0.0, 1.0, 0.0, -1.0, 0.0, 0.0]), atol=1e-6)


# -- goal bank (CPU) ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def bank_setup():
  cfg = kangaroo_standing_upper_body_robot_cfg()
  model = Scene(
    SceneCfg(
      num_envs=1,
      env_spacing=0.0,
      entities={"robot": cfg},
      terrain=TerrainEntityCfg(terrain_type="plane"),
    ),
    "cpu",
  ).compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  ranges = np.array(
    [model.jnt_range[model.joint("robot/" + n).id] for n in POLICY_JOINTS]
  )
  centre, half = ranges.mean(1), (ranges[:, 1] - ranges[:, 0]) / 2 * 0.9
  soft = np.stack([centre - half, centre + half], 1)
  bank_cfg = mdp.GoalBankCfg(num_samples=500, seed=1)
  bank = mdp.build_goal_bank(
    model,
    data.qpos.copy(),
    POLICY_JOINTS,
    soft,
    bank_cfg,
    base_body="base_link",
    torso_body="pelvis_2_link",
    left_site="tcp_left",
    right_site="tcp_right",
  )
  return model, data.qpos.copy(), soft, bank, bank_cfg


def test_bank_sample_zero_is_the_default_pose(bank_setup):
  model, qpos0, _, bank, _ = bank_setup
  qadr = [model.jnt_qposadr[model.joint("robot/" + n).id] for n in POLICY_JOINTS]
  assert np.allclose(bank.joint_pos[0].numpy(), qpos0[qadr], atol=1e-6)


def test_bank_samples_stay_in_the_soft_range(bank_setup):
  _, _, soft, bank, _ = bank_setup
  q = bank.joint_pos.numpy()
  assert np.all(q >= soft[:, 0] - 1e-6) and np.all(q <= soft[:, 1] + 1e-6)


def test_bank_samples_keep_clearance_and_balance(bank_setup):
  """Re-check samples on the CPU model with an independent method (mj_geomDistance): bodies of
  different groups (left arm, right arm, rest) are at least ``clearance`` apart, nothing
  penetrates beyond the default pose's structural contacts, and the CoM stays over the feet."""
  model, qpos0, _, bank, cfg = bank_setup
  data = mujoco.MjData(model)
  base = model.body("robot/base_link").id
  robot = {
    b for b in range(model.nbody) if model.body_rootid[b] == model.body_rootid[base]
  }
  qadr = [model.jnt_qposadr[model.joint("robot/" + n).id] for n in POLICY_JOINTS]

  def subtree(root):
    out = set()
    for b in robot:
      a = b
      while a != 0:
        if a == root:
          out.add(b)
          break
        a = model.body_parentid[a]
    return out

  left = subtree(model.body("robot/arm_left_1_link").id)
  right = subtree(model.body("robot/arm_right_1_link").id)
  live = [
    g
    for g in range(model.ngeom)
    if model.geom_bodyid[g] in robot
    and (model.geom_contype[g] or model.geom_conaffinity[g])
  ]
  geoms_of = {
    name: [g for g in live if model.geom_bodyid[g] in bodies]
    for name, bodies in (("left", left), ("right", right))
  }
  rest = [g for g in live if model.geom_bodyid[g] not in left | right]
  excluded = {int(sig) for sig in model.exclude_signature}

  def collides(a, b):
    """Whether MuJoCo checks this pair at all: compatible bits, not parent/child, not excluded."""
    ba, bb = int(model.geom_bodyid[a]), int(model.geom_bodyid[b])
    bits = (model.geom_contype[a] & model.geom_conaffinity[b]) or (
      model.geom_contype[b] & model.geom_conaffinity[a]
    )
    family = model.body_parentid[ba] == bb or model.body_parentid[bb] == ba
    signature = {(ba << 16) + bb, (bb << 16) + ba}
    return bool(bits) and not family and not (signature & excluded)

  candidates = [(a, b) for a in geoms_of["left"] for b in geoms_of["right"] + rest] + [
    (a, b) for a in geoms_of["right"] for b in rest
  ]
  across = [(a, b) for a, b in candidates if collides(a, b)]
  fromto = np.zeros(6)

  def distance(a, b):
    """Signed distance of two geoms, up to 0.1 m.

    MuJoCo 3.11's mj_geomDistance sometimes returns exactly 0.0 for mesh pairs that are far
    apart (measured: 66-142 mm), while its closest points in ``fromto`` are right. Whenever
    it returns a non-zero value, that value equals the ``fromto`` gap. So a 0.0 is replaced by
    the gap; negative values (penetration) are kept.
    """
    d = mujoco.mj_geomDistance(model, data, a, b, 0.1, fromto)
    return float(np.linalg.norm(fromto[:3] - fromto[3:])) if d == 0.0 else d

  def contacts():
    out = set()
    for k in range(data.ncon):
      g1, g2 = data.contact[k].geom1, data.contact[k].geom2
      if model.geom_bodyid[g1] in robot and model.geom_bodyid[g2] in robot:
        out.add((min(g1, g2), max(g1, g2)))
    return out

  data.qpos[:] = qpos0
  mujoco.mj_fwdPosition(model, data)
  structural = contacts()
  for q in bank.joint_pos.numpy()[:100]:
    data.qpos[:] = qpos0
    data.qpos[qadr] = q
    mujoco.mj_fwdPosition(model, data)
    assert not (contacts() - structural)
    closest = min(distance(a, b) for a, b in across)
    # A few mm of slack: mj_geomDistance and the margin-based contact search of the bank use
    # different algorithms on the same convex meshes.
    assert closest > cfg.clearance - 0.003, closest
    com = data.subtree_com[base]
    # The feet span x -0.13..0.06 and y +-0.21 m at the default pose; CoM stays inside.
    assert -0.13 < com[0] < 0.06 and abs(com[1]) < 0.21


def test_bank_quaternions_are_unit_and_w_positive(bank_setup):
  bank = bank_setup[3]
  for q in (bank.left_quat, bank.right_quat, bank.torso_quat):
    assert torch.allclose(q.norm(dim=-1), torch.ones(len(q)), atol=1e-5)
    assert torch.all(q[:, 0] >= 0)


# -- environment -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def env():
  cfg = kangaroo_upper_body_tracking_env_cfg()
  cfg.scene.num_envs = 8
  cfg.commands[COMMAND].bank = mdp.GoalBankCfg(num_samples=500)
  cfg.events.pop("push")
  e = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  e.reset()
  yield e
  e.close()


def test_actor_layout_is_the_deployment_contract(env):
  names = env.observation_manager.active_terms["actor"]
  assert tuple(names) == ACTOR_TERMS
  dims = dict(
    zip(names, env.observation_manager.group_obs_term_dim["actor"], strict=True)
  )
  expected = {
    "joint_pos": 16,
    "joint_vel": 16,
    "last_action": 16,
    "joint_target_rel": 16,
    "goal_tcp_pos_b": 6,
    "goal_tcp_rot6d_b": 12,
    "goal_torso_rot6d_b": 6,
    "tcp_pos_error_b": 6,
    "tcp_rot_error_b": 6,
    "torso_rot_error_b": 3,
  }
  assert {k: int(np.prod(v)) for k, v in dims.items()} == expected


def test_action_joints_are_in_deployer_order(env):
  term = env.action_manager.get_term("joint_pos")
  assert tuple(term.target_names) == POLICY_JOINTS


def test_episode_starts_with_the_goal_at_the_current_pose(env):
  env.reset()
  cmd = env.command_manager.get_term(COMMAND)
  errors = cmd.errors()
  assert errors["left_pos"].max() < 0.05 and errors["right_pos"].max() < 0.05
  assert errors["torso_ori"].max() < 0.1


def test_delta_action_moves_at_the_rate_and_stops_at_the_soft_limit(env):
  env.reset()
  term = env.action_manager.get_term("joint_pos")
  robot = env.scene["robot"]
  start = term.commanded_target.clone()
  act = torch.ones(env.num_envs, term.action_dim, device=env.device)
  env.step(act)
  step = term.commanded_target - start
  upper = robot.data.soft_joint_pos_limits[:, term.target_ids, 1]
  expected = torch.minimum(start + term.scale, upper) - start
  assert torch.allclose(step, expected, atol=1e-6)
  # Arm 1-2 at half of 1.95 rad/s, 50 Hz.
  i = POLICY_JOINTS.index("arm_left_1_joint")
  assert abs(term.scale[0, i].item() - 1.95 * 0.5 * CONTROL_DT) < 1e-9
  for _ in range(400):
    env.step(act)
  assert torch.all(term.commanded_target <= upper + 1e-6)
  env.reset()


def test_moving_goals_are_continuous(env):
  """Within a move, the goal travels at most a bounded distance per step: no teleporting."""
  env.reset()
  cmd = env.command_manager.get_term(COMMAND)
  zero = torch.zeros(
    env.num_envs, env.action_manager.total_action_dim, device=env.device
  )
  speed_max = cmd.cfg.move_speed_range[1] * 1.875  # min-jerk peak / mean
  prev = cmd.goal.clone()
  prev_end = cmd._end.clone()
  for _ in range(300):
    env.step(zero)
    same_segment = torch.all(cmd._end == prev_end, dim=-1) & (cmd._duration > 0)
    jump = (cmd.goal[:, 0:3] - prev[:, 0:3]).norm(dim=-1)
    assert torch.all(jump[same_segment] <= speed_max * env.step_dt * 1.05 + 1e-5)
    prev, prev_end = cmd.goal.clone(), cmd._end.clone()
  env.reset()


def test_goal_stays_put_for_five_seconds(env):
  """A new target is drawn no sooner than 5 s after the previous one."""
  env.reset()
  cmd = env.command_manager.get_term(COMMAND)
  zero = torch.zeros(
    env.num_envs, env.action_manager.total_action_dim, device=env.device
  )
  since = torch.zeros(env.num_envs, device=env.device)
  prev = cmd.target_index.clone()
  changes = 0
  for _ in range(600):
    env.step(zero)
    since += env.step_dt
    changed = cmd.target_index != prev
    assert torch.all(since[changed] >= 5.0 - 1e-4)
    changes += int(changed.sum())
    since[changed] = 0.0
    prev = cmd.target_index.clone()
  assert changes > 0
  env.reset()


# -- rewards -----------------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["left", "right"])
def test_orientation_reward_reaches_far_goals(side):
  """Regression (ub-v1): a typical goal is ~1.9 rad from the hand's orientation. With only the
  0.6 and 0.15 rad kernels the reward there was ~0 and flat, and orientation was never learned."""

  def reward(error: float) -> float:
    return sum(
      t.weight * math.exp(-((error / t.params["std"]) ** 2))
      for t in kangaroo_upper_body_tracking_env_cfg().rewards.values()
      if t.params.get("error_key") == f"{side}_ori"
    )

  assert reward(1.9) > 0.2
  assert reward(1.4) - reward(1.9) > 0.1
