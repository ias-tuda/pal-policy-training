"""Kangaroo upper-body goal tracking, standing on its own legs.

The policy drives the waist (``pelvis_1`` roll, ``pelvis_2`` yaw) and both 7-DoF arms, 16 joints.
The legs are held at the standing pose by stiff joint PDs, as on the robot when the upper body
runs a policy; the grippers are held at their default and are left to whoever uses the skill.

Robot and deployment contract
-----------------------------
* Plant: the tabletop grippers model (trunk, upper-arm and gripper colliders) with the G20 arm
  and waist gains and no gravity compensation -- the deployer's ``upper_body_nogravcomp`` mode,
  which reads the gains from this run's ``params/env.yaml``.
* Action: `mdp.DeltaJointPositionAction`, the deployer's ``delta_joint_position``.
* Observation: see `ACTOR_TERMS`; the goal terms are new in the deployer (see the README).
* Control at 50 Hz (2 ms physics, decimation 10), like every deployed Kangaroo policy.
"""

from __future__ import annotations

import dataclasses
import math

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp as loco_mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from pal_mjlab.robots.pal_kangaroo.kangaroo_constants import (
  KANGAROO_LEG_ACTUATORS,
  get_kangaroo_grippers_tabletop_robot_cfg,
)
from pal_mjlab.tasks.manipulation.robots import KANGAROO_GRIPPERS
from pal_mjlab.tasks.upper_body import mdp

ROBOT = "robot"
COMMAND = "upper_body_goal"
SELF_CONTACT_SENSOR = "arm_self_contact"

SIM_TIMESTEP = 0.002
DECIMATION = 10
CONTROL_DT = SIM_TIMESTEP * DECIMATION

#: The policy's joints, in the order the deployer's ``upper_body`` robot lists them.
POLICY_JOINTS = (
  "pelvis_1_joint",
  "pelvis_2_joint",
  *(f"arm_left_{i}_joint" for i in range(1, 8)),
  *(f"arm_right_{i}_joint" for i in range(1, 8)),
)
_POLICY_REGEX = (
  r"pelvis_[12]_joint",
  r"arm_left_[1-7]_joint",
  r"arm_right_[1-7]_joint",
)

#: PAL's joint speed limits, rad/s (URDF; the arm's as in `KANGAROO_GRIPPERS`). The waist has
#: the shoulder's, as the deployed upper-body policy did.
JOINT_SPEED_LIMITS = {
  r"pelvis_[12]_joint": 1.95,
  r"arm_.*_[12]_joint": 1.95,
  r"arm_.*_[3-7]_joint": 2.35,
}
#: The actuators' effort limits, N.m (`kangaroo_constants`: S_PLUS 50 on arm 1-2 and the waist,
#: S_MINUS / XS 25 on arm 3-7).
JOINT_EFFORT_LIMITS = {
  r"pelvis_[12]_joint": 50.0,
  r"arm_.*_[12]_joint": 50.0,
  r"arm_.*_[3-7]_joint": 25.0,
}
#: Fraction of the speed limit the policy may command. 0.5 caps the TCP at roughly 0.7 m/s:
#: brisk, and still well inside what the joints can do, for a first deployment.
DEFAULT_SPEED_FRACTION = 0.5

#: Stiff joint PDs holding the legs at the standing pose: the deployed standing upper-body
#: policy's (`kangaroo_grasp_upper_body_standing`, env.yaml). K, D, effort per joint group.
_LEG_HOLD = {
  r"leg_.*_1_joint": (3000.0, 34.868, 80.0),
  r"leg_.*_2_joint": (3000.0, 34.868, 230.0),
  r"leg_.*_3_joint": (3000.0, 34.868, 139.0),
  r"leg_.*_4_joint": (900.0, 10.462, 140.0),
  r"leg_.*_5_joint": (900.0, 10.462, 82.0),
  r"leg_.*_length_joint": (48000.0, 557.905, 1100.0),
}


def _stiff_leg_actuators() -> tuple[BuiltinPositionActuatorCfg, ...]:
  out = []
  for act in KANGAROO_LEG_ACTUATORS:
    (pattern,) = act.target_names_expr
    k, d, effort = _LEG_HOLD[pattern]
    out.append(dataclasses.replace(act, stiffness=k, damping=d, effort_limit=effort))
  return tuple(out)


def kangaroo_standing_upper_body_robot_cfg(gains: str = "G20") -> EntityCfg:
  """The tabletop grippers robot on gain code ``gains``, with stiffly held legs."""
  cfg = get_kangaroo_grippers_tabletop_robot_cfg(gains=gains)
  legs = _stiff_leg_actuators()
  n = len(KANGAROO_LEG_ACTUATORS)
  assert cfg.articulation is not None
  assert all(
    a.target_names_expr == b.target_names_expr
    for a, b in zip(cfg.articulation.actuators[:n], KANGAROO_LEG_ACTUATORS, strict=True)
  ), "leg actuators are expected first"
  articulation = dataclasses.replace(
    cfg.articulation, actuators=legs + tuple(cfg.articulation.actuators[n:])
  )
  return dataclasses.replace(cfg, articulation=articulation)


def _policy_joints() -> SceneEntityCfg:
  return SceneEntityCfg(ROBOT, joint_names=POLICY_JOINTS, preserve_order=True)


def _actor_terms() -> dict[str, ObservationTermCfg]:
  joints = _policy_joints()
  goal = {"command_name": COMMAND}
  return {
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      params={"asset_cfg": joints},
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      params={"asset_cfg": joints},
      noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "last_action": ObservationTermCfg(func=mdp.last_action),
    "joint_target_rel": ObservationTermCfg(func=mdp.joint_target_rel),
    "goal_tcp_pos_b": ObservationTermCfg(func=mdp.goal_tcp_pos_b, params=goal),
    "goal_tcp_rot6d_b": ObservationTermCfg(func=mdp.goal_tcp_rot6d_b, params=goal),
    "goal_torso_rot6d_b": ObservationTermCfg(func=mdp.goal_torso_rot6d_b, params=goal),
    "tcp_pos_error_b": ObservationTermCfg(
      func=mdp.tcp_pos_error_b, params=goal, noise=Unoise(n_min=-0.005, n_max=0.005)
    ),
    "tcp_rot_error_b": ObservationTermCfg(
      func=mdp.tcp_rot_error_b, params=goal, noise=Unoise(n_min=-0.02, n_max=0.02)
    ),
    "torso_rot_error_b": ObservationTermCfg(
      func=mdp.torso_rot_error_b, params=goal, noise=Unoise(n_min=-0.01, n_max=0.01)
    ),
  }


#: The actor's terms in order: the deployment contract.
ACTOR_TERMS = tuple(_actor_terms())


def _rewards() -> dict[str, RewardTermCfg]:
  joints = _policy_joints()

  def track(key: str, std: float, weight: float) -> RewardTermCfg:
    return RewardTermCfg(
      func=mdp.tracking_exp,
      weight=weight,
      params={"command_name": COMMAND, "error_key": key, "std": std},
    )

  return {
    # Tracking: a coarse and a fine kernel per hand position, the same for orientation.
    # Orientation has a third, far kernel: bank goals are ~1.9 rad from the hand on average,
    # where the 0.6 rad kernel is flat at ~0 (ub-v1 never learned orientation).
    "left_pos": track("left_pos", 0.20, 1.0),
    "left_pos_fine": track("left_pos", 0.03, 1.0),
    "right_pos": track("right_pos", 0.20, 1.0),
    "right_pos_fine": track("right_pos", 0.03, 1.0),
    "left_ori_far": track("left_ori", 2.0, 1.0),
    "right_ori_far": track("right_ori", 2.0, 1.0),
    "left_ori": track("left_ori", 0.6, 0.5),
    "left_ori_fine": track("left_ori", 0.15, 0.5),
    "right_ori": track("right_ori", 0.6, 0.5),
    "right_ori_fine": track("right_ori", 0.15, 0.5),
    "torso_ori": track("torso_ori", 0.2, 0.5),
    # Smoothness and the hardware's envelope.
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
    "joint_vel": RewardTermCfg(
      func=mdp.joint_vel_l2, weight=-0.005, params={"asset_cfg": joints}
    ),
    "joint_acc": RewardTermCfg(
      func=mdp.joint_acc_l2, weight=-1.0e-6, params={"asset_cfg": joints}
    ),
    "joint_pos_limits": RewardTermCfg(
      func=mdp.joint_pos_limits, weight=-5.0, params={"asset_cfg": joints}
    ),
    "effort": RewardTermCfg(
      func=mdp.effort_hinge,
      weight=-5.0,
      params={
        "asset_cfg": joints,
        "effort_limits": JOINT_EFFORT_LIMITS,
        "threshold": 0.8,
      },
    ),
    # Self-collision: contacts are punished, and so is the approach to the trunk.
    "self_contact": RewardTermCfg(
      func=loco_mdp.self_collision_cost,
      weight=-1.0,
      params={"sensor_name": SELF_CONTACT_SENSOR},
    ),
    "trunk_clearance": RewardTermCfg(
      func=mdp.keepout_box_penalty,
      weight=-0.5,
      params={
        "center": KANGAROO_GRIPPERS.trunk_keepout.center,
        "half_extents": KANGAROO_GRIPPERS.trunk_keepout.half_extents,
        "margin": KANGAROO_GRIPPERS.trunk_keepout.margin,
        "reference_body": KANGAROO_GRIPPERS.trunk_keepout.reference_body,
        "asset_cfg": SceneEntityCfg(
          ROBOT, body_names=KANGAROO_GRIPPERS.trunk_keepout.body_name_regex
        ),
      },
    ),
    # Balance: the base should not rock, and falling over ends the episode at a cost.
    "base_ang_vel": RewardTermCfg(
      func=loco_mdp.body_angular_velocity_penalty,
      weight=-0.05,
      params={"asset_cfg": SceneEntityCfg(ROBOT, body_names=("base_link",))},
    ),
    "terminated": RewardTermCfg(func=mdp.is_terminated, weight=-50.0),
  }


def kangaroo_upper_body_tracking_env_cfg(
  play: bool = False,
  speed_fraction: float = DEFAULT_SPEED_FRACTION,
  gains: str = "G20",
  command_cfg: CommandTermCfg | None = None,
) -> ManagerBasedRlEnvCfg:
  """The upper-body goal tracker on the standing Kangaroo."""
  if not 0.0 < speed_fraction <= 1.0:
    raise ValueError(f"speed_fraction must be in (0, 1], got {speed_fraction}")
  joints = _policy_joints()

  actor = _actor_terms()
  critic = {
    **{k: dataclasses.replace(v, noise=None) for k, v in actor.items()},
    "tcp_pos_b": ObservationTermCfg(
      func=mdp.tcp_pos_b, params={"command_name": COMMAND}
    ),
    "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
    "base_ang_vel": ObservationTermCfg(func=mdp.base_ang_vel),
    "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
  }
  observations = {
    "actor": ObservationGroupCfg(actor, enable_corruption=True, nan_policy="sanitize"),
    "critic": ObservationGroupCfg(
      critic, enable_corruption=False, nan_policy="sanitize"
    ),
  }

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": mdp.DeltaJointPositionActionCfg(
      entity_name=ROBOT,
      actuator_names=_POLICY_REGEX,
      preserve_order=True,
      scale={
        pattern: speed * speed_fraction * CONTROL_DT
        for pattern, speed in JOINT_SPEED_LIMITS.items()
      },
      use_default_offset=True,
    )
  }

  commands: dict[str, CommandTermCfg] = {
    COMMAND: command_cfg
    or mdp.UpperBodyGoalCommandCfg(entity_name=ROBOT, debug_vis=True)
  }

  events = {
    # Every joint to its default first (legs included: the four-bar needs its whole pose),
    # then every actuator told to hold it (see `hold_nominal_targets`), then a small jitter on
    # the policy's joints.
    "reset_to_default_pose": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (0.0, 0.0),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg(ROBOT, joint_names=(".*",)),
      },
    ),
    "hold_nominal_targets": EventTermCfg(func=mdp.hold_nominal_targets, mode="reset"),
    "reset_policy_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.03, 0.03),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": joints,
      },
    ),
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={"pose_range": {}, "velocity_range": {}},
    ),
    # Domain randomisation: actuation, friction, payload in the hands, encoder offsets, pushes.
    "pd_gains": EventTermCfg(
      func=dr.pd_gains,
      mode="startup",
      params={
        "asset_cfg": joints,
        "kp_range": (0.8, 1.2),
        "kd_range": (0.8, 1.2),
        "operation": "scale",
      },
    ),
    "joint_friction": EventTermCfg(
      func=dr.joint_friction,
      mode="startup",
      params={
        "asset_cfg": joints,
        "operation": "abs",
        "distribution": "uniform",
        "ranges": (0.0, 1.0),
      },
    ),
    "joint_damping": EventTermCfg(
      func=dr.joint_damping,
      mode="startup",
      params={
        "asset_cfg": joints,
        "operation": "abs",
        "distribution": "uniform",
        "ranges": (0.0, 0.1),
      },
    ),
    "hand_payload": EventTermCfg(
      func=dr.body_mass,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg(ROBOT, body_names=(r"arm_.*_7_link",)),
        "operation": "add",
        "distribution": "uniform",
        "ranges": (0.0, 0.5),
      },
    ),
    "encoder_bias": EventTermCfg(
      func=dr.encoder_bias,
      mode="reset",
      params={"asset_cfg": joints, "bias_range": (-0.005, 0.005)},
    ),
    "push": EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(4.0, 8.0),
      params={"velocity_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1)}},
    ),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.radians(20.0)}
    ),
    "non_finite_state": TerminationTermCfg(func=mdp.non_finite_state),
  }

  self_contact = ContactSensorCfg(
    name=SELF_CONTACT_SENSOR,
    # Each arm, gripper included, against the whole robot (other arm, trunk, legs, itself).
    primary=ContactMatch(
      mode="subtree", pattern=r"^arm_(left|right)_1_link$", entity=ROBOT
    ),
    secondary=ContactMatch(mode="subtree", pattern="base_link", entity=ROBOT),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={ROBOT: kangaroo_standing_upper_body_robot_cfg(gains)},
      sensors=(self_contact,),
      num_envs=1,
      env_spacing=2.5,
      extent=2.5,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=_rewards(),
    terminations=terminations,
    curriculum={},
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name=ROBOT,
      body_name="pelvis_2_link",
      distance=2.2,
      elevation=-10.0,
      azimuth=150.0,
    ),
    sim=SimulationCfg(
      nconmax=200,
      njmax=2000,
      mujoco=MujocoCfg(
        timestep=SIM_TIMESTEP,
        iterations=10,
        ls_iterations=20,
        impratio=10,
        cone="elliptic",
      ),
    ),
    decimation=DECIMATION,
    episode_length_s=20.0,
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push", None)
  return cfg
