# Upper-body goal tracking (Kangaroo)

A reusable skill: give the upper body a goal, and the policy drives the waist and both arms
there smoothly, without self-collisions, while the robot stands on its own legs. It is meant to
sit under other policies, teleoperation or a planner, and later to be the upper half of a
whole-body controller.

Task: `Mjlab-UpperBody-Tracking-Pal-Kangaroo-Grippers`

```bash
uv run train Mjlab-UpperBody-Tracking-Pal-Kangaroo-Grippers --env.scene.num-envs 4096
uv run play  Mjlab-UpperBody-Tracking-Pal-Kangaroo-Grippers --checkpoint-file <run>/model_<it>.pt
uv run pytest tests/test_upper_body_tracking.py
```

## Interface

| | |
| --- | --- |
| Goal | Left TCP pose, right TCP pose, torso (`pelvis_2_link`) orientation, all in `base_link`. |
| TCP | `arm_{left,right}_7_link` + 0.148 m along its z (sites `tcp_left`, `tcp_right`). The gripper points along the TCP's z. |
| Action | 16 joints: `pelvis_1` (roll), `pelvis_2` (yaw), `arm_left_1..7`, `arm_right_1..7`. Delta joint targets, at most half of PAL's joint speed limits. |
| Not driven | Legs (held by stiff joint PDs at the standing pose), grippers (held at default; open/close them from outside). |
| Rate | 50 Hz. |

## How goals are generated (`mdp/commands.py`, `mdp/goal_bank.py`)

Goals come from a **goal bank**. Configurations are sampled in joint space and mapped through
forward kinematics, so every goal is reachable. Each sample is rejected if:
- **Clearance:** bodies of different groups (left arm with gripper, right arm with gripper, the
  rest) come closer than 2 cm. Inside one group, only penetration is rejected: the joint limits
  already decide how close an arm's own links get (the wrist links sit 27 mm apart at the
  default pose).
- **Balance:** the centre of mass leaves the feet, minus 3 cm. That would tip the stiff-legged
  robot over.

Hands-behind-the-back poses are kept, but made 4x rarer. Building the 20,000-sample bank takes
about 18 s at env creation. All three goals of a sample come from
one configuration, so they are jointly feasible. Sample 0 is the default pose.

An episode starts with the goal at the default pose. It then runs segments: draw a new bank
sample and either **step** there (planner or waypoint style) or **move** there on a min-jerk
path at 0.1-0.5 m/s (teleoperation or streaming style). Then hold for 5 s.

## Observations (actor, 103-D; the deployment contract)

| Term | Dim | Meaning |
| --- | --- | --- |
| `joint_pos` | 16 | joint position minus default |
| `joint_vel` | 16 | joint velocity |
| `last_action` | 16 | raw last action |
| `joint_target_rel` | 16 | delta action's commanded target minus default |
| `goal_tcp_pos_b` | 6 | goal positions, left then right |
| `goal_tcp_rot6d_b` | 12 | goal orientations, rot6d = matrix columns 0 and 1 |
| `goal_torso_rot6d_b` | 6 | torso goal orientation, rot6d |
| `tcp_pos_error_b` | 6 | goal minus current TCP position |
| `tcp_rot_error_b` | 6 | axis-angle of `R_goal R_cur^T` per TCP |
| `torso_rot_error_b` | 3 | axis-angle of `R_goal R_cur^T` for the torso |

The URDF that `pal_policy_inferer` uses (KDL) and this MJCF give identical TCP and torso poses:
0.00 mm and 0.000 deg over 20 random configurations (checked 2026-11-27).

## Rewards

- Tracking: `exp(-(e/std)^2)` with a coarse and a fine kernel per hand, for position (0.2 m /
  3 cm) and orientation (0.6 / 0.15 rad, plus a far 2.0 rad kernel), plus torso orientation (0.2 rad).
- Smoothness: action rate, joint velocity and acceleration.
- Limits: joint limits; torque above 80 % of the effort limit.
- Collisions: arm-vs-robot contacts (contact sensor); approach to the trunk keep-out box.
- Balance: base angular velocity; falling over (base tilt > 20 deg) ends the episode at −50.

## Domain randomisation

- PD gains ±20 %.
- Joint friction 0–1 N·m and damping 0–0.1.
- 0–0.5 kg payload on each hand.
- ±5 mrad encoder bias.
- Velocity pushes of the base every 4–8 s.
- Observation noise.

## Extension points

- **Joint-space goals**: the bank keeps each sample's joint configuration (`GoalBank.joint_pos`,
  `UpperBodyGoalCommand.target_index`). A joint-target term and a mask that chooses which goals
  are active would give one policy both interfaces (as in HOVER).
- **Per-hand masking**: for tasks where only one hand matters.
- **Goal velocity**: an extra input for streamed goals (teleoperation).
- **Environment collisions**: see the collision-avoidance research notes.

## Deployment

See `pal-policy-deployment`, task `upper-body-tracking` (robot `upper_body_nojaw_nogravcomp`).
Goals arrive as a `geometry_msgs/PoseArray` on `/upper_body/goal`: `[left TCP, right TCP, torso]`
in `base_link`. `scripts/upper_body_goal_markers.py` gives you RViz markers, or `~demo:=circle`
for a scripted test.
