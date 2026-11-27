"""Evaluate an upper-body goal-tracking checkpoint.

Runs the task's play configuration (no observation noise, no pushes unless --pushes) for
--seconds and reports tracking errors split by what the goal is doing:

* settled: the goal has been still for at least --settle seconds (steady-state accuracy),
* moving:  the goal is travelling along a "move" segment (how far the hands lag behind),

plus falls, self-contacts and how close the joints run to their torque limits.

  uv run python scripts/eval_upper_body.py --checkpoint logs/rsl_rl/kangaroo_upper_body_tracking/<run>/model_1499.pt
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path

import pal_mjlab.tasks  # noqa: F401  # Populates the task registry.
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from pal_mjlab.tasks.upper_body.kangaroo.env_cfg import (
  COMMAND,
  JOINT_EFFORT_LIMITS,
  POLICY_JOINTS,
  SELF_CONTACT_SENSOR,
)

TASK = "Mjlab-UpperBody-Tracking-Pal-Kangaroo-Grippers"


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--num-envs", type=int, default=1024)
  p.add_argument("--seconds", type=float, default=30.0)
  p.add_argument("--settle", type=float, default=1.0)
  p.add_argument("--pushes", action="store_true", help="keep the training pushes")
  p.add_argument("--device", default="cuda")
  p.add_argument("--out", type=Path, default=None, help="write the summary as JSON")
  args = p.parse_args()

  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = args.num_envs
  cfg.episode_length_s = args.seconds + 1.0
  if args.pushes:
    cfg.events.update(load_env_cfg(TASK, play=False).events)
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=None)
  runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(load_rl_cfg(TASK)), device=args.device)
  runner.load(
    str(args.checkpoint),
    load_cfg={"actor": True},
    strict=True,
    map_location=args.device,
  )
  policy = runner.get_inference_policy(device=args.device)

  cmd = env.command_manager.get_term(COMMAND)
  robot = env.scene["robot"]
  sensor = env.scene[SELF_CONTACT_SENSOR]
  joint_ids, names = robot.find_joints(POLICY_JOINTS, preserve_order=True)
  limits = torch.tensor(
    [
      next(v for k, v in JOINT_EFFORT_LIMITS.items() if re.fullmatch(k, n))
      for n in names
    ],
    device=env.device,
  )

  keys = ("left_pos", "right_pos", "left_ori", "right_ori", "torso_ori")
  settled = {k: [] for k in keys}
  moving = {k: [] for k in keys}
  falls = 0
  contact_steps = 0
  torque_frac = []
  joint_speed = []

  obs = wrapped.get_observations()
  steps = int(args.seconds / env.step_dt)
  with torch.inference_mode():
    for _ in range(steps):
      obs, _, dones, extras = wrapped.step(policy(obs))
      e = cmd.errors()
      since_arrival = cmd._elapsed - cmd._duration
      is_settled = since_arrival >= args.settle
      is_moving = (cmd._duration > 0) & (cmd._elapsed < cmd._duration)
      for k in keys:
        settled[k].append(e[k][is_settled])
        moving[k].append(e[k][is_moving])
      term = env.termination_manager
      falls += int(term.get_term("fell").sum())
      contact_steps += int((sensor.data.found.sum(-1) > 0).sum())
      tau = robot.data.qfrc_actuator[:, joint_ids].abs() / limits
      torque_frac.append(tau.amax(dim=-1))
      joint_speed.append(robot.data.joint_vel[:, joint_ids].abs().amax(dim=-1))

  def stats(xs: list[torch.Tensor]) -> dict[str, float]:
    x = torch.cat(xs).float()
    if x.numel() == 0:
      return {}
    q = torch.quantile(x, torch.tensor([0.5, 0.9], device=x.device))
    return {"median": q[0].item(), "p90": q[1].item(), "mean": x.mean().item()}

  def success(xs: dict, pos: float, ori: float) -> float:
    ok = (
      (torch.cat(xs["left_pos"]) < pos)
      & (torch.cat(xs["right_pos"]) < pos)
      & (torch.cat(xs["left_ori"]) < ori)
      & (torch.cat(xs["right_ori"]) < ori)
    )
    return ok.float().mean().item()

  env_seconds = steps * env.step_dt * env.num_envs
  tf = torch.cat(torque_frac)
  summary = {
    "checkpoint": str(args.checkpoint),
    "env_seconds": env_seconds,
    "settled": {k: stats(v) for k, v in settled.items()},
    "moving": {k: stats(v) for k, v in moving.items()},
    "settled_success_3cm_0.2rad": success(settled, 0.03, 0.2),
    "settled_success_5cm_0.3rad": success(settled, 0.05, 0.3),
    "falls_per_hour": falls / env_seconds * 3600.0,
    "self_contact_fraction": contact_steps / (steps * env.num_envs),
    "torque_frac_p99": torch.quantile(tf, 0.99).item(),
    "joint_speed_p99": torch.quantile(torch.cat(joint_speed), 0.99).item(),
  }
  print(json.dumps(summary, indent=2))
  if args.out:
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
  env.close()


if __name__ == "__main__":
  main()
