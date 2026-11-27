"""Upper-body goal tracking: a reusable skill that drives the waist and both arms to Cartesian goals.

The policy gets a goal for each hand (TCP position and orientation) and for the torso
(orientation), all in ``base_link``'s frame, and outputs joint commands for the waist and both
arms. It is meant as the lower layer under other policies, teleoperation or a planner, and later
as the upper half of a whole-body controller. See ``kangaroo/env_cfg.py`` for the task and
``mdp/commands.py`` for how goals are generated.
"""
