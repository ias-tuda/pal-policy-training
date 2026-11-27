# Collision avoidance in learned upper-body / whole-body humanoid control

Literature survey for the Kangaroo upper-body goal tracker, 2026-11-27. It covers self-collision
and collisions with the environment or humans. Papers were checked against their arXiv, HAL or
EPFL pages; unverified details are marked as such.

## Summary

- **Most humanoid RL tracking and teleoperation works do nothing about collisions.** H2O,
  OmniH2O, HOVER, HumanPlus, AMO, FALCON, TWIST, GMT and ExBody2 only filter infeasible motions
  out of the training data. ExBody has a self-collision penalty. ConstrainedMimic (Stanford,
  2026) reports that such trackers still violate collision constraints, even with collision
  reward terms.
- **The field is converging on a hybrid:** shaping and geometric observations at training time,
  plus a light control-barrier-function (CBF) or velocity-damper **safety filter** at runtime.
  Recent work fine-tunes the policy with the filter in the loop (CoFiT, CBF-RL).
- **Gap in our setup:** goals come only from collision-free configurations, so the policy never
  practises the case that teleoperation or a planner will produce: a goal that *requires* a
  collision.

## Approaches

### 1. Reward shaping (contact penalties, distance penalties, termination)

Collisions are penalised by contact count or force, or by a smooth function of distance inside
a safety margin. Episodes can also terminate on collision.

- **ExBody** (Cheng et al., RSS 2024, arXiv 2402.16796) has a self-collision penalty.
- **Weihing & Eivazi** (arXiv 2607.15935, 2026), a reach-avoid benchmark on UR5e and Franka:
  termination plus a proximity penalty. The best agent still had 2.7 % self-collisions and
  4.8 % obstacle collisions. **Shaping alone does not reach zero.**

Pros and cons: trivial to add and free at runtime. Contact counts only signal after contact,
there are no guarantees, and a heavy penalty makes the policy timid.

**For us:** we already have a count penalty and a trunk keep-out box. Upgrade to a smooth barrier
over capsule pairs, `Σ relu(d_safe − d_ij)²`. mjlab's contact sensor reports penetration depth,
not distance before contact, so this needs our own batched capsule-distance kernel.

### 2. Geometric information as policy observations

The policy observes link-pair distances, a distance field, proximity rays or point clouds.

- **Weihing & Eivazi 2026:** per-link obstacle distances were "critical", cutting obstacle
  collisions from about 8 % to 4.5 %.
- **Ikeshima et al., IROS 2026** (arXiv 2610.29452): Euclidean distance field as observation,
  zero-shot to the real robot.
- **Kohlbrenner et al., 2026** (arXiv 2604.25554): proximity sensors as observation priors on
  an H1-2 upper body.
- **Agile But Safe** (He et al., RSS 2024, arXiv 2401.17583): ray distances plus a reach-avoid
  value function (quadruped).
- **Deep Reactive Policy** (CoRL 2025, arXiv 2509.06953): a point-cloud policy, learned from
  planner data.

Pros and cons: the policy learns to *anticipate*, for example by choosing a different elbow
configuration instead of stopping. Self-collision distances are a pure function of the joint
angles, so they need no perception. Obstacle observations need perception, and point-cloud RL
is expensive.

**For us:** observe the k smallest arm-pair capsule distances (hand–torso, hand–hand,
forearm–torso, hand–leg). The deployer computes them from FK. Later add sphere/capsule obstacles
with per-link distances.

### 3. Safety filters and shields around the learned policy

A small QP, `min ‖u − u_RL‖²` subject to `ḣ ≥ −γ h` with `h = d(q) − d_safe`. The velocity damper
of Faverjon & Tournassoud (ICRA 1987) is the kinematic version. Shields fall back to a safe
action, such as braking.

- **ConstrainedMimic** (Morton, Mohnot, Pavone; CoRL 2026; arXiv 2606.00374):
  - a kinematic CBF on the reference plus a torque-level CBF on the output, around *unmodified*
    TWIST2/SONIC on a G1, at more than 1 kHz;
  - only both filters together kept the minimum barrier positive (−0.41 unfiltered, +0.02 with
    both).
- **CoFiT** (Mohnot et al., arXiv 2610.02341): fine-tuning with the filter in the loop cut
  violation time by 91 % (TWIST2) and by 83 % on the hardware G1.
- **CBF-RL** (Yang, …, Ames; arXiv 2510.14959): filter plus barrier reward in training, so the
  policy can run without a filter. G1, IsaacLab.
- **SHIELD** (IROS 2025, arXiv 2505.11494): stochastic CBF over a learned G1 controller.
- **ATACOM** (Liu, Tateo, Bou-Ammar, Peters; **IAS**; CoRL 2021; arXiv 2404.09080): actions in
  the tangent space of the constraint manifold, safe *during* training. With learned ReDSDF
  distances on TIAGo++ (ICRA 2023, arXiv 2209.13308).
- Foundations:
  - Ames et al., ECC 2019 (CBF theory);
  - Singletary et al., L-CSS 2022 (kinematic CBFs, which match our Δq actions);
  - Alshiekh et al., AAAI 2018 (shielding);
  - Thumm & Althoff, ICRA 2022 (reachability fallback);
  - Kiemel & Kröger (ARMAR-6, braking fallback).

Pros and cons: explicit constraints, and obstacles can be added at runtime without retraining.
But the policy may fight the filter (fixed by in-loop fine-tuning), a reactive filter can get
stuck in local minima, and with impedance control the filter constrains the *commanded* motion,
not the executed one.

**For us:** a very good fit. Our action is a rate-limited Δq, so the native form is
`∇_q d_ij · Δq ≥ −γ (d_ij − d_safe)`. That is a QP with 16–18 variables and a few dozen
constraints, well under 1 ms in the ROS1 node.

### 4. Classical whole-body control with collision constraints

QP-based IK or inverse dynamics with prioritised tasks; pair distances enter as inequalities.

- Kanoun, Lamiraux, Wieber, T-RO 2011 (inequality tasks).
- Stasse et al., ICRA 2008 (HRP-2 self-collision).
- Quiroz-Omaña & Adorno, RA-L 2019.
- Khazoom et al., Humanoids 2022 (MIT Humanoid CBF WBC).
- Lee et al. 2026 (arXiv 2605.25546).
- **Jorgensen & Bhadeshiya, arXiv 2411.07534**: VR teleoperation of an upper body with relaxed
  barrier functions for self-collision. **Closest classical analogue to our teleoperation use
  case.**
- Totsila et al. 2025 (TIAGo++, OpenSoT, Coal capsule dampers).
- MPC: Haffemayer et al. (LAAS, `colmpc`).

PAL's own WBC is a hierarchical QP with self-collision handling. A third-party mirror of
`pal_wbc_utils` lists a `SelfCollisionSafetyKinematicTask`. **Unverified:** whether Kangaroo ships
with it; ask PAL.

**For us:** useful as a baseline (PAL WBC IK on the same goals) and as the template for the
runtime filter in approach 3.

### 5. Learned collision-distance models

Neural or polynomial distance functions: smooth, batched and differentiable.

- **ReDSDF** (Liu, …, Peters, Chalvatzaki; **IAS**; IROS 2022; arXiv 2203.04739): robot and
  human SDFs.
- Koptev, Figueroa, Billard: RA-L 2021 (iCub joint-space self-collision boundary as a QP
  constraint) and RA-L 2023 (neural joint-space SDF).
- Li et al., ICRA 2024 (Bernstein-polynomial link SDFs).
- cuRobo (sphere robot model, GPU queries).

**For us:** for self-collision, analytic capsules are simpler and exact enough. For humans,
ReDSDF and ATACOM are in-house IAS expertise and the best route to safe human–robot interaction.

### 6. Goal- and data-side handling

Collision-free goal sampling, curated or filtered motion data (H2O, ExBody2, GMT), retargeting
with hard non-penetration (OmniRetarget, arXiv 2509.26633), and collision-aware planner
references for a residual policy (Gonzalez & Sentis, arXiv 2608.10220).

These make the *target* safe, but not the *path*, and teleoperation goals are not under our
control.

**For us:** we do this already with the goal bank. Missing are path safety (e.g. hands swapping
sides) and **exposure to unsafe goals**, so the policy learns to stop at the boundary.

## What well-known humanoid works do

| Work | Self-collision | Environment | Notes |
|---|---|---|---|
| ExBody (RSS 2024) | penalty | – | |
| ExBody2 | – | – | data curation |
| H2O / OmniH2O | – | – | OmniH2O: "no guarantees or safety checks" for out-of-distribution goals |
| HOVER | – | – | falls only |
| HumanPlus, AMO, FALCON, TWIST, GMT | – | – | data filtering |
| Mobile-TeleVision | – (upper body by IK) | – | |
| Embrace Collisions | – | allows contact on purpose | counterpoint |
| ConstrainedMimic / CoFiT (2026) | CBF filters + fine-tuning | spheres, planes, cylinders | main RL-plus-filter references |
| CBF-RL (2025) | – | obstacles | filter in training |

## Recommendation for Kangaroo

1. **Distance-aware training.** This is the cheapest option and has no runtime dependencies.
   1. Build a capsule model of trunk, legs and arm links.
   2. Write a batched capsule-distance kernel and check it against `mj_geomDistance`.
   3. Add a barrier reward with `d_safe` of 3–5 cm.
   4. Observe the k smallest distances.
   5. Mix 10–20 % colliding or unreachable goals, plus side-swap sequences, into training.
   6. Evaluate the minimum distance and the "distance to goal at stop".
   7. Compute the same distances in the deployer (Pinocchio + Coal, or a port of the kernel).
2. **Runtime kinematic safety filter.** A velocity-damper or CBF QP on Δq in the ROS node.
   1. Start with self-collision only; add obstacle and human primitives from perception later.
   2. Port a closed-form version into training and fine-tune with it in the loop (CoFiT-style).
   3. This is also the natural merge point with the locomotion policy later.
3. **Environment obstacles as observations.**
   1. Randomised sphere or capsule obstacles near the goals and paths.
   2. Per-link obstacle distances as observations.
   3. Later, ReDSDF / an EDF for humans and scenes (IAS expertise).

## References

1. Faverjon & Tournassoud, ICRA 1987 (velocity damper; full text not accessed).
2. Kanoun, Lamiraux, Wieber, T-RO 27(4), 2011. https://hal.archives-ouvertes.fr/hal-00486755
3. Stasse et al., ICRA 2008. https://hal-lirmm.ccsd.cnrs.fr/lirmm-00798791
4. Quiroz-Omaña & Adorno, RA-L 2019. https://arxiv.org/abs/1906.07322
5. Ames et al., Control Barrier Functions: Theory and Applications, ECC 2019. https://arxiv.org/abs/1903.11199
6. Singletary, Kolathaya, Ames, Safety-Critical Kinematic Control of Robotic Systems, L-CSS 2022. https://arxiv.org/abs/2009.09100
7. Khazoom et al., Humanoid Self-Collision Avoidance Using WBC with CBFs, Humanoids 2022. https://arxiv.org/abs/2207.00692
8. Jorgensen & Bhadeshiya, VR Teleoperation ... Relaxed Barrier Functions for Self-Collision Avoidance, 2024. https://arxiv.org/abs/2411.07534
9. Lee et al., Safety-Critical WBC for Humanoids via ISSf CBFs, 2026. https://arxiv.org/abs/2605.25546
10. Morton, Mohnot, Pavone, ConstrainedMimic, CoRL 2026. https://arxiv.org/abs/2606.00374
11. Mohnot et al., Filter-Aware Fine-Tuning (CoFiT), 2026. https://arxiv.org/abs/2610.02341
12. Yang, Werner, de Sa, Ames, CBF-RL, 2025. https://arxiv.org/abs/2510.14959
13. Yang et al., SHIELD, IROS 2025. https://arxiv.org/abs/2505.11494
14. Alshiekh et al., Safe RL via Shielding, AAAI 2018. https://arxiv.org/abs/1708.08611
15. Dalal et al., Safe Exploration in Continuous Action Spaces, 2018. https://arxiv.org/abs/1801.08757
16. Thumm & Althoff, Provably Safe Deep RL ... Human Environments, ICRA 2022. https://arxiv.org/abs/2205.06311
17. Kiemel & Kröger, Collision-free and Torque-limited Trajectories (ARMAR-6). https://arxiv.org/abs/2103.03793
18. He, Zhang et al., Agile But Safe, RSS 2024. https://arxiv.org/abs/2401.17583
19. Liu, Bou-Ammar, Peters, Tateo, Safe RL on the Constraint Manifold (ATACOM). https://arxiv.org/abs/2404.09080
20. Liu et al., Safe RL of Dynamic High-Dimensional Robotic Tasks, ICRA 2023. https://arxiv.org/abs/2209.13308
21. Liu et al., ReDSDF, IROS 2022. https://arxiv.org/abs/2203.04739
22. Koptev, Figueroa, Billard, RA-L 2021. https://infoscience.epfl.ch/record/284240
23. Koptev, Figueroa, Billard, RA-L 2023. https://infoscience.epfl.ch/record/299201
24. Li, Zhang, Razmjoo, Calinon, Robot Geometry as Distance Fields, ICRA 2024. https://arxiv.org/abs/2307.00533
25. Sundaralingam et al., cuRobo. https://arxiv.org/abs/2310.17274
26. Haffemayer et al., MPC under hard collision constraints, 2024. https://hal.archives-ouvertes.fr/hal-04425002v2
27. Haffemayer et al., Collision Avoidance in MPC using Velocity Damper, ICRA 2025. https://laas.hal.science/hal-04707324v3
28. Totsila et al., Safe Bimanual Teleoperation with Language-Guided Collision Avoidance, 2025. https://arxiv.org/abs/2507.04791
29. PAL WBC: https://pal-robotics.com/blog/whole-body-control-online-planner-tiago-robot (pal_wbc_utils via third-party mirror)
30. Weihing & Eivazi, Reach-Avoid Benchmark, 2026. https://arxiv.org/abs/2607.15935
31. Ikeshima et al., Distance Field Driven RL, IROS 2026. https://arxiv.org/abs/2610.29452
32. Kohlbrenner et al., Egocentric Tactile and Proximity Sensors, 2026. https://arxiv.org/abs/2604.25554
33. Yang et al., Deep Reactive Policy, CoRL 2025. https://arxiv.org/abs/2509.06953
34. Yang et al., OmniRetarget, 2025. https://arxiv.org/abs/2509.26633
35. Gonzalez & Sentis, Self-Collision Avoidance References, 2026. https://arxiv.org/abs/2608.10220
36. ExBody https://arxiv.org/abs/2402.16796 · ExBody2 https://arxiv.org/abs/2412.13196 · H2O https://arxiv.org/abs/2403.04436 · OmniH2O https://arxiv.org/abs/2406.08858 · HOVER https://arxiv.org/abs/2410.21229 · HumanPlus https://arxiv.org/abs/2406.10454 · AMO https://arxiv.org/abs/2505.03738 · FALCON https://arxiv.org/abs/2505.06776 · Mobile-TeleVision https://arxiv.org/abs/2412.07773 · TWIST https://arxiv.org/abs/2505.02833 · GMT https://arxiv.org/abs/2506.14770 · Embrace Collisions https://arxiv.org/abs/2502.01465
