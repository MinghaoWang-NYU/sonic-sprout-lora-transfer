# TODO / progress log

Deadline: report + repository, 2026-12-22 23:59 ET. Plan and rationale: the Claude Doc "SONIC 迁移到 Sprout：Project 3 实现计划".

## A. Environment and G1 reproduction (task 1)
- [x] Maxwell environment: Python 3.11 (uv), Isaac Sim 5.1.0, Isaac Lab 2.3.2.post1 (pip), SONIC at commit 1e1ec4f,
      `install/setup_maxwell.sh`. Pins found necessary: `vector-quantize-pytorch==1.31.0`, `pyarrow==21.0.0`.
- [x] Smoke test (G1, sample data, 16 envs, 5 iterations) passes on one RTX 6000 Ada (~1.4 s / iteration).
- [x] BONES-SEED access; clip selection (`scripts/select_clips.py`): locomotion 1,920 / 240 / 240 clips, random 600.
- [x] G1 data (`scripts/prepare_g1_data.sh`): all 3,000 CSVs converted; SONIC's filter keeps all locomotion clips and
      544 of the 600 random clips.
- [x] Released checkpoint on G1, G1 encoder (`scripts/run_g1_baseline.sh`, results in `results/eval_g1.csv`):
      loco_test 100% success, MPJPE-L 21.1 mm, PA 15.9 mm; random_eval 98.9% success, MPJPE-L 27.0 mm.
- [x] Probe 1 on CPU: LoRA starts identical to SONIC, gradients only reach LoRA + action std; the adapter reproduces
      SONIC on a shuffled / sign-flipped / rescaled synthetic robot (`tests/test_p3.py`, 12 tests pass).
- [x] Probe 1 on GPU: LoRA training through `AdaptedActor` on G1 (identity map) runs in SONIC's trainer; the
      untrained adapter evaluated on loco_test matches the released policy (MPJPE-L 21.2 vs 21.1 mm) once the
      mass-randomisation range is the same (the current repo uses [0.8, 2.5], the release config [0.8, 1.5]).

## B. Dry run of the whole pipeline on Unitree H2 (31 DOF, shipped with SONIC and SOMA Retargeter)
- [x] Retargeting toolchain: SOMA Retargeter installed (`ext/soma-retargeter`, uv), headless batch script
      `scripts/retarget_bvh.sh`; its G1 output matches the BONES-SEED G1 CSVs within ~0.4 cm root / ~3.5 deg joints.
- [x] Generic CSV -> motion-library converter (`scripts/csv_to_motion_lib.py`, joint axes from the MJCF);
      identical to SONIC's G1 converter on 240 clips.
- [x] Joint-map drafting/checking tool (`scripts/fit_joint_map.py`: zero-pose joint axes + paired retargets);
      `configs/mapping/g1_to_h2.yaml` (29 same-name joints, sign +1, head joints unmapped).
- [x] Headless Robot Configurator (`scripts/make_retarget_config.py`): rebuilds the shipped H2 calibration exactly.
- [x] Robot module / experiment config / URDF->MJCF generators (`scripts/make_robot_module.py`,
      `scripts/make_exp_config.py`, `scripts/urdf_to_mjcf.py`): reproduce SONIC's G1/H2 orders, H2 action scales,
      the hand-written H2 config and SONIC's h2.xml kinematics.
- [x] `configs/robots/h2.json`, experiment config `sonic_p3_h2`; adapter training on H2 runs (~3.0 s / iteration
      at 4096 environments). Fixed: the adapted actor must report the target's action count (`num_actions`).
- [x] Retargeted the 2,400 locomotion clips to H2 (22.6 min), built `motion_lib_h2`; B0: 0% success, 9% progress.
- [x] Full experiment set on H2 (decided 12-18), all 15 runs trained and evaluated by 12-18 11:16
      (`jobs/h2.queue`, workers on GPUs 0, 1, 4, 5, 6, 7; `scripts/monitor.py`, `scripts/autoscale.sh`).
      Test clips, last checkpoint (2,000 iterations), success % / MPJPE-L mm (`results/eval_h2.csv`):
      B0 0.0 / 41.4; M1 97.5 / 27.4 (seed 1: 98.3 / 29.2); B1 98.3 / 27.3 (seed 1: 96.7 / 29.0);
      B2 33.3 / 48.8 (seed 1: 30.4 / 49.7); M3 99.2 / 30.5; M2 6.2 / 44.3; rank 4 97.1 / 29.7, rank 8 98.3 / 29.3,
      rank 32 97.9 / 27.1; S-a 60.8 / 60.1, S-b (critic frozen) 55.8 / 58.6; h2p3 B0 0.0 / 40.7, h2p3 M1 97.9 / 27.4.
      Every checkpoint is evaluated with seed 0 whatever seed the run trained with.
      Incident: evaluations of every run with p3 overrides failed (the overrides were passed to the evaluation
      script, whose base_eval config has no p3 section; it reads them from the run folder's config.yaml). Fixed
      in run_transfer.sh 12-18 10:47 and re-evaluated. Workers started before 02:55 ignored the evaluation-only
      retry and retrained h2_b1, h2_m2, h2_m1_r4, h2_m1_sb, h2_m1_r8 with the same seed (about 8.5 GPU hours);
      the second training is the one evaluated, the first ones are kept unevaluated.
- [x] Self-made pipeline on H2 (robot type `h2p3`, `scripts/setup_robot.sh h2p3 ...`): MJCF from the URDF, robot module,
      robot info, own SOMA Retargeter calibration (bounding-box scale 1.018, G1 IK weights), 8 check clips + videos;
      vs the shipped H2 calibration: root 0.3 cm, joints 2-2.5 deg apart.
- [x] h2p3: all 2,400 clips retargeted (22 min), joint map, motion library (1920/240/240), config, smoke test.
      Fixed on the way: `scripts/urdf_to_mjcf.py` now writes every hinge axis and folds MuJoCo's `<frame>`
      elements (fused fixed links) into their bodies; SONIC's motion library needs both. B0 and M1 run from the queue.

## C. Sprout (Fauna Robotics, 27 DOF; model from the open-source fauna-lab, integrated 12-18)
- [x] Model: fauna-lab commit 6311241 `assets/robots/sprout` (URDF, MJCF, USD, meshes via Git LFS; CC BY 4.0),
      fetched by `scripts/get_sprout.sh` into `robots_private/sprout/` (not in Git). Motor parameters (armature,
      torque and velocity limits per motor size) from fauna-lab's `packages/sprout-motor-params`; standing pose
      from fauna-lab's training config. The lab's own model was not needed.
- [x] URDF re-rooted at the pelvis (`scripts/reroot_urdf.py`; the shipped tree is rooted at the torso): link
      poses unchanged (3e-16 over random poses); the waist yaw angle changes sign (real robot: command -q).
- [x] MJCF from the URDF (`setup_robot.sh sprout mjcf`): 28 bodies, 27 hinges with unit axes, 25.0 kg; pelvis
      0.643 m above the ground in the standing pose. Robot module (`configs/robots/sprout_module.yaml`) and robot
      info `configs/robots/sprout.json`.
- [x] PD gains: Fauna's own RL gains (fauna-lab `envs/configs/robots.py`: 32.5 N m/rad, 1.0 N m s/rad for every
      motor group), set in the module spec (new `stiffness` / `damping` options of `make_robot_module.py`).
      SONIC's rule (10 Hz natural frequency, damping ratio 2) gave 97-153 N m/rad from Sprout's large
      armatures, so SONIC's exploration noise (about 0.14 rad on the targets) asked the 30 N m knee for 70% of
      its torque (G1: 10%). With those gains B0 fell within 0.1 s (3.0% of a clip) and M1's episodes stayed at
      about 7 steps over 55 iterations (H2: 13 -> 34 in 100); with Fauna's gains B0 lasts 28% of a clip and M1
      reached 71 steps by iteration 52.
- [x] Collision shapes: each gripper link keeps one convex shape (its visual mesh) instead of 12-13 grasping
      pieces (`scripts/simplify_collisions.py`, run by `get_sprout.sh`; 88 shapes -> 42). With both changes a
      training iteration takes 3.4-3.6 s instead of 6.5-7 s (H2: 3.0 s); the two were made together, so the
      speed-up is not split between them.
- [x] Retargeting calibration `configs/retarget/sprout.yaml`: Sprout's zero pose is a T-pose, so the calibration
      pose rolls the arms down (shoulder roll -/+1.75, shoulder yaw -0.2, elbow -/+1.70 rad, by forward
      kinematics). `make_retarget_config.py` now accepts URDF joint names in the zero pose (the configurator
      names joints after their child links). 8 check clips side by side with G1 look right; the retargeted
      feet are 0.7-1.5 cm below the ground (H2: about 3 cm above); not corrected, as SONIC loads motions
      without height fixing.
- [x] Joint map `configs/mapping/g1_to_sprout.yaml` (pairs `configs/mapping/pairs_sprout.yaml`):
      `fit_joint_map.py --target-pose` now compares the joint axes with Sprout in the calibration pose; every
      sign agrees with the paired retargets, offsets are the calibration angles. G1 ankle pitch -> Sprout ankle,
      G1 wrist yaw -> Sprout wrist pitch (parallel axes, dot 0.98); G1 waist roll/pitch, ankle roll and wrist
      pitch unmapped; Sprout's neck and grippers stay at the default pose. Hip pitch axes differ by 25 deg.
- [x] Action scales: every Sprout joint the map drives takes its G1 joint's scale (`action_scale` in
      `configs/robots/sprout_module.yaml`, new option of `make_robot_module.py`), so the map is +-1 per joint
      and SONIC's action-rate penalty and +-20 action clip, which act on normalized actions, mean the same
      joint motion as on G1. SONIC's rule (0.25 x torque limit / stiffness) would give Sprout 1.5-3.2x smaller
      scales than G1 with Fauna's gains (6-10x with the 10 Hz gains), i.e. 2-10x more penalty for the same
      motion. Neck and grippers keep the rule.
- [x] Experiment config `sonic_p3_sprout` (`make_exp_config.py`).
- [x] All 2,400 clips retargeted (28 min), motion library (1920 / 240 / 240 clips, all kept), smoke test.
- [x] B0 (zero-shot, test clips): 2.5% success, 27.6% progress, MPJPE-L 53.2 mm, MPJPE-G 193 mm
      (H2: 0%, 8.9%, 41.4 mm).
- Incident 12-18 13:40-13:49: the first B0 / M1 / B1 attempts ran with scrambled joints. `make_robot_module.py`
  ordered each link's children as in the URDF file; Isaac Lab sorts them by name. Both agree for G1 and H2,
  not for Sprout's re-rooted URDF (waist before hips, neck before shoulders), so the robot module's index
  arrays and `configs/robots/sprout.json` had another joint order than the simulation (B0 fell within 0.1 s,
  MPJPE-L 167 mm; found from a recorded rollout whose reference had the right hip yaw at -1.3 rad).
  Fixed: children sorted by name (G1 and H2 still equal SONIC's modules), and `p3/sonic_hooks.py` now
  checks the module's joint and body order against the simulation at start-up of every run. The runs
  were stopped after about 8 minutes and restarted; the restarted M1 was stopped again at 14:02 for the
  gain change above.
- SONIC's evaluation callback names G1 bodies for its per-part metrics (legs, hands, feet), so the first B0
  evaluation crashed on Sprout; `sonic_patches/apply.py` (eval-body-names) translates them by position
  (robots set up by `make_exp_config.py` list the same 14 bodies in G1's order).
- [x] M1 (test clips): 99.6% success, MPJPE-L 26.9 mm (H2: 97.5%, 27.4 mm); 98.75% on the validation clips
      already at iteration 250.
- Incident 12-18 17:10 - 12-19 00:15: disk quota. Isaac Lab converts the URDF to USD in a new
  /tmp/IsaacLab/usd_* folder for every process (training, each evaluation, smoke test) and never deletes
  it; 197 folders (9.3 GB) filled the 10 GB quota on Maxwell's system disk. From 17:10 every new process
  failed ("Disk quota exceeded"): B1's and B2's evaluations after full training, and the ten runs queued
  after them, which crashed at start-up within 20 s each and were given up. Fixed: the folders were
  deleted, and the generated robot module keeps one converted USD in $P3_DATA/usd/<robot> (`usd_dir`,
  converted again only when the URDF changes). B1 and B2 were re-queued for evaluation only, the ten
  runs from scratch (old claims in $P3_DATA/jobs/archive_sprout_20261218/).
- [x] Runs: `jobs/sprout.queue` (B0, M1, B1, B2, M3, M2, second seeds of M1/B1/B2, S-a, S-b, ranks 4/32/8),
      started 12-18 14:04 on GPU 6 (about 1.9 hours per 2,000-iteration run), GPU 7 added 14:59; restarted
      12-19 00:18 after the disk-quota incident; `scripts/autoscale.sh` added GPUs 1, 0, 4 and 5 overnight;
      all 14 done 12-19 07:06. Test success % / MPJPE-L mm (second seed): B0 2.5 / 53.2; M1 99.6 / 26.9
      (99.6 / 26.0); B1 99.2 / 26.4 (98.8 / 25.8); B2 89.2 / 36.1 (89.6 / 36.9); M3 99.2 / 26.8; M2 85.4 / 37.0;
      rank 4 / 8 / 32: 99.2 / 27.7, 100.0 / 28.3, 99.6 / 27.2; S-b 85.0 / 38.4; S-a 83.3 / 38.4
      (`results/eval_sprout.csv`, `results/figures/sprout_*`).

## D. Training runs (`scripts/run_transfer.sh`, ~3 s / iteration at 4096 envs on one GPU)
- [x] Sprout: `jobs/sprout.queue`, all 14 runs done 12-19 07:06 (see C).

## E. Analysis and delivery
- [ ] Results table, learning curves, rank sweep, scope/interface comparison, failure analysis (figures in English).
      `scripts/collect_results.sh <robot>` refreshes curves, evaluation table and figures from the runs so far.
- Failure-analysis material so far: h2_m1 iteration 376 logged an episode return of -73,887 (about 17 around it),
  almost all from `rew/anti_shake_ang_vel` (-1,604): a simulation blow-up in one environment; training went on
  normally. Figures smooth with a trailing median so one such iteration does not distort a curve.
- [ ] Report (<= 8 pages) and repository clean-up.

## Notes
- Isaac Kit reports no graphics device on Maxwell (physics runs headless); video rendering may need MuJoCo replay instead.
- SONIC's trainer uses one learning rate for actor and critic (`actor_learning_rate`), adapted by KL within
  `adaptive_lr_min..adaptive_lr_max` (1e-5..2e-4); `critic_learning_rate` is unused. LoRA runs raise both bounds 10x.
- Checkpoints are saved every 2000 iterations by default; our configs use `callbacks.model_save.save_frequency=250`.
- `env.sh` changes into the SONIC checkout: pass absolute paths to the scripts.
