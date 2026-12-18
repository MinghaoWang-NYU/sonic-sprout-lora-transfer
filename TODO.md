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

## C. Sprout (model files expected from the lab on 12-18)
- [ ] URDF + meshes, MJCF (same joint names as the URDF; hinge axes must be +x/+y/+z unit axes for SONIC's
      motion library, else patch `Humanoid_Batch`), motor parameters (armature, effort, velocity), standing pose.
- [ ] `sonic_patches/robots/sprout.py` + assets; `python sonic_patches/apply.py` registers it.
- [ ] `configs/robots/sprout.json` (`scripts/export_robot_info.py`); `configs/mapping/g1_to_sprout.yaml`
      (`scripts/fit_joint_map.py`).
- [ ] Retargeting: `configs/retarget/sprout.yaml` (zero pose, SOMA-joint -> link mapping, scale) ->
      `scripts/make_retarget_config.py` -> `scripts/retarget_bvh.sh fauna_sprout ...` -> `scripts/prepare_robot_data.sh`.
- [ ] Experiment config `sonic_p3_sprout` (copy of `sonic_p3_h2`: robot type, MJCF, body names).
- [ ] num_envs=1 / 16 start-up; B0 (`scripts/run_transfer.sh ... 0`).

## D. Training runs (`scripts/run_transfer.sh`, ~3 s / iteration at 4096 envs on one GPU)
- [ ] Sprout: B1, B2, M1 (x2 seeds); rank 4/8/32; scope S-a/S-b; M3, M2.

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
