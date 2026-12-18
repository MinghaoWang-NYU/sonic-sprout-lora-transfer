# TODO / progress log

Deadline: report + repository, 2026-12-22 23:59 ET. Plan and rationale: the Claude Doc "SONIC 迁移到 Sprout：Project 3 实现计划".

## A. Environment and G1 reproduction (task 1)
- [x] Maxwell environment: Python 3.11 (uv), Isaac Sim 5.1.0, Isaac Lab 2.3.2.post1 (pip), SONIC at commit 1e1ec4f,
      `install/setup_maxwell.sh`. Pins found necessary: `vector-quantize-pytorch==1.31.0`, `pyarrow==21.0.0`.
- [x] Smoke test (G1, sample data, 16 envs, 5 iterations) passes on one RTX 6000 Ada (~1.4 s / iteration).
- [x] BONES-SEED access; clip selection (`scripts/select_clips.py`): locomotion 1,920 / 240 / 240 clips, random 600.
- [ ] G1 data: extract the selected CSVs, convert to motion library, SONIC filter (`scripts/prepare_g1_data.sh`, running).
- [ ] Evaluate the released checkpoint on G1: loco_test and random_eval (success rate, mpjpe_l, mpjpe_g).
- [x] Probe 1 on CPU: LoRA starts identical to SONIC, gradients only reach LoRA + action std; the adapter reproduces
      SONIC on a shuffled / sign-flipped / rescaled synthetic robot (`tests/test_p3.py`, 12 tests pass).
- [ ] Probe 1 on GPU: 5 iterations of LoRA training on G1 through `AdaptedActor` (identity map).

## B. Sprout in SONIC's training environment
- [ ] Sprout model files from the lab (URDF + meshes, MJCF, motor parameters, default standing pose) — expected 12-18.
- [ ] `sonic_patches/robots/sprout.py` (joint/body order, mappings, actuators, action scale) and
      `sonic_patches/assets/{urdf,mjcf}`; `python sonic_patches/apply.py` registers it (tooling tested with a renamed H2).
- [ ] `configs/robots/sprout.json` via `scripts/export_robot_info.py`.
- [ ] Experiment config `sonic_sprout`: robot type, MJCF, 14 tracked bodies, contact/termination body names,
      tokenizer with only the G1-encoder terms, `active_encoders: [g1]`, no auxiliary losses.
- [ ] num_envs=1 / 16 start-up and kinematic replay.

## C. Sprout reference motions
- [ ] SOMA Retargeter config for Sprout; retarget the locomotion clips (BVH: `soma_uniform.tar.gz`, 45 GB).
- [ ] Convert to SONIC motion library (the G1 converter hard-codes G1 DOF axes: needs a Sprout variant), filter, split.

## D. Joint map and zero-shot test
- [ ] `configs/mapping/g1_to_sprout.yaml`; kinematic side-by-side check.
- [ ] B0: save the untrained model (`p3_save_init_only=true`) and evaluate.

## E. Training runs (~8 GPU-hours each, save_frequency lowered for checkpoint selection)
- [ ] B1, B2, M1 x 2 seeds; rank 4/8/32; scope S-a/S-b; M3, M2.

## F. Analysis and delivery
- [ ] Results table, learning curves, rank sweep, scope/interface comparison, failure analysis (figures in English).
- [ ] Report (<= 8 pages) and repository clean-up.

## Notes
- Isaac Kit reports no graphics device on Maxwell (physics runs headless); video rendering may need MuJoCo replay instead.
- SONIC's trainer uses one learning rate for actor and critic (`actor_learning_rate`), adapted by KL within
  `adaptive_lr_min..adaptive_lr_max` (1e-5..2e-4); `critic_learning_rate` is unused. LoRA runs raise both bounds 10x.
- Checkpoints are saved every 2000 iterations by default; our runs need a smaller `callbacks.model_save.save_frequency`.
