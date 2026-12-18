# SONIC → Sprout: transferring a pretrained humanoid controller with a joint map and LoRA

NYU CS-GY 6953 Deep Learning, Fall 2026 — Project 3 (open-ended research project).

[SONIC](https://nvlabs.github.io/GEAR-SONIC/) is NVIDIA's motion-tracking foundation controller for humanoids,
released only for the Unitree G1. This project asks whether it can be moved to a different humanoid,
Fauna Sprout, by keeping all pretrained weights frozen, mapping Sprout's joints onto the G1 joint
slots the network expects, and training only small LoRA updates with SONIC's own PPO pipeline and
reward (unchanged, apart from Sprout's link names).

> Status: work in progress. The whole experiment set has run on Unitree H2 as a dry run; Sprout
> (model from Fauna's open-source fauna-lab) is integrated and its runs are queued. See [TODO.md](TODO.md).

## Method

```
Sprout obs ──► joint map P ──► frozen SONIC (G1 encoder → FSQ token → g1_dyn decoder + LoRA) ──► joint map Q ──► Sprout PD targets
```

* **Joint map** (`p3/joint_map.py`): a hand-written YAML pairs every G1 joint slot with a Sprout joint
  (or none), with an axis sign and a zero offset. From it and both robots' default poses and action
  scales, the map converts reference joint positions, joint positions relative to the default pose,
  velocities, previous actions and the action itself, so that the same network output produces the
  same joint angle on either robot. G1 slots Sprout lacks read as "at the G1 default"; Sprout joints
  G1 lacks (grippers, neck) stay at their default.
* **Observation rewriting** (`p3/obs_layout.py`): only the joint-indexed terms of SONIC's policy,
  critic and tokenizer observations are rewritten; all other terms pass through.
* **Adapted modules** (`p3/adapted_modules.py`): `AdaptedActor` / `AdaptedCritic` subclass SONIC's
  `Actor` / `Critic`, build the networks with G1 dimensions so the released checkpoint loads
  unchanged, and wrap them with the joint map. They are selected from Hydra configs, so SONIC's
  trainer, rollout code and rewards are used as they are.
* **LoRA** (`p3/lora.py`): `LoRALinear` keeps the original weight names; B starts at zero, so training
  starts exactly from SONIC. After training, LoRA can be merged back into plain linear layers.

Methods compared:

| ID | Method | Joint map | SONIC weights | Trained |
|----|--------|-----------|---------------|---------|
| B0 | zero-shot | fixed | loaded | nothing |
| B1 | full fine-tuning | fixed | loaded | all |
| B2 | from scratch | fixed | random init | all |
| M1 | map + LoRA (main) | fixed | loaded, frozen | LoRA + action std |
| M2 | learned I/O maps + LoRA | random init, learned | loaded, frozen | maps + LoRA |
| M3 | map-initialised learned I/O maps + LoRA | from the YAML, learned | loaded, frozen | maps + LoRA |

Controlled experiments: LoRA rank r ∈ {4, 8, 16, 32} (α = 2r), and LoRA placement
(S-a: decoder hidden layers; S-b: all decoder layers; S-c = M1: all decoder layers + critic).

Parameter counts (G1 encoder + decoders + action std; teleop/SMPL encoders inactive; r = 16):

| Scope | Actor params | Actor trainable | Critic params | Critic trainable |
|-------|-------------:|----------------:|--------------:|-----------------:|
| S-a | 17,950,970 | 188,445 | 11,503,105 | 0 |
| S-b | 18,008,298 | 245,773 | 11,503,105 | 0 |
| S-c (M1) | 18,008,298 | 245,773 | 11,758,817 | 255,712 |

## Repository layout

```
p3/                 adapter, LoRA, observation rewriting, SONIC hooks (Python package)
sonic_patches/      idempotent edits to the SONIC checkout, experiment configs, new robots (apply.py)
configs/robots/     joint order, default pose and action scale of each robot (JSON)
configs/mapping/    joint maps G1 -> robot (YAML)
configs/retarget/   SOMA Retargeter robot specs for scripts/make_retarget_config.py
jobs/               experiment queues (one line per run) for scripts/worker.sh
scripts/            data, retargeting, robot setup, training/evaluation drivers, result parsing
install/            Maxwell setup (setup_maxwell.sh), environment (env.sh), version constraints
tests/              CPU tests, including an end-to-end check against the released SONIC weights
```

## Setup (Maxwell: Ubuntu 24.04, RTX 6000 Ada, no sudo)

```bash
bash install/setup_maxwell.sh 2>&1 | tee logs/setup.log    # Python 3.11, Isaac Sim 5.1.0, Isaac Lab 2.3.2,
                                                            # SONIC at a pinned commit, weights, patches
source install/env.sh                                       # before every session
```

Version notes: Isaac Sim 5.1.0 pins torch 2.7.0; `pyarrow` is held at 21.0.0 (newer needs NumPy 2) and
`vector-quantize-pytorch` at 1.31.0 (1.34 rejects SONIC's 32×32 FSQ).

Smoke test (G1, sample data):

```bash
python gear_sonic/train_agent_trl.py +exp=manager/universal_token/all_modes/sonic_release \
  num_envs=16 headless=True use_wandb=false ++algo.config.num_learning_iterations=5 \
  ++manager_env.commands.motion.motion_lib_cfg.motion_file=sample_data/robot_filtered \
  ++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file=sample_data/smpl_filtered
```

## Data

[BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) (gated; accept the license and run
`hf auth login` first).

```bash
python scripts/select_clips.py --metadata <bones_seed>/metadata/seed_metadata_v004.parquet --out $P3_DATA/lists
bash scripts/prepare_g1_data.sh          # G1 CSVs -> SONIC motion library, for the G1 reproduction
bash scripts/prepare_soma_bvh.sh         # human SOMA BVH clips of the locomotion set, for retargeting
bash scripts/run_g1_baseline.sh          # released checkpoint on G1 + adapter check (results/eval_g1.csv)
```

Locomotion set: "Basic Locomotion Neutral", standing, no props, no vertical movement, walking /
turning / transitions, 2–20 s; 1,200 original+mirror pairs split 80/10/10 by pair
(1,920 / 240 / 240 clips). A separate random set of 600 clips covers the whole dataset for evaluation.

## Adding a robot (dry-run on Unitree H2, then Fauna Sprout)

Every step below was checked on G1 and H2 against what SONIC and SOMA Retargeter ship.

| Step | Command | Check |
| --- | --- | --- |
| MJCF from a URDF (if only a URDF is available) | `python scripts/urdf_to_mjcf.py robot.urdf robot.xml` | H2: same bodies, joints, axes and zero-pose body positions as SONIC's h2.xml |
| SONIC robot module + assets | `python scripts/make_robot_module.py configs/robots/<robot>_module.yaml` then `python sonic_patches/apply.py --sonic $SONIC` | Isaac Lab / MuJoCo orders and index arrays equal SONIC's G1 and H2 modules (`--check`); every run checks the order against the simulation at start-up |
| Robot info for the adapter | `python scripts/export_robot_info.py ... --out configs/robots/<robot>.json` | action scales equal SONIC's |
| Joint map | `python scripts/fit_joint_map.py ... --out configs/mapping/g1_to_<robot>.yaml` | joint axes in the calibration pose + paired retargets (sign, offset, correlation) |
| Retargeting setup | `uv --project $P3/ext/soma-retargeter run --with pyyaml python scripts/make_retarget_config.py configs/retarget/<robot>.yaml` | rebuilds the shipped H2 calibration exactly |
| Retarget the clips | `bash scripts/retarget_bvh.sh <target> $P3_DATA/lists/bvh_members_all.txt $P3_DATA/retarget/<target> 32 [robot dir]` | G1 output vs BONES-SEED G1 CSVs: ~0.4 cm root, ~3.5 deg joints |
| Motion library | `bash scripts/prepare_robot_data.sh $P3_DATA/retarget/<target> <robot MJCF> $P3_DATA/motion_lib_<robot>` | converter equals SONIC's G1 converter on 240 clips |
| Experiment config | `python scripts/make_exp_config.py --name <robot> --mjcf <robot>.xml --body-map <bodies>.yaml` | equals the hand-written `sonic_p3_h2.yaml` for H2 |
| Zero-shot and training | `bash scripts/run_transfer.sh sonic_p3_<robot> <run> $P3_DATA/motion_lib_<robot> <iters> [p3.* overrides]` | `iters=0` evaluates the untrained adapter (B0) |

`scripts/setup_robot.sh <name> mjcf module info retarget map data config smoke b0` runs these steps in order
from `configs/robots/<name>_module.yaml`, `configs/robots/<name>_bodies.yaml` and `configs/retarget/<name>.yaml`
(H2 rebuilt this way as robot type `h2p3`). Experiments are lines of a queue file (`jobs/h2.queue`,
`jobs/sprout.queue`) run by `scripts/worker.sh`, one worker per GPU:

```bash
tmux new-session -d -s p3w4 "export CUDA_VISIBLE_DEVICES=4; bash scripts/worker.sh jobs/h2.queue 2>&1 | tee -a logs/worker_gpu4.log"
```

Workers share the queue (a job is claimed by creating `$P3_DATA/jobs/<run>.claimed`). Each takes the
first unclaimed job whose motion library exists and whose experiment config passed the smoke test
(`$P3_DATA/jobs/ready/<exp>`, written by `setup_robot.sh <name> smoke`), and waits while the remaining
jobs are not ready. `touch $P3_DATA/jobs/stop_gpu<gpu>` stops a worker after its current job
(`WORKER_ID=gpu4b` names a second worker on the same GPU, stopped by `stop_gpu4b`). Two runs on one
RTX 6000 Ada each take twice as long (about 6.3 s per iteration), so one worker per GPU is the default.
`scripts/autoscale.sh jobs/h2.queue 5 15` (tmux session `p3scale`) starts a worker on any GPU that has
been idle for 15 minutes, up to 5 workers, until no unclaimed job is left.
`scripts/monitor.py jobs/h2.queue` (tmux session `p3mon`) checks the runs every 5 minutes: when a run
has been trained and evaluated (validation clips at each checkpoint, test clips at the last, done by
`run_transfer.sh` right after training) it refreshes that robot's results; a run that ended without
its test evaluation is re-queued once (evaluation only if its last checkpoint exists); a run whose
logs stop changing for 20 minutes is flagged. `logs/status.md` has one row per run, `logs/monitor.log`
the events.
`sonic_patches/apply.py` replaces files atomically and leaves identical ones alone, so a robot can be
set up while other GPUs train.

Sprout: `bash scripts/get_sprout.sh` downloads the model from fauna-lab into `robots_private/sprout/`,
re-roots its URDF at the pelvis with `scripts/reroot_urdf.py` (the shipped tree hangs the pelvis below
the torso; SONIC's anchor body is the pelvis, so the waist yaw angle changes sign) and gives each gripper
link one collision shape instead of 12-13 (`scripts/simplify_collisions.py`; 88 shapes become 42, the
grippers never grasp here). Then `scripts/setup_robot.sh sprout mjcf module info retarget map data config
smoke` with `configs/robots/sprout_module.yaml` (armature, torque and velocity limits from fauna-lab's
motor parameters, fauna-lab's standing pose, and the PD gains of Fauna's own RL training, 32.5 N m/rad and
1.0 N m s/rad for every joint), `configs/robots/sprout_bodies.yaml` and `configs/retarget/sprout.yaml`.
SONIC's gain rule (10 Hz natural frequency, damping ratio 2) gives Sprout 97-153 N m/rad from its large
armatures: the zero-shot policy then fell within 0.1 s (3% of a clip on average) and M1's episodes did
not lengthen in 55 iterations; with Fauna's gains, B0 lasts 28% of a clip and M1 learns at once. Sprout's zero
pose is a T-pose, so the retargeting calibration pose (the pose matching G1's zero pose) rolls the arms
down: shoulder roll ∓1.75, shoulder yaw −0.2, elbow ∓1.70 rad, found by forward kinematics. The same
pose gives the joint map's offsets, and `fit_joint_map.py --target-pose` compares the joint axes in it.
`configs/mapping/pairs_sprout.yaml` pairs the joints whose names differ (G1 ankle pitch → Sprout ankle,
G1 wrist yaw → Sprout wrist pitch, whose axes are parallel in that pose); the reviewed map is
`configs/mapping/g1_to_sprout.yaml`. Every Sprout joint the map drives takes its G1 joint's action scale
(`action_scale` in the module spec), so one normalized action is the same joint angle on both robots and
SONIC's action-rate penalty and ±20 action clip, which act on normalized actions, keep their meaning.
SONIC's rule (0.25 × torque limit / stiffness) would give Sprout 1.5–3.2× smaller scales than G1, so the
same joint motion would cost 2–10× more action-rate penalty.

Results are read with `scripts/summarize_eval.py` (tracking metrics) and `scripts/parse_train_log.py`
(learning curves); `scripts/collect_results.sh <robot>` refreshes a robot's curves, evaluation table
and figures in `results/` from all its runs so far. SONIC's motion library takes joint angles as the sum of axis-angle components, so
a robot's MJCF hinge axes must be +x, +y or +z (the converter checks this).

Test videos: SONIC's evaluation runs without rendering, so a run's test evaluation is repeated with
recording on (`scripts/record_rollouts.sh <exp> <run> <motion lib>`, or `record_all_rollouts.sh` for
several runs on one GPU): every test clip's robot and reference trajectories go to
`$P3_DATA/rollouts/<run>/clips/<clip>.npz` (the metrics come out identical to the run's test result).
`scripts/pick_test_clips.py` chooses clips (spread over the test set, plus the ones most runs fail on)
and `MUJOCO_GL=egl scripts/render_rollouts.py` renders them with MuJoCo: the robot solid, the
reference translucent at the robot's position, global drift in the caption.

## Tests

```bash
SONIC_ROOT=<GR00T-WholeBodyControl> SONIC_WEIGHTS=<sonic_release/last.pt> \
PYTHONPATH=<GR00T-WholeBodyControl>:. pytest -q tests/test_p3.py
```

`test_adapted_modules_match_sonic` builds a synthetic robot (G1 with shuffled joint order, flipped
axes, other zero offsets, default pose and action scales), feeds it observations equivalent to
random G1 observations, and checks that the adapted actor and critic reproduce SONIC's G1 outputs.

## Acknowledgements and licenses

* SONIC / GR00T-WholeBodyControl (NVIDIA): code Apache-2.0, weights NVIDIA Open Model License.
  Not redistributed here; `install/setup_maxwell.sh` downloads them.
* BONES-SEED (Bones Studio): BONES-SEED License. Not redistributed.
* Isaac Lab (BSD-3), Isaac Sim (NVIDIA license).
* Fauna Sprout robot model (URDF, MJCF, USD, meshes) from Fauna Robotics' open-source
  [fauna-lab](https://github.com/Fauna-Robotics/fauna-lab) (commit 6311241): "Sprout robot model,
  Copyright Amazon.com, Inc. or its affiliates", licensed under CC BY 4.0 (fauna-lab's code: Apache-2.0).
  Not copied into this repository; `scripts/get_sprout.sh` downloads it. `configs/robots/sprout_module.yaml`
  takes Sprout's motor parameters and standing pose from fauna-lab.
* Large language model use: Claude (Anthropic) assisted with code and documentation.
