# Transferring a Pretrained Humanoid Motion Tracker to New Robots with a Joint Map and LoRA

NYU CS-GY 6953 Deep Learning, Fall 2026, Project 3 · Minghao Wang, Xinyue Chen, Ningning Han ·
Report: [report/main.pdf](report/main.pdf)

[SONIC](https://nvlabs.github.io/GEAR-SONIC/) is NVIDIA's motion-tracking policy for humanoids, released
only for the Unitree G1. We transfer it to Unitree H2 and Fauna Sprout: a hand-written joint map converts
each robot's joint observations and actions to and from G1's 29 joint slots, SONIC's weights stay frozen,
and LoRA adapters in its decoder and critic are trained with SONIC's own PPO setup and rewards.

## Results

Test set: 240 held-out walking clips per robot, final checkpoint, training seeds 0 / 1. Success: the clip
is tracked to its end. MPJPE-L: root-relative joint position error.

| Method | Trainable | H2 success (%) | H2 MPJPE-L (mm) | Sprout success (%) | Sprout MPJPE-L (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 zero-shot | 0 | 0.0 | 41.4 | 2.5 | 53.2 |
| B1 full fine-tuning | 29.3M | 98.3 / 96.7 | 27.3 / 29.0 | 99.2 / 98.8 | 26.4 / 25.8 |
| B2 from scratch | 29.3M | 33.3 / 30.4 | 48.8 / 49.7 | 89.2 / 89.6 | 36.1 / 36.9 |
| **M1 joint map + LoRA** | **0.50M** | 97.5 / 98.3 | 27.4 / 29.2 | 99.6 / 99.6 | 26.9 / 26.0 |

Controlled experiments (seed 0): LoRA ranks 4 to 32 perform alike; freezing the critic lowers success to
56–85%; random learnable input/output layers in place of the map (M2) do no better than training from
scratch. Every evaluated checkpoint is in `results/eval_<robot>.csv`; learning curves, figures and the
failure analysis are described in [results/README.md](results/README.md).

## Methods

| ID | Joint interface | SONIC weights | Trained |
| --- | --- | --- | --- |
| B0 | hand-written map | loaded | nothing |
| B1 | hand-written map | loaded | everything |
| B2 | hand-written map | random | everything |
| M1 | hand-written map | frozen | LoRA (r = 16) in decoder and critic |
| M2 | random learnable input/output layers | frozen | those layers + LoRA |
| M3 | learnable map initialized from the hand-written one | frozen | map + LoRA |

The controlled experiments vary M1's LoRA rank (r = 4, 8, 16, 32; α = 2r) and placement (S-a: decoder
hidden layers, S-b: all decoder layers, both with the critic frozen). `jobs/h2.queue` and
`jobs/sprout.queue` list the runs with their settings (H2's B0 and M1 come from `scripts/run_h2_dryrun.sh`).

## Repository layout

```
p3/              adapter: joint map, observation rewriting, LoRA, adapted actor and critic, SONIC hooks
sonic_patches/   edits, new robots and experiment configs for the SONIC checkout (apply.py)
configs/         robot info, joint maps G1 -> robot, retargeting specs
jobs/            experiment queues
scripts/         data, robot setup, training, evaluation, analysis, report figures
install/         environment setup
results/         evaluation tables, learning curves, figures, failure analysis
report/          report: LaTeX source and PDF
tests/           CPU tests of the adapter
```

## Setup

Tested on Ubuntu 24.04 with NVIDIA RTX 6000 Ada GPUs (one per run), without sudo.

```bash
bash install/setup_maxwell.sh   # Python 3.11, Isaac Sim 5.1.0, Isaac Lab 2.3.2, SONIC at commit 1e1ec4f
                                # with its weights; applies sonic_patches/
source install/env.sh           # every session: sets $P3 (this repo), $SONIC and $P3_DATA (data and runs)
git clone https://github.com/NVIDIA/soma-retargeter $P3/ext/soma-retargeter
git -C $P3/ext/soma-retargeter checkout cbdb2b4     # SOMA Retargeter; the scripts run it with uv
```

Paths under `/local_data/mw5945/` in `install/`, `scripts/` and some configs point to our workstation;
change them for yours. Version pins: `install/constraints.txt` and `install/setup_maxwell.sh`.

Data and robot models: [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) (gated: accept its
license, then `hf auth login`). G1 and H2 come with SONIC. Sprout comes from Fauna's
[fauna-lab](https://github.com/Fauna-Robotics/fauna-lab) through `scripts/get_sprout.sh` and is not
redistributed here.

## Running the experiments

```bash
cd $P3                          # install/env.sh leaves you in the SONIC checkout

# 1. Clip selection (1,920 / 240 / 240 walking clips), G1 data, SONIC on G1 (results/eval_g1.csv)
python scripts/select_clips.py --metadata <bones_seed>/metadata/seed_metadata_v004.parquet --out $P3_DATA/lists
bash scripts/prepare_g1_data.sh
bash scripts/prepare_soma_bvh.sh
bash scripts/run_g1_baseline.sh

# 2. H2 (robot files shipped with SONIC): retarget, build the motion library, run B0 and M1
bash scripts/retarget_bvh.sh unitree_h2 $P3_DATA/lists/bvh_members_all.txt $P3_DATA/retarget/unitree_h2 32
bash scripts/run_h2_dryrun.sh
mkdir -p $P3_DATA/jobs/ready && touch $P3_DATA/jobs/ready/sonic_p3_h2   # lets workers start H2 jobs

# 3. Sprout: model, then MJCF, SONIC robot module, joint map, retargeting, motion library, config, smoke test
bash scripts/get_sprout.sh
bash scripts/setup_robot.sh sprout mjcf module info retarget map data config smoke
#    the same with h2p3 rebuilds H2 from its URDF ("H2 via our pipeline" in the report)

# 4. The queued runs: one worker per GPU
CUDA_VISIBLE_DEVICES=0 bash scripts/worker.sh jobs/h2.queue
CUDA_VISIBLE_DEVICES=1 bash scripts/worker.sh jobs/sprout.queue
#    a single run: bash scripts/run_transfer.sh sonic_p3_sprout sprout_m1 $P3_DATA/motion_lib_sprout 2000

# 5. Evaluation tables, learning curves and figures in results/
for robot in h2 h2p3 sprout; do bash scripts/collect_results.sh $robot; done

# 6. Failure analysis and videos: replay each run's test clips with recording on
#    (scripts/record_all_rollouts.sh does several runs in a row)
bash scripts/record_rollouts.sh sonic_p3_sprout sprout_m1 $P3_DATA/motion_lib_sprout
python scripts/failure_analysis.py --data $P3_DATA --runs $(ls $P3_DATA/rollouts) --out results/failure_analysis.json
MUJOCO_GL=egl python scripts/render_rollouts.py <clip .npz files> --mjcf <robot MJCF> --label <run> --out <dir>

# 7. Report
python scripts/make_report_figures.py --frames <dir of video frames named <run>_t<time>.png>
python scripts/make_report_tables.py
cd report && latexmk -pdf main.tex
```

`run_transfer.sh` trains a run, then evaluates its checkpoints on the validation clips and the last one on
the test clips; 0 iterations evaluates the untrained adapter (B0).

## Hyperparameters and compute

- PPO and rewards are SONIC's (`gear_sonic/config/algo/ppo_im_phc.yaml`): 4,096 parallel environments,
  32 steps per environment per iteration, 5 epochs, 4 mini-batches, clip 0.2, γ = 0.99, λ = 0.95,
  learning rate adapted to a KL target of 0.01.
- 2,000 iterations per run. LoRA: r = 16, α = 32, learning rate 2e-4 (adapted within 1e-4 to 2e-3).
  B1 and B2: SONIC's fine-tuning rate, 2e-5 (within 1e-5 to 2e-4).
- Configs: `sonic_patches/config/exp/manager/universal_token/all_modes/sonic_p3_<robot>.yaml` plus the
  overrides in `jobs/*.queue`; Table IV of the report lists every setting.
- Compute: one NVIDIA RTX 6000 Ada per run, 1.4–1.8 h per H2 run and 1.7–2.4 h per Sprout run;
  27 runs, 49 GPU-hours.

## Tests

```bash
SONIC_ROOT=<GR00T-WholeBodyControl> SONIC_WEIGHTS=<sonic_release/last.pt> \
PYTHONPATH=<GR00T-WholeBodyControl>:. pytest -q tests/test_p3.py
```

Among other things, the tests check that the adapter reproduces SONIC's G1 outputs on a synthetic robot
whose joints are shuffled, sign-flipped and given other offsets, default poses and action scales.

## Acknowledgements

- SONIC / GR00T-WholeBodyControl (NVIDIA): code Apache-2.0, weights NVIDIA Open Model License; downloaded
  by `install/setup_maxwell.sh`, not redistributed.
- BONES-SEED (Bones Studio, BONES-SEED License); Isaac Lab (BSD-3) and Isaac Sim (NVIDIA); SOMA
  Retargeter (NVIDIA).
- Fauna Sprout robot model: fauna-lab (commit 6311241), © Amazon.com, Inc. or its affiliates, CC BY 4.0;
  downloaded by `scripts/get_sprout.sh`, not redistributed.
- Claude (Anthropic) assisted with code and documentation.
