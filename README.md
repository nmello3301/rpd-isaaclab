# rpd-isaaclab

Isaac Lab environments and evaluation harness accompanying the ENIAC 2026
paper **"Vision-Language-Action Models: Adaptive and Uncertainty-Gated Policy
Distillation for Robotic Manipulation"** (Mello & Barros, IME/USP). The
camera-ready PDF is `ENIAC_2026_camera-ready.pdf` in this repo.

## Scope

This repository provides the simulation-side pieces of the pipeline described
in Section 4 of the paper:

- **Isaac Lab task ports.** PickCube, PushCube, PullCube (plus LiftCubeSimple
  and StackCube variants), registered as `Isaac-RPD-*` gym IDs and built on
  Isaac Lab's Manager-Based RL workflow with a Franka Emika Panda arm and
  7-DoF end-effector delta control.
- **PPO baselines.** Per-task RSL-RL PPO configs used to (a) produce the
  vanilla-PPO numbers in Table 1 and (b) generate rollouts for VLA
  fine-tuning.
- **RLDS data collection.** Scripts to roll out a trained PPO policy, filter
  for successful episodes, and stage them into TFRecords in the RLDS layout
  Octo expects.
- **Octo evaluation harness.** `eval_octo.py` runs a fine-tuned Octo
  checkpoint against the Play variants of the tasks by dispatching HTTP
  requests to a dockerized Octo server (one `POST /predict` per parallel
  env per step).
- **Docker Compose for Octo.** JAX runtime for Octo is kept isolated from
  Isaac Lab (which is PyTorch-based). See [`docker-compose.yml`](docker-compose.yml).

The RPD student, the adaptive λ schedule, and the uncertainty-gated loss
themselves are implemented in a separate distillation trainer and are not
included in this repository.

## Layout

```
rpd_isaaclab/
  rpd_tasks/                        # gym-registered Isaac-RPD-* envs
    pick_cube/  push_cube/  pull_cube/
    lift_cube_simple/  stack_cube/
    common/                         # shared scene, MDP terms, camera
    assets/
  eval_octo.py                      # Octo eval client
  eval_octo.yaml                    # server URL, tasks, num_envs, thresholds
scripts/
  record_successful_episodes.py     # RLDS collector
  convert_to_tfrecords.py           # staged pickles -> TFRecords -> TFDS
  record_pickcube_samples.py        # side-by-side MP4 sampler
  batch_calls/                      # experiment YAMLs + batch driver
docker-compose.yml                  # Octo inference + finetune services
ENIAC_2026_camera-ready.pdf
```

## Requirements

- NVIDIA Isaac Sim / Isaac Lab (tested with Isaac Sim 5.1, Isaac Lab ~0.54).
  See https://isaac-sim.github.io/IsaacLab/
- Python 3.10 or 3.11 (Isaac Sim wheel ABI).
- CUDA-capable GPU. Main experiments ran on a single RTX 4090.
- RSL-RL (installed with Isaac Lab).
- Docker with the NVIDIA Container Toolkit, for the Octo server.

## Install

With an Isaac Lab environment activated:

```bash
git clone <your-fork-url> rpd-isaaclab
cd rpd-isaaclab
pip install -e ./rpd_isaaclab
```

Importing `rpd_tasks` registers:

- `Isaac-RPD-PickCube-Franka-IK-Rel-v0`  (+ `-Play-v0`)
- `Isaac-RPD-PushCube-Franka-IK-Rel-v0`  (+ `-Play-v0`, `-Play-13D-v0`)
- `Isaac-RPD-PullCube-Franka-IK-Rel-v0`  (+ `-Play-v0`)
- `Isaac-RPD-LiftCubeSimple-Franka-IK-Rel-v0` (+ `-Play-v0`)
- `Isaac-RPD-StackCube-Franka-IK-Rel-v0`  (+ `-Play-v0`)

## Train a PPO baseline

Standard RSL-RL train script from Isaac Lab (import `rpd_tasks` inside your
train entry point, or symlink the package):

```bash
python <isaaclab>/scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-RPD-PickCube-Franka-IK-Rel-v0 \
    --headless
```

Checkpoints land under `logs/rsl_rl/rpd_pick_cube/<run_name>/`.

## Record an RLDS dataset for Octo fine-tuning

```bash
python scripts/record_successful_episodes.py \
    --task pick --camera_angle 1 \
    --checkpoint logs/rsl_rl/rpd_pick_cube/<run>/model_1499.pt \
    --output_dir datasets/pick_a1 --max_episodes 5000 --headless
```

Then convert the staged pickles into TFRecords:

```bash
python scripts/convert_to_tfrecords.py --input datasets/pick_a1 \
    --output datasets/pick_a1_tfds
```

See each script's module docstring for the exact layout on disk.

## Octo server (Docker Compose)

Octo runs on JAX and is served in its own container. `docker-compose.yml`
defines two services that share the `octo-server` image, so the same
container can either serve inference on port 8000 or run a fine-tuning job.

**Point the compose file at your local paths first**, then:

```bash
# Inference server (blocks; kept running while you train / evaluate).
docker compose up -d octo-inference

# Fine-tune Octo on an RLDS dataset staged under ./datasets/. One-shot job.
docker compose run --rm octo-finetune \
    --dataset /workspace/datasets/pick_a1_tfds \
    --steps 50000 \
    --output /workspace/checkpoints/pick_a1
```

The inference container mounts a checkpoint directory (baked in via
`OCTO_CHECKPOINT`), because hot-swapping the ~500 MB checkpoint at runtime
tends to crash the server. Swap checkpoints by restarting the service with a
different mount / env value.

Client-side settings live in `rpd_isaaclab/eval_octo.yaml`
(`server.url`, `eval.num_envs`, `eval.request_timeout_s`, etc.).

## Evaluate Octo on the Isaac Lab tasks

With the inference container running:

```bash
cd rpd_isaaclab
python eval_octo.py --task pick --headless
```

Runs the number of parallel envs and episodes specified in `eval_octo.yaml`,
dispatches one `POST /predict` per env per step through a thread pool, and
writes per-episode outcomes to `eval_octo_results.csv`.

## Record side-by-side MP4 samples

```bash
python scripts/record_pickcube_samples.py \
    --checkpoint logs/rsl_rl/rpd_pick_cube/<run>/model_1499.pt \
    --headless
```

Outputs land in `outputs/pickcube_samples/<timestamp>/{success,fail}/`.

## Citation

```bibtex
@inproceedings{mello2026rpd,
  title     = {Vision-Language-Action Models: Adaptive and Uncertainty-Gated
               Policy Distillation for Robotic Manipulation},
  author    = {Mello, Nicolas and Barros, Leliane},
  booktitle = {Encontro Nacional de Intelig{\^e}ncia Artificial e
               Computacional (ENIAC)},
  year      = {2026}
}
```
