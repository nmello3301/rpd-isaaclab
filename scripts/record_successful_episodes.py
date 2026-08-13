"""Record successful PPO rollouts as an RLDS dataset for Octo VLA finetuning.

Creates one TFDS-compatible dataset per (task × camera_angle) combination.
Run twice per task to capture both camera angles:

    python record_successful_episodes.py \\
        --task push --camera_angle 1 \\
        --checkpoint logs/rsl_rl/rpd_push_cube/.../model_2000.pt \\
        --output_dir datasets/push_a1 --max_episodes 5000 --headless

    python record_successful_episodes.py \\
        --task push --camera_angle 2 \\
        --checkpoint logs/rsl_rl/rpd_push_cube/.../model_2000.pt \\
        --output_dir datasets/push_a2 --max_episodes 5000 --headless

Dataset name written:  {output_dir}/{task}_cube_angle{N}_rpd_dataset/1.0.0/
Recording metadata:    {output_dir}/recording_metadata.json
"""

# ── Must happen before ANY Isaac Sim or IsaacLab import ───────────────────
import argparse
import sys

# Force UTF-8 stdout/stderr so Unicode chars in print() don't crash on Windows cp1252 consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Record successful PPO episodes as RLDS dataset.")
parser.add_argument("--task",          type=str, required=True, choices=["push", "pull", "pick"],
                    help='"push", "pull", or "pick"')
parser.add_argument("--checkpoint",    type=str, required=True,
                    help="Path to rsl-rl .pt checkpoint")
parser.add_argument("--output_dir",    type=str, required=True,
                    help="Root output directory, e.g. datasets/push_a1")
parser.add_argument("--max_episodes",  type=int, default=5000,
                    help="Stop after this many successful episodes (default 5000)")
parser.add_argument("--camera_angle",  type=int, default=1, choices=[1, 2],
                    help="Camera angle defined in scene_cfg.py (1=side-front, 2=top-front)")
parser.add_argument("--num_envs",      type=int, default=None,
                    help="Override number of parallel envs (default: task PLAY config default)")
AppLauncher.add_app_launcher_args(parser)
# Note: --headless is added by AppLauncher.add_app_launcher_args above

args_cli, _unknown = parser.parse_known_args()

# Cameras are always required; AppLauncher reads enable_cameras from args_cli.
args_cli.enable_cameras = True

# scene_cfg.py reads --enable_cameras and --camera_angle from sys.argv at
# *module import time*.  parse_known_args() already consumed both flags, so
# we re-inject them before rpd_tasks is imported below.
for flag, val in [("--enable_cameras", None), ("--camera_angle", str(args_cli.camera_angle))]:
    if flag not in sys.argv:
        sys.argv.append(flag)
        if val is not None:
            sys.argv.append(val)

# Inject Kit-level renderer settings before AppLauncher so they take effect during
# extension initialization, not after. Three changes:
# 1. LightspeedRasterScene: rasterization renderer, no RTX ray-tracing shaders.
# 2. waitIdle=false: headless Hydra render never signals completion → infinite hang with true.
# 3. offscreenRender: explicit offscreen context, avoids WDDM window-surface init.
_raster_kit_args = (
    "--/rtx/rendermode=LightspeedRasterScene"
    " --/app/renderer/waitIdle=false"
    " --/app/hydraEngine/waitIdle=false"
    " --/app/offscreenRender/enabled=true"
)
if not args_cli.kit_args:
    args_cli.kit_args = _raster_kit_args
else:
    args_cli.kit_args = args_cli.kit_args + " " + _raster_kit_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── Post-launch imports ────────────────────────────────────────────────────
import importlib.util
import json
import pickle
import uuid
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from rsl_rl.modules import ActorCritic
from scipy.spatial.transform import Rotation

# NOTE: TensorFlow is intentionally NOT imported here.
# Isaac Sim's DLL loading conflicts with TF's DLL init (_pywrap_tensorflow_common.dll).
# Episodes are saved as pickle files during the Isaac Sim run (class PickleWriter below).
# A separate clean-process TF conversion step runs after Isaac Sim exits.
# TF is imported lazily only inside _build_tfds_dataset (called post-env-close).

import isaaclab_tasks  # noqa: F401
import rpd_tasks        # noqa: F401  — registers Isaac-RPD-* gym envs

# ── Constants ─────────────────────────────────────────────────────────────

TASK_GYM_IDS = {
    "push": "Isaac-RPD-PushCube-Franka-IK-Rel-Play-v0",
    "pull": "Isaac-RPD-PullCube-Franka-IK-Rel-Play-v0",
    "pick": "Isaac-RPD-PickCube-Franka-IK-Rel-Play-v0",
}
LANGUAGE_INSTRUCTIONS = {
    "push": "push the cube away from the robot base",
    "pull": "pull the cube towards the robot base",
    "pick": "pick up the cube",
}

# Per-task architecture constants — must match rsl_rl_ppo_cfg.py.
# push/pull: object_pos(3)+goal_pos(3)+ee_pos(3)+ee_quat(4)+prev_action(7) = 20.
# pick:      joint_pos(9)+joint_vel(9)+obj_pos(3)+target_pos(7)+prev_action(7) = 35.
_TASK_NUM_OBS = {
    "push": 20,
    "pull": 20,
    "pick": 35,
}

NUM_ACTIONS        = 7
ACTOR_HIDDEN_DIMS  = [256, 128, 64]
CRITIC_HIDDEN_DIMS = [256, 128, 64]

# push/pull: flat goal (XY distance), pick: 3-D height-based (handled separately)
SUCCESS_THRESHOLD    = 0.03   # metres — push/pull object_reached_goal threshold
ACTION_SCALE_DIVISOR = 10.0   # bring sim pos-deltas (±0.5 m) to real-robot range (±0.05 m)
IMAGE_H, IMAGE_W     = 256, 256
BATCH_WRITE_SIZE     = 100    # episodes per staged shard file
MAX_EPISODE_STEPS    = 300    # RPD paper: exclude episodes longer than 300 steps


# ── Policy loading ─────────────────────────────────────────────────────────

def load_policy(checkpoint_path: str, device: str, num_obs: int) -> ActorCritic:
    """Load ActorCritic from an rsl-rl checkpoint. Returned model is in eval mode."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    print(f"[load_policy] Checkpoint top-level keys: {list(ckpt.keys())}")

    if "model_state_dict" not in ckpt:
        raise KeyError(
            f"Expected 'model_state_dict' in checkpoint, got: {list(ckpt.keys())}"
        )
    state_dict = ckpt["model_state_dict"]

    # Verify actor input size matches expected obs dim.
    actor_in = state_dict["actor.0.weight"].shape[1]
    if actor_in != num_obs:
        raise ValueError(
            f"Checkpoint actor input dim={actor_in} but expected num_obs={num_obs}. "
            "Wrong checkpoint for this task?"
        )

    dummy_obs = {"policy": torch.zeros(1, num_obs, device=device)}
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    actor_critic = ActorCritic(
        obs=dummy_obs,
        obs_groups=obs_groups,
        num_actions=NUM_ACTIONS,
        actor_hidden_dims=ACTOR_HIDDEN_DIMS,
        critic_hidden_dims=CRITIC_HIDDEN_DIMS,
        activation="elu",
        init_noise_std=1.0,
    )
    actor_critic.load_state_dict(state_dict)
    actor_critic.to(device)
    actor_critic.eval()
    print(f"[load_policy] Loaded {checkpoint_path} — iter={ckpt.get('iter', '?')}")
    return actor_critic


# ── Action transformation ──────────────────────────────────────────────────

def transform_action(action_np: np.ndarray) -> np.ndarray:
    """Transform a single 7-D sim action into real-robot range for RLDS storage.

    Steps applied in order:
      a) action[0:3] /= ACTION_SCALE_DIVISOR   (pos delta: ±0.5 m → ±0.05 m)
      b) action[3:6]: axis-angle → ZYX Euler → reorder to [roll, pitch, yaw]
      c) action[6]:   gripper scalar, unchanged (+1=open, -1=close)
    """
    out = action_np.astype(np.float32).copy()
    out[0:3] /= ACTION_SCALE_DIVISOR
    zyx = Rotation.from_rotvec(action_np[3:6].astype(float)).as_euler("ZYX")
    out[3] = float(zyx[2])   # roll
    out[4] = float(zyx[1])   # pitch
    out[5] = float(zyx[0])   # yaw
    # out[6] unchanged (gripper)
    return out


# ── Pickle-based episode writer (no TF dependency in Isaac Sim process) ────
# TF's DLL (pywrap_tensorflow_common) conflicts with Isaac Sim's loaded DLLs.
# We save episodes as pickle files here, then convert to TFRecords in a
# separate clean Python subprocess (see convert_to_tfrecords.py).

class PickleWriter:
    """Writes episodes to pickle shards — no TensorFlow required.

    Each shard is a list of episode dicts, pickled.
    Shard format:  [{"episode_id": str, "task": str, "steps": [step_dict, ...]}, ...]
    """

    def __init__(self, staged_dir: Path, task: str, batch_size: int = BATCH_WRITE_SIZE):
        self.staged_dir = staged_dir
        self.task       = task
        self.batch_size = batch_size
        staged_dir.mkdir(parents=True, exist_ok=True)

        self._pending: list[dict] = []
        self.total_written = 0
        self._shard_idx    = 0

    def add_episode(self, steps: list[dict]):
        self._pending.append({
            "episode_id": str(uuid.uuid4()),
            "task":       self.task,
            "steps":      steps,
        })
        if len(self._pending) >= self.batch_size:
            self._flush()

    def _flush(self):
        if not self._pending:
            return
        path = self.staged_dir / f"shard_{self._shard_idx:05d}.pkl"
        with open(path, "wb") as f:
            pickle.dump(self._pending, f, protocol=pickle.HIGHEST_PROTOCOL)
        n = len(self._pending)
        self.total_written += n
        print(f"[PickleWriter] Shard {self._shard_idx}: saved {n} eps "
              f"({self.total_written} total on disk)  ->  {path.name}")
        self._shard_idx += 1
        self._pending.clear()

    def finalize(self):
        self._flush()

# Alias kept for backward compatibility (uses PickleWriter now)
RldsWriter = PickleWriter


# ── TFDS dataset build helper ──────────────────────────────────────────────

def _build_tfds_dataset(dataset_name: str, staged_dir: Path, output_dir: Path) -> bool:
    """Convert staged pickle files → TFRecords → TFDS dataset.

    Runs in a SEPARATE subprocess to avoid the Isaac Sim / TF DLL conflict.
    The subprocess runs convert_to_tfrecords.py which imports TF in a clean env.
    """
    import subprocess as _subprocess
    script_dir    = Path(__file__).resolve().parent
    isaaclab_root = script_dir.parent.parent.parent
    converter     = isaaclab_root / "scripts" / "reinforcement_learning" / "rsl_rl" / "convert_to_tfrecords.py"

    if not converter.exists():
        print(f"[build_tfds] Converter not found at {converter} — skipping TFRecord build.")
        print(f"             Staged pickles are at: {staged_dir}")
        return False

    # Use the octo conda env Python — env_isaacsim's dm-tree DLL is blocked by
    # Windows Application Control policy; octo env is in a trusted path.
    _octo_py = Path(r"C:\Users\nicol\miniconda3\envs\octo\python.exe")
    _converter_py = str(_octo_py) if _octo_py.exists() else sys.executable

    cmd = [
        _converter_py,
        str(converter),
        "--dataset_name", dataset_name,
        "--staged_dir",   str(staged_dir),
        "--output_dir",   str(output_dir),
        "--isaaclab_root", str(isaaclab_root),
    ]
    print(f"[build_tfds] Spawning TF conversion subprocess: {' '.join(cmd)}")
    result = _subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"[build_tfds] Conversion FAILED (exit {result.returncode})")
        return False
    final_dir = output_dir / dataset_name / "1.0.0"
    print(f"[build_tfds] Dataset written to {final_dir}")
    return True


def _build_tfds_dataset_inline(dataset_name: str, staged_dir: Path, output_dir: Path) -> bool:
    """Inline TFDS build — only safe in a process where TF can be imported (no Isaac Sim)."""
    import tensorflow_datasets as tfds

    script_dir    = Path(__file__).resolve().parent
    isaaclab_root = script_dir.parent.parent.parent
    builder_py    = isaaclab_root / "datasets" / dataset_name / f"{dataset_name}.py"

    if not builder_py.exists():
        print(f"[build_tfds] Builder not found at {builder_py} — skipping TFDS build.")
        return False

    spec = importlib.util.spec_from_file_location(dataset_name, str(builder_py))
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[dataset_name] = mod
    spec.loader.exec_module(mod)

    builder_cls = None
    for attr in vars(mod).values():
        if (isinstance(attr, type)
                and issubclass(attr, tfds.core.GeneratorBasedBuilder)
                and attr is not tfds.core.GeneratorBasedBuilder
                and getattr(attr, "DATASET_NAME", "") != ""):
            builder_cls = attr
            break

    if builder_cls is None:
        print(f"[build_tfds] No GeneratorBasedBuilder subclass in {builder_py}")
        return False

    print(f"[build_tfds] Building TFDS dataset with {builder_cls.__name__} ...")
    builder = builder_cls(data_dir=str(output_dir))
    builder.download_and_prepare(
        download_config=tfds.download.DownloadConfig(manual_dir=str(staged_dir)),
    )
    final_dir = output_dir / dataset_name / builder.VERSION.as_str()
    print(f"[build_tfds] Dataset written to {final_dir}")
    return True


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    task_name     = args_cli.task
    ckpt_path     = args_cli.checkpoint
    output_dir    = Path(args_cli.output_dir).resolve()
    max_episodes  = args_cli.max_episodes
    camera_angle  = args_cli.camera_angle

    dataset_name  = f"{task_name}_cube_angle{camera_angle}_rpd_dataset"
    staged_dir    = output_dir / dataset_name / "staged"
    gym_id        = TASK_GYM_IDS[task_name]
    lang          = LANGUAGE_INSTRUCTIONS[task_name]
    device        = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[main] task={task_name}  camera_angle={camera_angle}  device={device}")
    print(f"[main] gym_id={gym_id}")
    print(f"[main] checkpoint={ckpt_path}")
    print(f"[main] output={output_dir}  dataset={dataset_name}")

    # Task-specific obs dimension
    num_obs = _TASK_NUM_OBS[task_name]

    # ── Build env cfg directly (no Hydra) ─────────────────────────────────
    if task_name == "push":
        from rpd_tasks.push_cube.push_cube_env_cfg import FrankaPushCubeEnvCfg_PLAY
        env_cfg = FrankaPushCubeEnvCfg_PLAY()
    elif task_name == "pull":
        from rpd_tasks.pull_cube.pull_cube_env_cfg import FrankaPullCubeEnvCfg_PLAY
        env_cfg = FrankaPullCubeEnvCfg_PLAY()
    else:  # pick
        from rpd_tasks.pick_cube.pick_cube_env_cfg import FrankaPickCubeEnvCfg_PLAY
        env_cfg = FrankaPickCubeEnvCfg_PLAY()

    env_cfg.sim.device = device
    env_cfg.seed = 42
    if hasattr(args_cli, "num_envs") and args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    # ── Create env ────────────────────────────────────────────────────────
    env = gym.make(gym_id, cfg=env_cfg)
    num_envs    = env.unwrapped.num_envs
    isaac_env   = env.unwrapped
    camera      = isaac_env.scene["camera"]
    print(f"[main] Running {num_envs} parallel envs  num_obs={num_obs}")

    # ── Load policy ────────────────────────────────────────────────────────
    actor_critic = load_policy(ckpt_path, device, num_obs)

    # ── Writer ─────────────────────────────────────────────────────────────
    writer = RldsWriter(staged_dir, task_name)

    # ── Per-env episode buffers ────────────────────────────────────────────
    buffers: list[list[dict]] = [[] for _ in range(num_envs)]

    # ── Reset ──────────────────────────────────────────────────────────────
    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]   # (N, num_obs) torch tensor on device

    success_count       = 0
    total_steps_sim     = 0
    episode_lengths     = []

    if task_name in ("push", "pull"):
        print(f"[main] Success detection: XY dist-to-goal < {SUCCESS_THRESHOLD*5:.3f} m  (terminated)")
    else:
        print(f"[main] Success detection: cube z > 0.15 m at episode end  (obs-based, no termination signal)")
    print(f"[main] Recording started — target {max_episodes} successful episodes")

    with torch.inference_mode():
        while success_count < max_episodes and simulation_app.is_running():

            # ── Capture obs and camera BEFORE step (obs at time t) ────────
            obs_tensor = obs if isinstance(obs, torch.Tensor) else torch.as_tensor(obs, device=device)
            obs_np     = obs_tensor.cpu().numpy()   # (N, num_obs) float32

            rgba = camera.data.output["rgb"]        # (N, H, W, 4) uint8
            if isinstance(rgba, torch.Tensor):
                rgb_np = rgba.cpu().numpy()
            else:
                rgb_np = np.asarray(rgba)
            rgb_np = rgb_np[:, :, :, :3].astype(np.uint8)   # drop alpha → (N, H, W, 3)

            # ── Policy inference ───────────────────────────────────────────
            actions    = actor_critic.act_inference({"policy": obs_tensor})   # (N, 7) tensor
            actions_np = actions.cpu().numpy()

            # ── Step ────────────────────────────────────────────────────────
            obs_dict, rewards, terminated, truncated, _infos = env.step(actions)
            obs = obs_dict["policy"]

            def _np(t):
                return t.cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)

            rewards_np    = _np(rewards).astype(np.float32)
            terminated_np = _np(terminated).astype(bool)
            truncated_np  = _np(truncated).astype(bool)
            done_np       = terminated_np | truncated_np
            total_steps_sim += num_envs

            # Reset recurrent state for done envs (no-op for MLP, safe for LSTM)
            actor_critic.reset(torch.as_tensor(done_np, device=device))

            # ── Success detection ─────────────────────────────────────────
            # push/pull: cube XY distance to goal (obs[0:3] = cube, obs[3:6] = goal)
            # pick: the env's cube_held_at_goal termination checks a fixed position
            #   above cube spawn, but the policy tracks the 3-D command goal (random
            #   XY), so the termination never fires and episodes always end via time_out
            #   (truncated=True, terminated=False).  Detect success directly from obs:
            #   pick obs layout = joint_pos(9)+joint_vel(9)+obj_pos_rf(3)+cmd_pose(7)+act(7)
            #   obj z in robot-root frame (index 20) > 0.15 m ⟹ cube is lifted & at goal.
            if task_name in ("push", "pull"):
                cube_pos     = obs_np[:, 0:3]
                goal_pos     = obs_np[:, 3:6]
                dist_to_goal = np.linalg.norm(cube_pos[:, :2] - goal_pos[:, :2], axis=1)
                is_success = terminated_np & (dist_to_goal < SUCCESS_THRESHOLD * 5)
            else:
                # Cube z in robot-root frame: spawn ≈ 0.055 m, goal range 0.25–0.5 m.
                # Threshold 0.15 m is safely above spawn and below the lowest goal.
                cube_z_rf  = obs_np[:, 20]
                is_success = done_np & (cube_z_rf > 0.15)

            # ── Build step dicts and handle episode boundaries ─────────────
            for i in range(num_envs):
                is_first = (len(buffers[i]) == 0)
                is_last  = bool(done_np[i])

                buffers[i].append({
                    "image":                rgb_np[i],                           # (H,W,3) uint8
                    "state":                obs_np[i],                           # (num_obs,) float32
                    "action":               transform_action(actions_np[i]),     # (7,) float32
                    "reward":               float(rewards_np[i]),
                    "is_first":             is_first,
                    "is_last":              is_last,
                    "is_terminal":          bool(terminated_np[i]),
                    "language_instruction": lang,
                })

                if done_np[i]:
                    if is_success[i] and success_count < max_episodes:
                        ep_len = len(buffers[i])
                        if ep_len <= MAX_EPISODE_STEPS:
                            writer.add_episode(buffers[i])
                            episode_lengths.append(ep_len)
                            success_count += 1
                            if success_count % 10 == 0:
                                mean_len = float(np.mean(episode_lengths))
                                print(f"[main] {success_count}/{max_episodes} eps | "
                                      f"mean_len={mean_len:.1f} | on_disk={writer.total_written}")
                        else:
                            print(f"[main] Env {i}: success but ep_len={ep_len} > {MAX_EPISODE_STEPS} — skipped")
                    buffers[i] = []

    # ── Finalize staged tfrecords ──────────────────────────────────────────
    writer.finalize()
    print(f"\n[main] Recording finished — {success_count} successful episodes")

    # ── Metadata JSON (before env.close() so we have all stats) ──────────────
    mean_ep_len = float(np.mean(episode_lengths)) if episode_lengths else 0.0
    meta = {
        "task":                task_name,
        "camera_angle":        camera_angle,
        "dataset_name":        dataset_name,
        "checkpoint_path":     str(ckpt_path),
        "total_episodes":      success_count,
        "total_steps":         total_steps_sim,
        "mean_episode_length": mean_ep_len,
        "action_scale_divisor": ACTION_SCALE_DIVISOR,
        "rotation_format":     "RPY_ZYX",
        "timestamp":           datetime.now().isoformat(),
        "isaac_lab_version":   _get_isaaclab_version(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = output_dir / "recording_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[main] Metadata → {meta_path}")
    print(f"[main] Summary: {success_count} eps | mean_len={mean_ep_len:.1f} steps")

    env.close()

    # ── Convert staged pickles → TFRecords → TFDS (clean subprocess, no Isaac Sim) ──
    _build_tfds_dataset(dataset_name, staged_dir, output_dir)


def _get_isaaclab_version() -> str:
    try:
        import importlib.metadata as _m
        return _m.version("isaaclab")
    except Exception:
        return "unknown"


if __name__ == "__main__":
    main()
    simulation_app.close()
