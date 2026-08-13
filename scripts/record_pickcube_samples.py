"""Collect MP4 samples of PickCube rollouts — 3 successful and 3 failed.

Runs the PickCube env in parallel, plays a PPO checkpoint, and writes
per-episode MP4s (from the on-scene camera) into an output directory, split
into `success/` and `fail/` subfolders so you can eyeball them and pick two.

Usage (from IsaacLab root):

    ./isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/record_pickcube_samples.py --headless

Notable flags:
    --checkpoint PATH       Single checkpoint (.pt). Defaults to WORKS_DEFAULT/model_1499.pt.
    --checkpoints P1 P2 ... Try multiple checkpoints in order. Moves to the next
                            after --per_ckpt_max_steps if the current one produces
                            zero successes — useful when you don't know which
                            trained runs actually work.
    --n_success N           Target successful episodes (default 3).
    --n_fail    N           Target failed episodes    (default 3).
    --output_dir DIR        Where to drop MP4s (default: outputs/pickcube_samples/<timestamp>).

Success rule (matches record_successful_episodes.py):
    cube z in robot-root frame > 0.15 m at episode end.
"""

# ── Must happen before ANY Isaac Sim / IsaacLab import ────────────────────
import argparse
import sys
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from isaaclab.app import AppLauncher

_DEFAULT_CKPT = str(
    Path(__file__).resolve().parents[3]
    / "logs" / "rsl_rl" / "rpd_pick_cube" / "WORKS_DEFAULT" / "model_1499.pt"
)

parser = argparse.ArgumentParser(description="Collect MP4 samples of PickCube successes and failures.")
parser.add_argument("--checkpoint",  type=str, default=None,
                    help="Single .pt checkpoint. Ignored if --checkpoints is set.")
parser.add_argument("--checkpoints", type=str, nargs="+", default=None,
                    help="Ordered list of .pt checkpoints to try. Skips to next after "
                         "--per_ckpt_max_steps if the current one produces 0 successes.")
parser.add_argument("--n_success",   type=int, default=3)
parser.add_argument("--n_fail",      type=int, default=3)
parser.add_argument("--output_dir",  type=str, default=None,
                    help="Output directory (default: outputs/pickcube_samples/<timestamp>).")
parser.add_argument("--per_ckpt_max_steps", type=int, default=1500,
                    help="Max env steps per checkpoint before giving up if no successes seen.")
parser.add_argument("--overall_max_steps",  type=int, default=8000,
                    help="Hard global cap across all checkpoints.")
parser.add_argument("--fps",         type=int, default=25)
parser.add_argument("--camera_angle", type=int, default=1, choices=[1, 2],
                    help="Primary angle (scene default). A second camera is always added and both are stacked side-by-side in the MP4.")
AppLauncher.add_app_launcher_args(parser)
args_cli, _unknown = parser.parse_known_args()

# scene_cfg.py reads camera flags from sys.argv at import time; re-inject.
args_cli.enable_cameras = True
for flag, val in [("--enable_cameras", None), ("--camera_angle", str(args_cli.camera_angle))]:
    if flag not in sys.argv:
        sys.argv.append(flag)
        if val is not None:
            sys.argv.append(val)

# Rasterizer + non-blocking hydra: same recipe as record_successful_episodes.py,
# required for reliable headless rendering on Windows.
_raster_kit_args = (
    "--/rtx/rendermode=LightspeedRasterScene"
    " --/app/renderer/waitIdle=false"
    " --/app/hydraEngine/waitIdle=false"
    " --/app/offscreenRender/enabled=true"
)
args_cli.kit_args = (args_cli.kit_args + " " + _raster_kit_args) if args_cli.kit_args else _raster_kit_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── Post-launch imports ───────────────────────────────────────────────────
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from rsl_rl.modules import ActorCritic

import isaaclab.sim as sim_utils
from isaaclab.sensors import TiledCameraCfg
from scipy.spatial.transform import Rotation

import isaaclab_tasks  # noqa: F401
import rpd_tasks        # noqa: F401  — registers Isaac-RPD-* envs

# Camera pose table mirrors rpd_tasks.common.scene_cfg._CAMERA_ANGLES so we can
# spawn a second camera at the *other* angle in the same scene.
_CAMERA_ANGLES = {
    1: dict(pos=(1.5, 0.6, 0.6), yaw=212.5, pitch=23.7, roll=0.0),
    2: dict(pos=(1.1, 0.0, 1.2), yaw=180.0, pitch=63.7, roll=0.0),
}


def _make_camera_cfg(prim_name: str, angle_id: int) -> TiledCameraCfg:
    a = _CAMERA_ANGLES[angle_id]
    q_xyzw = Rotation.from_euler("ZYX", [a["yaw"], a["pitch"], a["roll"]], degrees=True).as_quat()
    return TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/" + prim_name,
        width=256, height=256, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0,
            horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5),
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=(float(a["pos"][0]), float(a["pos"][1]), float(a["pos"][2])),
            rot=(float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])),
            convention="world",
        ),
    )

# ── Constants (must match rsl_rl_ppo_cfg.py for pick) ─────────────────────
GYM_ID             = "Isaac-RPD-PickCube-Franka-IK-Rel-Play-v0"
NUM_OBS_PICK       = 35
NUM_ACTIONS        = 7
ACTOR_HIDDEN_DIMS  = [256, 128, 64]
CRITIC_HIDDEN_DIMS = [256, 128, 64]
SUCCESS_Z_THRESH   = 0.15


def load_policy(ckpt_path: str, device: str) -> ActorCritic:
    ckpt = torch.load(ckpt_path, map_location=device)
    if "model_state_dict" not in ckpt:
        raise KeyError(f"Expected 'model_state_dict' in {ckpt_path}, got: {list(ckpt.keys())}")
    state_dict = ckpt["model_state_dict"]
    actor_in = state_dict["actor.0.weight"].shape[1]
    if actor_in != NUM_OBS_PICK:
        raise ValueError(f"Checkpoint actor input dim={actor_in} != pick obs dim {NUM_OBS_PICK}: {ckpt_path}")
    dummy_obs  = {"policy": torch.zeros(1, NUM_OBS_PICK, device=device)}
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    ac = ActorCritic(
        obs=dummy_obs, obs_groups=obs_groups, num_actions=NUM_ACTIONS,
        actor_hidden_dims=ACTOR_HIDDEN_DIMS, critic_hidden_dims=CRITIC_HIDDEN_DIMS,
        activation="elu", init_noise_std=1.0,
    )
    ac.load_state_dict(state_dict)
    ac.to(device).eval()
    print(f"[load_policy] {ckpt_path}  (iter={ckpt.get('iter', '?')})")
    return ac


def write_mp4(path: Path, frames: list[np.ndarray], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(path), frames, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    print(f"[save] {path.name}  ({len(frames)} frames)")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args_cli.checkpoints:
        ckpt_list = args_cli.checkpoints
    else:
        ckpt_list = [args_cli.checkpoint or _DEFAULT_CKPT]
    for p in ckpt_list:
        if not Path(p).exists():
            print(f"[warn] Checkpoint missing: {p}")

    out_root = Path(args_cli.output_dir).resolve() if args_cli.output_dir else (
        Path(__file__).resolve().parents[3]
        / "outputs" / "pickcube_samples" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    (out_root / "success").mkdir(parents=True, exist_ok=True)
    (out_root / "fail").mkdir(parents=True, exist_ok=True)
    print(f"[main] output dir: {out_root}")

    # ── Build env ────────────────────────────────────────────────────────
    from rpd_tasks.pick_cube.pick_cube_env_cfg import FrankaPickCubeEnvCfg_PLAY
    env_cfg = FrankaPickCubeEnvCfg_PLAY()
    env_cfg.sim.device = device
    env_cfg.seed = 42

    # Primary camera ("camera") is spawned by scene_cfg from --camera_angle.
    # Add the *other* angle as a second camera in the same scene so both views
    # come from the same rollout and we can stack them side-by-side.
    primary_angle   = args_cli.camera_angle
    secondary_angle = 2 if primary_angle == 1 else 1
    env_cfg.scene.camera2 = _make_camera_cfg("Camera2", secondary_angle)

    env = gym.make(GYM_ID, cfg=env_cfg)
    isaac_env = env.unwrapped
    num_envs  = isaac_env.num_envs
    camera    = isaac_env.scene["camera"]
    camera2   = isaac_env.scene["camera2"]
    print(f"[main] {num_envs} parallel envs, primary angle={primary_angle}, secondary angle={secondary_angle}, fps={args_cli.fps}")

    frame_buffers: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
    # Last non-blank frame per env per camera. Two TiledCameras alternate
    # render passes in Isaac Sim, so at every tick one of the two returns a
    # (near-)blank buffer. Substituting the cached frame keeps both halves of
    # the side-by-side MP4 populated (at worst one tick stale).
    last_good_cam1: list[np.ndarray | None] = [None] * num_envs
    last_good_cam2: list[np.ndarray | None] = [None] * num_envs
    n_success_saved = 0
    n_fail_saved    = 0
    total_steps     = 0

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]

    for ckpt_path in ckpt_list:
        if n_success_saved >= args_cli.n_success and n_fail_saved >= args_cli.n_fail:
            break
        try:
            policy = load_policy(ckpt_path, device)
        except Exception as e:
            print(f"[skip] {ckpt_path}: {e}")
            continue

        ckpt_tag = Path(ckpt_path).parent.name + "__" + Path(ckpt_path).stem
        ckpt_steps      = 0
        ckpt_successes  = 0
        ckpt_fails      = 0
        # Clear buffers on checkpoint switch so we don't attribute frames across policies.
        for i in range(num_envs):
            frame_buffers[i] = []

        with torch.inference_mode():
            while simulation_app.is_running():
                if n_success_saved >= args_cli.n_success and n_fail_saved >= args_cli.n_fail:
                    break
                if ckpt_steps >= args_cli.per_ckpt_max_steps and ckpt_successes == 0:
                    print(f"[main] {ckpt_tag}: no successes in {ckpt_steps} steps — moving on.")
                    break
                if total_steps >= args_cli.overall_max_steps:
                    print(f"[main] overall step cap ({args_cli.overall_max_steps}) reached — stopping.")
                    break

                obs_tensor = obs if isinstance(obs, torch.Tensor) else torch.as_tensor(obs, device=device)
                obs_np = obs_tensor.cpu().numpy()

                def _grab_rgb(cam):
                    r = cam.data.output["rgb"]
                    r = r.cpu().numpy() if isinstance(r, torch.Tensor) else np.asarray(r)
                    return r[:, :, :, :3].astype(np.uint8)
                rgb1_np = _grab_rgb(camera)     # (N, H, W, 3) — primary angle
                rgb2_np = _grab_rgb(camera2)    # (N, H, W, 3) — secondary angle
                # Per-env staleness fix: substitute cached frame when this
                # camera didn't render this tick. "Blank" = mean pixel value
                # under 5 (uninitialized/black tile).
                for i in range(num_envs):
                    f1 = rgb1_np[i]
                    if f1.mean() < 5.0 and last_good_cam1[i] is not None:
                        f1 = last_good_cam1[i]
                    else:
                        last_good_cam1[i] = f1
                    f2 = rgb2_np[i]
                    if f2.mean() < 5.0 and last_good_cam2[i] is not None:
                        f2 = last_good_cam2[i]
                    else:
                        last_good_cam2[i] = f2
                    frame_buffers[i].append(np.concatenate([f1, f2], axis=1))  # (H, 2W, 3)

                actions = policy.act_inference({"policy": obs_tensor})
                obs_dict, _rew, terminated, truncated, _infos = env.step(actions)
                obs = obs_dict["policy"]

                def _np(t): return t.cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
                term_np = _np(terminated).astype(bool)
                trunc_np = _np(truncated).astype(bool)
                done_np  = term_np | trunc_np
                policy.reset(torch.as_tensor(done_np, device=device))

                ckpt_steps  += 1
                total_steps += 1

                if done_np.any():
                    cube_z_rf = obs_np[:, 20]   # cube z in robot-root frame (pre-reset obs)
                    for i in np.nonzero(done_np)[0]:
                        frames = frame_buffers[i]
                        success = bool(cube_z_rf[i] > SUCCESS_Z_THRESH)
                        if success and n_success_saved < args_cli.n_success:
                            path = out_root / "success" / f"success_{n_success_saved:02d}_env{i}_{ckpt_tag}.mp4"
                            write_mp4(path, frames, args_cli.fps)
                            n_success_saved += 1
                            ckpt_successes += 1
                        elif (not success) and n_fail_saved < args_cli.n_fail:
                            path = out_root / "fail" / f"fail_{n_fail_saved:02d}_env{i}_{ckpt_tag}.mp4"
                            write_mp4(path, frames, args_cli.fps)
                            n_fail_saved += 1
                            ckpt_fails += 1
                        frame_buffers[i] = []
                        last_good_cam1[i] = None
                        last_good_cam2[i] = None
                    print(f"[progress] step={total_steps}  success={n_success_saved}/{args_cli.n_success}  "
                          f"fail={n_fail_saved}/{args_cli.n_fail}  ({ckpt_tag})")

    env.close()
    print(f"\n[done] saved {n_success_saved} success, {n_fail_saved} fail")
    print(f"[done] browse: {out_root}")


if __name__ == "__main__":
    main()
    simulation_app.close()
