"""Record successful LiftCubeSimple rollouts as side-by-side MP4 videos.

Both camera angles (angle 1: side-front, angle 2: top-front) are rendered
simultaneously in a single Isaac Sim process via two TiledCameraCfg fields
on a custom DualCameraSceneCfg.  No double launch penalty.

Output: <output_dir>/ep_001_side_by_side.mp4, ep_002_side_by_side.mp4, ...
        Each frame is 512×256 (angle 1 left | angle 2 right).

Usage (from IsaacLab root, env_isaacsim environment):
    python self_implemented/USED_FOR_THESIS/batch_calls/record_lift_sidebyside.py \\
        --checkpoint logs/rsl_rl/rpd_lift_cube_simple/baseline/model_1999.pt \\
        [--output_dir videos/lift_sidebyside] \\
        [--num_episodes 3] \\
        [--num_envs 4] \\
        [--fps 25] \\
        [--headless]
"""

import argparse
import sys
from pathlib import Path

# ── AppLauncher must be instantiated before any Isaac Sim import ───────────

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Record side-by-side LiftCubeSimple rollouts.")
parser.add_argument("--checkpoint",   type=str, required=True,
                    help="Path to rsl-rl .pt checkpoint file")
parser.add_argument("--output_dir",   type=str, default="videos/lift_sidebyside",
                    help="Output directory for MP4 files (default: videos/lift_sidebyside)")
parser.add_argument("--num_episodes", type=int, default=3,
                    help="Number of successful episodes to capture (default: 3)")
parser.add_argument("--num_envs",     type=int, default=4,
                    help="Parallel envs — 2 cameras per env, keep modest (default: 4)")
parser.add_argument("--fps",          type=int, default=25,
                    help="Output video frame rate (default: 25)")
AppLauncher.add_app_launcher_args(parser)

args_cli, _unknown = parser.parse_known_args()

# Cameras are always required; tell AppLauncher to enable the rendering pipeline.
args_cli.enable_cameras = True

# scene_cfg.py reads --enable_cameras from sys.argv at *module import time*,
# so we inject it now.  We deliberately omit --camera_angle because both angles
# are wired up explicitly in DualCameraSceneCfg below.
if "--enable_cameras" not in sys.argv:
    sys.argv.append("--enable_cameras")

# Rasterizer Kit args: disable RTX ray-tracing for fast headless camera output.
_kit_args = (
    "--/rtx/rendermode=LightspeedRasterScene"
    " --/app/renderer/waitIdle=false"
    " --/app/hydraEngine/waitIdle=false"
    " --/app/offscreenRender/enabled=true"
)
if not getattr(args_cli, "kit_args", None):
    args_cli.kit_args = _kit_args
else:
    args_cli.kit_args = args_cli.kit_args + " " + _kit_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── Post-launch imports ────────────────────────────────────────────────────

import numpy as np
import torch
import gymnasium as gym
from scipy.spatial.transform import Rotation

import isaaclab.sim as sim_utils
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass
from rsl_rl.modules import ActorCritic

import isaaclab_tasks  # noqa: F401

# Register RPD tasks (including lift_cube_simple)
_rpd_root = Path(__file__).resolve().parent.parent / "rpd_isaaclab"
sys.path.insert(0, str(_rpd_root))
import rpd_tasks  # noqa: F401

from rpd_tasks.lift_cube_simple.lift_cube_simple_env_cfg import (
    LiftCubeSimpleSceneCfg,
    FrankaLiftCubeSimpleEnvCfg_PLAY,
)


# ── Constants ──────────────────────────────────────────────────────────────

TASK_GYM_ID    = "Isaac-RPD-LiftCubeSimple-Franka-IK-Rel-Play-v0"

# Observation layout (matches LiftCubeSimple / PickCube):
#   joint_pos[0:9] | joint_vel[9:18] | obj_pos_rf[18:21] | cmd_pose[21:28] | action[28:35]
NUM_OBS        = 35
NUM_ACTIONS    = 7
ACTOR_HIDDEN   = [256, 128, 64]
CRITIC_HIDDEN  = [256, 128, 64]

# Cube Z in robot-root frame above this threshold → successful lift.
# Goal spawn range is 0.25–0.5 m; 0.15 m is safely above table (0.055 m).
SUCCESS_Z_IDX  = 20    # index of cube Z in flattened obs
SUCCESS_Z_TH   = 0.15  # metres


# ── Camera angle registry (mirrors scene_cfg.py) ───────────────────────────

_CAMERA_ANGLES = {
    1: dict(pos=(1.5,  0.6, 0.6), yaw=212.5, pitch=23.7, roll=0.0),
    2: dict(pos=(1.1,  0.0, 1.2), yaw=180.0, pitch=63.7, roll=0.0),
}


def _make_camera_cfg(angle_id: int) -> TiledCameraCfg:
    """Build a 256×256 TiledCameraCfg for the given angle id."""
    a = _CAMERA_ANGLES[angle_id]
    r = Rotation.from_euler("ZYX", [a["yaw"], a["pitch"], a["roll"]], degrees=True)
    q = r.as_quat()  # (x, y, z, w)
    pos = tuple(float(v) for v in a["pos"])
    rot = (float(q[3]), float(q[0]), float(q[1]), float(q[2]))  # (w, x, y, z)
    return TiledCameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Camera_A{angle_id}",
        width=256,
        height=256,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 1.0e5),
        ),
        offset=TiledCameraCfg.OffsetCfg(pos=pos, rot=rot, convention="world"),
    )


# ── Dual-camera env cfg ────────────────────────────────────────────────────

@configclass
class DualCameraSceneCfg(LiftCubeSimpleSceneCfg):
    """Replaces the single inherited camera with two angle-specific cameras."""

    # Disable the single-angle camera created by ManipulationSceneCfg when
    # --enable_cameras is present; our two explicit cameras take its place.
    camera    = None
    camera_a1: TiledCameraCfg = _make_camera_cfg(1)
    camera_a2: TiledCameraCfg = _make_camera_cfg(2)


@configclass
class DualCameraEnvCfg(FrankaLiftCubeSimpleEnvCfg_PLAY):
    scene: DualCameraSceneCfg = DualCameraSceneCfg(num_envs=4, env_spacing=2.5)

    def __post_init__(self):
        super().__post_init__()  # fills robot / object / actions / ee_frame


# ── Policy loading ─────────────────────────────────────────────────────────

def load_policy(checkpoint_path: str, device: str) -> ActorCritic:
    ckpt = torch.load(checkpoint_path, map_location=device)
    if "model_state_dict" not in ckpt:
        raise KeyError(f"Expected 'model_state_dict', got keys: {list(ckpt.keys())}")
    state_dict = ckpt["model_state_dict"]

    actor_in = state_dict["actor.0.weight"].shape[1]
    if actor_in != NUM_OBS:
        raise ValueError(
            f"Checkpoint actor input dim={actor_in}, expected NUM_OBS={NUM_OBS}. "
            "Wrong checkpoint or task?"
        )

    dummy_obs  = {"policy": torch.zeros(1, NUM_OBS, device=device)}
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    ac = ActorCritic(
        obs=dummy_obs,
        obs_groups=obs_groups,
        num_actions=NUM_ACTIONS,
        actor_hidden_dims=ACTOR_HIDDEN,
        critic_hidden_dims=CRITIC_HIDDEN,
        activation="elu",
        init_noise_std=1.0,
    )
    ac.load_state_dict(state_dict)
    ac.to(device)
    ac.eval()
    print(f"[load_policy] iter={ckpt.get('iter', '?')}  path={checkpoint_path}")
    return ac


# ── Video writing ──────────────────────────────────────────────────────────

def _add_labels(frame: np.ndarray) -> np.ndarray:
    """Burn 'Angle 1' and 'Angle 2' labels into a 512×256 frame using cv2.
    Returns the frame unchanged if cv2 is not available."""
    try:
        import cv2  # optional; gracefully omitted if missing
        out = frame.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(out, "Angle 1", (8,  22), font, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, "Angle 2", (264, 22), font, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        return out
    except ImportError:
        return frame


def write_video(frames: list[np.ndarray], output_path: Path, fps: int) -> None:
    """Write a list of (H, W, 3) uint8 RGB frames to an MP4 file.

    Tries imageio first (preferred), falls back to cv2.
    """
    labeled = [_add_labels(f) for f in frames]

    try:
        import imageio
        with imageio.get_writer(
            str(output_path), fps=fps, format="mp4", codec="libx264", quality=8
        ) as writer:
            for f in labeled:
                writer.append_data(f)
        print(f"[write_video] {len(labeled)} frames → {output_path}  (imageio)")
        return
    except Exception as e_img:
        print(f"[write_video] imageio failed ({e_img}), trying cv2 ...")

    try:
        import cv2
        h, w = labeled[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(output_path), fourcc, float(fps), (w, h))
        for f in labeled:
            out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        out.release()
        print(f"[write_video] {len(labeled)} frames → {output_path}  (cv2)")
        return
    except Exception as e_cv2:
        raise RuntimeError(
            f"Could not write video. imageio: {e_img}  cv2: {e_cv2}"
        ) from e_cv2


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    checkpoint_path = Path(args_cli.checkpoint)
    output_dir      = Path(args_cli.output_dir).resolve()
    num_episodes    = args_cli.num_episodes
    num_envs        = args_cli.num_envs
    fps             = args_cli.fps
    device          = "cuda" if torch.cuda.is_available() else "cpu"

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"[record] checkpoint  = {checkpoint_path}")
    print(f"[record] output_dir  = {output_dir}")
    print(f"[record] num_episodes= {num_episodes}   num_envs={num_envs}   fps={fps}")
    print(f"[record] device      = {device}")
    print(f"{'='*60}\n")

    # ── Build env ────────────────────────────────────────────────────────
    env_cfg                 = DualCameraEnvCfg()
    env_cfg.scene.num_envs  = num_envs
    env_cfg.sim.device      = device
    env_cfg.seed            = 42

    env        = gym.make(TASK_GYM_ID, cfg=env_cfg)
    isaac_env  = env.unwrapped
    cam_a1     = isaac_env.scene["camera_a1"]
    cam_a2     = isaac_env.scene["camera_a2"]
    print(f"[record] Env ready — {num_envs} parallel envs, 2 cameras per env.")

    # ── Load policy ───────────────────────────────────────────────────────
    actor_critic = load_policy(str(checkpoint_path), device)

    # ── Per-env frame buffers ─────────────────────────────────────────────
    # buf_a1[i] and buf_a2[i] accumulate (256, 256, 3) uint8 frames for env i.
    # Memory estimate: num_envs × 2 cameras × 250 steps × 192 KB ≈ 375 MB for 4 envs.
    buf_a1: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
    buf_a2: list[list[np.ndarray]] = [[] for _ in range(num_envs)]

    obs_dict, _ = env.reset()
    obs         = obs_dict["policy"]   # (N, 35) tensor on device
    saved_count = 0

    def _to_rgb(t) -> np.ndarray:
        """RGBA tensor/array → (N, H, W, 3) uint8."""
        arr = t.cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
        return arr[:, :, :, :3].astype(np.uint8)

    print(f"[record] Running rollouts — target {num_episodes} successful episode(s) ...\n")

    with torch.inference_mode():
        while saved_count < num_episodes and simulation_app.is_running():

            obs_t  = obs if isinstance(obs, torch.Tensor) else torch.as_tensor(obs, device=device)
            obs_np = obs_t.cpu().numpy()  # (N, 35) float32

            # Capture camera frames BEFORE the step so episode starts at initial pose.
            rgb_a1 = _to_rgb(cam_a1.data.output["rgb"])  # (N, 256, 256, 3)
            rgb_a2 = _to_rgb(cam_a2.data.output["rgb"])

            for i in range(num_envs):
                buf_a1[i].append(rgb_a1[i])
                buf_a2[i].append(rgb_a2[i])

            # Policy inference + env step
            actions                                  = actor_critic.act_inference({"policy": obs_t})
            obs_dict, _, terminated, truncated, _inf = env.step(actions)
            obs                                      = obs_dict["policy"]

            def _bool_np(t) -> np.ndarray:
                return (t.cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)).astype(bool)

            done_np = _bool_np(terminated) | _bool_np(truncated)
            actor_critic.reset(torch.as_tensor(done_np, device=device))

            # Success: cube Z in robot-root frame was above threshold when episode ended.
            # obs_np uses the pre-step observation (before reset), which reflects the
            # final cube position that triggered termination.
            cube_z   = obs_np[:, SUCCESS_Z_IDX]
            is_succ  = done_np & (cube_z > SUCCESS_Z_TH)

            for i in range(num_envs):
                if done_np[i]:
                    if is_succ[i] and saved_count < num_episodes:
                        # Stitch angle1 (left) | angle2 (right) for each frame → (256, 512, 3)
                        sidebyside = [
                            np.concatenate([f1, f2], axis=1)
                            for f1, f2 in zip(buf_a1[i], buf_a2[i])
                        ]
                        ep_num   = saved_count + 1
                        out_path = output_dir / f"ep_{ep_num:03d}_side_by_side.mp4"
                        write_video(sidebyside, out_path, fps)
                        saved_count += 1
                        print(
                            f"[record] Saved ep {saved_count}/{num_episodes} — "
                            f"{len(sidebyside)} frames, cube_z={cube_z[i]:.3f} m"
                        )

                    # Clear buffer whether or not we saved (episode is over)
                    buf_a1[i] = []
                    buf_a2[i] = []

    env.close()

    print(f"\n[record] Done — {saved_count} video(s) written to {output_dir}")
    if saved_count < num_episodes:
        print(
            f"[record] WARNING: only {saved_count}/{num_episodes} episodes collected. "
            "The policy may not lift reliably — try a stronger checkpoint or "
            "lower SUCCESS_Z_TH."
        )


if __name__ == "__main__":
    main()
    simulation_app.close()
