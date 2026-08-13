"""Interactive camera positioner for RPD tasks.

Keeps the sim running in the main thread. Type commands in the same terminal
while the IsaacSim GUI is open.

Commands:
  move x|y|z <metres>          e.g.  move x 0.3
  rotate yaw|pitch|roll <deg>  e.g.  rotate pitch -5
  save                         save camera_view.png right now
  pos                          print current position and angles
  reset                        return to the hardcoded starting pose
  quit                         close everything

Pitch convention: positive = camera tilts downward toward the table.
Yaw convention:  positive = camera pans to the left (counter-clockwise from above).

Run:
  python <path>/view_camera.py --task Isaac-RPD-PickCube-Franka-IK-Rel-v0 --headless --enable_cameras
"""

import argparse
import threading

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-RPD-PickCube-Franka-IK-Rel-v0")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports that need the sim app to exist first ─────────────────────────────
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import rpd_tasks  # noqa: F401, E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402
from rpd_tasks.common.scene_cfg import _CAMERA_ANGLES, _DEFAULT_CAMERA_ANGLE, _resolve_camera_angle  # noqa: E402

# ── starting camera pose: mirrors whichever angle was selected via --camera_angle ──
_angle_id   = _resolve_camera_angle()
_angle_def  = _CAMERA_ANGLES[_angle_id]
_INIT_POS   = np.array(_angle_def["pos"], dtype=np.float64)
_INIT_YAW   = float(_angle_def["yaw"])
_INIT_PITCH = float(_angle_def["pitch"])
_INIT_ROLL  = float(_angle_def["roll"])

# ── shared mutable state (main thread reads, cmd thread writes) ───────────────
cam_pos   = _INIT_POS.copy()
cam_yaw   = _INIT_YAW
cam_pitch = _INIT_PITCH
cam_roll  = _INIT_ROLL
_needs_pose     = True   # re-apply world pose (set on user command OR episode reset)
_save_pending   = False  # True when a save has been requested
_save_countdown = 0      # env steps remaining before saving; fires when it reaches 0
_quit           = False

# Steps to wait after a pose change before saving.
#
# Timeline with SAVE_SETTLE_STEPS = 2:
#   Step N:   env.step() renders OLD pos → set_world_poses(new pos) → countdown 2→1
#   Step N+1: env.step() renders NEW pos → countdown 1→0 → camera.update() → SAVE ✓
#
# IMPORTANT – write ordering guarantee (prevents race with command thread):
#   Always write _save_countdown BEFORE _save_pending so the main thread never
#   sees _save_pending=True with _save_countdown=0 (which would fire a premature save).
SAVE_SETTLE_STEPS = 2


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_tensors(pos, yaw, pitch, roll, device):
    """Convert (pos, euler-ZYX) → torch tensors suitable for set_world_poses."""
    r = Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=True)
    q_xyzw = r.as_quat()                                        # scipy → (x,y,z,w)
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32)
    t_pos = torch.tensor(pos, dtype=torch.float32, device=device).unsqueeze(0)
    t_rot = torch.tensor(q_wxyz, dtype=torch.float32, device=device).unsqueeze(0)
    return t_pos, t_rot


def _save_frame(env):
    rgb   = env.scene["camera"].data.output["rgb"]   # (1, 256, 256, 3) uint8
    frame = rgb[0].cpu().numpy()
    mn, mx, mean = int(frame.min()), int(frame.max()), float(frame.mean())
    print(f"  debug: rgb min={mn}  max={mx}  mean={mean:.1f}"
          + ("  ← all-zero buffer!" if mx == 0 else ""))
    path  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_view.png")
    try:
        import PIL.Image
        PIL.Image.fromarray(frame).save(path)
    except ImportError:
        path = path.replace(".png", ".ppm")
        h, w, _ = frame.shape
        with open(path, "wb") as f:
            f.write(f"P6\n{w} {h}\n255\n".encode())
            f.write(frame.tobytes())
    return path


def _print_state():
    print(f"    pos   : x={cam_pos[0]:+.3f}  y={cam_pos[1]:+.3f}  z={cam_pos[2]:+.3f}  (metres)")
    print(f"    angles: yaw={cam_yaw:+.1f}°  pitch={cam_pitch:+.1f}°  roll={cam_roll:+.1f}°")


# ── command thread (reads stdin while main thread runs the sim) ───────────────

def _cmd_loop():
    global cam_pos, cam_yaw, cam_pitch, cam_roll
    global _needs_pose, _save_pending, _save_countdown, _quit

    print()
    print("=" * 54)
    print("  Camera positioner — type commands below")
    print("  move x|y|z <m>          e.g.  move z -0.1")
    print("  rotate yaw|pitch|roll <deg>   rotate pitch 5")
    print("  save  |  pos  |  reset  |  quit")
    print("=" * 54)
    _print_state()
    print()

    while not _quit:
        try:
            line = input("> ").strip()
        except EOFError:
            _quit = True
            break
        if not line:
            continue
        parts = line.split()
        cmd = parts[0].lower()

        if cmd in ("quit", "q", "exit"):
            _quit = True

        elif cmd == "pos":
            _print_state()

        elif cmd == "save":
            # Save current pose — one step is enough for fresh data.
            # Write countdown BEFORE pending to prevent premature save race.
            _save_countdown = 1
            _save_pending   = True

        elif cmd == "reset":
            cam_pos   = _INIT_POS.copy()
            cam_yaw   = _INIT_YAW
            cam_pitch = _INIT_PITCH
            cam_roll  = _INIT_ROLL
            _needs_pose     = True
            # Write countdown BEFORE pending (race-condition guard).
            _save_countdown = SAVE_SETTLE_STEPS
            _save_pending   = True
            print("  Reset to initial pose.")
            _print_state()

        elif cmd == "move" and len(parts) == 3:
            axis = parts[1].lower()
            try:
                delta = float(parts[2])
            except ValueError:
                print("  bad value — expected a number"); continue
            idx = {"x": 0, "y": 1, "z": 2}.get(axis)
            if idx is None:
                print("  axis must be x, y or z"); continue
            cam_pos[idx] += delta
            _needs_pose = True
            # Write countdown BEFORE pending (race-condition guard).
            _save_countdown = SAVE_SETTLE_STEPS
            _save_pending   = True
            _print_state()

        elif cmd == "rotate" and len(parts) == 3:
            axis = parts[1].lower()
            try:
                delta = float(parts[2])
            except ValueError:
                print("  bad value — expected a number"); continue
            if axis == "yaw":
                cam_yaw += delta
            elif axis == "pitch":
                cam_pitch += delta
            elif axis == "roll":
                cam_roll += delta
            else:
                print("  axis must be yaw, pitch or roll"); continue
            _needs_pose = True
            # Write countdown BEFORE pending (race-condition guard).
            _save_countdown = SAVE_SETTLE_STEPS
            _save_pending   = True
            _print_state()

        else:
            print(f"  unknown command: {line!r}")


# ── build environment ─────────────────────────────────────────────────────────
env_cfg = parse_env_cfg(args_cli.task, num_envs=1)
env     = ManagerBasedRLEnv(cfg=env_cfg)
env.reset()

action = torch.zeros(env.action_space.shape, device=env.device)

cmd_thread = threading.Thread(target=_cmd_loop, daemon=True)
cmd_thread.start()

# ── main sim loop ─────────────────────────────────────────────────────────────
step = 0
while simulation_app.is_running() and not _quit:
    obs, rew, terminated, truncated, info = env.step(action)
    step += 1

    # Check save countdown BEFORE applying pose change: camera.data was just
    # refreshed by env.step() above.  If countdown reaches 0, the render from
    # the new position has already happened (set_world_poses was called on the
    # previous iteration) and the data is fresh.
    if _save_pending:
        if _save_countdown > 0:
            _save_countdown -= 1
        if _save_countdown == 0:
            saved = _save_frame(env)
            print(f"  → saved {saved}")
            _save_pending = False

    # Re-apply camera pose silently after any auto-reset (no PNG save)
    if terminated.any() or truncated.any():
        _needs_pose = True

    if _needs_pose:
        t_pos, t_rot = _make_tensors(cam_pos, cam_yaw, cam_pitch, cam_roll, env.device)
        env.scene["camera"].set_world_poses(t_pos, t_rot, convention="world")
        _needs_pose = False

env.close()
simulation_app.close()
import sys; sys.exit(0)  # bypass omni.syntheticdata shutdown crash on Windows
