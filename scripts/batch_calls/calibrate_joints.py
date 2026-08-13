"""Interactive calibration helper to find correct GRASP_INIT_JOINTS.

Keyboard controls (click the terminal first so it has focus):
  1 2 3 4 5 6   → increase joint 1–6 by INCREMENT
  Q W E R T Y   → decrease joint 1–6 by INCREMENT
  Enter         → print current joint values + midpoint offset
  +/-           → double / halve the step increment
  Ctrl+C        → quit

Workflow
--------
1. Run this script:
       python self_implemented/USED_FOR_THESIS/batch_calls/calibrate_joints.py
2. Isaac Sim GUI opens.  Click the terminal window to give it keyboard focus.
3. Nudge joints with the keys above until the gripper brackets the cube.
4. Press Enter to print joint values and the midpoint→target offset.
5. Repeat until distance < 0.02 m.
6. Copy the printed joint list into GRASP_INIT_JOINTS in events.py.

Optional flags
--------------
--num_envs N       number of parallel envs  (default: 1)
--increment F      starting step size in radians (default: 0.05)
"""

import argparse

parser = argparse.ArgumentParser(description="Calibrate GRASP_INIT_JOINTS interactively.")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--increment", type=float, default=0.05, help="Joint step size in radians.")
parser.add_argument(
    "--pose",
    choices=["open", "closed"],
    default="open",
    help="Which pose to start from: 'open' (GRASP_INIT_JOINTS, fingers at 0.04 m) "
         "or 'closed' (GRASP_CLOSED_JOINTS, fingers at 0.0 m). Default: open.",
)

from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports that need the app live ──────────────────────────────────────────
import json
import msvcrt
import os
import sys
import tempfile

import gymnasium as gym
import torch

# Wire curriculum_grasp_prob = 1.0 and force the requested pose
_overrides = {
    "reward_mode": "custom",
    "curriculum_grasp_prob": 1.0,
    "curriculum_grip_split": 1.0 if args_cli.pose == "closed" else 0.0,
}
_tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
json.dump(_overrides, _tmp)
_tmp.close()
os.environ["RPD_REWARD_OVERRIDES"] = _tmp.name

import isaaclab_tasks  # noqa: F401

sys.path.insert(
    0,
    str(
        __import__("pathlib").Path(__file__).parent.parent  # USED_FOR_THESIS/
        / "rpd_isaaclab"
    ),
)
import rpd_tasks  # noqa: F401

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

sys.path.insert(
    0,
    str(
        __import__("pathlib").Path(__file__).parent.parent
        / "rpd_isaaclab"
        / "rpd_tasks"
        / "common"
        / "mdp"
    ),
)
from events import GRASP_INIT_JOINTS, GRASP_CLOSED_JOINTS, GRASP_MIDPOINT_LOCAL, CUBE_SPAWN_Z  # noqa: E402

TASK = "Isaac-RPD-PickCube-Franka-IK-Rel-v0"

env_cfg = parse_env_cfg(TASK, num_envs=args_cli.num_envs)
env_cfg.episode_length_s = 100_000.0   # prevent auto-resets during calibration
env = gym.make(TASK, cfg=env_cfg, render_mode=None)
env.reset()

raw = env.unwrapped
robot = raw.scene["robot"]
cube = raw.scene["object"]
finger_ids, _ = robot.find_bodies(["panda_leftfinger", "panda_rightfinger"])
zero_action = torch.zeros(args_cli.num_envs, env.action_space.shape[-1], device=raw.device)
all_env_ids = torch.arange(args_cli.num_envs, device=raw.device)

# ── mutable state ────────────────────────────────────────────────────────────
# Work in CPU float32; broadcast to all envs when writing to sim.
_start_joints = GRASP_CLOSED_JOINTS if args_cli.pose == "closed" else GRASP_INIT_JOINTS
current_joints = _start_joints.clone()       # shape (9,)  — 7 arm + 2 finger
increment = args_cli.increment               # radians per keypress (arm joints)
finger_increment = 0.005                     # metres per keypress (fingers, range 0–0.04)


# ── key → (joint_index, sign) ────────────────────────────────────────────────
# Joints 0–5 = panda_joint1–6  |  6 = joint7  |  7,8 = finger_joint1,2
# 8/I move both fingers together (open/close). 9/O removed (fingers always mirrored).
_POSITIVE = {b'1': 0, b'2': 1, b'3': 2, b'4': 3, b'5': 4, b'6': 5, b'7': 6}
_NEGATIVE = {b'q': 0, b'w': 1, b'e': 2, b'r': 3, b't': 4, b'y': 5, b'u': 6}
_FINGERS_OPEN  = b'8'   # increase both finger joints together
_FINGERS_CLOSE = b'i'   # decrease both finger joints together


def _apply_joints() -> None:
    """Force the robot to current_joints in the sim (bypasses the IK controller)."""
    n = args_cli.num_envs
    pos = current_joints.unsqueeze(0).expand(n, -1).clone().to(raw.device)
    vel = torch.zeros_like(pos)
    robot.write_joint_state_to_sim(pos, vel, env_ids=all_env_ids)


def _print_sample() -> None:
    """Print current joint values and finger-midpoint diagnostics."""
    joint_pos = robot.data.joint_pos[0].cpu()

    finger_pos_w = robot.data.body_pos_w[:, finger_ids, :]
    midpoint_w = (finger_pos_w[:, 0, :] + finger_pos_w[:, 1, :]) * 0.5
    env_origin = raw.scene.env_origins[0].cpu()
    midpoint_local = midpoint_w[0].cpu() - env_origin

    # Use the LIVE cube position as the target — not the hardcoded constant.
    cube_pos_w = cube.data.root_pos_w[0].cpu()
    cube_local = cube_pos_w - env_origin

    offset = midpoint_local - cube_local
    dist = offset.norm().item()

    print("\n" + "─" * 62)
    label = "GRASP_CLOSED_JOINTS" if args_cli.pose == "closed" else "GRASP_INIT_JOINTS"
    vals = [f"{v:.4f}" for v in joint_pos.tolist()]
    print(f"{label}  = [{', '.join(vals)}]")
    print()
    print(f"  Finger midpoint (local) : {midpoint_local.numpy().round(4).tolist()}")
    print(f"  Cube position   (local) : {cube_local.numpy().round(4).tolist()}")
    print(f"  Offset (mid−cube)       : {offset.numpy().round(4).tolist()}")
    result = "✓ GOOD (< 0.02 m)" if dist < 0.02 else "✗ keep adjusting"
    print(f"  Distance mid→cube       : {dist:.4f} m  {result}")
    print()
    print(f"  >> Copy into events.py if satisfied:")
    print(f"     {label} finger values: {joint_pos[-2:].numpy().round(4).tolist()}")
    print(f"     GRASP_MIDPOINT_LOCAL  = {midpoint_local.numpy().round(4).tolist()}")
    print(f"  Current increment       : {increment:.4f} rad  (use +/- to change)")
    print("─" * 62)


# ── initial setup ─────────────────────────────────────────────────────────────
env.step(zero_action)   # flush physics once
_apply_joints()

_pose_label = "CLOSED (fingers 0.0 m)" if args_cli.pose == "closed" else "OPEN (fingers 0.04 m)"
print(
    f"\n[calibrate_joints] Pose: {_pose_label}  — CLICK THE TERMINAL WINDOW first.\n"
    "\n"
    "  1 2 3 4 5 6 7   →  joint1–6, joint7  POSITIVE\n"
    "  Q W E R T Y U   →  joint1–6, joint7  NEGATIVE\n"
    "  8               →  open  both fingers (step 0.005 m, clamped 0–0.04)\n"
    "  I               →  close both fingers (step 0.005 m, clamped 0–0.04)\n"
    "  Enter         →  print joint values + midpoint offset\n"
    "  +  /  -       →  double / halve step increment\n"
    "  Ctrl+C        →  quit\n"
    f"\n  Starting joints : {current_joints.tolist()}\n"
    f"  Target midpoint : {GRASP_MIDPOINT_LOCAL.tolist()}\n"
    f"  Step increment  : {increment:.4f} rad\n"
)

_print_sample()

# ── main loop ─────────────────────────────────────────────────────────────────
try:
    while simulation_app.is_running():
        # Poll for keypress (non-blocking so the sim keeps running)
        if msvcrt.kbhit():
            raw_key = msvcrt.getch()
            key = raw_key.lower()

            if key in _POSITIVE:
                idx = _POSITIVE[key]
                current_joints[idx] += increment
                print(f"  joint{idx+1} → {current_joints[idx]:+.4f} rad  (step {increment:.4f})")
                _apply_joints()

            elif key in _NEGATIVE:
                idx = _NEGATIVE[key]
                current_joints[idx] -= increment
                print(f"  joint{idx+1} → {current_joints[idx]:+.4f} rad  (step {increment:.4f})")
                _apply_joints()

            elif raw_key == _FINGERS_OPEN:
                current_joints[7] = (current_joints[7] + finger_increment).clamp(0.0, 0.04)
                current_joints[8] = (current_joints[8] + finger_increment).clamp(0.0, 0.04)
                print(f"  fingers OPEN  → {current_joints[7]:+.4f} m  (finger step {finger_increment:.4f})")
                _apply_joints()

            elif key == _FINGERS_CLOSE:
                current_joints[7] = (current_joints[7] - finger_increment).clamp(0.0, 0.04)
                current_joints[8] = (current_joints[8] - finger_increment).clamp(0.0, 0.04)
                print(f"  fingers CLOSE → {current_joints[7]:+.4f} m  (finger step {finger_increment:.4f})")
                _apply_joints()

            elif key in (b'\r', b'\n'):    # Enter
                _print_sample()

            elif raw_key in (b'+', b'='):  # + key (with or without shift)
                increment *= 2.0
                print(f"  increment → {increment:.4f} rad")

            elif raw_key == b'-':
                increment /= 2.0
                print(f"  increment → {increment:.4f} rad")

            elif key == b'\x03':           # Ctrl+C
                break

        env.step(zero_action)
        # Re-apply joints every frame so the action system cannot override our pose.
        _apply_joints()

except KeyboardInterrupt:
    pass

env.close()
os.unlink(_tmp.name)
print("[calibrate_joints] Done.")
