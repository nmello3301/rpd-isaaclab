"""Visualise the curriculum grasp-init pose.

Boots the PickCube env with the Isaac Sim GUI open, forces every reset to use
the gripper-over-cube initialisation (curriculum_grasp_prob = 1.0), and then
steps with zero actions so you can rotate the camera and inspect the pose.

Usage (run from the IsaacLab root, same as train.py):
    python self_implemented/USED_FOR_THESIS/batch_calls/check_grasp_pose.py

Optional flags passed through to AppLauncher / the env:
    --num_envs  N     number of parallel envs to show   (default: 4)
    --num_steps N     zero-action steps to hold the pose (default: 200)

The script does NOT train — it only exists to let you eyeball the pose and
confirm that GRASP_INIT_JOINTS actually centres the gripper on the cube.
"""

"""Isaac Sim must be launched before any other import."""

import argparse
import json
import os
import sys
import tempfile

# ---------------------------------------------------------------------------
# Argument parsing (must happen before AppLauncher)
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="Visualise the curriculum grasp-init pose.")
parser.add_argument("--num_envs", type=int, default=4, help="Number of parallel environments to display.")
parser.add_argument("--num_steps", type=int, default=200, help="Steps to hold the pose before exiting.")
parser.add_argument(
    "--pose",
    choices=["open", "closed"],
    default="open",
    help="Which grasp pose to visualise: 'open' (fingers at 0.04 m, must discover closing) "
         "or 'closed' (fingers at 0.0 m, cube already gripped). Default: open.",
)

# AppLauncher adds --headless etc.; we add our args first so they don't clash
from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Launch the GUI (user did NOT pass --headless, so the viewport opens)
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below runs after the Omniverse app is live."""

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

# ---------------------------------------------------------------------------
# Wire curriculum_grasp_prob = 1.0 via the same env-var mechanism used in
# normal training so the exact same code path is exercised.
# ---------------------------------------------------------------------------

_overrides = {
    "reward_mode": "custom",
    "curriculum_grasp_prob": 1.0,   # every reset uses the grasp-init pose
    # grip_split drives which joint config is used:
    #   1.0 → all envs get closed grip
    #   0.0 → all envs get open grip
    "curriculum_grip_split": 1.0 if args_cli.pose == "closed" else 0.0,
}

_tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
json.dump(_overrides, _tmp)
_tmp.close()
os.environ["RPD_REWARD_OVERRIDES"] = _tmp.name

# ---------------------------------------------------------------------------
# Register tasks (mirrors what the train script does via hydra / gym)
# ---------------------------------------------------------------------------

import isaaclab_tasks  # noqa: E402, F401  — registers base Isaac Lab tasks

# Register our RPD tasks
sys.path.insert(
    0,
    str(
        __import__("pathlib").Path(__file__).parent.parent  # USED_FOR_THESIS/
        / "rpd_isaaclab"
    ),
)
import rpd_tasks  # noqa: E402, F401  — registers Isaac-RPD-* tasks

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

# ---------------------------------------------------------------------------
# Create env
# ---------------------------------------------------------------------------

TASK = "Isaac-RPD-PickCube-Franka-IK-Rel-v0"

# parse_env_cfg reads env_cfg_entry_point from the task registry and returns
# the populated cfg object; gym.make then receives it via cfg= (Isaac Lab API)
env_cfg = parse_env_cfg(TASK, num_envs=args_cli.num_envs)
env = gym.make(TASK, cfg=env_cfg, render_mode=None)
env.reset()

print(
    f"\n[check_grasp_pose] Env created with {args_cli.num_envs} envs.\n"
    f"  Pose: {args_cli.pose.upper()} grip  "
    f"({'GRASP_CLOSED_JOINTS — fingers at 0.0 m' if args_cli.pose == 'closed' else 'GRASP_INIT_JOINTS — fingers at 0.04 m'})\n"
    f"  curriculum_grasp_prob = 1.0  →  every env spawned in grasp-init pose.\n"
    f"  Stepping {args_cli.num_steps} times with zero actions — inspect the pose in the viewport.\n"
)

# ---------------------------------------------------------------------------
# Hold the pose with zero actions
# ---------------------------------------------------------------------------

zero_action = torch.zeros(args_cli.num_envs, env.action_space.shape[-1], device=env.unwrapped.device)

for step in range(args_cli.num_steps):
    env.step(zero_action)
    if step == 0:
        # Print finger body positions so the user can verify alignment with the cube
        robot = env.unwrapped.scene["robot"]
        # Resolve finger body indices the same way the reward functions do
        finger_ids, _ = robot.find_bodies(["panda_leftfinger", "panda_rightfinger"])
        finger_pos = robot.data.body_pos_w[:, finger_ids, :]  # (N, 2, 3)
        midpoint = (finger_pos[:, 0, :] + finger_pos[:, 1, :]) * 0.5
        cube = env.unwrapped.scene["object"]
        cube_pos = cube.data.root_pos_w[:, :3]
        dist = torch.norm(midpoint - cube_pos, dim=1)
        print("[check_grasp_pose] After first step:")
        print(f"  finger midpoint (env 0): {midpoint[0].cpu().numpy().round(4)}")
        print(f"  cube position  (env 0): {cube_pos[0].cpu().numpy().round(4)}")
        print(f"  midpoint→cube dist (all envs): {dist.cpu().numpy().round(4)}")
        print()

env.close()
os.unlink(_tmp.name)
print("[check_grasp_pose] Done.")
