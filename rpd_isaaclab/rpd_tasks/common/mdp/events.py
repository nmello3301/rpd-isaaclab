"""Custom event functions for RPD manipulation tasks.

Most randomisation is handled by the base isaaclab.envs.mdp functions
(``reset_scene_to_default``, ``reset_root_state_uniform``).  This module
adds task-specific events such as the PickCube curriculum grasp initialisation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Import them explicitly so task env_cfgs can reference mdp.reset_* via the
# common mdp module without a separate import.
from isaaclab.envs.mdp import reset_root_state_uniform, reset_scene_to_default  # noqa: F401


# ---------------------------------------------------------------------------
# PickCube curriculum: pre-position gripper over cube
# ---------------------------------------------------------------------------

# Franka Panda joint configuration (9 DOF: panda_joint1-7 + finger_joint1-2).
# Goal: place the finger midpoint at approximately GRASP_MIDPOINT_LOCAL (below).
#
# Tuning guide — run check_grasp_pose.py and read the printed midpoint, then
# adjust joints until the reported midpoint matches GRASP_MIDPOINT_LOCAL.
# Fingers are set to fully open (0.04 m each) so the agent still discovers closure.
GRASP_INIT_JOINTS: torch.Tensor = torch.tensor(
    [
        #  j1      j2      j3      j4      j5     j6     j7
        0.0004, 0.4507, 0.0003, -2.4009, 0.0,  2.8747, 0.7849,
        # finger_joint1  finger_joint2 (fully open)
        0.04,  0.04,
    ],
    dtype=torch.float32,
)

# Same arm pose as GRASP_INIT_JOINTS but fingers fully closed (0.0 m each).
# Used by the gripped-start curriculum variant: the agent begins with the cube
# already captured so it only needs to learn the lift.
GRASP_CLOSED_JOINTS: torch.Tensor = torch.tensor(
    [
        #  j1      j2      j3      j4      j5     j6     j7
        0.0004, 0.4507, 0.0003, -2.4009, 0.0,  2.8747, 0.7849,
        # finger_joint1  finger_joint2 (half-closed, gripping the cube)
        0.02,  0.02,
    ],
    dtype=torch.float32,
)

# Expected finger midpoint position in the LOCAL env frame (i.e. relative to
# env origin) when the arm is at GRASP_INIT_JOINTS.
# The cube is teleported to (x, y, CUBE_SPAWN_Z) in the same frame so it is
# guaranteed to be centred under the gripper regardless of the random cube spawn.
#
# HOW TO CALIBRATE:
#   1. Run check_grasp_pose.py — it prints the actual midpoint in local coords.
#   2. Copy the reported (x, y) values here; keep z as the printed z value.
#   3. The cube will be placed at that (x, y) at CUBE_SPAWN_Z height.
GRASP_MIDPOINT_LOCAL: torch.Tensor = torch.tensor(
    [0.4926, 0.0004, 0.0738], dtype=torch.float32
)
"""Expected local-frame position of the finger midpoint under GRASP_INIT_JOINTS."""

CUBE_SPAWN_Z: float = 0.055
"""Cube centre height above the env floor (matches the cube's init_state z)."""


def curriculum_grasp_init(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    grasp_prob: float = 0.2,
    grip_split: float = 0.5,
    reward_mode: str = "custom",
) -> None:
    """Reset event: pre-position the gripper over the cube for a fraction of episodes.

    For each resetting environment independently rolls U[0,1) and applies the
    curriculum initialisation when the sample is below ``grasp_prob``.

    Within the selected envs the ``grip_split`` parameter controls the ratio of
    two initialisation variants:
      * **Open grip** (fraction = 1 - grip_split): arm pre-positioned, fingers
        open at 0.04 m — agent must discover closing.  Uses GRASP_INIT_JOINTS.
      * **Closed grip** (fraction = grip_split): same arm pose, fingers fully
        closed at 0.0 m — agent starts with the cube already captured and only
        needs to learn the lift.  Uses GRASP_CLOSED_JOINTS.

    In both variants the cube is teleported to ``GRASP_MIDPOINT_LOCAL`` (x, y)
    at ``CUBE_SPAWN_Z`` height so it sits centred in the gripper.

    Args:
        env_ids:     Indices of environments currently being reset (provided by
                     the EventManager — do not pass manually).
        grasp_prob:  Probability per environment of receiving the curriculum
                     initialisation.  Default 0.2 (20%).
        grip_split:  Fraction of curriculum envs that start with fingers already
                     closed around the cube.  Default 0.5 (50% closed / 50% open).
        reward_mode: ``"canonical"`` or ``"custom"`` — forwarded from the env
                     cfg so it can be tagged in tensorboard.
    """
    if len(env_ids) == 0 or grasp_prob <= 0.0:
        # still log the tag even when curriculum is disabled
        env.extras.setdefault("log", {})
        env.extras["log"]["Episode_Curriculum/grasp_init_fraction"] = 0.0
        env.extras["log"]["Config/reward_mode"] = 0.0 if reward_mode == "canonical" else 1.0
        return

    # Per-env Bernoulli sample over the resetting envs
    mask = torch.rand(len(env_ids), device=env.device) < grasp_prob
    selected_ids = env_ids[mask]

    if len(selected_ids) > 0:
        # One-time calibration reminder
        if not getattr(env, "_curriculum_grasp_warned", False):
            print(
                "\n[CurriculumGraspInit] Applying GRASP_INIT_JOINTS for the first time.\n"
                f"  Target midpoint local  : {GRASP_MIDPOINT_LOCAL.tolist()}\n"
                f"  Cube spawn local       : [{GRASP_MIDPOINT_LOCAL[0].item():.3f}, "
                f"{GRASP_MIDPOINT_LOCAL[1].item():.3f}, {CUBE_SPAWN_Z:.3f}]\n"
                "  Run check_grasp_pose.py and compare the printed midpoint to update\n"
                "  GRASP_INIT_JOINTS / GRASP_MIDPOINT_LOCAL if the arm looks wrong.\n"
            )
            env._curriculum_grasp_warned = True

        from isaaclab.assets import Articulation, RigidObject

        # --- 1. Override robot joint positions ---
        # Split selected envs into closed-grip and open-grip subsets.
        n = len(selected_ids)
        closed_mask = torch.rand(n, device=env.device) < grip_split
        closed_ids = selected_ids[closed_mask]
        open_ids   = selected_ids[~closed_mask]

        robot: Articulation = env.scene["robot"]
        joint_vel_zero = torch.zeros(1, GRASP_INIT_JOINTS.shape[0], device=env.device)

        if len(open_ids) > 0:
            joint_pos = GRASP_INIT_JOINTS.unsqueeze(0).expand(len(open_ids), -1).clone().to(env.device)
            robot.write_joint_state_to_sim(joint_pos, joint_vel_zero.expand(len(open_ids), -1), env_ids=open_ids)

        if len(closed_ids) > 0:
            joint_pos = GRASP_CLOSED_JOINTS.unsqueeze(0).expand(len(closed_ids), -1).clone().to(env.device)
            robot.write_joint_state_to_sim(joint_pos, joint_vel_zero.expand(len(closed_ids), -1), env_ids=closed_ids)

        # --- 2. Teleport the cube to be directly under the gripper ---
        # Pattern mirrors reset_root_state_uniform in isaaclab/envs/mdp/events.py:
        #   world_pos = default_root_state[:, :3] + env.scene.env_origins + offset
        # default_root_state[:, :3] stores LOCAL position (without env origin).
        cube: RigidObject = env.scene["object"]
        root_state = cube.data.default_root_state[selected_ids].clone()

        # Replace the local (x, y, z) with the gripper midpoint (x, y) at cube height
        local_pos = GRASP_MIDPOINT_LOCAL.to(env.device).clone()
        local_pos[2] = CUBE_SPAWN_Z  # snap z to cube resting height
        root_state[:, :3] = local_pos.unsqueeze(0)  # broadcast to (N, 3)

        # Convert to world frame (same as reset_root_state_uniform does)
        root_state[:, :3] += env.scene.env_origins[selected_ids]

        # Identity quaternion (w=1, x=y=z=0) — cube starts upright
        root_state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
        # Zero velocities
        root_state[:, 7:] = 0.0

        cube.write_root_pose_to_sim(root_state[:, :7], env_ids=selected_ids)
        cube.write_root_velocity_to_sim(root_state[:, 7:], env_ids=selected_ids)

    # Log metrics for tensorboard (RSL-RL reads env.extras["log"] after each step)
    fraction = mask.float().mean().item()
    env.extras.setdefault("log", {})
    env.extras["log"]["Episode_Curriculum/grasp_init_fraction"] = fraction
    env.extras["log"]["Config/reward_mode"] = 0.0 if reward_mode == "canonical" else 1.0
