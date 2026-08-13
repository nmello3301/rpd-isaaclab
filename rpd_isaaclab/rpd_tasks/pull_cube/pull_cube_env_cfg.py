"""PullCube-v1: grasp a cube and pull it toward the robot base.

The cube spawns at x ∈ [0.50, 0.65] (far side of table).
The target spawns at x ∈ [0.20, 0.40] (near side), so the target is ALWAYS
closer to the robot than the cube — the robot must pull the cube toward itself.

The robot must contact or grasp the cube and drag it across the table.
A gripper-close reward encourages the agent to close its fingers around the cube.

Observations given to the policy (13-D):
  - cube position in robot root frame          (3)
  - goal position in robot root frame          (3)
  - end-effector position in robot root frame  (3)
  - end-effector orientation in world frame    (4)

Actions (7-D):
  - delta x, y, z, yaw, pitch, roll via IK    (6)
  - gripper open/close scalar                  (1)

All reward weights are configurable at run time via RPD_REWARD_OVERRIDES
(JSON file pointed to by the env var of the same name).
"""

import json
import os
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.utils import configclass

from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

from rpd_tasks.common import mdp
from rpd_tasks.common.scene_cfg import ManipulationSceneCfg


def _load_reward_overrides() -> dict:
    path = os.environ.get("RPD_REWARD_OVERRIDES")
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


_ow = _load_reward_overrides()


##
# Scene
##


@configclass
class PullCubeSceneCfg(ManipulationSceneCfg):
    """Scene for PullCube: adds a single manipulable cube."""

    object: RigidObjectCfg = MISSING  # filled by Franka cfg


##
# MDP settings
##


@configclass
class CommandsCfg:
    # Goal is near the robot base — target is ALWAYS at smaller x than cube spawn.
    # Cube spawns at x ∈ [0.50, 0.65]; goal here is x ∈ [0.20, 0.40].
    object_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=MISSING,  # set by Franka cfg
        resampling_time_range=(6.0, 6.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.20, 0.40),
            pos_y=(-0.20, 0.20),
            pos_z=(0.055, 0.055),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
    )


@configclass
class ActionsCfg:
    arm_action: mdp.JointPositionActionCfg | mdp.DifferentialInverseKinematicsActionCfg = MISSING
    gripper_action: mdp.BinaryJointPositionActionCfg = MISSING


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # Cube position in robot root frame (3)
        object_position = ObsTerm(func=mdp.object_position_in_robot_root_frame)
        # Goal XYZ in robot root frame (3)
        goal_position = ObsTerm(
            func=mdp.goal_position_in_robot_root_frame,
            params={"command_name": "object_pose"},
        )
        # End-effector position in robot root frame (3)
        ee_position = ObsTerm(func=mdp.ee_pos_in_robot_root_frame)
        # End-effector orientation quaternion in world frame (4)
        ee_orientation = ObsTerm(func=mdp.ee_quat_in_world_frame)
        # Previous action output from the policy (7): 6 IK deltas + 1 gripper scalar
        previous_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    # Cube spawns at x ∈ [0.50, 0.65] (default init pos x=0.55 ± range below)
    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.05, 0.10), "y": (-0.20, 0.20), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


@configclass
class RewardsCfg:
    # Dense: guide end-effector to the cube
    reaching_object = RewTerm(
        func=mdp.object_ee_distance,
        params={"std": _ow.get("reaching_std", 0.1)},
        weight=_ow.get("reaching_weight", 1.5),
    )

    # Dense: reward EE for approaching from behind the cube relative to goal.
    # For pull, "behind" = EE on the far side (larger x), pushing toward the robot.
    # Scaled by proximity so alignment matters most when the EE is close to the cube.
    gripper_alignment = RewTerm(
        func=mdp.gripper_behind_cube_reward,
        params={
            "std": _ow.get("alignment_std", 0.1),
            "command_name": "object_pose",
        },
        weight=_ow.get("gripper_alignment_weight", 3.0),
    )

    # Dense: encourage closing fingers when inside the grasp zone around the cube.
    # This incentivises the agent to grip the cube rather than just knock it.
    # Set gripper_close_weight=0 (or negative) to discourage gripping.
    gripper_close = RewTerm(
        func=mdp.gripper_close_reward,
        params={
            "grasp_zone_m": _ow.get("grasp_zone_cm", 5.0) / 100.0,
            "robot_cfg": SceneEntityCfg("robot", body_names=["panda_leftfinger", "panda_rightfinger"]),
        },
        weight=_ow.get("gripper_close_weight", 20.0),
    )

    # Dense: reward keeping fingers open while in the approach zone.
    # Active when grasp_zone_m <= dist(midpoint, cube) <= approach_zone_m.
    # Complements a negative gripper_close_weight to promote open-palm contact.
    # Default weight=0 (inactive); set gripper_open_weight > 0 to enable.
    gripper_open = RewTerm(
        func=mdp.gripper_open_reward,
        params={
            "grasp_zone_m": _ow.get("grasp_zone_cm", 5.0) / 100.0,
            "approach_zone_m": _ow.get("approach_zone_cm", 10.0) / 100.0,
            "robot_cfg": SceneEntityCfg("robot", body_names=["panda_leftfinger", "panda_rightfinger"]),
        },
        weight=_ow.get("gripper_open_weight", 0.0),
    )

    # Anti-exploit: penalize cube rising above max_height (discourages lifting).
    # Default weight=0 (inactive); set cube_lift_penalty < 0 (e.g. -20) to enable.
    cube_lift_penalty = RewTerm(
        func=mdp.object_lifted_penalty,
        params={"max_height": _ow.get("cube_max_height", 0.07)},
        weight=_ow.get("cube_lift_penalty", 0.0),
    )

    # Dense progress: reward per step the cube moves closer to goal.
    cube_progress = RewTerm(
        func=mdp.object_goal_progress,
        params={"command_name": "object_pose"},
        weight=_ow.get("cube_progress_weight", 50.0),
    )

    # Dense coarse: pull cube toward goal (wide kernel, std widened for full-range gradient)
    pull_to_goal_coarse = RewTerm(
        func=mdp.object_goal_distance_flat,
        params={"std": _ow.get("pull_std_coarse", 0.30), "command_name": "object_pose"},
        weight=_ow.get("pull_to_goal_coarse", 10.0),
    )

    # Dense fine: precision alignment once cube is near goal (tight kernel)
    pull_to_goal_fine = RewTerm(
        func=mdp.object_goal_distance_flat,
        params={"std": _ow.get("pull_std_fine", 0.03), "command_name": "object_pose"},
        weight=_ow.get("pull_to_goal_fine", 5.0),
    )

    # One-time bonus each time the cube sets a new closest distance to the goal.
    # Reward scales with proximity: small when cube is far, large when nearly there.
    # Default weight=0 (inactive); set new_best_weight > 0 in yaml to enable.
    new_best_distance = RewTerm(
        func=mdp.new_best_distance_reward,
        params={
            "std": _ow.get("new_best_std", 0.15),
            "milestone_m": _ow.get("new_best_milestone_m", 0.02),
            "command_name": "object_pose",
        },
        weight=_ow.get("new_best_weight", 0.0),
    )

    # Sparse: large one-shot bonus when cube reaches target (episode also terminates)
    success_bonus = RewTerm(
        func=mdp.flat_goal_success_bonus,
        params={
            "command_name": "object_pose",
            "threshold": _ow.get("goal_threshold", 0.03),
        },
        weight=_ow.get("success_bonus", 300.0),
    )

    # Smoothness penalties
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=_ow.get("action_rate", -1e-3))
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=_ow.get("joint_vel", -1e-3),
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # Cube fell off table
    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("object")},
    )
    # Success: cube pulled to target
    object_reached_goal = DoneTerm(
        func=mdp.object_reached_goal,
        params={"command_name": "object_pose", "threshold": _ow.get("goal_threshold", 0.03)},
    )


@configclass
class CurriculumCfg:
    pass


##
# Environment
##


@configclass
class PullCubeEnvCfg(ManagerBasedRLEnvCfg):
    """Base config for PullCube (robot/object filled by subclass)."""

    scene: PullCubeSceneCfg = PullCubeSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 7.0
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625


@configclass
class FrankaPullCubeEnvCfg(PullCubeEnvCfg):
    """Franka Panda + IK-Rel control for PullCube."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            body_name="panda_hand",
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
            scale=0.5,
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.107]),
        )
        # Single number controls both fingers symmetrically: positive → open, negative → close
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_finger.*"],
            open_command_expr={"panda_finger_.*": 0.04},
            close_command_expr={"panda_finger_.*": 0.0},
        )

        self.commands.object_pose.body_name = "panda_hand"

        # Purple cube — distinctive color for pull task.
        # Default init at x=0.55; reset_object_position jitters by (-0.05, +0.10) → x ∈ [0.50, 0.65]
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.55, 0, 0.055], rot=[1, 0, 0, 0]),
            spawn=sim_utils.CuboidCfg(
                size=(0.05, 0.05, 0.05),
                rigid_props=RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.2, 0.8)),
            ),
        )

        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/panda_hand",
                    name="end_effector",
                    offset=OffsetCfg(pos=[0.0, 0.0, 0.1034]),
                ),
            ],
        )


@configclass
class FrankaPullCubeEnvCfg_PLAY(FrankaPullCubeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
