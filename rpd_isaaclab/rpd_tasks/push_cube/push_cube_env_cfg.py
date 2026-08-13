"""PushCube-v1: push a cube to a 2-D target position on the table surface.

The cube spawns at x ∈ [0.25, 0.45] (close side of table).
The target spawns at x ∈ [0.55, 0.75] (far side), so the target is ALWAYS
ahead of (larger x than) the cube — the robot must push away from itself.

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
class PushCubeSceneCfg(ManipulationSceneCfg):
    """Scene for PushCube: adds a single manipulable cube."""

    object: RigidObjectCfg = MISSING  # filled by Franka cfg


##
# MDP settings
##


@configclass
class CommandsCfg:
    # Goal is on the table surface at a LARGER x than the cube's spawn range.
    # Cube spawns at x ∈ [0.25, 0.45]; goal here is x ∈ [0.55, 0.75].
    # This guarantees the target is always ahead of the cube (push direction = +x).
    object_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=MISSING,  # set by Franka cfg
        resampling_time_range=(5.0, 5.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.55, 0.75),
            pos_y=(-0.25, 0.25),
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
    # Cube spawns at x ∈ [0.25, 0.45] (default init pos x=0.35 ± 0.10)
    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.10, 0.10), "y": (-0.20, 0.20), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


@configclass
class RewardsCfg:
    # Dense: guide end-effector toward the cube.
    # Height-gated: returns 0 when cube_z < cube_on_table_min_height so the policy
    # cannot farm reaching reward while the cube is falling off the table.
    # std widened to 0.25 so the gradient is non-zero from ~75 cm away — prevents
    # the policy from getting stuck in the zero-gradient region far from the cube.
    reaching_object = RewTerm(
        func=mdp.object_ee_distance_on_table,
        params={
            "std": _ow.get("reaching_std", 0.25),
            "cube_min_height": _ow.get("cube_on_table_min_height", 0.04),
        },
        weight=_ow.get("reaching_weight", 4.0),
    )

    # Dense: reward EE for being behind the cube relative to the goal direction.
    # Scaled by proximity so correct approach angle matters most near contact.
    gripper_alignment = RewTerm(
        func=mdp.gripper_behind_cube_reward,
        params={
            "std": _ow.get("alignment_std", 0.15),
            "command_name": "object_pose",
        },
        weight=_ow.get("gripper_alignment_weight", 3.0),
    )

    # Dense progress: per-step decrease in cube-goal distance.
    # This is the sole goal-tracking reward — no tanh kernels that give passive reward.
    # Positive when cube moves toward goal, negative when it moves away.
    cube_progress = RewTerm(
        func=mdp.object_goal_progress,
        params={"command_name": "object_pose"},
        weight=_ow.get("cube_progress_weight", 75.0),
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

    # Sparse contact: ~1 when EE is within contact_threshold of cube, ~0 otherwise.
    # Provides a narrow gradient band near the cube surface — no dense workspace reward.
    # Default weight=0 (inactive); set contact_weight > 0 in yaml to enable.
    gripper_contact = RewTerm(
        func=mdp.gripper_contact_reward,
        params={
            "threshold": _ow.get("contact_threshold_m", 0.08),
            "sharpness": _ow.get("contact_sharpness", 20.0),
        },
        weight=_ow.get("contact_weight", 0.0),
    )

    # Contact-gated progress: cube_progress only while EE is touching the cube.
    # Prevents reward from tapping the cube once and retreating.
    # Default weight=0 (inactive); set contact_progress_weight > 0 in yaml to enable.
    contact_progress = RewTerm(
        func=mdp.contact_gated_cube_progress,
        params={
            "contact_threshold": _ow.get("contact_threshold_m", 0.08),
            "command_name": "object_pose",
        },
        weight=_ow.get("contact_progress_weight", 0.0),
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

    # Dense cube-to-goal distance (tanh kernel), height-gated.
    # Returns 0 when cube_z < cube_on_table_min_height — prevents exploiting this
    # reward while the cube is falling off the table.
    # Default weight=0 (inactive); set cube_goal_distance_weight > 0 to enable.
    cube_goal_distance = RewTerm(
        func=mdp.object_goal_distance_on_table,
        params={
            "std": _ow.get("cube_goal_distance_std", 0.3),
            "command_name": "object_pose",
            "cube_min_height": _ow.get("cube_on_table_min_height", 0.04),
        },
        weight=_ow.get("cube_goal_distance_weight", 0.0),
    )

    # Drop penalty: fires when cube falls below the table surface.
    # Counteracts the exploit where the policy pushes the cube off the table to
    # collect reaching reward over a short episode and avoid long-episode penalties.
    # Default weight=0 (inactive); set drop_penalty_weight to a large negative value.
    drop_penalty = RewTerm(
        func=mdp.object_height_penalty,
        params={"min_height": _ow.get("drop_threshold", 0.04)},
        weight=_ow.get("drop_penalty_weight", 0.0),
    )

    # Lift penalty: fires when cube is raised above max_height (default 7 cm).
    # Cube rests at z=0.055 m, so this triggers after ~1.5 cm of lift.
    # Use a large negative weight to make grasp-and-swing unprofitable.
    # Default weight=0 (inactive); set cube_lift_penalty to a negative value.
    cube_lift_penalty = RewTerm(
        func=mdp.object_lifted_penalty,
        params={"max_height": _ow.get("cube_max_height", 0.07)},
        weight=_ow.get("cube_lift_penalty", 0.0),
    )

    # Continuous per-step penalty once cube passes goal_x.
    # Proportional to (cube_x - goal_x), felt every step — not discounted away
    # like a terminal-only penalty.  Use with large negative weight (e.g. -500).
    # Default weight=0 (inactive); set cube_past_goal_weight to a negative value.
    cube_past_goal = RewTerm(
        func=mdp.cube_past_goal_penalty,
        params={"command_name": "object_pose"},
        weight=_ow.get("cube_past_goal_weight", 0.0),
    )

    # Overshoot penalty: fires when cube_x > goal_x + overshoot_m.
    # Paired with the object_overshot_goal_x termination — the terminal step
    # receives this one-shot negative reward before the episode resets.
    # Default weight=0 (inactive); set overshoot_penalty to a large negative value.
    overshoot_penalty = RewTerm(
        func=mdp.object_overshot_penalty,
        params={
            "overshoot_m": _ow.get("overshoot_m", 0.05),
            "command_name": "object_pose",
        },
        weight=_ow.get("overshoot_penalty", 0.0),
    )

    # EE-above-cube penalty: fires when EE is higher than cube_z + margin.
    # Returns (ee_z - cube_z - margin).clamp(0) — proportional height overshoot.
    # Use a negative weight to discourage overhead/top-down approaches.
    # Default weight=0 (inactive); set ee_above_cube_penalty_weight to a negative value.
    ee_above_cube = RewTerm(
        func=mdp.ee_above_cube_penalty,
        params={"margin": _ow.get("ee_above_cube_margin", 0.0)},
        weight=_ow.get("ee_above_cube_penalty_weight", 0.0),
    )

    # EE height reward: rewards the EE for being at cube height when nearby.
    # target_height=0.055 m = cube resting z; height_std=0.03 m (3 cm tolerance).
    # Combined with gripper_alignment this shapes the approach: behind the cube,
    # at table level, ready for a flat push.  Default weight=0 (inactive).
    ee_height = RewTerm(
        func=mdp.ee_height_at_cube_reward,
        params={
            "target_height": _ow.get("ee_target_height", 0.055),
            "height_std": _ow.get("ee_height_std", 0.03),
            "proximity_std": _ow.get("ee_proximity_std", 0.20),
        },
        weight=_ow.get("ee_height_weight", 0.0),
    )

    # Gripper-closed reward: rewards keeping fingers pinched together.
    # A fully-closed gripper presents a flat push surface instead of a grasp.
    # Default weight=0 (inactive); set gripper_closed_weight > 0 to enable.
    gripper_closed = RewTerm(
        func=mdp.gripper_closed_reward,
        params={"max_sep": _ow.get("gripper_max_sep", 0.08)},
        weight=_ow.get("gripper_closed_weight", 0.0),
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
    # Cube fell off table.
    # drop_min_height overridable via RPD_REWARD_OVERRIDES:
    #   -0.05 (default) — only fires after cube has fallen well past table edge
    #    0.03 — fires immediately when cube center dips below table surface
    #           (cube bottom at ~0.03m when resting, so this triggers as cube tips over edge)
    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": _ow.get("drop_min_height", -0.05), "asset_cfg": SceneEntityCfg("object")},
    )
    # Failure: cube overshot the goal in X by more than overshoot_m.
    # The cube spawns at smaller X than the goal, so crossing goal_x + overshoot_m
    # means the push went too far and the episode is unrecoverable.
    # Default inactive (weight=0); set overshoot_m in yaml to override threshold.
    object_overshot = DoneTerm(
        func=mdp.object_overshot_goal_x,
        params={
            "overshoot_m": _ow.get("overshoot_m", 0.05),
            "command_name": "object_pose",
        },
    )
    # Success: cube reached target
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
class PushCubeEnvCfg(ManagerBasedRLEnvCfg):
    """Base config for PushCube (robot/object filled by subclass)."""

    scene: PushCubeSceneCfg = PushCubeSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 2
        # Episode length overridable at run time via RPD_REWARD_OVERRIDES key "episode_length_s".
        # Default raised from 6 → 10 s to give the policy more time to complete longer pushes.
        self.episode_length_s = float(_ow.get("episode_length_s", 10.0))
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625


@configclass
class FrankaPushCubeEnvCfg(PushCubeEnvCfg):
    """Franka Panda + IK-Rel control for PushCube."""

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

        # Orange cube — distinctive color for push task
        # Default init at x=0.35; reset_object_position jitters by ±0.10 → x ∈ [0.25, 0.45]
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.35, 0, 0.055], rot=[1, 0, 0, 0]),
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
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.6, 0.1)),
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
class FrankaPushCubeEnvCfg_PLAY(FrankaPushCubeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class FrankaPushCubeEnvCfg_PLAY_13D(FrankaPushCubeEnvCfg_PLAY):
    """Play config for checkpoints trained WITHOUT previous_action (13-D obs).

    Use this when playing runs trained before previous_action was added:
        --task Isaac-RPD-PushCube-Franka-IK-Rel-Play-13D-v0
    """

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.previous_action = None
