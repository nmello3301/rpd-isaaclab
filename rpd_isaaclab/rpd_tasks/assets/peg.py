"""Peg (cylinder) asset configuration for LiftPegUpright task."""

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg

# A thin cylinder lying flat on the table initially.
# radius=0.015 m, height=0.12 m, cylinder axis=Z by default.
# Rotated 90 deg around Y so it lies along X on the table.
# When lying along X: support height = radius = 0.015, so center z ≈ 0.04 m.
PEG_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Object",
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=[0.5, 0.0, 0.04],
        rot=[0.7071, 0.0, 0.7071, 0.0],  # 90 deg around Y: cylinder lies along X
    ),
    spawn=sim_utils.CylinderCfg(
        radius=0.015,
        height=0.12,
        axis="Z",
        rigid_props=RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0,
            max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0,
            disable_gravity=False,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.08),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.5, 0.1)),  # orange-ish
    ),
)
