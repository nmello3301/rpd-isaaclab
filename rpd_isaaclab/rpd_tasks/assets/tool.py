"""Tool asset configurations for PullCubeTool and PokeCube tasks."""

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg

# Red hook-like tool: elongated box lying along X on the table.
# size=(0.15, 0.025, 0.025) — 15 cm long, 2.5 cm wide/tall.
# Center z = half_height + table_clearance = 0.0125 + 0.025 ≈ 0.04 m.
HOOK_TOOL_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Tool",
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=[0.45, 0.15, 0.04],
        rot=[1.0, 0.0, 0.0, 0.0],
    ),
    spawn=sim_utils.CuboidCfg(
        size=(0.15, 0.025, 0.025),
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
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1)),  # red
    ),
)

# Blue poke rod: thin elongated box lying along X on the table.
# size=(0.12, 0.015, 0.015) — 12 cm long, 1.5 cm wide/tall.
POKE_ROD_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Rod",
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=[0.45, 0.15, 0.035],
        rot=[1.0, 0.0, 0.0, 0.0],
    ),
    spawn=sim_utils.CuboidCfg(
        size=(0.12, 0.015, 0.015),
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
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.1, 0.8)),  # blue
    ),
)
