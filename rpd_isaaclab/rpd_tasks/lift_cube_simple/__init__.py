"""LiftCubeSimple task registration."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-RPD-LiftCubeSimple-Franka-IK-Rel-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.lift_cube_simple_env_cfg:FrankaLiftCubeSimpleEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LiftCubeSimplePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-RPD-LiftCubeSimple-Franka-IK-Rel-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.lift_cube_simple_env_cfg:FrankaLiftCubeSimpleEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LiftCubeSimplePPORunnerCfg",
    },
    disable_env_checker=True,
)
