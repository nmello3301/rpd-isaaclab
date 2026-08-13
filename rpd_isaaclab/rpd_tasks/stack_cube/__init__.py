"""StackCube task registration."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-RPD-StackCube-Franka-IK-Rel-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stack_cube_env_cfg:FrankaStackCubeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StackCubePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-RPD-StackCube-Franka-IK-Rel-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stack_cube_env_cfg:FrankaStackCubeEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StackCubePPORunnerCfg",
    },
    disable_env_checker=True,
)
