"""PullCube task registration."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-RPD-PullCube-Franka-IK-Rel-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.pull_cube_env_cfg:FrankaPullCubeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PullCubePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-RPD-PullCube-Franka-IK-Rel-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.pull_cube_env_cfg:FrankaPullCubeEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PullCubePPORunnerCfg",
    },
    disable_env_checker=True,
)
