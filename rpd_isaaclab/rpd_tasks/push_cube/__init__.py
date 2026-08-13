"""PushCube task registration."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-RPD-PushCube-Franka-IK-Rel-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.push_cube_env_cfg:FrankaPushCubeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PushCubePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-RPD-PushCube-Franka-IK-Rel-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.push_cube_env_cfg:FrankaPushCubeEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PushCubePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-RPD-PushCube-Franka-IK-Rel-Play-13D-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.push_cube_env_cfg:FrankaPushCubeEnvCfg_PLAY_13D",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PushCubePPORunnerCfg",
    },
    disable_env_checker=True,
)
