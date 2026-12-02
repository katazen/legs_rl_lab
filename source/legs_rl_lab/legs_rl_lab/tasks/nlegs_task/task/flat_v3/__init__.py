import gymnasium as gym

gym.register(
    id="nlegs_body_flat_v3",
    entry_point=f"{__name__}.body_env:FlatBodyEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV3EnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV3PlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV3PPORunnerCfg",
    },
)
