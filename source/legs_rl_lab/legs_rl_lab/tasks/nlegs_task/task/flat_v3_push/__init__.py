import gymnasium as gym

gym.register(
    id="nlegs_body_flat_v3_push",
    entry_point=f"{__name__}.body_env:FlatBodyPushEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV3PushEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV3PushPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV3PushPPORunnerCfg",
    },
)

gym.register(
    id="nlegs_body_flat_v3_push_teacher",
    entry_point=f"{__name__}.body_env:FlatBodyPushEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV3PushTeacherEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV3PushPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV3PushPPORunnerCfg",
    },
)
