import gymnasium as gym

gym.register(
    id="nlegs_body_flat_v2_push",
    entry_point=f"{__name__}.body_env:FlatBodyPushEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV2PushEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV2PushPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV2PushPPORunnerCfg",
    },
)

gym.register(
    id="nlegs_body_flat_v2_push_teacher",
    entry_point=f"{__name__}.body_env:FlatBodyPushEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV2PushTeacherEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV2PushPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.body_env_cfg:FlatBodyV2PushPPORunnerCfg",
    },
)
