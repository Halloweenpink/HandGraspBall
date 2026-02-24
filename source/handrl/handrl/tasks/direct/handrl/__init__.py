# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="handgrasp",  # 把项目注册到这个 id 名下
    entry_point=f"{__name__}.handrl_env:HandrlEnv",  # 可以导入 handrl_env.py 文件里面的 HandrlEnv 类
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.handrl_env_cfg:HandrlEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)