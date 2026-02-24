(0) 命令行入口：运行 train.py 文件
  python scripts/skrl/train.py --task handgrasp [--num_envs ...] 
  可以加上 --headless 不显示训练过程，加速训练
  [--video] ...

      |
      v

(1) train.py 启动 Isaac Sim
  - AppLauncher(args_cli) -> simulation_app
  - （可选）开启摄像头用于视频录制

      |
      v

(2) 导入任务包，触发 Gym 注册（side-effect）
  import handrl.tasks
    └─ 目的：执行 handrl/tasks/.../__init__.py 里的 gym.register(...)

      |
      v

(3) Gym 注册表（你的 __init__.py）
  gym.register(
    id="handgrasp",
    entry_point="handrl.tasks.direct.handrl.handrl_env:HandrlEnv",
    kwargs={
      "env_cfg_entry_point": "handrl.tasks.direct.handrl.handrl_env_cfg:HandrlEnvCfg",
      "skrl_cfg_entry_point": "handrl.tasks.direct.handrl.agents:skrl_ppo_cfg.yaml",
    }
  )

      |
      v

(4) Hydra 任务配置装饰器（train.py 里的 @hydra_task_config）
  @hydra_task_config(task_name="handgrasp", agent_cfg_entry_point_key="skrl_cfg_entry_point")
    ├─ 调用 isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry(...)
    │    ├─ gym.spec("handgrasp") 取出 kwargs
    │    ├─ import env_cfg_entry_point -> HandrlEnvCfg
    │    └─ load skrl_cfg_entry_point -> 读 yaml -> agent_cfg(dict)
    └─ 把 env_cfg / agent_cfg 作为 main(...) 的入参

      |
      v

(5) main(env_cfg, agent_cfg) 内：覆盖部分 CLI 参数
  - env_cfg.scene.num_envs = args_cli.num_envs（如果传了）
  - env_cfg.sim.device = args_cli.device（如果传了）
  - env_cfg.seed / agent_cfg["seed"] 设置随机种子
  - 生成 log_dir，并 dump env.yaml/agent.yaml（用于复现实验）

      |
      v

(6) 创建 Gym 环境实例
  env = gym.make("handgrasp", cfg=env_cfg, render_mode=...)
    ├─ gym 根据 entry_point import HandrlEnv
    └─ HandrlEnv(cfg=env_cfg) 触发 DirectRLEnv 初始化流程：
         ├─ _setup_scene(): 生成地面/机器人/球，clone 多环境
         ├─ reset(): 初始化 episode buffers、调用 _reset_idx(...)
         └─ env.step_dt = dt * decimation（控制频率）

      |
      v

(7) (可选) 多智能体转单智能体
  if env.unwrapped is DirectMARLEnv and algorithm == "ppo":
      env = multi_agent_to_single_agent(env)

      |
      v

(8) (可选) 视频录制 wrapper
  env = gym.wrappers.RecordVideo(env, ...)

      |
      v

(9) skrl 环境适配
  env = SkrlVecEnvWrapper(env, ml_framework="torch")
    └─ 作用：
       - 把 IsaacLab/Gym 的 obs/action/reward/done 转成 skrl 期望的张量形式
       - 保持 vectorized env（num_envs 并行）

      |
      v

(10) skrl Runner 创建与（可选）恢复训练
  runner = Runner(env, agent_cfg)
  if args_cli.checkpoint:
      runner.agent.load(checkpoint)

      |
      v

(11) 训练循环 runner.run()
    - rollout：policy.act(obs) -> actions
    - env.step(actions):
        HandrlEnv.step(action):
          _pre_physics_step(action)   # 把 [-1,1] 动作映射到关节目标 q_des
          _apply_action()             # 写 position targets 到 articulation drive
          simulate physics (decimation 步)
          _get_observations()         # q, qd, tip->ball 等拼 obs
          _get_rewards()              # 距离/接触奖励 + 动作惩罚
          _get_dones()                # success/timeout
    - update：PPO 计算优势、更新网络参数
    - logging：打印训练指标、保存 checkpoints（best/last 等）

      |
      v

最后训练好了之后直接运行 play.py 文件 
(12) play.py（推理/演示）分支（对比 train）
  - 仍然走 (1)~(9) 创建 env + wrapper
  - 但不做 update，只做：
      runner.agent.load(resume_path)
      while simulation_app.is_running():
          actions = agent.act(obs)（通常取 mean_actions）
          obs, reward, done = env.step(actions)