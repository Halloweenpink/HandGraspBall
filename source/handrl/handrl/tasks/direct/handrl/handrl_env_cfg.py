# SPDX-License-Identifier: BSD-3-Clause
"""
这个整个任务的配置文件，所有可以调的参数都在这里，被 handrl_env.py 读取里面的参数
"""

from isaaclab.actuators import ImplicitActuatorCfg
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass


@configclass
class HandrlEnvCfg(DirectRLEnvCfg):
    """Five-finger grasp a fixed ball in front (Direct RL)."""

    # ---------------------------------------------------------------------
    # Basic env
    # ---------------------------------------------------------------------
    decimation = 2  # 没多少个仿真步长执行一次 RL 推理步
    episode_length_s = 6.0  # 每个 episode 的总时长
    is_finite_horizon = False

    # --- Control joints (11 DoF) ---
    # 我们控制手部模型的关节（共 11 个）
    control_joint_names = [
        """
        Roll（翻滚 / 旋前旋后）：绕骨骼长轴的旋转（比如拧钥匙的动作） —— 让拇指指尖从朝向手掌外侧转到朝向其他四指指尖
        Pitch（俯仰 / 屈伸）：屈伸（比如手指 “点头” 的动作）
        Yaw（偏航 / 收展）：收展（比如手指 “左右摆动” 的动作）
        """
        # thumb
        "thunb_cmc_roll",  # 这里好像打错了，得检查一下
        "thumb_cmc_pitch",
        "thumb_dip",  # 拇指没有 dip 只有 ip
        # index
        "index_mcp_pitch",
        "index_dip",  # 食指远侧指间关节的屈伸动作（食指指尖的 “点头” 动作，比如弹钢琴时指尖的发力动作）
        # middle
        "middle_mcp_pitch",
        "middle_dip",
        # ring
        "ring_mcp_pitch",
        "ring_dip",
        # pinky
        "pinky_mcp_pitch",
        "pinky_dip",
    ]


    # --- Action -> joint target mapping (rad) ---
    # 手指动作的角度
    action_pos_ranges = {
        # thumb
        "thunb_cmc_roll": (-1.39, 0.0),
        "thumb_cmc_pitch": (0.0, 0.99),
        "thumb_dip": (0.0, 1.22),
        # index
        "index_mcp_pitch": (0.0, 1.26),
        "index_dip": (0.0, 1),
        # middle
        "middle_mcp_pitch": (0.0, 1.26),
        "middle_dip": (0.0, 1.14),
        # ring
        "ring_mcp_pitch": (0.0, 1.26),
        "ring_dip": (0.0, 1.14),
        # pinky
        "pinky_mcp_pitch": (0.0, 1.26),
        "pinky_dip": (0.0, 1.14),
    }

    # ---------------------------------------------------------------------
    # Fingertips (body/link names inside the articulation)
    # NOTE: must match self._robot.data.body_names
    # ---------------------------------------------------------------------
    fingertip_body_names = [
        "thumb_distal",
        "index_distal",
        "middle_distal",
        "ring_distal",
        "pinky_distal",
    ]

    # ---------------------------------------------------------------------
    # Task object: fixed ball
    # ---------------------------------------------------------------------
    ball_name = "ball"
    ball_radius = 0.04
    ball_pos = (0.05, 0.0, 0.30)  # in front of the hand base (world)

    # ---------------------------------------------------------------------
    # Spaces 这里是理解强化学习算法最关键的地方：输入输出都在这里
    # 观测空间的大小，注意观测空间没有接触力，通过奖励函数“感觉到”接触力带来的好处。
    # obs = q(11)关节空间 + qd(11)关节速度 + tip_to_ball vec (5*3=15) 5个指尖到被抓起球的3维相对向量 = 37
    # ---------------------------------------------------------------------
    action_space = 11
    observation_space = 37
    state_space = 0

    # ---------------------------------------------------------------------
    # Simulation + scene
    # dt(delta time) 物理仿真步长
    # render_interval 渲染间隔
    # ---------------------------------------------------------------------
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=decimation)

    # 多环境训练参数
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=256,           #训练时并行采样的环境数量
        env_spacing=2.0,        #每个环境在仿真世界之间的距离（避免碰撞）
        replicate_physics=True, 
        filter_collisions=True, 
        # num_envs=1,
        # env_spacing=2.0,
        # replicate_physics=False,   
        # filter_collisions=True,
    )

    # ---------------------------------------------------------------------
    # Rewards / termination
    # 奖励函数各部分的权重和判定阈值/终止条件的超参数：奖励函数在 handrl_env.py 中定义（_get_rewards()）
    # ---------------------------------------------------------------------
    rew_tip_dist = 3.0            # encourage fingertips close to ball
    rew_contact = 1.0             # reward fingertip contacts
    rew_action = 0.001            # action regularization
    contact_force_thresh = 0.5    # N (tune)
    success_min_contacts = 3      # at least N fingertips touching
    success_dist_thresh = 0.03    # m (mean fingertip distance)

    # ---------------------------------------------------------------------
    # 灵巧手机器人
    # ---------------------------------------------------------------------
    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            # 用的是 usd 而不是 urdf
            usd_path="/home/chen/myfiles/linkerhand-urdf-main/l6/right/linkerhand_l6_right/linkerhand_l6_right.usd",
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=True,
                enabled_self_collisions=False,
            ),
            activate_contact_sensors=True,  # IMPORTANT for contact reward
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.2),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        actuators={
            "hand_act": ImplicitActuatorCfg(
                joint_names_expr=control_joint_names,
                stiffness=80.0,  # 这些物理值都是调试出来的
                damping=8.0,
                effort_limit_sim=10.0,     # if fingers don't move, try 20~50
                velocity_limit_sim=20.0,
            )
        },
    )

    # ---------------------------------------------------------------------
    # 球 Ball (RigidObjectCfg)
    # Uses SphereCfg to spawn a physics sphere.
    # ---------------------------------------------------------------------
    ball_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Ball",
        spawn=sim_utils.SphereCfg(
            radius=ball_radius,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,   # fixed ball
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.2, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=ball_pos),
    )