import torch
import isaaclab.sim as sim_utils

from isaaclab.envs import DirectRLEnv
from isaaclab.assets import Articulation, RigidObject


class HandrlEnv(DirectRLEnv):
    """Direct RL env: control 5 finger joints to grasp a fixed ball."""

    # ---------------------------------------------------------------------
    # Scene setup (called by DirectRLEnv during init)
    # ---------------------------------------------------------------------
    def _setup_scene(self): 
        # Ground
        ground_cfg = sim_utils.GroundPlaneCfg()
        ground_cfg.func("/World/groundPlane", ground_cfg)

        # Robot
        self._robot = Articulation(self.cfg.robot_cfg)
        self.scene.articulations["robot"] = self._robot

        # Ball
        self._ball = RigidObject(self.cfg.ball_cfg)

        # light
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

        # Register ball into scene (container name may vary across minor versions)
        if hasattr(self.scene, "rigid_objects"):
            self.scene.rigid_objects[self.cfg.ball_name] = self._ball
        elif hasattr(self.scene, "rigid_object"):
            # unlikely, but keep a fallback
            self.scene.rigid_object[self.cfg.ball_name] = self._ball
        else:
            raise AttributeError(
                "InteractiveScene has no 'rigid_objects' container. "
                "Please print(dir(self.scene)) and share it, I'll adapt the code."
            )

        # 多环境克隆（使用封装好的方法） Clone environments
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[])

    # ---------------------------------------------------------------------
    # Init
    # ---------------------------------------------------------------------
    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Resolve controlled joint ids
        joint_names = self._robot.data.joint_names
        for name in self.cfg.control_joint_names:
            if name not in joint_names:
                raise ValueError(f"Joint '{name}' not found. Available joints: {joint_names}")

        self._joint_ids = [joint_names.index(n) for n in self.cfg.control_joint_names]
        self._num_ctrl = len(self._joint_ids)

        # Resolve fingertip body ids
        body_names = self._robot.data.body_names
        for name in self.cfg.fingertip_body_names:
            if name not in body_names:
                raise ValueError(
                    f"Fingertip body '{name}' not found. "
                    f"Available bodies: {body_names}"
                )
        self._tip_body_ids = [body_names.index(n) for n in self.cfg.fingertip_body_names]

        # Buffers
        self._q_des = torch.zeros((self.num_envs, self._num_ctrl), device=self.device)

        # Optional one-time debug
        # print("Controlled joints:", list(zip(self.cfg.control_joint_names, self._joint_ids)))
        # print("Fingertips:", list(zip(self.cfg.fingertip_body_names, self._tip_body_ids)))
        # print("joint_pos_target shape:", self._robot.data.joint_pos_target.shape)

    # ---------------------------------------------------------------------
    # RL hooks 
    # 钩子：在程序主流程的「特定执行节点」上，预留一个 “接口插槽”；当程序运行到这个节点时，会自动触发你插入的代码，执行完再回到主流程继续跑。
    # ---------------------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor):
        # actions: [N, 5] in [-1, 1]
        actions = actions.clamp(-1.0, 1.0)

        # 把 RL 标准动作输出变成可以执行的关节角 map each action dim to its joint's absolute range
        for i, name in enumerate(self.cfg.control_joint_names):
            lo, hi = self.cfg.action_pos_ranges[name]
            self._q_des[:, i] = (actions[:, i] + 1.0) * 0.5 * (hi - lo) + lo

    def _apply_action(self):
        # Different builds store joint_pos_target as [N,J] or [N,J,1]
        tgt_buf = self._robot.data.joint_pos_target
        if tgt_buf.ndim == 3:
            targets = self._q_des.unsqueeze(-1)  # [N,5,1]
        else:
            targets = self._q_des               # [N,5]

        self._robot.set_joint_position_target(targets, joint_ids=self._joint_ids)

    # ---------------------------------------------------------------------
    # Observations
    # ---------------------------------------------------------------------
    def _get_observations(self):
        q = self._robot.data.joint_pos[:, self._joint_ids]
        qd = self._robot.data.joint_vel[:, self._joint_ids]
        if q.ndim == 3:
            q = q.squeeze(-1)
        if qd.ndim == 3:
            qd = qd.squeeze(-1)

        # Ball world position
        ball_pos_w = self._ball.data.root_pos_w
        # Some builds store as [N,1,3]
        if ball_pos_w.ndim == 3:
            ball_pos_w = ball_pos_w.squeeze(1)

        # Fingertip world positions: [N,5,3]
        tip_pos_w = self._robot.data.body_pos_w[:, self._tip_body_ids, :]

        # tip -> ball relative vectors
        rel = ball_pos_w.unsqueeze(1) - tip_pos_w  # [N,5,3]
        rel_flat = rel.reshape(self.num_envs, -1)  # [N,15]

        obs = torch.cat([q, qd, rel_flat], dim=-1)  # [N,25]
        return {"policy": obs}

    # ---------------------------------------------------------------------
    # Rewards
    # ---------------------------------------------------------------------
    def _get_rewards(self):
        # 距离奖励（核心）distance reward
        ball_pos_w = self._ball.data.root_pos_w
        if ball_pos_w.ndim == 3:
            ball_pos_w = ball_pos_w.squeeze(1)

        tip_pos_w = self._robot.data.body_pos_w[:, self._tip_body_ids, :]  # [N,5,3]
        rel = ball_pos_w.unsqueeze(1) - tip_pos_w
        d = torch.norm(rel, dim=-1)              # [N,5]
        rew_dist = -d.mean(dim=-1)               # [N]

        rew = self.cfg.rew_tip_dist * rew_dist
        # 动作惩罚，让策略更加平滑
        rew += -self.cfg.rew_action * torch.sum(self.actions**2, dim=-1)

        # 接触奖励（可选）希望让手包住球，而不只是接近 contact reward (requires activate_contact_sensors=True)
        if hasattr(self._robot.data, "net_contact_forces_w"):
            f = self._robot.data.net_contact_forces_w[:, self._tip_body_ids, :]  # [N,5,3]
            fmag = torch.norm(f, dim=-1)                                         # [N,5]
            contacts = (fmag > self.cfg.contact_force_thresh).float()
            rew += self.cfg.rew_contact * contacts.mean(dim=-1)

        return rew

    # ---------------------------------------------------------------------
    # Dones 
    # ---------------------------------------------------------------------
    def _get_dones(self):
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        # 成功条件：距离足够小；接触的指尖数量足够多 success: >= success_min_contacts and mean distance < success_dist_thresh
        ball_pos_w = self._ball.data.root_pos_w
        if ball_pos_w.ndim == 3:
            ball_pos_w = ball_pos_w.squeeze(1)

        tip_pos_w = self._robot.data.body_pos_w[:, self._tip_body_ids, :]
        rel = ball_pos_w.unsqueeze(1) - tip_pos_w
        d = torch.norm(rel, dim=-1)
        dist_ok = d.mean(dim=-1) < self.cfg.success_dist_thresh

        contact_ok = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        if hasattr(self._robot.data, "net_contact_forces_w"):
            f = self._robot.data.net_contact_forces_w[:, self._tip_body_ids, :]
            fmag = torch.norm(f, dim=-1)
            num_contacts = (fmag > self.cfg.contact_force_thresh).sum(dim=-1)
            contact_ok = num_contacts >= self.cfg.success_min_contacts

        terminated = dist_ok & contact_ok
        return terminated, time_out

    # ---------------------------------------------------------------------
    # Reset
    # ---------------------------------------------------------------------
    def _reset_idx(self, env_ids: torch.Tensor):
        super()._reset_idx(env_ids)

        # Reset robot joints: set controlled joints to 0, others default
        joint_pos = self._robot.data.default_joint_pos[env_ids].clone()
        joint_vel = self._robot.data.default_joint_vel[env_ids].clone()
        joint_pos[:, self._joint_ids] = 0.0
        joint_vel[:, self._joint_ids] = 0.0
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        # Ball is kinematic-fixed at init_state; no need to reset pose normally.
        # If you want per-episode random ball pos, implement here:
        # self._ball.write_root_pose_to_sim(...)