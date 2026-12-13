




from __future__ import annotations

import torch
from dataclasses import MISSING
from isaaclab.envs.mdp import UniformVelocityCommand
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.utils import configclass

from .command_sampling import MODE_NAMES, sample_mixed_commands


class QuadrupedMixedVelocityCommand(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.mode_ids = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

    def _resample_command(self, env_ids):
        n = len(range(self.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        if n == 0:
            return
        velocities, modes = sample_mixed_commands(
            n, device=self.device, weights=self.cfg.mode_weights,
            ranges={
                'lin_x': self.cfg.ranges.lin_vel_x,
                'lin_y': self.cfg.ranges.lin_vel_y,
                'yaw': self.cfg.ranges.ang_vel_z,
            },
            min_linear_m_s=self.cfg.min_linear_m_s,
            min_yaw_rad_s=self.cfg.min_yaw_rad_s,
            speed_band_weights=self.cfg.speed_band_weights,
            linear_speed_bands_m_s=self.cfg.linear_speed_bands_m_s,
            yaw_speed_bands_rad_s=self.cfg.yaw_speed_bands_rad_s,
        )
        cap = float(self.cfg.hard_terrain_max_linear_m_s)
        types = getattr(getattr(self._env.scene, 'terrain', None), 'terrain_types', None)
        if cap > 0 and self.cfg.hard_terrain_columns and types is not None:
            cols = torch.as_tensor(self.cfg.hard_terrain_columns, device=types.device)
            hard = torch.isin(types[env_ids], cols).to(velocities.device)
            norm = velocities[:, :2].norm(dim=-1, keepdim=True)
            factor = torch.where(hard[:, None] & (norm > cap), cap / norm.clamp_min(1e-6),
                                 torch.ones_like(norm))
            velocities[:, :2] = velocities[:, :2] * factor
        self.vel_command_b[env_ids] = velocities
        self.mode_ids[env_ids] = modes
        self.is_standing_env[env_ids] = modes == 0
        self.is_heading_env[env_ids] = False

    def _update_command(self):
        
        
        pass


@configclass
class QuadrupedMixedVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = QuadrupedMixedVelocityCommand
    mode_weights: dict[str, float] = MISSING
    min_linear_m_s: float = 0.15
    min_yaw_rad_s: float = 0.15
    speed_band_weights: dict[str, float] = MISSING
    linear_speed_bands_m_s: dict[str, list[float]] = MISSING
    yaw_speed_bands_rad_s: dict[str, list[float]] = MISSING
    hard_terrain_columns: tuple = ()
    hard_terrain_max_linear_m_s: float = 0.0
