




from .config import ROOT


def _delayed_dc_motor_cfg():
    





    import torch
    from isaaclab.actuators import DCMotor, DCMotorCfg
    from isaaclab.utils import configclass

    class CustomDRDelayedDCMotor(DCMotor):
        

        def __init__(self, cfg, *args, **kwargs):
            super().__init__(cfg, *args, **kwargs)
            if not 0 <= cfg.min_delay <= cfg.max_delay < cfg.policy_decimation:
                raise ValueError('PDF delay must be 0..3 physics steps within a 4-step policy cycle')
            self._nominal_stiffness = self.stiffness.detach().clone()
            self._nominal_damping = self.damping.detach().clone()
            self._motor_strength = torch.ones((self._num_envs, 1), device=self._device,
                                              dtype=self.stiffness.dtype)
            self._phase = torch.zeros(self._num_envs, device=self._device, dtype=torch.long)
            self._lag = torch.zeros_like(self._phase)
            self._active_pos = torch.zeros_like(self.computed_effort)
            self._pending_pos = torch.zeros_like(self.computed_effort)
            self._need_init = torch.ones(self._num_envs, device=self._device, dtype=torch.bool)
            self._reset_count = 0
            ep_lo, ep_hi = (int(v) for v in cfg.episode_delay_range)
            if not (0 <= ep_lo <= ep_hi <= 8 and 0.0 <= float(cfg.episode_delay_probability) <= 1.0):
                raise ValueError('episode delay must be 0 <= low <= high <= 8 physics steps, probability in [0, 1]')
            
            depth = max(int(cfg.max_delay), ep_hi) + 1
            self._hist = torch.zeros((self._num_envs, depth, self.computed_effort.shape[1]),
                                     device=self._device, dtype=self.computed_effort.dtype)
            self._ep_fixed = torch.zeros(self._num_envs, device=self._device, dtype=torch.bool)
            self._ep_delay = torch.zeros_like(self._phase)
            names = list(getattr(self, 'joint_names', None) or getattr(self, '_joint_names'))
            def per_joint(values, what):
                missing = [n for n in names if n not in values]
                if missing:
                    raise KeyError(f'{what}: no value for {missing}')
                return torch.tensor([[float(values[n]) for n in names]], device=self._device,
                                    dtype=self.stiffness.dtype)
            
            self._visc_nominal = per_joint(cfg.plant_viscous_nominal, 'plant_viscous_nominal')
            self._fric_nominal = per_joint(cfg.plant_friction_nominal, 'plant_friction_nominal')
            self._damp_extra = torch.zeros_like(self.computed_effort)   
            self._fric_extra = torch.zeros_like(self.computed_effort)
            
            group = lambda n: 'hip' if '_hip_' in n else ('thigh' if '_thigh_' in n else 'calf')
            self._filter_on = bool(cfg.target_filter_enabled)
            self._slew_final = torch.tensor([[float(cfg.target_max_delta[group(n)]) for n in names]],
                                            device=self._device, dtype=self.stiffness.dtype)
            self._slew_start = torch.full_like(self._slew_final, float(cfg.target_initial_delta))
            self._target_lo = per_joint(cfg.target_lower, 'target_lower')
            self._target_hi = per_joint(cfg.target_upper, 'target_upper')
            self._filtered = torch.zeros_like(self.computed_effort)
            self._ramp_steps = float(max(0, int(cfg.target_ramp_physics_steps)))
            self._ramp_count = torch.zeros((), device=self._device, dtype=self.stiffness.dtype)

        def reset(self, env_ids):
            super().reset(env_ids)
            ids = (torch.arange(self._num_envs, device=self._device, dtype=torch.long)
                   if env_ids is None or isinstance(env_ids, slice)
                   else torch.as_tensor(env_ids, device=self._device, dtype=torch.long).reshape(-1))
            if len(ids) == 0:
                return
            self._phase[ids] = 0
            self._lag[ids] = 0
            self._need_init[ids] = True
            n = len(ids)
            if self.cfg.custom_dr_enabled:
                kpl, kph = self.cfg.kp_scale_range
                kdl, kdh = self.cfg.kd_scale_range
                ml, mh = self.cfg.motor_strength_range
                kp_factor = kpl + (kph - kpl) * torch.rand((n, 1), device=self._device)
                kd_factor = kdl + (kdh - kdl) * torch.rand((n, 1), device=self._device)
                strength = ml + (mh - ml) * torch.rand((n, 1), device=self._device)
                self.stiffness[ids] = self._nominal_stiffness[ids] * kp_factor
                self.damping[ids] = self._nominal_damping[ids] * kd_factor
                self._motor_strength[ids] = strength
                dl, dh = self.cfg.joint_damping_scale_range
                fl, fh = self.cfg.joint_friction_scale_range
                shape = (n, self._visc_nominal.shape[1])
                self._damp_extra[ids] = (dl + (dh - dl) * torch.rand(shape, device=self._device) - 1.0) * self._visc_nominal
                self._fric_extra[ids] = (fl + (fh - fl) * torch.rand(shape, device=self._device) - 1.0) * self._fric_nominal
                el, eh = (int(v) for v in self.cfg.episode_delay_range)
                self._ep_fixed[ids] = torch.rand(n, device=self._device) < float(self.cfg.episode_delay_probability)
                self._ep_delay[ids] = torch.randint(el, eh + 1, (n,), device=self._device, dtype=torch.long)
            else:
                self.stiffness[ids] = self._nominal_stiffness[ids]
                self.damping[ids] = self._nominal_damping[ids]
                self._motor_strength[ids] = 1.
                self._damp_extra[ids] = 0.
                self._fric_extra[ids] = 0.
                self._ep_fixed[ids] = False
                self._ep_delay[ids] = 0
            self._reset_count += 1
            if self._reset_count <= 2:
                print(f'[DR] ACTUATOR_RESET envs={n} dr={self.cfg.custom_dr_enabled} '
                      f'kp x{tuple(self.cfg.kp_scale_range)} kd x{tuple(self.cfg.kd_scale_range)} '
                      f'strength x{tuple(self.cfg.motor_strength_range)} '
                      f'damping x{tuple(self.cfg.joint_damping_scale_range)} '
                      f'friction x{tuple(self.cfg.joint_friction_scale_range)} '
                      f'delay: {1 - float(self.cfg.episode_delay_probability):.0%} of episodes 0..{self.cfg.max_delay} '
                      f'physics steps new every policy step, {float(self.cfg.episode_delay_probability):.0%} '
                      f'{tuple(self.cfg.episode_delay_range)} physics steps fixed per episode; '
                      f'target filter={self._filter_on} final={[round(v, 3) for v in self._slew_final.tolist()[0]]} '
                      f'ramp={int(self._ramp_steps)} physics steps', flush=True)

        def compute(self, control_action, joint_pos, joint_vel):
            if control_action.joint_positions is None:
                raise RuntimeError('Quadruped must receive position targets from the policy')
            
            
            self._active_pos.copy_(torch.where(self._need_init[:, None], joint_pos, self._active_pos))
            self._filtered.copy_(torch.where(self._need_init[:, None], joint_pos, self._filtered))
            self._hist.copy_(torch.where(self._need_init[:, None, None],
                                         joint_pos[:, None, :].expand_as(self._hist), self._hist))
            self._need_init.zero_()
            new_policy_step = self._phase == 0
            command = control_action.joint_positions
            if self._filter_on:
                
                
                if self._ramp_steps > 0:
                    frac = (self._ramp_count / self._ramp_steps).clamp(max=1.0)
                    self._ramp_count.add_(1.0)
                else:
                    frac = torch.ones_like(self._ramp_count)
                slew = self._slew_start + (self._slew_final - self._slew_start) * frac
                desired = torch.minimum(torch.maximum(command, self._target_lo), self._target_hi)
                step = torch.minimum(torch.maximum(desired - self._filtered, -slew), slew)
                limited = torch.minimum(torch.maximum(self._filtered + step, self._target_lo), self._target_hi)
                self._filtered.copy_(torch.where(new_policy_step[:, None], limited, self._filtered))
                command = self._filtered
            self._pending_pos.copy_(torch.where(new_policy_step[:, None], command, self._pending_pos))
            if self.cfg.custom_dr_enabled:
                sampled_lag = torch.randint(self.cfg.min_delay, self.cfg.max_delay + 1,
                                            (self._num_envs,), dtype=torch.long, device=self._device)
            else:
                sampled_lag = torch.zeros_like(self._lag)
            self._lag.copy_(torch.where(new_policy_step, sampled_lag, self._lag))
            
            
            
            self._hist[:, 1:] = self._hist[:, :-1].clone()
            self._hist[:, 0] = self._pending_pos
            delay = torch.where(self._ep_fixed, self._ep_delay, self._lag)
            index = delay.view(-1, 1, 1).expand(-1, 1, self._hist.shape[2])
            self._active_pos.copy_(self._hist.gather(1, index).squeeze(1))
            control_action.joint_positions = self._active_pos
            if control_action.joint_velocities is None:
                control_action.joint_velocities = torch.zeros_like(joint_vel)
            if control_action.joint_efforts is None:
                control_action.joint_efforts = torch.zeros_like(joint_vel)
            self._phase.add_(1).remainder_(self.cfg.policy_decimation)
            result = super().compute(control_action, joint_pos, joint_vel)
            
            
            self.applied_effort = self._clip_effort(self.computed_effort * self._motor_strength, joint_vel)
            
            
            
            plant = -self._damp_extra * joint_vel - self._fric_extra * torch.tanh(joint_vel / 0.05)
            result.joint_efforts = self.applied_effort + plant
            return result

    @configclass
    class CustomDRDelayedDCMotorCfg(DCMotorCfg):
        class_type: type = CustomDRDelayedDCMotor
        min_delay: int = 0
        max_delay: int = 3
        policy_decimation: int = 4
        custom_dr_enabled: bool = False
        kp_scale_range: tuple[float, float] = (1.0, 1.0)
        kd_scale_range: tuple[float, float] = (1.0, 1.0)
        motor_strength_range: tuple[float, float] = (1.0, 1.0)
        joint_damping_scale_range: tuple[float, float] = (1.0, 1.0)
        joint_friction_scale_range: tuple[float, float] = (1.0, 1.0)
        plant_viscous_nominal: dict = {}
        plant_friction_nominal: dict = {}
        target_filter_enabled: bool = False
        target_max_delta: dict = {}
        target_initial_delta: float = 0.4
        target_ramp_physics_steps: int = 0
        target_lower: dict = {}
        target_upper: dict = {}
        episode_delay_range: tuple[int, int] = (0, 0)
        episode_delay_probability: float = 0.0

    return CustomDRDelayedDCMotorCfg



def robot_config(config, evaluation=False):
    import isaaclab.sim as sim_utils
    from isaaclab_newton.sim.schemas import NewtonArticulationCfg
    from isaaclab.assets.articulation import ArticulationCfg
    r = config['robot']; physical = r['physical_model']
    dr = config.get('domain_randomization', {})

    usd = str(ROOT / r['usd'])
    gains = lambda key: dict(zip(r['joint_order'], r[key]))
    lo, hi = (int(v) for v in physical.get('command_delay_physics_steps', (0, 0)))
    if not 0 <= lo <= hi:
        raise ValueError('command_delay_physics_steps must satisfy 0 <= min <= max')
    DelayedDCMotorCfg = _delayed_dc_motor_cfg()
    tf = config['control'].get('target_filter', {})
    if tf.get('enabled', False):
        md = tf['max_delta_rad_per_policy_step']
        if set(md) != {'hip', 'thigh', 'calf'} or not all(0 < float(v) <= 1.0 for v in md.values()):
            raise ValueError('control.target_filter.max_delta_rad_per_policy_step needs hip, thigh, calf in (0, 1]')
    for key in ('joint_damping_scale', 'joint_friction_scale', 'kp_scale', 'kd_scale', 'motor_strength_scale'):
        lo_hi = [float(v) for v in dr.get(key, (1., 1.))]
        if len(lo_hi) != 2 or not 0.0 <= lo_hi[0] <= lo_hi[1]:
            raise ValueError(f'domain_randomization.{key} must be [low, high] with 0 <= low <= high')
    cfg = ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(usd_path=usd, activate_contact_sensors=True,
            articulation_props=[NewtonArticulationCfg(self_collision_enabled=physical['self_collision'])]),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,r['spawn_height_m']),
            joint_pos=gains('stand_q'), joint_vel={'.*':0.}),
        joint_ordering=tuple(r['joint_order']),
        soft_joint_pos_limit_factor=physical['soft_joint_pos_limit_factor'],
        actuators={'legs':DelayedDCMotorCfg(joint_names_expr=['.*_hip_joint','.*_thigh_joint','.*_calf_joint'],
            saturation_effort=physical['saturation_effort'], actuator_effort_limit=gains('torque_limit'),
            actuator_velocity_limit=physical['velocity_limit'], stiffness=gains('kp'), damping=gains('kd'),
            armature=physical['armature'], friction=physical['friction'], viscous_friction=physical['viscous_friction'],
            min_delay=lo, max_delay=hi,
            policy_decimation=int(config['control']['decimation']),
            custom_dr_enabled=(bool(dr.get('enabled', False)) and not evaluation
                               and config['terrain']['mode'] == 'curriculum'),
            kp_scale_range=tuple(float(v) for v in dr['kp_scale']),
            kd_scale_range=tuple(float(v) for v in dr['kd_scale']),
            motor_strength_range=tuple(float(v) for v in dr['motor_strength_scale']),
            joint_damping_scale_range=tuple(float(v) for v in dr.get('joint_damping_scale', (1., 1.))),
            joint_friction_scale_range=tuple(float(v) for v in dr.get('joint_friction_scale', (1., 1.))),
            plant_viscous_nominal=dict(physical['viscous_friction']),
            plant_friction_nominal=dict(physical['friction']),
            target_filter_enabled=bool(tf.get('enabled', False)),
            target_max_delta={k: float(v) for k, v in tf.get('max_delta_rad_per_policy_step',
                                                             {'hip': 1., 'thigh': 1., 'calf': 1.}).items()},
            target_initial_delta=float(tf.get('initial_rad_per_policy_step', 0.4)),
            target_ramp_physics_steps=(0 if evaluation else int(tf.get('ramp_iterations', 0))
                                       * int(config['algorithm']['rollout_steps'])
                                       * int(config['control']['decimation'])),
            target_lower=gains('joint_lower'), target_upper=gains('joint_upper'),
            episode_delay_range=tuple(int(v) for v in dr.get('episode_delay_physics_steps', (0, 0))),
            episode_delay_probability=float(dr.get('episode_delay_probability', 0.0)))})
    return cfg, usd
