






from dataclasses import dataclass
import torch


from .config import load_config
REWARD_CONFIG = load_config()['rewards']
PAPER_WEIGHTS = REWARD_CONFIG['scales']


@dataclass
class RewardInput:
    cmd_xy: torch.Tensor                 
    cmd_yaw: torch.Tensor                
    lin_vel_b: torch.Tensor              
    ang_vel_b: torch.Tensor              
    projected_gravity: torch.Tensor      
    qdd: torch.Tensor                    
    torque: torch.Tensor                 
    qd: torch.Tensor                     
    height_above_terrain: torch.Tensor   
    foot_z_body: torch.Tensor            
    foot_speed_xy_body: torch.Tensor     
    action: torch.Tensor                 
    prev_action: torch.Tensor            
    prev2_action: torch.Tensor           


def paper_reward_terms(s: RewardInput, height_target_m: float,
                       foot_target_z_body_m: float, sigma=None, sigma_lin=None, sigma_yaw=None):
    sigma = REWARD_CONFIG["sigma"] if sigma is None else sigma
    sigma_lin = sigma if sigma_lin is None else sigma_lin
    sigma_yaw = sigma if sigma_yaw is None else sigma_yaw
    if not (sigma > 0 and sigma_lin > 0 and sigma_yaw > 0):
        raise ValueError("tracking sigma must be positive")
    d = {}
    
    
    d["tracking_lin_vel"] = torch.exp(-torch.sum((s.cmd_xy - s.lin_vel_b[:, :2])**2, dim=-1)/sigma_lin)
    
    
    d["tracking_ang_vel"] = torch.exp(-(s.cmd_yaw - s.ang_vel_b[:, 2])**2/sigma_yaw)
    d["lin_vel_z"] = s.lin_vel_b[:, 2].square()
    d["ang_vel_xy"] = s.ang_vel_b[:, :2].square().sum(-1)
    d["orientation"] = s.projected_gravity[:, :2].square().sum(-1)
    d["dof_acc"] = s.qdd.square().sum(-1)
    d["joint_power"] = (s.torque*s.qd).abs().sum(-1)
    d["torques"] = s.torque.square().sum(dim=-1)  
    d["dof_vel"] = s.qd.square().sum(dim=-1)
    d["base_height"] = (height_target_m - s.height_above_terrain).square()
    d["foot_clearance"] = ((foot_target_z_body_m - s.foot_z_body).square()
                            * s.foot_speed_xy_body).sum(-1)
    d["action_rate"] = (s.action - s.prev_action).square().sum(-1)
    d["smoothness"] = (s.action - 2*s.prev_action + s.prev2_action).square().sum(-1)
    return d


def weighted_paper_reward(terms, dt, weights=None):
    




    import math

    weights = PAPER_WEIGHTS if weights is None else weights
    if not terms:
        raise ValueError("Reward functions returned no terms")
    result = torch.zeros_like(next(iter(terms.values())))
    for name, weight in weights.items():
        scale = float(weight)
        if not math.isfinite(scale):
            raise ValueError(f"Reward weight {name} must be finite")
        if name not in terms:
            if scale != 0:
                raise ValueError(f"Reward '{name}' has a weight but no implemented equation")
            continue
        result = result + scale * terms[name]
    return result * dt


def foot_slip_penalty(contact_mask: torch.Tensor, foot_vel_xy: torch.Tensor):
    
    return (contact_mask.to(foot_vel_xy.dtype)*foot_vel_xy.square().sum(-1)).sum(-1)


def legged_gym_air_time_reward(air_time: torch.Tensor, filtered_contact: torch.Tensor,
                                command: torch.Tensor, dt: float,
                                min_command_speed_m_s: float = None,
                                min_command_yaw_rad_s: float = None):
    

    if dt <= 0:
        raise ValueError('Policy timestep must be positive')
    if command.ndim != 2 or command.shape[-1] != 3:
        raise ValueError('Airtime command must have shape [B,3]')
    speed_min = (REWARD_CONFIG['feet_air_time_min_command_speed_m_s']
                 if min_command_speed_m_s is None else min_command_speed_m_s)
    yaw_min = (REWARD_CONFIG['feet_air_time_min_command_yaw_rad_s']
               if min_command_yaw_rad_s is None else min_command_yaw_rad_s)
    target = float(REWARD_CONFIG['feet_air_time_target_s'])
    cap = float(REWARD_CONFIG['feet_air_time_max_s'])
    if not 0.0 < target < cap:
        raise ValueError('Require 0 < feet_air_time_target_s < feet_air_time_max_s')
    moving = ((command[:, :2].norm(dim=-1) > float(speed_min)) |
              (command[:, 2].abs() > float(yaw_min)))
    first_contact = (air_time > 0.0) & filtered_contact
    new_air_time = air_time + dt
    reward = ((new_air_time.clamp(max=cap) - target) * first_contact).sum(dim=-1)
    reward = reward * moving.to(reward.dtype)
    new_air_time = torch.where(filtered_contact | (~moving).unsqueeze(-1),
                               torch.zeros_like(new_air_time), new_air_time)
    return reward, new_air_time






def joint_limit_penalty(q: torch.Tensor, joint_lower: torch.Tensor,
                        joint_upper: torch.Tensor, margin_rad: float) -> torch.Tensor:
    




    if not margin_rad > 0:
        raise ValueError("Joint-limit soft margin must be positive")
    
    margin = torch.minimum(torch.as_tensor(margin_rad, device=q.device, dtype=q.dtype),
                           0.25 * (joint_upper - joint_lower).clamp_min(1e-6))
    lo = ((joint_lower + margin - q) / margin).clamp_min(0.0)
    hi = ((q - (joint_upper - margin)) / margin).clamp_min(0.0)
    return (lo.square() + hi.square()).sum(dim=-1)


def extra_reward_terms(*, q, qd, torque, stand_q, joint_lower, joint_upper,
                       torque_limit, velocity_limit, command,
                       contact, foot_velocity_xy, foot_contact_forces=None,
                       collision_forces=None, air_time=None, previous_contact=None,
                       dt=.02, active=(), feet_air_time_min_command_speed_m_s=None,
                       feet_air_time_min_command_yaw_rad_s=None,
                       joint_limit_soft_margin_rad=None):
    



    active = set(active)
    out = {}
    if "termination" in active:
        raise ValueError("termination requires post-step flags, not reward-manager term")
    if "foot_slip" in active:
        out["foot_slip"] = foot_slip_penalty(contact, foot_velocity_xy)
    if "joint_limit" in active:
        margin = (REWARD_CONFIG["joint_limit_soft_margin_rad"]
                  if joint_limit_soft_margin_rad is None else joint_limit_soft_margin_rad)
        out["joint_limit"] = joint_limit_penalty(q, joint_lower, joint_upper, margin)
    if "feet_air_time" in active:
        if air_time is None or previous_contact is None:
            raise ValueError("feet_air_time requires episode-specific contact history")
        filtered = contact | previous_contact
        out["feet_air_time"], updated = legged_gym_air_time_reward(
            air_time, filtered, command, dt,
            min_command_speed_m_s=feet_air_time_min_command_speed_m_s,
            min_command_yaw_rad_s=feet_air_time_min_command_yaw_rad_s,
        )
        out["_updated_air_time"] = updated
        out["_updated_contact"] = contact
    return out


"""Opt-in standing cost. Returns rates; RewardManager owns reward dt scaling."""
import torch

LEGS = ('BL', 'BR', 'FL', 'FR')


def exact_indices(names, required):
    if any(names.count(name) != 1 for name in required):
        raise ValueError(f'Expected exactly one of each {required}, found {names}')
    return tuple(names.index(name) for name in required)


class QuietStandMemory:
    def __init__(self, n, device):
        self.stop_time = torch.zeros(n, device=device)
        self.previous_contact = torch.zeros(n, 4, dtype=torch.bool, device=device)

    def clear(self, ids):
        self.stop_time[ids] = 0
        self.previous_contact[ids] = False


def quiet_stand_cost(memory, *, command, q, qd, stand_q, joint_names,
                     forces, body_names, dt, base_lin_vel_b, base_ang_vel_b,
                     flat_mask, no_pose=True,
                     contact_threshold_N=None, linear_threshold_m_s=None, yaw_threshold_rad_s=None,
                     ramp_s=None, missing_foot_weight=None, hip_velocity_weight=None,
                     nonhip_velocity_weight=None, hip_pose_weight=None,
                     nonhip_pose_weight=None, rough_pose_scale=None,
                     base_xy_weight=None, base_angular_weight=None,
                     projected_gravity_b=None, base_tilt_weight=None):
    contact_threshold_N = REWARD_CONFIG["quiet_contact_threshold_N"] if contact_threshold_N is None else contact_threshold_N
    linear_threshold_m_s = REWARD_CONFIG["quiet_linear_threshold_m_s"] if linear_threshold_m_s is None else linear_threshold_m_s
    yaw_threshold_rad_s = REWARD_CONFIG["quiet_yaw_threshold_rad_s"] if yaw_threshold_rad_s is None else yaw_threshold_rad_s
    ramp_s = REWARD_CONFIG["quiet_ramp_s"] if ramp_s is None else ramp_s
    missing_foot_weight = REWARD_CONFIG["quiet_missing_foot_weight"] if missing_foot_weight is None else missing_foot_weight
    hip_velocity_weight = REWARD_CONFIG["quiet_hip_velocity_weight"] if hip_velocity_weight is None else hip_velocity_weight
    nonhip_velocity_weight = REWARD_CONFIG["quiet_nonhip_velocity_weight"] if nonhip_velocity_weight is None else nonhip_velocity_weight
    hip_pose_weight = REWARD_CONFIG["quiet_hip_pose_weight"] if hip_pose_weight is None else hip_pose_weight
    nonhip_pose_weight = REWARD_CONFIG["quiet_nonhip_pose_weight"] if nonhip_pose_weight is None else nonhip_pose_weight
    rough_pose_scale = REWARD_CONFIG["quiet_rough_pose_scale"] if rough_pose_scale is None else rough_pose_scale
    base_xy_weight = REWARD_CONFIG["quiet_base_xy_weight"] if base_xy_weight is None else base_xy_weight
    base_angular_weight = REWARD_CONFIG["quiet_base_angular_weight"] if base_angular_weight is None else base_angular_weight
    if q.ndim != 2 or q.shape[-1] != 12 or qd.shape != q.shape:
        raise ValueError("Standing reward needs [B,12] joint angles and velocities")
    if base_lin_vel_b.shape != (q.shape[0], 3) or base_ang_vel_b.shape != (q.shape[0], 3):
        raise ValueError("Standing reward needs [B,3] measured body velocities")
    if flat_mask.shape != (q.shape[0],) or flat_mask.dtype != torch.bool:
        raise ValueError("Standing reward needs a [B] boolean flat-terrain mask")
    if not (0 <= rough_pose_scale <= 1):
        raise ValueError("quiet_rough_pose_scale must be in [0,1]")
    if any(w < 0 for w in (hip_pose_weight, nonhip_pose_weight, base_xy_weight, base_angular_weight)):
        raise ValueError("Standing sub-cost weights must be nonnegative")
    hips = exact_indices(list(joint_names), tuple(f'{leg}_hip_joint' for leg in LEGS))
    
    nonhips = exact_indices(list(joint_names), tuple(
        f'{leg}_{kind}_joint' for kind in ('thigh', 'calf') for leg in LEGS
    ))
    feet = exact_indices(list(body_names), tuple(f'{leg}_foot' for leg in LEGS))
    current = forces[:, feet].norm(dim=-1) > contact_threshold_N
    stable = current | memory.previous_contact
    memory.previous_contact.copy_(current)
    
    stopped = ((command[:, :2].abs() <= linear_threshold_m_s).all(dim=-1)
               & (command[:, 2].abs() <= yaw_threshold_rad_s))
    memory.stop_time.copy_(torch.where(stopped, memory.stop_time + dt, 0.0))
    phase = (memory.stop_time / ramp_s).clamp(0, 1)
    gate = phase.square() * (3 - 2 * phase)
    hip_velocity = (qd[:, hips] / 1.0).square().sum(-1)
    nonhip_velocity = (qd[:, nonhips] / 1.0).square().sum(-1)
    missing = (~stable).to(q.dtype).sum(-1)
    
    hip_pose = (q[:, hips] - stand_q[:, hips]).square().sum(-1)
    nonhip_pose = (q[:, nonhips] - stand_q[:, nonhips]).square().sum(-1)
    
    
    pose_scale = torch.where(flat_mask, torch.ones_like(hip_pose),
                             torch.ones_like(hip_pose) * float(rough_pose_scale))
    pose_component = pose_scale * (
        hip_pose_weight * hip_pose + nonhip_pose_weight * nonhip_pose
    )
    base_xy_component = base_xy_weight * base_lin_vel_b[:, :2].square().sum(-1)
    base_angular_component = base_angular_weight * base_ang_vel_b.square().sum(-1)
    
    base_tilt_weight = 0.0 if base_tilt_weight is None else float(base_tilt_weight)
    if base_tilt_weight < 0:
        raise ValueError("base_tilt_weight must be nonnegative")
    if base_tilt_weight > 0:
        if projected_gravity_b is None or projected_gravity_b.shape != (q.shape[0], 3):
            raise ValueError("base_tilt_weight needs [B,3] projected gravity")
        base_angular_component = base_angular_component + base_tilt_weight * projected_gravity_b[:, :2].square().sum(-1)
    cost = gate * (
        hip_velocity_weight * hip_velocity
        + nonhip_velocity_weight * nonhip_velocity
        + pose_component
        + base_xy_component + base_angular_component
        + missing_foot_weight * missing
    )
    return cost, {
        'contact': stable, 'stopped': stopped,
        'hip_velocity_sq': hip_velocity, 'hip_pose_sq': hip_pose,
        'nonhip_velocity_sq': nonhip_velocity, 'nonhip_pose_sq': nonhip_pose,
        'stand_pose_component': pose_component,
        'stand_base_component': base_xy_component + base_angular_component,
        'hip_velocity_cost': hip_velocity_weight * hip_velocity,
        'nonhip_velocity_cost': nonhip_velocity_weight * nonhip_velocity,
        'missing_foot_count': missing, 'foot_contact_fraction': stable.float().mean(-1),
        'stop_gate': gate,
    }


def standing_diagnostics(stats, cost, lin_b, ang_b, flat, weight, dt):
    





    hip_v2 = stats['hip_velocity_sq'] / 4
    nonhip_v2 = stats['nonhip_velocity_sq'] / 8
    hip_q2 = stats['hip_pose_sq'] / 4
    nonhip_q2 = stats['nonhip_pose_sq'] / 8
    xy = lin_b[:, :2].norm(dim=-1)
    angular = ang_b.norm(dim=-1)
    all_four = stats['contact'].all(-1)
    success = all_four & (hip_v2 < .01) & (hip_q2 < .01) & (xy < .1) & (angular < .1)
    values = dict(all_four_contact_percent=100 * all_four.float(),
                  missing_foot_count=stats['missing_foot_count'],
                  hip_velocity_mean_square=hip_v2, hip_position_mean_square=hip_q2,
                  nonhip_velocity_mean_square=nonhip_v2,
                  nonhip_position_mean_square=nonhip_q2,
                  pose_component=stats['stand_pose_component'],
                  base_motion_component=stats['stand_base_component'],
                  base_xy_speed=xy, base_angular_speed=angular,
                  standing_reward=cost * weight * dt, success_fraction=success.float())
    for i, leg in enumerate(LEGS):
        values[leg + '_contact_fraction'] = stats['contact'][:, i].float()
    result = {}
    for population, selected in [('flat', flat), ('rough', ~flat)]:
        selected = selected & stats['stopped']
        result[population + '/samples'] = selected.sum().detach()
        for key, value in values.items():
            result[population + '/' + key] = value[selected].sum().detach()
    return result






def nonfoot_contact_count(net_forces_w: torch.Tensor, body_names: list[str] | tuple[str,...],
                          allowed_foot_names: list[str] | tuple[str,...],
                          threshold_n: float = None) -> torch.Tensor:
    threshold_n = REWARD_CONFIG["undesired_contact_threshold_N"] if threshold_n is None else threshold_n
    if net_forces_w.ndim != 3 or net_forces_w.shape[-1] != 3:
        raise ValueError("Contact force tensor must be (num_envs, num_sensor_bodies, 3)")
    if net_forces_w.shape[1] != len(body_names) or len(set(body_names)) != len(body_names):
        raise ValueError("Sensor body names do not match contact-force tensor")
    allowed = set(allowed_foot_names)
    if len(allowed) != 4 or any(name not in body_names for name in allowed):
        raise ValueError("Exactly four mapped feet are required before contact penalty")
    if 'base_link' not in body_names:
        raise ValueError("Contact sensor must contain base_link to check non-foot contacts")
    if not 0 < float(threshold_n) < float('inf'):
        raise ValueError("Contact threshold in newtons must be positive and finite")
    indices = [i for i, name in enumerate(body_names) if name not in allowed]
    if not indices:
        raise ValueError("No non-foot bodies were resolved by the sensor")
    nonfoot_forces = net_forces_w[:, indices, :]
    return (nonfoot_forces.norm(dim=-1) > threshold_n).float().sum(dim=-1)


def feet_stumble_count(foot_forces: torch.Tensor, ratio: float, min_force_n: float) -> torch.Tensor:
    




    fxy = foot_forces[..., :2].norm(dim=-1)
    fz = foot_forces[..., 2].abs()
    return ((fxy > ratio * fz) & (fxy > min_force_n)).to(foot_forces.dtype).sum(dim=-1)


REFERENCE_TRACKING_SIGMA = 0.25


def reference_tracking(cmd_xy: torch.Tensor, lin_vel_xy: torch.Tensor) -> torch.Tensor:
    
    return torch.exp(-(cmd_xy - lin_vel_xy).square().sum(-1) / REFERENCE_TRACKING_SIGMA)


TRACKING_STAT_KEYS = ('samples', 'tracking', 'x_error_sq', 'x_error', 'y_error_sq',
                      'yaw_error_sq', 'fast_samples', 'fast_x_error',
                      'straight_samples', 'straight_yaw_error', 'straight_y_error')
STRAIGHT_TOLERANCE = 0.05   


def accumulate_tracking_stats(sums: dict, cmd: torch.Tensor, lin_b: torch.Tensor,
                              ang_b: torch.Tensor, tracking: torch.Tensor,
                              hard: torch.Tensor | None = None, threshold: float = .15) -> None:
    




    cmd_xy = cmd[:, :2]
    fwd, bwd = cmd_xy[:, 0] > threshold, cmd_xy[:, 0] < -threshold
    groups = [('forward', fwd), ('backward', bwd)]
    if hard is not None:
        groups += [('forward_hard', fwd & hard), ('backward_hard', bwd & hard)]
    for label, mask in groups:
        ex = lin_b[mask, 0] - cmd_xy[mask, 0]
        ey = lin_b[mask, 1] - cmd_xy[mask, 1]
        eyaw = ang_b[mask, 2] - cmd[mask, 2]
        fast = cmd_xy[mask, 0].abs() > 1.0
        
        straight = (cmd_xy[mask, 1].abs() < STRAIGHT_TOLERANCE) & (cmd[mask, 2].abs() < STRAIGHT_TOLERANCE)
        values = (mask.sum(), tracking[mask].sum(), ex.square().sum(), ex.sum(),
                  ey.square().sum(), eyaw.square().sum(), fast.sum(), ex[fast].sum(),
                  straight.sum(), eyaw[straight].sum(), ey[straight].sum())
        for key, value in zip(TRACKING_STAT_KEYS, values):
            name = 'tracking_' + label + '/' + key
            value = value.detach().to(lin_b.dtype)
            sums[name] = sums.get(name, torch.zeros_like(value)) + value


def tracking_metrics(sums: dict) -> dict:
    
    result = {}
    for label in ('forward', 'backward', 'forward_hard', 'backward_hard'):
        prefix = 'tracking_' + label + '/'
        samples = sums.get(prefix + 'samples')
        if samples is None or samples.item() <= 0:
            continue
        out = 'tracking/' + label + '/'
        result[out + 'samples'] = float(samples.item())
        result[out + 'mean'] = float((sums[prefix + 'tracking'] / samples).item())
        result[out + 'x_rmse'] = float((sums[prefix + 'x_error_sq'] / samples).sqrt().item())
        result[out + 'x_bias'] = float((sums[prefix + 'x_error'] / samples).item())
        result[out + 'y_rmse'] = float((sums[prefix + 'y_error_sq'] / samples).sqrt().item())
        result[out + 'yaw_rmse'] = float((sums[prefix + 'yaw_error_sq'] / samples).sqrt().item())
        fast_n = sums[prefix + 'fast_samples']
        if fast_n.item() > 0:
            result[out + 'fast_x_bias'] = float((sums[prefix + 'fast_x_error'] / fast_n).item())
        straight_n = sums.get(prefix + 'straight_samples')
        if straight_n is not None and straight_n.item() > 0:
            
            result[out + 'straight_yaw_bias'] = float((sums[prefix + 'straight_yaw_error'] / straight_n).item())
            result[out + 'straight_y_bias'] = float((sums[prefix + 'straight_y_error'] / straight_n).item())
    return result


def termination_reward(failed, weight):
    
    return weight * failed


def mask_invalid_ground_height(base_height_cost, ground_valid):
    
    return torch.where(ground_valid, base_height_cost, 0.0)


class RearSwingMemory:
    




    LEGS = ('BL', 'BR', 'FL', 'FR')

    def __init__(self, n, device, settings):
        self.settings = settings
        count = len(self.LEGS)
        self.previous = torch.zeros(n, count, dtype=torch.bool, device=device)
        self.active = torch.zeros_like(self.previous)
        self.stance = torch.zeros(n, count, device=device)
        self.duration = torch.zeros_like(self.stance)
        self.peak = torch.zeros_like(self.stance)
        self.samples = [[] for _ in self.LEGS]
        self.count = torch.zeros(count, device=device)
        self.stumble_sum = torch.zeros(count, device=device)
        self.steps = 0

    def clear(self, ids):
        for tensor in (self.previous, self.active, self.stance, self.duration, self.peak):
            tensor[ids] = 0

    def update(self, contact, clearance, valid, command, rough, forces, dt, target=None, leg_weights=None):
        

        c = self.settings
        filtered = contact | self.previous
        moving = ((command[:, :2].norm(dim=-1) > c['movement_threshold']) |
                  (command[:, 2].abs() > c['movement_yaw_threshold_rad_s']))
        eligible = rough[:, None] & moving[:, None] & valid & torch.isfinite(clearance)
        start = (~filtered) & (self.stance >= c['minimum_stance_s']) & eligible
        self.active = (self.active | start) & eligible
        self.duration = torch.where(self.active & ~filtered, self.duration + dt, self.duration)
        self.peak = torch.where(start, torch.zeros_like(self.peak), self.peak)
        self.peak = torch.where(self.active & ~filtered,
                                torch.maximum(self.peak, torch.nan_to_num(clearance)), self.peak)
        completed = (self.active & filtered & contact & eligible &
                     (self.duration >= c['minimum_swing_s']) &
                     (self.duration <= c['maximum_swing_s']) &
                     (self.peak >= c['minimum_peak_m']))
        tgt = c['target_m'] if target is None else target.to(self.peak.dtype)[:, None]
        event = completed * (self.peak / tgt).clamp(0, 1)
        if leg_weights is not None:
            event = event * leg_weights.to(event.dtype)[None, :]
        for i in range(len(self.LEGS)):
            self.samples[i].append(self.peak[:, i][completed[:, i]].detach())
        self.count += completed.sum(0)
        self.stumble_sum += ((forces[..., :2].norm(dim=-1) > 5 * forces[..., 2].abs()) & eligible).sum(0)
        self.steps += contact.shape[0]
        
        self.active &= (~filtered) & (self.duration <= c['maximum_swing_s'])
        self.duration = torch.where(self.active, self.duration, 0.)
        self.stance = torch.where(filtered & eligible, self.stance + dt, 0.)
        self.previous.copy_(contact)
        self.last_completed = completed
        self.last_peak = self.peak.clone()
        return event.sum(-1)

    def metrics(self):
        result = {}
        for i, leg in enumerate(self.LEGS):
            prefix = 'swing/' + leg + '/'
            result[prefix+'swing_count'] = float(self.count[i])
            result[prefix+'stumble_contact_proxy'] = float(self.stumble_sum[i] / max(self.steps, 1))
            x = torch.cat(self.samples[i]) if self.samples[i] else self.peak.new_empty(0.)
            result[prefix+'peak_clearance_m'] = float(x.mean()) if x.numel() else 0.
            for p in (50, 90):
                result[prefix+f'peak_clearance_p{p}_m'] = float(torch.quantile(x, p/100)) if x.numel() else 0.
        self.samples = [[] for _ in self.LEGS]
        self.count.zero_(); self.stumble_sum.zero_(); self.steps = 0
        return result



STAND_GUARD_KEYS = ('contact_threshold_N', 'command_linear_abs_max_m_s', 'command_yaw_abs_max_rad_s',
                    'ramp_s', 'missing_foot_weight', 'hip_velocity_weight', 'nonhip_velocity_weight',
                    'hip_pose_weight', 'nonhip_pose_weight', 'rough_pose_scale',
                    'base_xy_weight', 'base_angular_weight', 'base_tilt_weight')


def hip_deviation_scale(cmd, flat, hard, cfg):
    

    one = torch.ones_like(cmd[:, 0])
    lateral = (cmd[:, 1].abs() > float(cfg['lateral_threshold_m_s'])) | (cmd[:, 2].abs() > float(cfg['yaw_threshold_rad_s']))
    s = torch.where(lateral, one * float(cfg['lateral_or_turn']), one)
    s = s * torch.where(hard, one * float(cfg['hard']), torch.where(flat, one, one * float(cfg['rough'])))
    return s


def trot_symmetry(feet_down):
    


    bl, br, fl, fr = feet_down.unbind(-1)
    return ((fl == br).float() + (fr == bl).float() + (fl != fr).float() + (bl != br).float()) / 4


def gait_symmetry_scale(cmd, flat, hard, cfg):
    
    one = torch.ones_like(cmd[:, 0])
    moving = (cmd[:, :2].norm(dim=-1) > float(cfg['min_command_speed_m_s']))
    s = torch.where(hard, one * float(cfg['hard']), torch.where(flat, one, one * float(cfg['rough'])))
    return s * moving.to(s.dtype)


def hip_deviation_penalty(q, stand_q, joint_names):
    
    hips = exact_indices(list(joint_names), tuple(f'{leg}_hip_joint' for leg in LEGS))
    return (q[:, hips] - stand_q[:, hips]).square().sum(-1)


def hard_terrain_mask(b, columns):
    
    cached = getattr(b, '_hard_terrain_mask', None)
    if cached is not None and cached.shape == columns.shape and cached.device == columns.device:
        return cached
    cfg = b.config
    if cfg['terrain'].get('mode') != 'curriculum':
        mask = torch.zeros(columns.shape, dtype=torch.bool, device=columns.device)
    else:
        from .environment import _family_columns
        hard = torch.as_tensor(_family_columns(cfg['terrain'], cfg['commands']['hard_terrain_families']),
                               dtype=columns.dtype, device=columns.device)
        mask = torch.isin(columns, hard)
    b._hard_terrain_mask = mask
    return mask

def _paper_reward_term(env):
    




    from .environment import _sample, _foot_data, _get, _as_torch, terrain_contact_forces
    b = getattr(env, "_policy_runtime", None)
    if b is None:
        raise RuntimeError("state estimation reward called before environment adapter attached")
    with torch.no_grad():
        one, priv, state = _sample(env, training=True)
        b.pre_reset_privileged = priv.detach().clone()
        foot_z, foot_speed, foot_v_xy, contact = _foot_data(env)
        qdd = (state["dq"] - b.prev_dq) / b.step_dt
        
        tau = _get(env, "applied_torque")
        ri = RewardInput(
            cmd_xy=state["cmd"][:, :2],cmd_yaw=state["cmd"][:, 2],
            lin_vel_b=state["lin_b"], ang_vel_b=state["ang_b"],
            projected_gravity=state["gravity"], qdd=qdd,torque=tau,qd=state["dq"],
            height_above_terrain=state["height"],foot_z_body=foot_z,
            foot_speed_xy_body=foot_speed,action=b.pending_action,
            prev_action=b.prev_action,prev2_action=b.prev2_action,
        )
        rewards_cfg = b.config["rewards"]
        weights = rewards_cfg["scales"]
        terms = paper_reward_terms(ri, rewards_cfg['body_height_target_m'],
                                   rewards_cfg['foot_clearance_target_z_body_m'], rewards_cfg['sigma'],
                                   rewards_cfg.get('sigma_lin'), rewards_cfg.get('sigma_yaw'))
        
        
        track_ref = reference_tracking(state["cmd"][:, :2], state["lin_b"][:, :2])
        terms['base_height'] = mask_invalid_ground_height(terms['base_height'], b.ground_valid)
        from .terrain_stage import reserved_terrain_assignment
        flat, columns = reserved_terrain_assignment(state['q'].shape[0], b.config['terrain'], state['q'].device)
        if rewards_cfg.get('base_height_skip_hard_terrain', False):
            
            
            
            terms['base_height'] = terms['base_height'] * (~hard_terrain_mask(b, columns)).to(terms['base_height'].dtype)
        hard_z = float(rewards_cfg.get('lin_vel_z_hard_scale', 1.0))
        if hard_z != 1.0:
            
            
            v = terms['lin_vel_z']
            terms['lin_vel_z'] = v * torch.where(hard_terrain_mask(b, columns),
                                                 torch.full_like(v, hard_z), torch.ones_like(v))
        rough_scale = float(rewards_cfg.get('orientation_rough_scale', 1.0))
        if rough_scale != 1.0:
            o = terms['orientation']
            terms['orientation'] = o * torch.where(flat, torch.ones_like(o), torch.full_like(o, rough_scale))
        paper_terms = dict(terms)
        additions = rewards_cfg['additions']
        active = {k for k, v in additions.items() if v and k != 'termination'}
        q, h = state['q'], b.hardware
        def limit_tensor(key):
            return torch.as_tensor(h[key], dtype=q.dtype, device=q.device).unsqueeze(0)
        extras = extra_reward_terms(
            q=q, qd=state['dq'], torque=tau, stand_q=limit_tensor('stand_q'),
            joint_lower=limit_tensor('joint_lower'), joint_upper=limit_tensor('joint_upper'),
            torque_limit=limit_tensor('torque_limit'), velocity_limit=rewards_cfg['joint_velocity_limit_rad_s'],
            command=state['cmd'], contact=contact, foot_velocity_xy=foot_v_xy,
            air_time=b.air_time, previous_contact=b.prev_contact, dt=b.step_dt,
            active=active - {'stand_still', 'undesired_contact', 'rear_swing', 'hip_deviation', 'feet_impact',
                            'feet_stumble', 'gait_symmetry'},
            feet_air_time_min_command_speed_m_s=rewards_cfg['feet_air_time_min_command_speed_m_s'],
            feet_air_time_min_command_yaw_rad_s=rewards_cfg['feet_air_time_min_command_yaw_rad_s'],
            joint_limit_soft_margin_rad=rewards_cfg['joint_limit_soft_margin_rad'])
        if '_updated_air_time' in extras:
            b.air_time.copy_(extras.pop('_updated_air_time'))
            b.prev_contact.copy_(extras.pop('_updated_contact'))
        sensor = env.scene['contact_forces']
        
        
        forces = terrain_contact_forces(sensor, q.device)
        if 'undesired_contact' in active:
            extras['undesired_contact'] = nonfoot_contact_count(
                forces, list(sensor.body_names), b.sensor_foot_names,
                rewards_cfg['undesired_contact_threshold_N'])
        if 'feet_stumble' in active:
            extras['feet_stumble'] = feet_stumble_count(
                forces[:, b.sensor_foot_ids], float(rewards_cfg['stumble_force_ratio']),
                float(rewards_cfg['stumble_min_force_N']))
        foot_force_n = forces[:, b.sensor_foot_ids].norm(dim=-1)
        from .quadruped_custom_dr import _as_torch as _property
        weight_n = _property(env.scene['robot'].data.body_mass).to(foot_force_n.dtype).sum(-1) * 9.81
        if 'feet_impact' in active:
            
            
            excess = foot_force_n - float(rewards_cfg['feet_impact_force_ratio']) * weight_n[:, None]
            extras['feet_impact'] = (excess.clamp_min(0.0) / weight_n[:, None]).sum(-1)
        if 'hip_deviation' in active:
            extras['hip_deviation'] = hip_deviation_penalty(q, limit_tensor('stand_q'), h['joint_order'])
            hs = rewards_cfg.get('hip_deviation_scales')
            if hs:
                
                
                extras['hip_deviation'] = extras['hip_deviation'] * hip_deviation_scale(
                    state['cmd'], flat, hard_terrain_mask(b, columns), hs)
        if 'gait_symmetry' in active:
            gs = rewards_cfg['gait_symmetry']
            foot_order = [b.sensor_foot_names.index(n) for n in ('BL_foot', 'BR_foot', 'FL_foot', 'FR_foot')]
            feet_down = forces[:, b.sensor_foot_ids][:, foot_order].norm(dim=-1) > float(gs['contact_threshold_N'])
            extras['gait_symmetry'] = trot_symmetry(feet_down) * gait_symmetry_scale(
                state['cmd'], flat, hard_terrain_mask(b, columns), gs)
        if 'stand_still' in active:
            
            
            sg = b.config['stand_guard']
            absent = [k for k in STAND_GUARD_KEYS if k not in sg]
            if absent:
                raise KeyError(f'params.yaml stand_guard is missing {absent}')
            extras['stand_still'], stats = quiet_stand_cost(
                b.quiet_stand, command=state['cmd'], q=q, qd=state['dq'],
                stand_q=limit_tensor('stand_q'), joint_names=h['joint_order'],
                forces=forces, body_names=list(sensor.body_names), dt=b.step_dt,
                base_lin_vel_b=state['lin_b'], base_ang_vel_b=state['ang_b'],
                flat_mask=flat,
                contact_threshold_N=sg['contact_threshold_N'],
                linear_threshold_m_s=sg['command_linear_abs_max_m_s'],
                yaw_threshold_rad_s=sg['command_yaw_abs_max_rad_s'],
                ramp_s=sg['ramp_s'],
                missing_foot_weight=sg['missing_foot_weight'],
                hip_velocity_weight=sg['hip_velocity_weight'],
                nonhip_velocity_weight=sg['nonhip_velocity_weight'],
                hip_pose_weight=sg['hip_pose_weight'],
                nonhip_pose_weight=sg['nonhip_pose_weight'],
                rough_pose_scale=sg['rough_pose_scale'],
                base_xy_weight=sg['base_xy_weight'],
                base_angular_weight=sg['base_angular_weight'],
                projected_gravity_b=state['gravity'], base_tilt_weight=sg['base_tilt_weight'])
            diagnostics = standing_diagnostics(stats, extras['stand_still'], state['lin_b'],
                                              state['ang_b'], flat, additions['stand_still'], b.step_dt)
            for key, value in diagnostics.items():
                b.stand_stat_sums[key] = b.stand_stat_sums.get(key, torch.zeros_like(value)) + value
            b.last_standing_diagnostics = diagnostics
        if 'rear_swing' in active:  
            from .physics_measurements import measure
            from .rewards import RearSwingMemory
            if not hasattr(b, 'rear'):
                b.rear = RearSwingMemory(q.shape[0], q.device, rewards_cfg['rear_swing'])
            clearance, valid = measure(env, b, _get)
            swing_ids = [b.sensor_foot_names.index(name) for name in
                         ('BL_foot', 'BR_foot', 'FL_foot', 'FR_foot')]
            foot_forces = forces[:, b.sensor_foot_ids][:, swing_ids]
            
            
            rs = rewards_cfg['rear_swing']
            swing_target, scored, leg_w = None, ~flat, None
            if 'target_hard_m' in rs:
                hard = hard_terrain_mask(b, columns)
                base = torch.full_like(state['q'][:, 0], float(rs['target_m']))
                swing_target = torch.where(hard, torch.full_like(base, float(rs['target_hard_m'])), base)
                if 'target_flat_m' in rs:
                    
                    
                    swing_target = torch.where(flat, torch.full_like(base, float(rs['target_flat_m'])), swing_target)
                    scored = torch.ones_like(flat)
            if 'leg_weights' in rs:
                leg_w = torch.as_tensor([float(x) for x in rs['leg_weights']], device=q.device)
            extras['rear_swing'] = b.rear.update(
                foot_forces.norm(dim=-1) > rewards_cfg['quiet_contact_threshold_N'],
                clearance[:, swing_ids], valid[:, swing_ids], state['cmd'], scored,
                foot_forces, b.step_dt, target=swing_target, leg_weights=leg_w) / b.step_dt
        terms.update(extras)
        total = weighted_paper_reward(paper_terms, 1.0, weights)
        for name, tensor in terms.items():
            if name not in paper_terms:
                total = total + float(additions[name]) * tensor
        
        
        b.last_terms = {k: v.mean().detach() for k, v in terms.items()}
        
        
        if rewards_cfg.get("only_positive_rewards", False):
            b.last_terms['clipped_fraction'] = (total < 0).to(total.dtype).mean().detach()
        
        
        diag = {'negative_step_fraction': (total < 0).to(total.dtype).mean()}
        body_names = list(sensor.body_names)
        force_norm = forces.norm(dim=-1)
        for i, name in enumerate(body_names):
            if name not in b.sensor_foot_names:
                diag['diag_undesired_' + name] = (force_norm[:, i] > float(rewards_cfg['undesired_contact_threshold_N'])).to(q.dtype).mean()
        lo, hi = limit_tensor('joint_lower'), limit_tensor('joint_upper')
        margin = torch.minimum(torch.full_like(lo, float(rewards_cfg['joint_limit_soft_margin_rad'])),
                               0.25 * (hi - lo).clamp_min(1e-6))
        per_joint = (((lo + margin - q) / margin).clamp_min(0).square()
                     + ((q - (hi - margin)) / margin).clamp_min(0).square())
        for j, name in enumerate(h['joint_order']):
            diag['diag_joint_limit_' + name] = per_joint[:, j].mean()
        valid_flat = (flat & b.ground_valid.to(torch.bool)).to(q.dtype)
        diag['diag_base_height_flat_m'] = (state['height'] * valid_flat).sum() / valid_flat.sum().clamp_min(1.0)
        valid_rough = (~flat & ~hard_terrain_mask(b, columns) & b.ground_valid.to(torch.bool)).to(q.dtype)
        diag['diag_base_height_rough_m'] = (state['height'] * valid_rough).sum() / valid_rough.sum().clamp_min(1.0)
        if 'gait_symmetry' in active:
            walk_flat = (flat & (state['cmd'][:, :2].norm(dim=-1) > 0.15)).to(q.dtype)
            sym = trot_symmetry(forces[:, b.sensor_foot_ids][:, [b.sensor_foot_names.index(n) for n in
                                ('BL_foot', 'BR_foot', 'FL_foot', 'FR_foot')]].norm(dim=-1) > 1.0)
            diag['diag_trot_symmetry_flat'] = (sym * walk_flat).sum() / walk_flat.sum().clamp_min(1.0)
        hip_ids = [h['joint_order'].index(f'{leg}_hip_joint') for leg in LEGS]
        walk_straight_flat = (flat & (state['cmd'][:, 0].abs() > 0.15) & (state['cmd'][:, 1].abs() < 0.15)
                              & (state['cmd'][:, 2].abs() < 0.3)).to(q.dtype)
        hip_rms = (q[:, hip_ids] - limit_tensor('stand_q')[:, hip_ids]).square().mean(-1).sqrt()
        diag['diag_hip_rms_walk_straight_flat_rad'] = (hip_rms * walk_straight_flat).sum() / walk_straight_flat.sum().clamp_min(1.0)
        g = state['gravity']
        tilt_deg = torch.rad2deg(torch.atan2(g[:, :2].norm(dim=-1), (-g[:, 2]).clamp_min(1e-6)))
        stand_cmd = ((state['cmd'][:, :2].abs() <= 0.1).all(-1) & (state['cmd'][:, 2].abs() <= 0.1))
        for label, sel in (('stand_flat', stand_cmd & flat), ('walk', ~stand_cmd)):
            sel = sel.to(q.dtype)
            diag['diag_tilt_deg_' + label] = (tilt_deg * sel).sum() / sel.sum().clamp_min(1.0)
        diag['diag_peak_foot_force_ratio'] = (foot_force_n / weight_n[:, None]).max(dim=-1).values.mean()
        tf = b.config['control'].get('target_filter', {})
        if tf.get('enabled', False):
            md = tf['max_delta_rad_per_policy_step']
            slew = torch.tensor([[float(md['hip' if '_hip_' in n else ('thigh' if '_thigh_' in n else 'calf')])
                                  for n in h['joint_order']]], device=q.device, dtype=q.dtype)
            step = (ri.action - ri.prev_action).abs() * float(h['action_scale'])
            diag['diag_action_step_over_slew_fraction'] = (step > slew).to(q.dtype).mean()
        b.last_terms.update({k: v.detach() for k, v in diag.items()})
        for k, v in b.last_terms.items():
            w = weights.get(k, additions.get(k, 0.0))
            weighted = v * float(w) * b.step_dt
            if k not in b.term_sums:
                b.term_sums[k] = v.clone()
                b.weighted_term_sums[k] = weighted.clone()
            else:
                b.term_sums[k] += v
                b.weighted_term_sums[k] += weighted
        b.term_count += 1
        
        
        cmd_xy = state["cmd"][:, :2]
        speed = cmd_xy.norm(dim=-1)
        moving = speed > 0.15
        projected = (state["lin_b"][:, :2] * cmd_xy).sum(-1) / speed.clamp_min(1e-6)
        b.episode_tracking_sum += track_ref * moving
        b.episode_moving_steps += moving.float()
        b.episode_progress_m += projected * b.step_dt * moving
        b.episode_expected_m += speed * b.step_dt * moving
        for direction, mask in enumerate((cmd_xy[:, 0] > .15, cmd_xy[:, 0] < -.15)):
            b.direction_tracking[:, direction] += track_ref * mask
            b.direction_steps[:, direction] += mask.float()
            b.direction_expected[:, direction] += speed * b.step_dt * mask
        accumulate_tracking_stats(b.stand_stat_sums, state['cmd'], state['lin_b'], state['ang_b'],
                                  track_ref, hard_terrain_mask(b, columns))
        b.last_score = track_ref.detach().clone()
        b.prev2_action.copy_(b.prev_action)
        b.prev_action.copy_(b.pending_action)
        b.prev_dq.copy_(state["dq"])
        b.reward_calls += 1
        
        
        
        if rewards_cfg.get("only_positive_rewards", False):
            total = total.clamp_min(0.0)
        return total

