








from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch

from .observations import (
    ONE_STEP, PRIV_OBS, NewestFirstHistory, one_step_observation,
    privileged_observation,
)
from .rewards import QuietStandMemory, termination_reward
from .command_sampling import MODE_NAMES, DEFAULT_MODE_WEIGHTS, validate_mixed_commands, validate_speed_bands, DEFAULT_SPEED_BAND_WEIGHTS, DEFAULT_LINEAR_BANDS, DEFAULT_YAW_BANDS


class _Buffers:
    def __init__(self, n: int, device: torch.device):
        self.prev_action = torch.zeros((n, 12), dtype=torch.float32, device=device)
        self.prev2_action = torch.zeros_like(self.prev_action)
        self.prev_dq = torch.zeros_like(self.prev_action)
        self.air_time = torch.zeros((n, 4), dtype=torch.float32, device=device)
        self.prev_contact = torch.zeros((n, 4), dtype=torch.bool, device=device)
        self.pending_action = torch.zeros_like(self.prev_action)
        self.pre_reset_privileged = None
        self.reward_calls = 0
        self.foot_ids = None
        self.sensor_foot_ids = None
        self.sensor_foot_names = None
        self.robot = None
        self.hardware = None
        self.config = None
        self.step_dt = .02
        self.last_score = None
        self.last_terms = {}
        self.term_sums = {}
        self.weighted_term_sums = {}
        self.term_count = 0
        self.contact_overlap_sum = torch.zeros((), device=device)
        self.termination_reasons = None
        self.failure_termination = None
        self.termination_counts = {}
        
        self.episode_tracking_sum = torch.zeros((n,), device=device)
        self.episode_moving_steps = torch.zeros((n,), device=device)
        self.episode_progress_m = torch.zeros((n,), device=device)
        self.episode_expected_m = torch.zeros((n,), device=device)
        self.direction_tracking = torch.zeros((n, 2), device=device)
        self.direction_steps = torch.zeros((n, 2), device=device)
        self.direction_expected = torch.zeros((n, 2), device=device)
        self.promotion_direction_tracking = torch.zeros((n, 2), device=device)
        self.promotion_direction_steps = torch.zeros((n, 2), device=device)
        self.promotion_direction_expected = torch.zeros((n, 2), device=device)
        self.promotion_streak = torch.zeros(n, device=device, dtype=torch.long)
        self.terrain_up_count = torch.zeros((), device=device)
        self.terrain_down_count = torch.zeros((), device=device)
        self.quiet_stand = QuietStandMemory(n, device)
        self.stand_stat_sums = {}
        self.hip_indices = None
        self.stance_flat_steps = torch.zeros((), device=device)
        self.stance_rough_steps = torch.zeros((), device=device)
        self.unintended_steps = torch.zeros((), device=device)
        self.hip_q_sq_sum = torch.zeros((), device=device)
        self.hip_qd_sq_sum = torch.zeros((), device=device)
        self.hip_sample_count = torch.zeros((), device=device)
        
        self.gyro_bias = torch.zeros((n, 3), dtype=torch.float32, device=device)
        self.gravity_bias = torch.zeros((n, 2), dtype=torch.float32, device=device)
        self.joint_bias = torch.zeros((n, 12), dtype=torch.float32, device=device)
        self.obs_bias_active = False

    def resample_observation_bias(self, ids):
        dr = (self.config or {}).get('domain_randomization', {})
        bias = dr.get('observation_bias') if dr.get('enabled', False) else None
        if (not bias or (self.config or {}).get('terrain', {}).get('mode') != 'curriculum'):
            self.obs_bias_active = False
            return
        self.obs_bias_active = True
        for tensor, key in ((self.gyro_bias, 'gyro_rad_s'), (self.gravity_bias, 'gravity_xy'),
                            (self.joint_bias, 'joint_position_rad')):
            amplitude = float(bias[key])
            tensor[ids] = (2.0 * torch.rand_like(tensor[ids]) - 1.0) * amplitude

    def clear(self, ids):
        self.resample_observation_bias(ids)
        self.prev_action[ids] = 0
        self.prev2_action[ids] = 0
        self.prev_dq[ids] = 0
        self.air_time[ids] = 0
        self.prev_contact[ids] = False
        self.episode_tracking_sum[ids] = 0
        self.episode_moving_steps[ids] = 0
        self.episode_progress_m[ids] = 0
        self.episode_expected_m[ids] = 0
        self.direction_tracking[ids] = 0
        self.direction_steps[ids] = 0
        self.direction_expected[ids] = 0
        self.quiet_stand.clear(ids)
        if hasattr(self, "rear"):
            self.rear.clear(ids)


def _as_torch(array, name: str, device):
    t = getattr(array, "torch", array)
    if not isinstance(t, torch.Tensor):
        raise RuntimeError(f"Newton sensor/data {name} is not a Torch tensor")
    if t.device != device:
        raise RuntimeError(f"Newton {name} is on {t.device}, expected {device}")
    return t


def terrain_contact_forces(sensor, device):
    matrix = sensor.data.force_matrix_w
    if matrix is None:
        raise RuntimeError('Terrain-filtered force_matrix_w is required; net forces include self-contact')
    matrix = _as_torch(matrix, 'force_matrix_w', device)
    if matrix.ndim != 4 or matrix.shape[2] < 1 or matrix.shape[1] != len(sensor.body_names):
        raise RuntimeError(f'Invalid terrain force matrix: {matrix.shape}')
    return matrix.sum(dim=2)


def _get(env, field):
    b = env._policy_runtime
    return _as_torch(getattr(b.robot.data, field), field, b.prev_action.device)


def _foot_data(env):
    b = env._policy_runtime
    scene = env.scene
    if b.foot_ids is None:
        ids, names = b.robot.find_bodies(".*_foot")
        if len(ids) != 4 or len(names) != 4:
            raise RuntimeError(f"Expected four foot bodies, found {names}")
        b.foot_ids = torch.as_tensor(ids, dtype=torch.long, device=b.prev_action.device)
        try:
            sensor = scene["contact_forces"]
        except (KeyError, AttributeError) as exc:
            raise RuntimeError("Missing contact_forces Newton sensor") from exc
        sensor_names = list(sensor.body_names)
        expected_nonfeet = ['base_link'] + [f'{leg}_{link}' for leg in ('BL','BR','FL','FR')
                                            for link in ('hip','thigh','calf')]
        missing = set(expected_nonfeet) - set(sensor_names)
        if missing:
            raise RuntimeError(f'Missing nonfoot terrain sensors: {sorted(missing)}')
        print('CONTACT_MAP feet=' + str(names) + ' nonfeet=' +
              str([name for name in sensor_names if name not in names]), flush=True)
        mapped = []
        for name in names:
            if name not in sensor_names:
                raise RuntimeError(f"Contact sensor missing {name}: {sensor_names}")
            mapped.append(sensor_names.index(name))
        b.sensor_foot_ids = torch.as_tensor(mapped, dtype=torch.long, device=b.prev_action.device)
        b.sensor_foot_names = tuple(names)
    pos = _get(env, "body_pos_w")[:, b.foot_ids]
    vel = _get(env, "body_lin_vel_w")[:, b.foot_ids]
    root_pos = _get(env, "root_pos_w")
    root_vel_w = _get(env, "root_lin_vel_w")
    
    
    try:
        from isaaclab.utils.math import quat_apply_inverse as _qinv
    except ImportError:
        from isaaclab.utils.math import quat_rotate_inverse as _qinv
    quat = _get(env, "root_quat_w")
    n_env, n_feet = pos.shape[:2]
    q = quat[:, None, :].expand(-1, n_feet, -1).reshape(-1, 4)
    p_b = _qinv(q, (pos - root_pos[:, None, :]).reshape(-1, 3)).view(n_env, n_feet, 3)
    v_b = _qinv(q, (vel - root_vel_w[:, None, :]).reshape(-1, 3)).view(n_env, n_feet, 3)
    foot_z_body = p_b[..., 2]
    foot_xy_relative_speed = v_b[..., :2].norm(dim=-1)
    sensor = scene["contact_forces"]
    forces = terrain_contact_forces(sensor, b.prev_action.device)  
    if forces.ndim != 3 or forces.shape[-1] != 3:
        raise RuntimeError(f"Unexpected contact array {tuple(forces.shape)}")
    contact = forces[:, b.sensor_foot_ids, :].norm(dim=-1) > 1.0
    return foot_z_body, foot_xy_relative_speed, vel[:, :, :2], contact


def _height_scans(env):
    b = env._policy_runtime
    sensor = env.scene["height_scanner"]
    hits = _as_torch(sensor.data.ray_hits_w, "ray_hits_w", b.prev_action.device)
    if hits.ndim != 3 or hits.shape[1:] != (187, 3):
        raise RuntimeError(f"history-based locomotion requires 187 height rays, found {tuple(hits.shape)}")
    root = _get(env, "root_pos_w")
    root_z = root[:, 2]
    valid = torch.isfinite(hits).all(-1)
    
    nearby = valid & ((hits[:, :, :2] - root[:, None, :2]).square().sum(-1) <= 0.30**2)
    ground_valid = nearby.any(-1)
    ground = torch.where(nearby, hits[:, :, 2], float('nan')).nanmedian(dim=-1).values
    b.ground_valid = ground_valid
    
    
    
    
    scan_z = torch.where(valid, hits[:, :, 2], root_z[:, None] - 1.5)
    relative = torch.clamp(root_z[:, None] - 0.5 - scan_z, -1., 1.)
    
    height = root_z - torch.where(ground_valid, ground, root_z)
    return relative, height


def _invalid_ground(env):
    
    if getattr(env, '_policy_runtime', None) is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    _height_scans(env)
    return ~env._policy_runtime.ground_valid




def _sample(env, *, training: bool):
    b = env._policy_runtime
    q = _get(env, "joint_pos")
    dq = _get(env, "joint_vel")
    cmd = env.command_manager.get_command("base_velocity")
    cmd = _as_torch(cmd, "base_velocity command", b.prev_action.device)
    if cmd.shape != (q.shape[0], 3):
        raise RuntimeError(f"Expected Nx3 velocity commands, received {cmd.shape}")
    lin_b = _get(env, "root_lin_vel_b")
    ang_b = _get(env, "root_ang_vel_b")
    grav_b = _get(env, "projected_gravity_b")
    h = b.hardware
    joint0 = torch.as_tensor(h["stand_q"], device=q.device, dtype=q.dtype).unsqueeze(0)
    ang_o, grav_o, q_o = ang_b, grav_b, q
    if training and getattr(b, 'obs_bias_active', False):
        
        ang_o = ang_b + b.gyro_bias.to(ang_b.dtype)
        g = grav_b.clone()
        g[:, :2] = g[:, :2] + b.gravity_bias.to(g.dtype)
        grav_o = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q_o = q + b.joint_bias.to(q.dtype)
    one = one_step_observation(cmd, ang_o, grav_o, q_o, dq, joint0,
                               b.pending_action if training else b.prev_action,
                               training=training, noise=b.config['observation']['noise']['enabled'], config=b.config)
    heights, height = _height_scans(env)
    applied = getattr(env, '_external_force_b', None)
    if applied is None:
        ext = torch.zeros((q.shape[0], 3), device=q.device, dtype=q.dtype)
    else:
        scale = float(b.config.get('domain_randomization', {}).get('force_obs_scale', 1.0 / 30.0))
        ext = applied.to(q.dtype) * scale
    priv = privileged_observation(one, lin_b, ext, heights, config=b.config, training=training)
    if one.shape != (q.shape[0], ONE_STEP) or priv.shape != (q.shape[0], PRIV_OBS):
        raise RuntimeError("Unexpected actor or critic dimensions")
    result = one, priv, {"q": q, "dq": dq, "cmd": cmd, "lin_b": lin_b,
                         "ang_b": ang_b, "gravity": grav_b, "height": height}
    return result


from .rewards import _paper_reward_term


class NewtonFlatAdapter:
    physics_backend = "newton_mjwarp"

    def __init__(self, env, context, config, hardware, n, device):
        self.env = env
        self.context = context
        self.config = config
        self.hardware = hardware
        self.device = torch.device(device)
        self.n = n
        self.robot = env.unwrapped.scene["robot"]
        self.history = NewestFirstHistory(n, device=self.device)
        if list(self.robot.joint_names) != list(hardware["joint_order"]):
            raise RuntimeError(f"Policy vs Newton joints disagree: {list(self.robot.joint_names)}")
        
        
        defaults = _as_torch(self.robot.data.default_joint_pos, "default_joint_pos", self.device)
        q0 = torch.tensor(hardware["stand_q"], device=self.device, dtype=defaults.dtype)
        if not torch.allclose(defaults[0], q0, atol=1e-4):
            raise RuntimeError(f"Newton USD default pose mismatch: {defaults[0].tolist()} vs {q0.tolist()}")
        actual_limits = _as_torch(self.robot.data.joint_pos_limits, "joint_pos_limits", self.device)[0]
        expected_limits = torch.tensor(
            list(zip(hardware["joint_lower"], hardware["joint_upper"])),
            device=self.device, dtype=actual_limits.dtype,
        )
        if not torch.allclose(actual_limits, expected_limits, atol=1e-3):
            raise RuntimeError("Newton joint limits disagree with Quadruped M2 URDF")
        default_root = _as_torch(self.robot.data.default_root_pose, "default_root_pose", self.device)
        if abs(float(default_root[0, 2]) - float(hardware["spawn_height_m"])) > 1e-3:
            raise RuntimeError("Newton spawn height disagrees with M2 config")
        if int(env.unwrapped.action_manager.total_action_dim) != 12:
            raise RuntimeError("Newton environment action dimension must be 12")
        self.runtime = _Buffers(n, self.device)
        self.runtime.robot = self.robot
        self.runtime.config = config
        self.runtime.hardware = hardware
        self.runtime.step_dt = float(config["control"]["policy_dt_s"])
        if abs(float(env.unwrapped.step_dt) - self.runtime.step_dt) > 1e-9:
            raise RuntimeError('Reward policy dt differs from RewardManager dt')
        env.unwrapped._policy_runtime = self.runtime
        
        for k in ("joint_pos", "joint_vel", "root_lin_vel_b", "root_ang_vel_b",
                  "projected_gravity_b", "body_pos_w", "body_lin_vel_w",
                  "root_pos_w", "root_lin_vel_w", "root_quat_w", "applied_torque"):
            _get(env.unwrapped, k)
        self.started = False
        self.evaluation = False

    def reset(self):
        
        
        diagnostic = not getattr(self, "started", False)
        started = time.perf_counter()
        if diagnostic: print('[RESET] native reset begin', flush=True)
        self.env.unwrapped._terrain_placement_reset = True
        try:
            self.env.reset()
        finally:
            self.env.unwrapped._terrain_placement_reset = False
        if diagnostic: print(f'[RESET] native reset returned {time.perf_counter()-started:.3f}s; contact feedback begin', flush=True)
        self.history.history.zero_()
        self.runtime.clear(slice(None))
        self.runtime.pending_action.zero_()
        _foot_data(self.env.unwrapped)
        if diagnostic: print(f'[RESET] contacts returned {time.perf_counter()-started:.3f}s; height scans begin', flush=True)
        _height_scans(self.env.unwrapped)
        if diagnostic: print(f'[RESET] height scans returned {time.perf_counter()-started:.3f}s; observations begin', flush=True)
        one, priv, _ = _sample(self.env.unwrapped, training=not self.evaluation)
        hist = self.history.push(one)
        self.started = True
        if diagnostic: print(f'[RESET] complete {time.perf_counter()-started:.3f}s history={tuple(hist.shape)}', flush=True)
        return {"history": hist, "privileged": priv}

    def step(self, action):
        if not self.started:
            raise RuntimeError("Call adapter.reset() before adapter.step()")
        if action.shape != (self.n, 12) or action.device != self.device:
            raise ValueError("Policy action shape/device mismatch")
        if not torch.isfinite(action).all():
            raise FloatingPointError("Nonfinite policy action")
        self.runtime.pending_action.copy_(action.detach())
        before = self.runtime.reward_calls
        self.runtime.failure_termination = None
        self.runtime.termination_reasons = None
        _ob, _r, terminated, truncated, _info = self.env.step(action)
        if self.runtime.reward_calls != before + 1:
            raise RuntimeError("state estimation paper reward was not called exactly once by Newton")
        if self.runtime.pre_reset_privileged is None:
            raise RuntimeError("Missing pre-reset privileged observation")
        done = terminated.bool() | truncated.bool()
        for name, mask in (self.runtime.termination_reasons or {}).items():
            count = mask.sum().detach()
            self.runtime.termination_counts[name] = self.runtime.termination_counts.get(name, 0) + count
        
        
        
        termination_weight = float(self.config["rewards"]["additions"].get("termination", 0.0))
        if termination_weight != 0.0:
            failed = terminated.bool().float()
            _r = _r + termination_reward(failed, termination_weight)
            b = self.runtime
            mean_failed = failed.mean().detach()
            weighted = mean_failed * termination_weight  
            if "termination" not in b.term_sums:
                b.term_sums["termination"] = mean_failed.clone()
                b.weighted_term_sums["termination"] = weighted.clone()
            else:
                b.term_sums["termination"] += mean_failed
                b.weighted_term_sums["termination"] += weighted
        
        
        prereset = self.runtime.pre_reset_privileged.detach().clone()
        self.runtime.clear(done)
        self.runtime.pending_action[done] = 0
        one, priv, _ = _sample(self.env.unwrapped, training=not self.evaluation)
        history = self.history.push(one, reset_mask=done)
        if not all(torch.isfinite(x).all() for x in (history, priv, _r)):
            raise FloatingPointError("Nonfinite Newton transition")
        return {"history": history, "privileged": priv, "pre_reset_privileged": prereset,
                "reward": _r.detach().clone(), "done": done.clone(),
                "timeout": (truncated.bool() & ~terminated.bool()).clone()}

    def reward_metrics(self):
        
        b = self.runtime
        if b.term_count == 0:
            return {}
        count = b.term_count
        result = {}
        for population in ('flat', 'rough'):
            samples = b.stand_stat_sums.get(population + '/samples')
            if samples is None:
                continue
            result[f'stand/{population}/samples'] = int(samples.item())
            if samples.item() == 0:
                continue
            for key, value in b.stand_stat_sums.items():
                if not key.startswith(population + '/') or key.endswith('/samples'):
                    continue
                mean = value / samples
                key = key.replace('velocity_mean_square', 'velocity_rms_rad_s').replace('position_mean_square', 'position_rms_rad') if 'mean_square' in key else key
                result['stand/' + key] = float(mean.sqrt().item() if 'rms_' in key else mean.item())
        from .rewards import tracking_metrics
        result.update(tracking_metrics(b.stand_stat_sums))
        b.stand_stat_sums.clear()
        for name, total in b.termination_counts.items():
            result[f"termination_counts/{name}"] = int(total.item())
        b.termination_counts.clear()
        for k in sorted(b.term_sums):
            result[f"reward_raw/{k}"] = float((b.term_sums[k] / count).item())
            result[f"reward_weighted/{k}"] = float((b.weighted_term_sums[k] / count).item())
        result["contacts/paper_undesired_overlap_per_step"] = float((b.contact_overlap_sum / count).item())
        b.contact_overlap_sum.zero_()
        b.term_sums.clear()
        b.weighted_term_sums.clear()
        b.term_count = 0
        samples = max(1, int(count * b.prev_action.shape[0]))
        result['stance/flat_fraction'] = float((b.stance_flat_steps / samples).item())
        result['stance/uneven_fraction'] = float((b.stance_rough_steps / samples).item())
        result['stance/unintended_steps_per_env_step'] = float((b.unintended_steps / samples).item())
        result['hip/rms_deviation_rad'] = float((b.hip_q_sq_sum / b.hip_sample_count.clamp_min(1)).sqrt().item())
        result['hip/rms_velocity_radps'] = float((b.hip_qd_sq_sum / b.hip_sample_count.clamp_min(1)).sqrt().item())
        b.stance_flat_steps.zero_(); b.stance_rough_steps.zero_()
        b.unintended_steps.zero_(); b.hip_q_sq_sum.zero_(); b.hip_qd_sq_sum.zero_()
        b.hip_sample_count.zero_()
        if hasattr(self, "env") and hasattr(self.env.unwrapped, "command_manager"):
            cmd_term = self.env.unwrapped.command_manager.get_term("base_velocity")
            if hasattr(cmd_term, "mode_ids"):
                frequency = torch.bincount(cmd_term.mode_ids, minlength=len(MODE_NAMES)).float()
                frequency /= max(1, cmd_term.mode_ids.numel())
                for i, name in enumerate(MODE_NAMES):
                    result[f"commands/{name}_fraction"] = float(frequency[i].item())
        
        if hasattr(self, "env") and hasattr(self.env.unwrapped, "command_manager"):
            command = self.env.unwrapped.command_manager.get_command("base_velocity")
            planar = command[:, :2].norm(dim=-1)
            result["commands/planar_speed_mean_m_s"] = float(planar.mean().item())
            result["commands/yaw_speed_mean_rad_s"] = float(command[:, 2].abs().mean().item())
            result["commands/near_stationary_fraction"] = float((planar <= .15).float().mean().item())
            
            modes = getattr(self.env.unwrapped.command_manager.get_term("base_velocity"), "mode_ids", None)
            if modes is not None:
                for label, values, selected in (
                    ("linear", planar, (modes >= 1) & (modes <= 4)),
                    ("yaw", command[:, 2].abs(), modes == 5),
                ):
                    band_key = "linear_speed_bands_m_s" if label == "linear" else "yaw_speed_bands_rad_s"
                    bands = self.config["commands"].get(band_key, {})
                    denom = selected.float().sum().clamp_min(1.)
                    for name, (lo, hi) in bands.items():
                        covered = selected & (values >= float(lo)) & (values <= float(hi))
                        result[f"commands/{label}_{name}_fraction"] = float((covered.float().sum() / denom).item())
        if hasattr(b, 'rear'):
            result.update(b.rear.metrics())
        return result

    def set_velocity_command(self, command):
        
        if not self.evaluation:
            raise RuntimeError("Direct velocity override is for evaluation only")
        term = self.env.unwrapped.command_manager.get_command("base_velocity")
        cmd = torch.as_tensor(command, device=self.device, dtype=term.dtype)
        if cmd.ndim == 1:
            cmd = cmd.unsqueeze(0)
        if tuple(cmd.shape) != (self.n, 3):
            raise ValueError(f"Expected ({self.n}, 3) velocity commands, got {tuple(cmd.shape)}")
        term.copy_(cmd)

    def curriculum_state_dict(self):
        return {"stage": "flat"}

    def load_curriculum_state_dict(self, state):
        if state != self.curriculum_state_dict():
            raise ValueError("Incompatible flat-stage curriculum in checkpoint")

    def curriculum_metrics(self):
        return {"curriculum/terrain_stage": 0.0}

    def close(self):
        try:
            self.env.close()
        finally:
            self.context.__exit__(None, None, None)


def _select_usd_body_suffix(root: str, bodies: list[str], link_name: str) -> str:
    
    candidates = [
        path for path in bodies if path.rsplit("/", 1)[-1] == link_name
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one USD rigid body named {link_name!r}, "
            f"found {candidates}; default prim={root!r}; "
            f"rigid-body paths={bodies}. The scanner path cannot be guessed."
        )
    match = candidates[0]
    if match != root and not match.startswith(root + "/"):
        raise RuntimeError(f"Unexpected USD root/body relationship: {root}, {match}")
    return match[len(root):]


def _robot_link_suffix_from_usd(usd_file: str, link_name: str) -> str:
    






    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(usd_file))
    if stage is None:
        raise RuntimeError(f"Cannot open Quadruped USD asset: {usd_file}")
    default = stage.GetDefaultPrim()
    if not default or not default.IsValid():
        raise RuntimeError(f"Quadruped USD has no default prim: {usd_file}")
    root = default.GetPath().pathString
    bodies = [
        prim.GetPath().pathString
        for prim in Usd.PrimRange(default)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    suffix = _select_usd_body_suffix(root, bodies, link_name)
    print(f"[NEWTON] Rigid base in source USD: {root + suffix}", flush=True)
    print(f"[NEWTON] Ray-caster attachment: {{ENV_REGEX_NS}}/Robot{suffix}", flush=True)
    return suffix


def _environment_config(user_config, hardware, num_envs, device, evaluation=False):
    from isaaclab.utils import replace
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.envs.mdp import JointPositionActionCfg
    
    
    try:
        from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
    except ImportError:
        from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
    from .robot import robot_config
    QUADRUPED_M2_CFG, QUADRUPED_HW2_USD = robot_config(user_config, evaluation=evaluation)
    base_suffix = _robot_link_suffix_from_usd(
        QUADRUPED_HW2_USD, hardware["root_body_name"]
    )
    cfg = LocomotionVelocityRoughEnvCfg()
    cfg.seed = int(user_config["seed"])
    
    
    
    
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    choices = cfg.sim.physics
    mjwarp = getattr(choices, "newton_mjwarp", None)
    if mjwarp is None:
        mjwarp = getattr(choices, "default", choices)
    if not isinstance(mjwarp, NewtonCfg):
        raise RuntimeError(f"Expected NewtonCfg, got {type(mjwarp).__name__}")
    if mjwarp.solver_cfg is not None and not isinstance(mjwarp.solver_cfg, MJWarpSolverCfg):
        raise RuntimeError(f"Expected MJWarp solver, got {type(mjwarp.solver_cfg).__name__}")
    
    mjwarp.solver_cfg = MJWarpSolverCfg(**user_config['simulation']['solver'])
    mjwarp.num_substeps = user_config['simulation']['num_substeps']
    mjwarp.use_cuda_graph = user_config['simulation']['use_cuda_graph']
    cfg.sim.physics = mjwarp
    cfg.sim.use_newton_actuators = False
    cfg.sim.renderer = NewtonWarpRendererCfg()  

    cfg.scene.num_envs = num_envs
    cfg.scene.robot = replace(QUADRUPED_M2_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    cfg.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot" + base_suffix
    cfg.scene.height_scanner.mesh_prim_paths = ["/World/ground"]
    
    cfg.scene.height_scanner.global_world_only = True
    
    
    from isaaclab_newton.sensors.ray_caster.newton_raycast_sensor import NewtonRaycastSensor
    import warp as wp
    from isaaclab.sensors.ray_caster.kernels import ALIGNMENT_YAW, update_ray_caster_kernel
    from .raycast_kernels import raise_world_ray_origins

    class GroundRaycastSensor(NewtonRaycastSensor):
        def _update_ray_infos(self, env_mask):
            self._update_newton_site_transforms(
                self._sensor_site_indices, self._newton_pose_w,
                self._newton_pos_w.warp, self._newton_quat_w.warp)
            starts = self.ray_starts.warp if hasattr(self.ray_starts, 'warp') else self._ray_starts_local
            directions = self.ray_directions.warp if hasattr(self.ray_directions, 'warp') else self._ray_directions_local
            quat = self._data.quat_w_world if hasattr(self._data, 'quat_w_world') else self._data.quat_w
            wp.launch(update_ray_caster_kernel, dim=(self._num_envs, self.num_rays),
                      inputs=[self._newton_pose_w, env_mask, self._offset_pos_wp,
                              self._offset_quat_wp, self.drift.warp, self.ray_cast_drift.warp,
                              starts, directions, int(ALIGNMENT_YAW)],
                      outputs=[self._data.pos_w.warp, quat.warp,
                               self._ray_starts_w, self._ray_directions_w], device=self._device)
            
            
            wp.launch(raise_world_ray_origins,
                      dim=(self._num_envs, self.num_rays),
                      inputs=[self._ray_starts_w, env_mask, 2.0], device=self._device)

    cfg.scene.height_scanner.class_type = GroundRaycastSensor
    cfg.scene.height_scanner.offset.pos = (0.0, 0.0, 0.0)
    cfg.scene.height_scanner.max_distance = 100.0
    
    
    cfg.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/.*"
    
    
    cfg.scene.contact_forces.filter_shape_prim_expr = [cfg.scene.terrain.prim_path + "/.*"]
    if user_config["terrain"]["mode"] == "curriculum":
        from isaaclab.managers import CurriculumTermCfg as CurrTerm
        from .terrain_stage import configure_generated_terrain, performance_gated_terrain_levels
        settings = configure_generated_terrain(cfg, user_config)
        cfg.curriculum.terrain_levels = CurrTerm(
            func=performance_gated_terrain_levels,
            params={
                "promote_tracking": settings["promote"],
                "demote_tracking": settings["demote"],
                "promote_progress_fraction": settings["progress_up"],
                "demote_progress_fraction": settings["progress_down"],
                "minimum_commanded_distance_m": settings["min_expected"],
            },
        )
    else:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
        cfg.scene.terrain.max_init_terrain_level = None
        cfg.curriculum.terrain_levels = None
    cfg.decimation = int(user_config["control"]["decimation"])
    cfg.episode_length_s = float(user_config["control"]["episode_seconds"])
    cfg.sim.dt = float(user_config["control"]["physics_dt_s"])
    cfg.sim.device = str(device)
    cfg.actions.joint_pos = JointPositionActionCfg(
        asset_name="robot", joint_names=list(hardware["joint_order"]),
        scale=float(hardware["action_scale"]), use_default_offset=True,
    )
    
    for k in ("physics_material", "add_base_mass", "base_com", "base_external_force_torque",
              "reset_robot_joints", "push_robot"):
        if hasattr(cfg.events, k):
            setattr(cfg.events, k, None)
    dr = user_config.get('domain_randomization', {})
    if (not evaluation and user_config['terrain']['mode'] == 'curriculum' and dr.get('enabled', False)):
        _configure_domain_randomization(cfg, dr, hardware)
    settings = user_config['simulation']
    cfg.events.reset_base.params['pose_range'] = settings['reset_pose_range']
    cfg.events.reset_base.params['velocity_range'] = settings['reset_velocity_range']
    cfg.terminations.base_contact.params['threshold'] = settings['base_contact_threshold_N']
    
    from .newton_commands import QuadrupedMixedVelocityCommandCfg
    c = cfg.commands.base_velocity
    commands = user_config["commands"]
    probabilities = commands.get("mode_weights", DEFAULT_MODE_WEIGHTS)
    min_linear = float(commands.get("minimum_linear_speed_m_s", 0.15))
    min_yaw = float(commands.get("minimum_yaw_speed_rad_s", 0.15))
    ranges = {
        "lin_x": commands["lin_x"], "lin_y": commands["lin_y"],
        "yaw": commands["yaw"],
    }
    validate_mixed_commands(probabilities, ranges, min_linear, min_yaw)
    speed_weights = commands.get("speed_band_weights", DEFAULT_SPEED_BAND_WEIGHTS)
    linear_bands = commands.get("linear_speed_bands_m_s", DEFAULT_LINEAR_BANDS)
    yaw_bands = commands.get("yaw_speed_bands_rad_s", DEFAULT_YAW_BANDS)
    validate_speed_bands(speed_weights, linear_bands, yaw_bands, ranges, min_linear, min_yaw)
    c.ranges.lin_vel_x = tuple(ranges["lin_x"])
    c.ranges.lin_vel_y = tuple(ranges["lin_y"])
    c.ranges.ang_vel_z = tuple(ranges["yaw"])
    c.ranges.heading = None
    time_range = tuple(float(v) for v in commands.get("resample_time_range_s", (5.0, 10.0)))
    if len(time_range) != 2 or not (0 < time_range[0] <= time_range[1]):
        raise ValueError("commands.resample_time_range_s must have 0 < low <= high")
    hard_columns, hard_cap = (), 0.0
    if commands.get('terrain_dependent', False) and user_config['terrain']['mode'] == 'curriculum':
        hard_columns = _family_columns(user_config['terrain'], commands['hard_terrain_families'])
        hard_cap = float(commands['hard_terrain_max_linear_m_s'])
        print(f'[COMMANDS] planar speed capped at {hard_cap} m/s on columns {hard_columns}', flush=True)
    cfg.commands.base_velocity = QuadrupedMixedVelocityCommandCfg(
        asset_name=c.asset_name, ranges=c.ranges,
        heading_command=False, rel_heading_envs=0.0,
        rel_standing_envs=0.0,
        resampling_time_range=(1.0e8, 1.0e8) if evaluation else time_range,
        mode_weights=dict(probabilities), min_linear_m_s=min_linear,
        min_yaw_rad_s=min_yaw,
        speed_band_weights=dict(speed_weights),
        linear_speed_bands_m_s=dict(linear_bands),
        yaw_speed_bands_rad_s=dict(yaw_bands),
        debug_vis=False,
        hard_terrain_columns=tuple(hard_columns),
        hard_terrain_max_linear_m_s=hard_cap,
    )
    from isaaclab.managers import TerminationTermCfg as DoneTerm
    if settings.get('base_contact_terrain_only', False):
        
        
        cfg.terminations.base_contact = DoneTerm(func=_terrain_base_contact, params={
            'threshold_n': float(settings['base_contact_threshold_N']),
            'body_name': hardware['root_body_name']})
    else:
        cfg.terminations.base_contact.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names="base_link")
    cfg.terminations.invalid_ground = (DoneTerm(func=_invalid_ground, time_out=False)
        if user_config['simulation']['invalid_ground_termination'] else None)
    if evaluation:
        
        
        playback = user_config.get('playback', {})
        if not playback.get('reset_on_timeout', True):
            cfg.terminations.time_out = None
        if not playback.get('reset_on_fall', True):
            cfg.terminations.base_contact = None
            cfg.terminations.invalid_ground = None
        print(f'[PLAYBACK] reset_on_fall={playback.get("reset_on_fall", True)} '
              f'reset_on_timeout={playback.get("reset_on_timeout", True)}', flush=True)
    from isaaclab.managers import RewardTermCfg as RewTerm
    from isaaclab.utils import configclass
    @configclass
    class LocomotionRewardsCfg:
        paper = RewTerm(func=_paper_reward_term, weight=1.0)
    cfg.rewards = LocomotionRewardsCfg()
    return cfg




def _configure_domain_randomization(cfg, dr, hardware):
    





    from isaaclab.envs import mdp
    from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
    from .quadruped_custom_dr import QuadrupedBodyPropertiesDR, QuadrupedJointArmatureDR
    if not dr.get('enabled', False):
        return
    e = cfg.events
    base = hardware['root_body_name']
    rng = lambda key: tuple(float(x) for x in dr[key])
    
    
    e.physics_material = EventTerm(func=mdp.randomize_rigid_body_material, mode='reset', params={
        'asset_cfg': SceneEntityCfg('robot', body_names='.*_foot'),
        'static_friction_range': rng('friction_range'),
        'dynamic_friction_range': rng('friction_range'),
        'restitution_range': rng('restitution_range'),
        'num_buckets': 64})
    if dr.get('terrain_friction') is not None:
        
        
        terrain = getattr(cfg.scene, 'terrain', None)
        material = getattr(terrain, 'physics_material', None) if terrain is not None else None
        if material is None:
            raise RuntimeError('domain_randomization.terrain_friction is set but the terrain has no physics_material')
        material.static_friction = float(dr['terrain_friction'])
        material.dynamic_friction = float(dr['terrain_friction'])
        if hasattr(material, 'restitution'):
            material.restitution = 0.0
        print(f"[DR] terrain friction {float(dr['terrain_friction'])} (feet sample {dr['friction_range']})", flush=True)
    e.add_base_mass = None
    e.base_com = None
    e.quadruped_body_properties = EventTerm(func=QuadrupedBodyPropertiesDR, mode='reset', params={
        'base_name': base,
        'base_mass_scale': rng('base_mass_scale'),
        'link_mass_scale': rng('individual_link_mass_scale'),
        'base_com_m': {a: rng_of for a, rng_of in dr['base_com_m'].items()},
        'link_com_m': {a: rng_of for a, rng_of in dr['individual_link_com_m'].items()},
        'payload_mass_offset_kg': rng('payload_mass_offset_kg'),
    })
    e.reset_robot_joints = EventTerm(func=mdp.reset_joints_by_scale, mode='reset', params={
        'position_range': rng('joint_reset_scale'), 'velocity_range': (0., 0.)})
    
    armature = [float(v) for v in dr.get('joint_armature_scale', (1.0, 1.0))]
    if armature != [1.0, 1.0]:
        e.quadruped_joint_armature = EventTerm(func=QuadrupedJointArmatureDR, mode='reset',
                                               params={'scale_range': tuple(armature)})
    
    push = float(dr.get('push_velocity_m_s', 0.0))
    e.push_robot = None
    if push > 0:
        e.push_robot = EventTerm(func=mdp.push_by_setting_velocity, mode='interval',
                                 interval_range_s=tuple(float(v) for v in dr['push_interval_s']),
                                 params={'velocity_range': {'x': (-push, push), 'y': (-push, push)}})
    e.base_external_force_torque = None
    xf = dr['external_force']
    if xf.get('enabled', False):
        params = {'force_range_n': [tuple(float(v) for v in xf[a]) for a in ('x', 'y', 'z')],
                  'zero_probability': float(xf['zero_probability']), 'body_name': base}
        e.external_force_reset = EventTerm(func=_sample_external_force, mode='reset', params=params)
        e.external_force_interval = EventTerm(func=_sample_external_force, mode='interval',
                                         interval_range_s=tuple(float(v) for v in xf['resample_interval_s']),
                                         params=params)
    print('[DR] profile ' + str(dr.get('profile')) + ': foot friction=' + str(dr['friction_range']) +
          ', restitution=' + str(dr['restitution_range']) + ', base mass x' + str(dr['base_mass_scale']) +
          ', payload ' + str(dr['payload_mass_offset_kg']) + ' kg, base CoM ' + str(dr['base_com_m']) +
          ', base force ' + str({k: xf[k] for k in ('x', 'y', 'z')}) + ' p0=' + str(xf['zero_probability']) +
          ', kp x' + str(dr['kp_scale']) + ' kd x' + str(dr['kd_scale']) +
          ', strength x' + str(dr['motor_strength_scale']) +
          ', joint damping x' + str(dr.get('joint_damping_scale')) +
          ', joint friction x' + str(dr.get('joint_friction_scale')) +
          ', observation bias ' + str(dr.get('observation_bias')) +
          ', joint armature x' + str(dr.get('joint_armature_scale', [1.0, 1.0])) +
          ', pushes +-' + str(push) + ' m/s every ' + str(dr.get('push_interval_s')) + ' s' +
          ', delay ' + str(dr.get('episode_delay_probability', 0.0)) + ' fixed ' +
          str(dr.get('episode_delay_physics_steps')) + ' / else 0..3 per policy step (physics steps)', flush=True)



def _sample_external_force(env, env_ids, force_range_n, zero_probability, body_name):
    

    device = torch.device(env.device)
    n = env.num_envs
    if getattr(env, '_external_force_b', None) is None:
        env._external_force_b = torch.zeros(n, 3, device=device)
    ids = (torch.arange(n, device=device) if env_ids is None or isinstance(env_ids, slice)
           else torch.as_tensor(env_ids, device=device, dtype=torch.long))
    if ids.numel() == 0:
        return
    lo = torch.tensor([r[0] for r in force_range_n], device=device)
    hi = torch.tensor([r[1] for r in force_range_n], device=device)
    f = lo + (hi - lo) * torch.rand(ids.numel(), 3, device=device)
    f = torch.where(torch.rand(ids.numel(), 1, device=device) < zero_probability,
                    torch.zeros_like(f), f)
    env._external_force_b[ids] = f
    robot = env.scene['robot']
    body_ids, names = robot.find_bodies(body_name)
    if len(body_ids) != 1:
        raise RuntimeError(f'External force needs exactly one {body_name}, found {names}')
    forces = f[:, None, :].contiguous()
    torques = torch.zeros_like(forces)
    composer = getattr(robot, 'permanent_wrench_composer', None)
    if composer is not None:
        composer.set_forces_and_torques(forces=forces, torques=torques, body_ids=body_ids, env_ids=ids)
    elif hasattr(robot, 'set_external_force_and_torque'):
        robot.set_external_force_and_torque(forces, torques, body_ids=body_ids, env_ids=ids)
    else:
        raise RuntimeError('No persistent external-wrench API on this Isaac Lab build')


def _terrain_base_contact(env, threshold_n, body_name='base_link'):
    sensor = env.scene['contact_forces']
    device = torch.device(env.device)
    idx = list(sensor.body_names).index(body_name)
    history = getattr(sensor.data, 'force_matrix_w_history', None)
    if history is not None:
        h = _as_torch(history, 'force_matrix_w_history', device)
        if h.ndim == 5:  
            return h[:, :, idx].sum(dim=2).norm(dim=-1).amax(dim=1) > threshold_n
    return terrain_contact_forces(sensor, device)[:, idx].norm(dim=-1) > threshold_n


def _family_columns(terrain, families):
    
    names = list(terrain['catalog'])
    unknown = set(families) - set(names)
    if unknown:
        raise ValueError(f'Unknown hard_terrain_families: {sorted(unknown)}')
    bounds, total = [], 0.0
    for spec in terrain['catalog'].values():
        total += float(spec['proportion'])
        bounds.append(total)
    cols = int(terrain['columns'])
    out = [c for c in range(cols)
           if names[next(i for i, b in enumerate(bounds) if c / cols + .001 < b)] in families]
    if not out:
        raise ValueError('hard_terrain_families matched no generator column')
    return out


def _center_visible_indices(num_envs: int, count: int) -> list[int]:
    





    import math
    if not 1 <= count <= num_envs:
        raise ValueError("visible env count must be in [1, num_envs]")
    rows = math.ceil(num_envs / max(1, int(math.sqrt(num_envs))))
    cols = math.ceil(num_envs / rows)
    view_rows = max(1, int(math.sqrt(count)))
    view_cols = math.ceil(count / view_rows)
    start_row = max(0, (rows - view_rows) // 2)
    start_col = max(0, (cols - view_cols) // 2)
    selected = [r * cols + c
                for r in range(start_row, start_row + view_rows)
                for c in range(start_col, start_col + view_cols)
                if r * cols + c < num_envs]
    if len(selected) < count:
        raise ValueError(f"Could not select {count} central envs from grid")
    return selected[:count]

def create_env(*, config, hardware, num_envs, device, physics, visualizer=None, evaluation=False, max_visible_envs=None, playback_sand=False, playback_flat=False):
    if physics != "newton_mjwarp":
        raise ValueError("Only Newton MJWarp is supported")
    if config["terrain"]["mode"] not in ("flat", "curriculum"):
        raise RuntimeError("Supported terrain modes are flat and curriculum")
    import gymnasium as gym
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.utils import validate
    cfg = _environment_config(config, hardware, num_envs, device, evaluation=evaluation)
    if playback_sand:
        if not evaluation:
            raise ValueError("Sand override is playback-only")
        from isaaclab.sim import PreviewSurfaceCfg
        from .viewer import SAND_RGB
        cfg.scene.terrain.visual_material = PreviewSurfaceCfg(diffuse_color=SAND_RGB, roughness=1., metallic=0.)
    
    
    
    if visualizer == 'newton_gl' and max_visible_envs is not None:
        from isaaclab_visualizers.newton import NewtonGLVisualizerCfg
        visible = _center_visible_indices(num_envs, max_visible_envs)
        cfg.sim.default_visualizer_cfg = NewtonGLVisualizerCfg(
            max_visible_envs=len(visible), visible_env_indices=visible,
            randomly_sample_visible_envs=False,
            eye=(12.0, -12.0, 9.0), lookat=(0.0, 0.0, 0.1),
            window_width=1280, window_height=800,
            update_frequency=5, enable_live_plots=False,
        )
        print(f'[NEWTON VIEWER] {len(visible)} visible of {num_envs} trained; '
              f'env ids={visible}', flush=True)
    elif visualizer not in (None, 'newton_gl'):
        raise ValueError(f'Unsupported viewer: {visualizer!r}')
    if playback_flat and visualizer == 'newton_gl':
        from isaaclab_visualizers.newton import NewtonGLVisualizerCfg
        cfg.sim.default_visualizer_cfg = NewtonGLVisualizerCfg(
            max_visible_envs=1, visible_env_indices=[0],
            randomly_sample_visible_envs=False, eye=(12., -12., 9.), lookat=(0., 0., .1))
    selected = getattr(cfg.sim.physics, "default", cfg.sim.physics)
    if "newton" not in type(selected).__module__.lower():
        raise RuntimeError(f"Refusing non-Newton backend {type(selected)}")
    validate(cfg)
    parser = argparse.ArgumentParser(add_help=False)
    add_launcher_args(parser)
    args = parser.parse_args([])
    args.device = cfg.sim.device
    args.visualizer = [] if visualizer is None else [visualizer]
    if max_visible_envs is not None and hasattr(args, "max_visible_envs"):
        args.max_visible_envs = int(max_visible_envs)
    context = launch_simulation(cfg, args)
    context.__enter__()
    try:
        task = ("Quadruped-StateEstimationEncoders-Terrain-Newton-v0" if config["terrain"]["mode"] == "curriculum"
                else "Quadruped-StateEstimationEncoders-Flat-Newton-v0")
        if task not in gym.registry:
            gym.register(id=task, entry_point="isaaclab.envs:ManagerBasedRLEnv",
                         disable_env_checker=True)
        env = gym.make(task, cfg=cfg)
        if config["terrain"]["mode"] == "curriculum":
            from .terrain_stage import NewtonTerrainAdapter
            result = NewtonTerrainAdapter(env, context, config, hardware, num_envs, torch.device(device))
        else:
            result = NewtonFlatAdapter(env, context, config, hardware, num_envs, torch.device(device))
        result.evaluation = bool(evaluation)
        return result
    except Exception:
        context.__exit__(*sys.exc_info())
        raise
