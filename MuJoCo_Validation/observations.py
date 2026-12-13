




import torch

ONE_STEP = 45
HISTORY_STEPS = 6
POLICY_OBS = ONE_STEP * HISTORY_STEPS
PRIV_OBS = ONE_STEP + 3 + 3 + 187


def as_torch(x, like):
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x, device=like.device, dtype=like.dtype)


def one_step_observation(cmd, ang_b, projected_g, joint_pos, joint_vel,
                         stand_q, prev_action, *, training=False, noise=True, generator=None, config=None):
    
    if cmd.shape[-1] != 3 or ang_b.shape[-1] != 3 or projected_g.shape[-1] != 3:
        raise ValueError("Commands, IMU angular velocity, gravity must each have 3 components")
    if joint_pos.shape[-1] != 12 or joint_vel.shape[-1] != 12 or prev_action.shape[-1] != 12:
        raise ValueError("Each joint/action component must contain 12 values")
    from .config import load_config
    c = (config or load_config())["observation"]
    stand = as_torch(stand_q, joint_pos)
    x = torch.cat([cmd * as_torch(c['commands_scale'], cmd),
                   ang_b * c['angular_velocity_scale'], projected_g,
                   (joint_pos - stand) * c['joint_position_scale'], joint_vel * c['joint_velocity_scale'], prev_action], dim=-1)
    if x.shape[-1] != ONE_STEP:
        raise AssertionError(f"Expected 45-D one-step obs, got {x.shape[-1]}")
    if training and noise:
        amplitudes = as_torch([c['noise']['command']]*3 + [c['noise']['angular_velocity']]*3 + [c['noise']['gravity']]*3 +
                              [c['noise']['joint_position']]*12 + [c['noise']['joint_velocity']]*12 + [c['noise']['action']]*12, x)
        rand = torch.rand(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        x = x + (2.0*rand - 1.0)*amplitudes
    return torch.clamp(x, -c['clip'], c['clip'])


class NewestFirstHistory:
    def __init__(self, n_envs: int, device="cpu", dtype=torch.float32):
        self.history = torch.zeros((n_envs, POLICY_OBS), device=device, dtype=dtype)

    def push(self, current_45, reset_mask=None):
        if current_45.shape != self.history[:, :ONE_STEP].shape:
            raise ValueError(f"history push shape {current_45.shape} expected {self.history[:, :ONE_STEP].shape}")
        if reset_mask is not None:
            self.history[reset_mask] = 0
        
        self.history[:, ONE_STEP:] = self.history[:, :-ONE_STEP].clone()
        self.history[:, :ONE_STEP] = current_45
        return self.history.clone()

    def clear(self, reset_mask):
        self.history[reset_mask] = 0


def privileged_observation(step_45, lin_vel_b, force_body, sampled_terrain_heights,
                           config=None, training=False):
    
    from .config import load_config
    c = (config or load_config())['observation']
    heights = sampled_terrain_heights * c['height_scale']
    if training and c['noise']['enabled']:
        amplitude = float(c['noise']['privileged_height'])
        heights = heights + (2.0 * torch.rand_like(heights) - 1.0) * amplitude
    out = torch.cat((step_45, lin_vel_b * c['linear_velocity_scale'], force_body, heights), dim=-1)
    if out.shape[-1] != PRIV_OBS:
        raise ValueError(f"Expected {PRIV_OBS} critic dims, got {out.shape[-1]}")
    return out

