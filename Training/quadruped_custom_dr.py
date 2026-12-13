





from __future__ import annotations

import re
import torch

try:
    from isaaclab.managers import ManagerTermBase
except ImportError:
    
    class ManagerTermBase:
        def __init__(self, cfg, env):
            self.cfg, self.env = cfg, env


_LEG_LINK = re.compile(r'^(BL|BR|FL|FR)_(?:hip|thigh|calf|foot)$')


def _as_torch(x):
    if isinstance(x, torch.Tensor):
        return x
    if hasattr(x, 'torch'):
        return x.torch
    try:
        import warp as wp
        return wp.to_torch(x)
    except (ImportError, TypeError):
        raise TypeError(f'Cannot convert physics property array {type(x).__name__} to torch')


def _ids(env_ids, n, device):
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(n, device=device, dtype=torch.long)
    return torch.as_tensor(env_ids, device=device, dtype=torch.long).reshape(-1)


def _uniform(shape, bounds, device, dtype):
    low, high = map(float, bounds)
    if high < low:
        raise ValueError(f'Invalid uniform bounds: {bounds!r}')
    return low + (high - low) * torch.rand(shape, device=device, dtype=dtype)


class QuadrupedBodyPropertiesDR(ManagerTermBase):
    









    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._nominal_mass = None
        self._nominal_com = None
        self._base_idx = None
        self._link_ids = None
        self.calls = 0

    def _capture_nominal(self, env, base_name):
        robot = env.scene['robot']
        
        
        if not (hasattr(robot, 'set_masses_index') and hasattr(robot, 'set_coms_index')):
            raise RuntimeError('Current articulation lacks indexed mass/CoM setters')
        if not (hasattr(robot.data, 'body_mass') and hasattr(robot.data, 'body_com_pos_b')):
            raise RuntimeError('Current articulation lacks ordered mass/local-CoM data')
        masses = _as_torch(robot.data.body_mass).detach().clone()
        coms = _as_torch(robot.data.body_com_pos_b).detach().clone()
        names = list(robot.body_names)
        if masses.ndim != 2 or masses.shape != (env.num_envs, len(names)):
            raise RuntimeError(f'Unexpected mass property shape {tuple(masses.shape)} for {names}')
        if coms.ndim != 3 or coms.shape[:2] != masses.shape or coms.shape[-1] not in (3, 7):
            raise RuntimeError(f'Unexpected link-frame CoM shape: {tuple(coms.shape)}')
        if names.count(base_name) != 1:
            raise RuntimeError(f'Exactly one {base_name} is required, got {names}')
        base_idx = names.index(base_name)
        leg_ids = [i for i, name in enumerate(names)
                   if i != base_idx and _LEG_LINK.fullmatch(name) and bool((masses[:,i] > 1e-8).all())]
        other_mass_bearing = [name for i,name in enumerate(names)
                              if i != base_idx and bool((masses[:,i] > 1e-8).all()) and i not in leg_ids]
        if other_mass_bearing:
            raise RuntimeError('Unclassified mass-bearing non-base links: ' + str(other_mass_bearing))
        if not leg_ids:
            raise RuntimeError('No non-base mass-bearing Quadruped leg links found')
        if not torch.isfinite(masses).all() or not torch.isfinite(coms).all():
            raise FloatingPointError('Nonfinite original physics properties')
        self._nominal_mass, self._nominal_com = masses, coms
        self._base_idx, self._link_ids = base_idx, leg_ids
        print(f'[DR13] cached ORIGINAL properties: {len(names)} bodies, {len(leg_ids)} leg links, '
              f'base={base_name} (body {base_idx}); com_width={coms.shape[-1]}', flush=True)

    def __call__(self, env, env_ids, base_name,
                 base_mass_scale, link_mass_scale, base_com_m,
                 link_com_m, payload_mass_offset_kg):
        robot = env.scene['robot']
        if self._nominal_mass is None:
            self._capture_nominal(env, base_name)
        ref_mass = self._nominal_mass
        ref_com = self._nominal_com
        ids = _ids(env_ids, env.num_envs, ref_mass.device)
        if ids.numel() == 0:
            return
        m = ref_mass[ids].clone()
        c = ref_com[ids].clone()
        base = self._base_idx
        leg = self._link_ids
        n, dt = len(ids), m.dtype
        m[:, base] = (ref_mass[ids, base] * _uniform((n,), base_mass_scale, m.device, dt)
                      + _uniform((n,), payload_mass_offset_kg, m.device, dt))
        if (m[:, base] <= 0).any():
            raise RuntimeError('Payload/mass scaling sampled a non-positive base mass')
        m[:, leg] = ref_mass[ids][:, leg] * _uniform((n, len(leg)), link_mass_scale, m.device, dt)
        for col, axis in enumerate(('x', 'y', 'z')):
            c[:, base, col] = ref_com[ids, base, col] + _uniform((n,), base_com_m[axis], c.device, c.dtype)
            c[:, leg, col] = ref_com[ids][:, leg, col] + _uniform((n,len(leg)), link_com_m[axis], c.device, c.dtype)
        
        
        all_body_ids = list(range(m.shape[1]))
        robot.set_masses_index(masses=m.contiguous(), body_ids=all_body_ids, env_ids=ids)
        robot.set_coms_index(coms=c.contiguous(), body_ids=all_body_ids, env_ids=ids)
        new_m = _as_torch(robot.data.body_mass)[ids]
        new_c = _as_torch(robot.data.body_com_pos_b)[ids]
        if not torch.allclose(new_m, m, rtol=1e-5, atol=1e-5):
            raise RuntimeError('Newton mass readback differs from sampled masses')
        if not torch.allclose(new_c[..., :3], c[..., :3], rtol=1e-5, atol=1e-5):
            raise RuntimeError('Newton CoM readback differs from sampled local CoMs')
        self.calls += 1
        if self.calls <= 2:
            print(f'[DR13] MASS_COM_READBACK_OK reset_call={self.calls} envs={len(ids)} '
                  'NOTE: backend mass-matrix effect still requires independent validation', flush=True)


class QuadrupedJointArmatureDR(ManagerTermBase):
    





    WRITERS = ('write_joint_armature_to_sim_index', 'set_joint_armature_index', 'write_joint_armature_to_sim')

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._nominal = None
        self._writer = None
        self.calls = 0

    def _capture(self, env):
        robot = env.scene['robot']
        data = getattr(robot.data, 'joint_armature', None)
        if data is None:
            raise RuntimeError('robot.data.joint_armature is not available on this Isaac Lab build: '
                               'set domain_randomization.joint_armature_scale: [1.0, 1.0]')
        self._writer = next((w for w in self.WRITERS if hasattr(robot, w)), None)
        if self._writer is None:
            raise RuntimeError('No joint armature writer (' + ', '.join(self.WRITERS) + ') on this '
                               'Isaac Lab build: set domain_randomization.joint_armature_scale: [1.0, 1.0]')
        arm = _as_torch(data).detach().clone()
        if arm.ndim != 2 or arm.shape[0] != env.num_envs or not torch.isfinite(arm).all() or (arm < 0).any():
            raise RuntimeError(f'Unexpected joint armature data {tuple(arm.shape)}')
        self._nominal = arm
        print(f'[DR] joint armature: writer={self._writer}, nominal per joint '
              f'{[round(v, 4) for v in arm[0].tolist()]}', flush=True)

    def __call__(self, env, env_ids, scale_range):
        robot = env.scene['robot']
        if self._nominal is None:
            self._capture(env)
        ids = _ids(env_ids, env.num_envs, self._nominal.device)
        if ids.numel() == 0:
            return
        joints = self._nominal.shape[1]
        armature = (self._nominal[ids] * _uniform((len(ids), joints), scale_range, self._nominal.device,
                                                  self._nominal.dtype)).contiguous()
        writer = getattr(robot, self._writer)
        joint_ids = list(range(joints))
        try:
            writer(armature=armature, joint_ids=joint_ids, env_ids=ids)
        except TypeError:
            writer(armature, joint_ids=joint_ids, env_ids=ids)
        readback = _as_torch(robot.data.joint_armature)[ids]
        if not torch.allclose(readback, armature, rtol=1e-5, atol=1e-6):
            raise RuntimeError('Joint armature readback differs from the sampled values')
        self.calls += 1
        if self.calls <= 2:
            print(f'[DR] ARMATURE_READBACK_OK reset_call={self.calls} envs={len(ids)} x{tuple(scale_range)}', flush=True)
