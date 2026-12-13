
from pathlib import Path
import math
import yaml

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = Path(__file__).with_name('params.yaml')

def load_config(path=DEFAULT_CONFIG):
    with Path(path).open() as stream:
        data = yaml.safe_load(stream)
    rewards_path = Path(path).with_name('rewards.yaml')
    if not rewards_path.is_file():
        rewards_path = ROOT / 'rewards.yaml'
    with rewards_path.open() as stream:
        data['rewards'] = yaml.safe_load(stream)
    r = data['rewards']
    allowed = {'termination', 'foot_slip', 'feet_air_time', 'undesired_contact', 'stand_still', 'rear_swing',
               'joint_limit', 'hip_deviation', 'feet_impact', 'feet_stumble', 'gait_symmetry'}
    unexpected = {k for k,v in r['additions'].items() if v and k not in allowed}
    if unexpected or r.get('formulation', 'state_estimation') != 'state_estimation':
        raise ValueError(f'Unsupported 4800 reward selection: {unexpected}')
    if any(not math.isfinite(float(v)) for v in {**r['scales'], **r['additions']}.values()):
        raise ValueError('Reward weights must be finite')
    return data


def hardware_from_config(config):
    h = {k: config["robot"][k] for k in ("schema", "mjcf", "root_body_name", "joint_order", "stand_q", "crouch_q", "kp", "kd", "torque_limit", "joint_lower", "joint_upper", "spawn_height_m", "action_scale", "verified")}
    return h
