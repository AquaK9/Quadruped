
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import torch

FORMAT = "quadruped_state_estimation_encoders_own_v1"
LEGACY_FORMAT = "grallator_himloco_own_v1"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "model_008900.pt"


def verify_playback_architecture(checkpoint, model):
    
    obs = checkpoint['config']['observation']
    if any(obs.get(k) != v for k,v in [('one_step',45),('history_steps',6),('critic',238)]):
        raise ValueError('Incompatible checkpoint observation requirements: expected 45/6/238')
    expected, actual = model.state_dict(), checkpoint['model']
    if expected.keys() != actual.keys() or any(expected[k].shape != actual[k].shape for k in expected):
        raise ValueError('Incompatible checkpoint state estimation network architecture')
    print('POLICY_INTERFACE_COMPATIBLE policy_obs=45 history=270 actions=12 critic=238', flush=True)


PHYSICAL_KEYS = ('root_body_name','joint_order','stand_q','crouch_q','kp','kd','torque_limit',
                 'joint_lower','joint_upper','spawn_height_m','action_scale')

def hardware_fingerprint(h):
    canonical=json.dumps({k:h[k] for k in PHYSICAL_KEYS},sort_keys=True,separators=(',',':'))
    return hashlib.sha256(canonical.encode()).hexdigest()


def verify_hardware(checkpoint, hardware):
    if checkpoint['joint_order'] != hardware['joint_order']:
        raise ValueError('Checkpoint joint order mismatch')
    if checkpoint['hardware_sha256'] == hardware_fingerprint(hardware):
        return
    
    
    baseline=json.loads(Path(__file__).with_name('verification').joinpath('hardware_baseline.json').read_text())
    if checkpoint['hardware_sha256'] not in baseline['legacy_fingerprints'] or any(
            hardware[k] != baseline[k] for k in PHYSICAL_KEYS):
        raise ValueError('Checkpoint hardware mismatch')


def save_checkpoint(path, model, trainer, config, hardware, iteration, curricula=None, num_envs=None):
    path=Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Never overwrite an existing checkpoint: {path}")
    data={"format":FORMAT, "date_utc":datetime.now(timezone.utc).isoformat(),
          "iteration":int(iteration),"num_envs":int(num_envs or config["algorithm"]["num_envs"]),"model":model.state_dict(),"trainer":trainer.state_dict(),
          "config":config,"hardware_sha256":hardware_fingerprint(hardware),
          "joint_order":hardware["joint_order"],"curricula":curricula or {},
          "torch_rng":torch.random.get_rng_state(),
          "cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    temp=path.with_name('.'+path.name+'.unfinished')
    if temp.exists():
        raise FileExistsError(f"Leftover unfinished save must be inspected: {temp}")
    try:
        torch.save(data,temp)
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()
    return path


def read_checkpoint(path, *, map_location="cpu"):
    ckpt=torch.load(Path(path).expanduser(),map_location=map_location,weights_only=True)
    if not isinstance(ckpt,dict) or ckpt.get("format") not in (FORMAT, LEGACY_FORMAT):
        raise ValueError(f"Unsupported checkpoint format. This player accepts {FORMAT}; external rsl_rl checkpoints need an explicit converter/adapter")
    return ckpt
