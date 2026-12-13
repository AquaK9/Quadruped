
import argparse
import torch
from .config import ROOT, load_config
from .checkpoints import DEFAULT_CHECKPOINT, read_checkpoint, verify_hardware
from .network import StateEstimationEncoderActorCritic
from .environment import create_env, _sample, _height_scans


def inject_command(env, command):
    env.set_velocity_command(torch.tensor([command]*env.n, device=env.device))
    
    env.history.history[:, :3] = torch.tensor(command, device=env.device) * torch.tensor([2.,2.,.25], device=env.device)


def playback_config(checkpoint, args):
    
    return load_config()


def argument_parser():
    p = argparse.ArgumentParser(description="Play the state estimation policy in Newton.")
    p.add_argument('--reset-on-fall', action=argparse.BooleanOptionalAction, default=True, help='Reset on training base-contact and invalid-ground terminations (default: enabled; disable for diagnostics)')
    p.add_argument('--reset-on-timeout', action=argparse.BooleanOptionalAction, default=True, help='Reset on the training episode timeout (default: enabled; disable for diagnostics)')
    default_ckpt = load_config()['checkpoint']['original'] or DEFAULT_CHECKPOINT
    p.add_argument('--allow-quadruped-pace-dr-transfer', action='store_true',
                   help='Guarded transfer for original PACE nominal values and selected Quadruped DR')
    p.add_argument('--checkpoint', default=default_ckpt, required=default_ckpt is None)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--viz', choices=['newton_gl', 'none'], default='newton_gl')
    p.add_argument('--steps', type=int, default=100000)
    p.add_argument('--terrain', choices=['rough', 'flat', 'pyramid'], default='rough')
    p.add_argument('--num-envs', type=int, default=5)
    p.add_argument('--command', nargs=3, type=float, default=[0., 0., 0.], help='Headless validation command')
    p.add_argument('--zero-action', action='store_true',
                   help='Ignore the policy and hold stand_q (zero actions); print the base height the '
                        'rewards measure. Use with --terrain flat --viz none --steps 150.')
    return p


def main():
    p = argument_parser()
    a = p.parse_args()
    if a.steps < 1: p.error('--steps must be positive')
    if a.num_envs < 1: p.error('--num-envs must be positive')
    from pathlib import Path
    path = Path(a.checkpoint).expanduser()
    if not path.exists(): path = ROOT / path
    c = read_checkpoint(path)
    config = load_config()
    from .config import hardware_from_config
    h = hardware_from_config(config)
    if a.allow_quadruped_pace_dr_transfer:
        from .transfer_guard import verify_quadruped_pace_dr_transfer
        verify_quadruped_pace_dr_transfer(c,config,h)
    try:
        verify_hardware(c,h)
    except ValueError:
        if not a.allow_quadruped_pace_dr_transfer:
            raise
    device = torch.device(a.device)
    torch.manual_seed(c['config']['seed'])
    model = StateEstimationEncoderActorCritic(prototypes=c['config']['model']['prototypes']).to(device)
    from .checkpoints import verify_playback_architecture
    verify_playback_architecture(c, model)
    model.load_state_dict(c['model'], strict=True); model.eval()
    cfg = playback_config(c, a)
    cfg['playback'] = dict(reset_on_fall=a.reset_on_fall, reset_on_timeout=a.reset_on_timeout)
    if a.terrain == 'flat':
        cfg['terrain']['mode'] = 'curriculum'
        cfg['terrain']['playback_single_world'] = 'flat'
    if a.num_envs == 1 or a.terrain == 'pyramid':
        
        cfg['terrain']['playback_single_world'] = a.terrain
    env = create_env(config=cfg, hardware=h, num_envs=a.num_envs, device=device,
                     physics='newton_mjwarp', visualizer=None if a.viz=='none' else a.viz,
                     evaluation=True, playback_sand=True, playback_flat=a.terrain=='flat')
    try:
        env.reset()
        controls = None
        if a.viz == 'newton_gl':
            from .viewer import apply_sand, install_keyboard
            apply_sand(env); controls = install_keyboard(env)
        total = 0.
        for _ in range(a.steps):
            inject_command(env, controls.command() if controls else a.command)
            if a.zero_action:
                action = torch.zeros(env.n, 12, device=env.device)
            else:
                with torch.inference_mode(): action = model.act_inference(env.history.history)
            if not torch.isfinite(action).all():
                raise FloatingPointError('Nonfinite action')
            result = env.step(action)
            total += float(result['reward'].mean())
            if a.zero_action and (_ + 1) % 25 == 0:
                scan, height = _height_scans(env.env.unwrapped)  
                print(f'STAND_HEIGHT t={(_ + 1) * 0.02:.2f}s median={height.median():.4f} '
                      f'min={height.min():.4f} max={height.max():.4f}', flush=True)
            if controls and not all(v._viewer.is_running() for v in env.env.unwrapped.sim.visualizers): break
        import json
        print('METRICS ' + json.dumps(env.reward_metrics(), sort_keys=True))
        print(f'PLAYBACK_OK steps={_+1} reward_sum={total:.6f} backend={env.physics_backend}')
    finally:
        env.close()


if __name__ == '__main__':
    main()
