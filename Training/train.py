import argparse
from pathlib import Path
import os
import sys
import time
import json
import torch
from .config import load_config
from .network import StateEstimationEncoderActorCritic
from .ppo import StateEstimationEncoderPPO,Rollout,Step
from .checkpoints import read_checkpoint,save_checkpoint,hardware_fingerprint,verify_hardware

from .config import ROOT, DEFAULT_CONFIG
from .environment import create_env


def same_terrain_layout(saved, current):
    


    def struct(t):
        cat = t.get('catalog') or {}
        return ([(n, v.get('kind'), v.get('proportion')) for n, v in cat.items()],
                [t.get(k) for k in ('columns', 'levels', 'tile_size_m', 'reserved_flat_fraction')])
    return struct(saved) == struct(current)

def tensor(name, src, shape, device):
    t=src[name]
    if not isinstance(t,torch.Tensor) or tuple(t.shape)!=shape or t.device!=device:
        raise ValueError(f"Adapter {name} must be torch.Tensor{shape} on {device}; got {t.shape if hasattr(t,'shape') else type(t)}")
    return t

class Tee:
    def __init__(self, terminal, stream):
        self.terminal, self.stream = terminal, stream
    def write(self, text):
        self.terminal.write(text); self.stream.write(text)
    def flush(self):
        self.terminal.flush(); self.stream.flush()


def verify_continuation(path, config):
    
    import hashlib
    source = read_checkpoint(path)
    if int(source['iteration']) == 4800 and config['checkpoint'].get('source_sha256'):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != config['checkpoint']['source_sha256']:
            raise ValueError('Iteration 4800 must retain original checkpoint bytes')
    model = StateEstimationEncoderActorCritic(prototypes=config['model']['prototypes'])
    from .checkpoints import verify_playback_architecture
    verify_playback_architecture(source, model)
    for key in ('optimizer', 'estimator_optimizer', 'lr', 'num_updates'):
        if key not in source['trainer']:
            raise ValueError('Missing state estimation/PPO optimizer state: '+key)
    return source


def _verify_calibrated_calf_limit_transfer(checkpoint, cfg, hardware, *, allow_reward_weight_changes=False):
    




    from math import radians
    from pathlib import Path

    saved_cfg = checkpoint.get('config', {})
    old = saved_cfg.get('robot', {})
    new = cfg['robot']
    names = new['joint_order']
    if (len(names) != 12 or len(set(names)) != 12
            or checkpoint.get('joint_order') != names
            or old.get('joint_order') != names):
        raise ValueError('Calf-limit transfer refused: joint order changed')

    
    
    allowed_robot_changes = {'joint_lower', 'joint_upper', 'crouch_q', 'usd'}
    for key in old.keys() | new.keys():
        if key not in allowed_robot_changes and old.get(key) != new.get(key):
            raise ValueError(f'Calf-limit transfer refused: robot.{key} differs')
    for section in ('control', 'observation', 'model', 'algorithm',
                    'simulation', 'domain_randomization', 'terrain',
                    'commands'):
        if saved_cfg.get(section) != cfg.get(section):
            raise ValueError(f'Calf-limit transfer refused: {section} differs')

    
    
    
    
    previous_rewards = saved_cfg.get('rewards')
    current_rewards = cfg.get('rewards')
    changed_weights = []
    if previous_rewards != current_rewards:
        if not allow_reward_weight_changes:
            raise ValueError('Calf-limit transfer refused: rewards differs; '
                             'use --allow-reward-weight-transfer only if these '
                             'are intentional coefficient changes')
        if not isinstance(previous_rewards, dict) or not isinstance(current_rewards, dict):
            raise ValueError('Calf-limit transfer refused: reward config not a mapping')
        for key in previous_rewards.keys() | current_rewards.keys():
            if key not in ('scales', 'additions') and previous_rewards.get(key) != current_rewards.get(key):
                raise ValueError(f'Calf-limit transfer refused: rewards.{key} differs '
                                 '(non-weight reward change)')
        for key in ('scales', 'additions'):
            before = previous_rewards.get(key)
            after = current_rewards.get(key)
            if not isinstance(before, dict) or not isinstance(after, dict) or before.keys() != after.keys():
                raise ValueError(f'Calf-limit transfer refused: rewards.{key} keys changed')
            for name in sorted(before):
                if before[name] != after[name]:
                    changed_weights.append((f'{key}.{name}', before[name], after[name]))
        if not changed_weights:
            raise ValueError('Calf-limit transfer refused: unexplained reward mismatch')
        print('REWARD_WEIGHT_TRANSFER_OK: intentional changes:', flush=True)
        for name, old_value, new_value in changed_weights:
            print(f'  rewards.{name}: {old_value} -> {new_value}', flush=True)

    for field in ('joint_lower', 'joint_upper', 'crouch_q'):
        if len(old.get(field, [])) != 12 or len(new.get(field, [])) != 12:
            raise ValueError(f'Calf-limit transfer refused: invalid {field} length')
        
        if any(abs(float(old[field][i]) - float(new[field][i])) > 1e-6
               for i, name in enumerate(names) if '_calf_' not in name):
            raise ValueError(f'Calf-limit transfer refused: non-calf {field} changed')

    
    
    targets = {
        'BL_calf_joint': ((0.0, 1.4), (-8.52, 76.98)),
        'BR_calf_joint': ((-1.4, 0.0), (-74.55, 6.55)),
        'FL_calf_joint': ((0.0, 1.4), (-14.92, 75.39)),
        'FR_calf_joint': ((-1.4, 0.0), (-73.82, 8.52)),
    }
    for name, (old_range, new_degrees) in targets.items():
        i = names.index(name)
        lower, upper = map(radians, new_degrees)
        for key, expected_old, expected_new in (
            ('joint_lower', old_range[0], lower),
            ('joint_upper', old_range[1], upper),
        ):
            if abs(float(old[key][i]) - expected_old) > 2e-4:
                raise ValueError(f'Calf-limit transfer refused: unexpected saved {name}.{key}')
            if abs(float(new[key][i]) - expected_new) > 2e-4:
                raise ValueError(f'Calf-limit transfer refused: unexpected current {name}.{key}')
        
        
        margin = radians(3)
        expected_crouch = max(lower + margin, min(float(old['crouch_q'][i]), upper - margin))
        if abs(float(new['crouch_q'][i]) - expected_crouch) > 2e-4:
            raise ValueError(f'Calf-limit transfer refused: unexpected crouch for {name}')

    
    
    usd_rel = str(new.get('usd', ''))
    import re
    if not re.fullmatch(r'usd_overrides/Quadruped_calf_limits_\d{8}_\d{6}\.usda', usd_rel):
        raise ValueError('Calf-limit transfer refused: unexpected calibrated USD path')
    usd_path = Path(__file__).resolve().parent / usd_rel
    if not usd_path.is_file():
        raise ValueError(f'Calf-limit transfer refused: USD override missing: {usd_path}')

    print('CALF_LIMIT_TRANSFER_OK: saved iteration=' + str(checkpoint['iteration'])
          + ' | same 12 joints, PACE, PD, PPO/state estimation and curriculum; reward changes only if separately authorized'
          + ' | only calibrated calf bounds, crouch and USD overlay changed', flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config', default=str(DEFAULT_CONFIG))
    p.add_argument('--from-scratch', action='store_true')
    p.add_argument('--output-dir', type=Path, default=ROOT/'runs')
    p.add_argument('--device',default='cuda:0')
    
    p.add_argument('--viz', choices=('none', 'newton_gl'), default='none',
                   help='Optional Newton GL viewer during training')
    p.add_argument('--visible-envs', type=int, default=12,
                   help='How many simulated environments are rendered, not trained')
    p.add_argument('--additional-iterations', dest='iterations',type=int,default=4000)
    p.add_argument('--num-envs',type=int,default=None)
    p.add_argument('--resume-from', dest='resume',default=None)
    p.add_argument('--resume-lr-source', choices=('config','checkpoint'), default='config',
                   help='Restore optimizer moments; use edited config LR or saved adaptive LR')
    p.add_argument('--run-id',default=None)
    p.add_argument('--reset-curriculum', action='store_true',
                   help='Keep weights/optimizers but restart terrain levels at 0')
    p.add_argument('--wandb', action='store_true')
    p.add_argument('--wandb-project',default=None)
    p.add_argument('--allow-calibrated-calf-limits', action='store_true',
                   help='Opt-in guarded transfer for the four calibrated virtual-calf limits only')
    p.add_argument('--allow-reward-weight-transfer', action='store_true',
                   help='Only with --allow-calibrated-calf-limits: opt in to altered reward coefficients (not reward equations/targets)')
    p.add_argument('--allow-quadruped-pace-dr-transfer', action='store_true',
                   help='Guarded transfer for original PACE nominal values and selected Quadruped DR')
    args=p.parse_args()
    if args.iterations <= 0:
        p.error('--iterations must be >0')
    if bool(args.resume) == bool(args.from_scratch):
        p.error('Choose exactly one of --from-scratch or --resume-from')
    cfg=load_config(args.config)
    if args.resume:
        resume_path=Path(args.resume).expanduser()
        if not resume_path.exists(): resume_path=ROOT/resume_path
        args.resume=str(resume_path.resolve())
        source=verify_continuation(args.resume, cfg)
        
        
        saved_filter = (source.get('config') or {}).get('control', {}).get('target_filter', {})
        current_filter = cfg['control'].get('target_filter', {})
        if saved_filter.get('enabled', False) and current_filter.get('enabled', False) \
                and int(current_filter.get('ramp_iterations', 0)) > 0:
            print('TARGET_FILTER checkpoint already filtered: ramp_iterations '
                  + str(current_filter['ramp_iterations']) + ' -> 0', flush=True)
            current_filter['ramp_iterations'] = 0
    from .config import hardware_from_config
    h=hardware_from_config(cfg)
    if not torch.cuda.is_available() and str(args.device).startswith('cuda'):
        raise RuntimeError('CUDA not available; verify NVIDIA GPU environment')
    n=args.num_envs or (int(source['num_envs']) if args.resume else int(cfg['algorithm']['num_envs']))
    if args.viz != 'none' and not (1 <= args.visible_envs <= n):
        p.error('--visible-envs must be between 1 and --num-envs')
    if args.resume and n != int(source['num_envs']):
        p.error('Resume requires the saved environment count to restore curriculum')
    device=torch.device(args.device)
    torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32=True if device.type=='cuda' else False
    import uuid
    run_id=args.run_id or time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
    import re
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',run_id):
        raise ValueError('run-id must be a simple directory name')
    run_dir=args.output_dir.expanduser().resolve()/run_id
    out=run_dir/'checkpoints'
    if run_dir.exists():
        raise FileExistsError('Run directory already exists; specify unique --run-id')
    out.mkdir(parents=True)
    log_path = run_dir/'train.log'
    log_stream = log_path.open('x', buffering=1)
    sys.stdout = Tee(sys.stdout, log_stream)
    sys.stderr = Tee(sys.stderr, log_stream)
    print(f'RUN {run_id} resume={args.resume} additional_iterations={args.iterations}', flush=True)
    wandb = None
    if args.wandb:
        import wandb
        wandb.init(project=args.wandb_project or cfg['wandb']['project'],
                   name=run_id, config=cfg, dir=str(run_dir))
    factory=create_env
    
    env=factory(config=cfg,hardware=h,num_envs=n,device=device,physics='newton_mjwarp',
                visualizer=None if args.viz == 'none' else args.viz,
                max_visible_envs=args.visible_envs if args.viz != 'none' else None)
    if not hasattr(env,'curriculum_state_dict') or not hasattr(env,'load_curriculum_state_dict'):
        raise RuntimeError('Newton adapter must save AND restore terrain/command curriculum state exactly')
    if getattr(env,'physics_backend',None)!='newton_mjwarp':
        raise RuntimeError('The adapter is not actually running Newton MJWarp')
    model=StateEstimationEncoderActorCritic(prototypes=int(cfg['model']['prototypes']), config=cfg).to(device)
    trainer=StateEstimationEncoderPPO(model,cfg['algorithm'])
    start=0
    resume_curricula=None
    if args.resume:
        ckpt=read_checkpoint(args.resume,map_location=device)
        if args.allow_quadruped_pace_dr_transfer:
            from .transfer_guard import verify_quadruped_pace_dr_transfer
            verify_quadruped_pace_dr_transfer(ckpt,cfg,h)
        try:
            verify_hardware(ckpt, h)
        except ValueError:
            if args.allow_quadruped_pace_dr_transfer:
                pass  
            else:
                if not args.allow_calibrated_calf_limits:
                    raise
                _verify_calibrated_calf_limit_transfer(
                    ckpt, cfg, h,
                    allow_reward_weight_changes=args.allow_reward_weight_transfer)
        if int(ckpt.get('num_envs',-1))!=n:
            raise ValueError('Cannot resume with different parallel environment count')
        model.load_state_dict(ckpt['model'],strict=True)
        from .resume_optimizer import restore_trainer
        resume_metrics = restore_trainer(trainer, ckpt['trainer'],
            configured_lr=cfg['algorithm']['learning_rate'],
            use_configured_lr=args.resume_lr_source == 'config')
        resume_metrics.update(ppo_clip=cfg['algorithm']['clip_ratio'],
            desired_kl=cfg['algorithm']['desired_kl'], entropy_coefficient=cfg['algorithm']['entropy_coef'],
            restored_iteration=int(ckpt['iteration']))
        import json
        print('RESUME_OPTIMIZERS ' + json.dumps(resume_metrics, sort_keys=True), flush=True)
        print('EFFECTIVE_PPO ' + json.dumps(dict(cfg['algorithm'],
            effective_learning_rate=trainer.lr,
            actor_critic_optimizer_lr=resume_metrics['actor_critic_optimizer_lr'],
            state_estimator_optimizer_lr=resume_metrics['state_estimator_optimizer_lr']), sort_keys=True), flush=True)
        if wandb is not None: wandb.config.update({'resume_optimizer_effective':resume_metrics}, allow_val_change=True)
        start=int(ckpt['iteration'])
        resume_curricula=ckpt.get('curricula')
        saved_t=ckpt.get('config',{}).get('terrain',{})
        same_layout=same_terrain_layout(saved_t, cfg['terrain'])
        if same_layout and saved_t.get('catalog')!=cfg['terrain'].get('catalog'):
            
            
            print('CURRICULUM_KEPT terrain parameters changed, families and columns unchanged', flush=True)
        if args.reset_curriculum or not same_layout:
            
            
            print('CURRICULUM_RESET reason=' + ('flag' if args.reset_curriculum else 'terrain layout changed'), flush=True)
        elif isinstance(resume_curricula,dict) and 'env' in resume_curricula:
            env.load_curriculum_state_dict(resume_curricula['env'])
        else:
            print('Checkpoint contains no environment curriculum; using configured initial state', flush=True)
        if 'torch_rng' in ckpt:
            torch.random.set_rng_state(ckpt['torch_rng'].cpu())
        if torch.cuda.is_available() and ckpt.get('cuda_rng'):
            
            
            cuda_rng_states = ckpt['cuda_rng']

            if isinstance(cuda_rng_states, torch.Tensor):
                cuda_rng_states = [cuda_rng_states]

            cuda_rng_states = [
                state.detach().cpu().contiguous()
                for state in cuda_rng_states
            ]

            for i, state in enumerate(cuda_rng_states):
                if state.dtype != torch.uint8:
                    raise TypeError(
                        f"CUDA RNG state {i} must be uint8, got {state.dtype}"
                    )

            if len(cuda_rng_states) != torch.cuda.device_count():
                raise ValueError(
                    f"Checkpoint has {len(cuda_rng_states)} CUDA RNG states, "
                    f"but current runtime has {torch.cuda.device_count()} CUDA devices."
                )

            torch.cuda.set_rng_state_all(cuda_rng_states)
            print(
                f"[STATE_ESTIMATOR] Successfully restored {len(cuda_rng_states)} CUDA RNG states.",
                flush=True
            )
    print('[STARTUP] reset begin (contacts, height scans and episode dynamics)', flush=True)
    t_startup=time.perf_counter()
    obs=env.reset()
    
    
    if cfg['control'].get('random_initial_episode_length', True):
        u = env.env.unwrapped
        u.episode_length_buf[:] = torch.randint_like(u.episode_length_buf, high=int(u.max_episode_length))
    print(f'[STARTUP] reset returned after {time.perf_counter()-t_startup:.3f}s', flush=True)
    import json
    for key,shape in [('history',(n,270)),('privileged',(n,238))]:
        tensor(key,obs,shape,device)
    for it in range(start+1,start+args.iterations+1):
        if it == start+1: print('[STARTUP] first rollout: CUDA synchronization begin', flush=True)
        t_sync=time.perf_counter()
        if device.type=='cuda':
            torch.cuda.synchronize(device)
        if it == start+1: print(f'[STARTUP] synchronization complete after {time.perf_counter()-t_sync:.3f}s; initializing rollout storage', flush=True)
        t_iteration=time.perf_counter()
        rollout=Rollout(n,int(cfg['algorithm']['rollout_steps']),device)
        if it == start+1: print(f'[STARTUP] rollout storage initialized (grows per step); collecting {rollout.horizon} policy steps (first physics step may compile CUDA kernels)', flush=True)
        for _ in range(rollout.horizon):
            with torch.no_grad():
                action,logp,value,old_mu,old_sigma=trainer.act(obs['history'],obs['privileged'])
            result=env.step(action)
            if it == start+1 and _ in (0,9,49,99):
                print(f'[STARTUP] first rollout step {_+1}/{rollout.horizon} returned; elapsed={time.perf_counter()-t_iteration:.3f}s', flush=True)
            for k,shape in [('history',(n,270)),('privileged',(n,238)),
                            ('pre_reset_privileged',(n,238)),('reward',(n,))]:
                tensor(k,result,shape,device)
            for k in ('done','timeout'):
                if result[k].shape!=(n,) or result[k].device!=device or result[k].dtype!=torch.bool:
                    raise ValueError(f'{k} must be shape N, dtype torch.bool on GPU')
            rollout.add(Step(obs['history'].detach(),obs['privileged'].detach(),action.detach(),
                             logp.detach(),value.detach(),result['reward'].detach(),
                             result['done'].detach(),result['timeout'].detach(),
                             result['pre_reset_privileged'].detach(),old_mu,old_sigma))
            obs=result
        
        if device.type=='cuda':
            torch.cuda.synchronize(device)
        t_rollout=time.perf_counter()
        if any(not torch.isfinite(rollout.data[k] if hasattr(rollout,'data') else torch.stack([getattr(s,k) for s in rollout.steps])).all().item()
               for k in ('reward','history','privileged','next_privileged')):
            raise FloatingPointError('Non-finite transition discovered in rollout')
        with torch.no_grad():
            rollout.finish(model.evaluate,obs['privileged'],cfg['algorithm']['gamma'],cfg['algorithm']['gae_lambda'])
        if it == start+1: print('[STARTUP] first rollout complete; PPO update begin', flush=True)
        metrics=trainer.learn(rollout)
        if it == start+1: print('[STARTUP] first PPO update returned', flush=True)
        if device.type=='cuda':
            torch.cuda.synchronize(device)
        t_update=time.perf_counter()
        sample_count=n*rollout.horizon
        metrics.update({'perf/sim_env_steps_per_second': sample_count/max(t_rollout-t_iteration,1e-9),
                        'perf/total_env_steps_per_second': sample_count/max(t_update-t_iteration,1e-9),
                        'perf/update_seconds':t_update-t_rollout})
        if device.type=='cuda':
            metrics['perf/peak_allocated_gib']=torch.cuda.max_memory_allocated(device)/(1024**3)
            torch.cuda.reset_peak_memory_stats(device)
        
        metrics['rollout/mean_step_reward'] = float(rollout.data['reward'].mean().item())
        metrics['rollout/done_fraction'] = float(rollout.data['done'].float().mean().item())
        metrics['rollout/timeout_fraction'] = float(rollout.data['timeout'].float().mean().item())
        if hasattr(env, 'reward_metrics'):
            metrics.update(env.reward_metrics())
        metrics['iteration']=it
        if hasattr(env,'curriculum_metrics'):
            metrics.update(env.curriculum_metrics())
        if wandb is not None:
            wandb.log(metrics,step=it)
        
        with (run_dir/'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps({k: (float(v) if isinstance(v, (int, float)) else str(v))
                                     for k, v in metrics.items()}) + '\n')
        if it%10==0 or args.iterations<=5:
            print('iter',it, ' '.join(f'{k}={v:.4g}' for k,v in metrics.items() if k!='iteration'),flush=True)
        if it%int(cfg['algorithm']['save_every'])==0 or it==start+args.iterations:
            target=out/f'model_{it:06d}.pt'
            save_checkpoint(target,model,trainer,cfg,h,it,
                curricula={'env':env.curriculum_state_dict()},num_envs=n)
            print('CHECKPOINT:',target,flush=True)
    if wandb is not None:
        wandb.finish()
    if hasattr(env,'close'):
        env.close()

if __name__=='__main__':
    main()
