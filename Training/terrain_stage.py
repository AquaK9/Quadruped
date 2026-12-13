






from __future__ import annotations

import math
import torch


def validate_terrain_settings(t: dict) -> dict:
    if t.get('mode') != 'curriculum':
        raise ValueError('terrain.mode must be curriculum')
    rows, cols = int(t.get('levels', 10)), int(t.get('columns', 12))
    if not 2 <= rows <= 32 or not 7 <= cols <= 40:
        raise ValueError('Terrain requires 2..32 levels and 7..40 columns')
    size = float(t.get('tile_size_m', 8.0))
    threshold = float(t.get('promote_tracking', 0.80))
    demote = float(t.get('demote_tracking', 0.50))
    progress_up = float(t.get('promote_progress_fraction', 0.70))
    progress_down = float(t.get('demote_progress_fraction', 0.35))
    min_expected = float(t.get('minimum_commanded_distance_m', 1.0))
    vals = (size, threshold, demote, progress_up, progress_down, min_expected)
    if not all(math.isfinite(x) for x in vals) or size < 4.0 or not (0 < demote < threshold < 1) or not (0 < progress_down < progress_up <= 1) or min_expected <= 0:
        raise ValueError('Invalid terrain curriculum thresholds')
    return dict(rows=rows,cols=cols,size=size,promote=threshold,demote=demote,
                progress_up=progress_up,progress_down=progress_down,
                min_expected=min_expected)


def configure_generated_terrain(cfg, user_config):
    
    import isaaclab.terrains as terrain_gen
    from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
    from copy import deepcopy

    t = user_config['terrain']
    setting = validate_terrain_settings(t)
    gen = deepcopy(ROUGH_TERRAINS_CFG)
    gen.seed = int(user_config['seed'])
    gen.curriculum = True
    gen.num_rows = setting['rows']
    gen.num_cols = setting['cols']
    gen.size = (setting['size'], setting['size'])
    gen.border_width = 10.0
    gen.use_cache = False
    gen.difficulty_range = (0.0, 1.0)
    gen.sub_terrains = {
        'flat': terrain_gen.MeshPlaneTerrainCfg(proportion=0.10),
        'random_rough': terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.20, noise_range=(0.005, 0.12), noise_step=0.005, border_width=0.25),
        'smooth_slope': terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.10, slope_range=(0.0, 0.38), platform_width=2.0, border_width=0.25),
        'rough_slope': terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.10, slope_range=(0.0, 0.38), platform_width=2.0, border_width=0.25),
        'boxes': terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.20, grid_width=0.45, grid_height_range=(0.02, 0.18), platform_width=2.0),
        'stairs_up': terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.15, step_height_range=(0.02, 0.20), step_width=0.35,
            platform_width=3.0, border_width=1.0, holes=False),
        'stairs_down': terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.15, step_height_range=(0.02, 0.20), step_width=0.35,
            platform_width=3.0, border_width=1.0, holes=False),
    }
    
    if t.get('catalog_mode') == 'quadruped_comprehensive_v1':
        from .terrain_catalog import build_catalog
        gen.sub_terrains = build_catalog(terrain_gen, t)
        gen.horizontal_scale = float(t['horizontal_scale_m'])
        gen.vertical_scale = float(t['vertical_scale_m'])
        print('[TERRAIN] comprehensive catalog:',
              ', '.join(gen.sub_terrains), flush=True)
    elif t.get('catalog_mode') not in (None, 'legacy_v1'):
        raise ValueError(f"Unknown terrain catalog_mode: {t['catalog_mode']!r}")
    cfg.scene.terrain.terrain_type = 'generator'
    cfg.scene.terrain.terrain_generator = gen
    cfg.scene.terrain.max_init_terrain_level = 0
    return setting


def terrain_promotion_flags(tracking: torch.Tensor, progress: torch.Tensor,
                            expected: torch.Tensor, terminated: torch.Tensor,
                            *, promote_tracking=.80, demote_tracking=.50,
                            promote_progress_fraction=.70, demote_progress_fraction=.35,
                            min_expected=1.0, demote_on_any_termination=True):
    
    eligible = expected >= min_expected
    ratio = progress / expected.clamp_min(1e-6)
    up = eligible & (~terminated) & (tracking >= promote_tracking) & (ratio >= promote_progress_fraction)
    poor = (tracking < demote_tracking) | (ratio < demote_progress_fraction)
    if demote_on_any_termination:
        down = eligible & (~up) & (terminated | poor)
    else:
        
        early_fall = terminated & ((~eligible) | (ratio < demote_progress_fraction))
        down = (eligible & (~up) & poor) | early_fall
    return up, down


def reserved_terrain_assignment(n, terrain_settings, device):
    




    from .terrain_catalog import validate_catalog_config
    validate_catalog_config(terrain_settings)
    fraction = terrain_settings['reserved_flat_fraction']
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError('reserved_flat_fraction must be in (0, 1)')
    catalog = terrain_settings['catalog']
    if list(catalog)[0] != 'flat' or catalog['flat']['kind'] != 'MeshPlaneTerrainCfg':
        raise ValueError('Reserved allocation requires first catalog entry flat plane')
    cols = terrain_settings['columns']
    boundaries = torch.tensor([v['proportion'] for v in catalog.values()], dtype=torch.float64).cumsum(0)
    choices = torch.searchsorted(boundaries, torch.arange(cols, dtype=torch.float64) / cols + .001, right=True)
    flat_cols = (choices == 0).nonzero().flatten().to(device)
    rough_cols = (choices != 0).nonzero().flatten().to(device)
    if terrain_settings.get('playback_single_world') == 'pyramid':
        family=list(catalog).index('pyramid_up')
        columns=(choices == family).nonzero().flatten().to(device)
        if not len(columns): raise ValueError('No pyramid_up column in unchanged catalog')
        return torch.zeros(n,dtype=torch.bool,device=device), columns[torch.arange(n,device=device)%len(columns)]
    if n == 1 and terrain_settings.get('playback_single_world') in ('flat','rough'):
        flat = terrain_settings['playback_single_world'] == 'flat'
        return torch.tensor([flat],device=device), (flat_cols if flat else rough_cols)[:1].clone()
    count = round(n * fraction)
    if not 0 < count < n or not len(flat_cols) or not len(rough_cols):
        raise ValueError('Allocation must contain flat and rough environments/columns')
    ids = torch.arange(n, device=device)
    flat = ids < count
    types = torch.empty(n, dtype=torch.long, device=device)
    types[:count] = flat_cols[ids[:count] % len(flat_cols)]
    types[count:] = rough_cols[(ids[count:]-count) % len(rough_cols)]
    return flat, types


def performance_gated_terrain_levels(env, env_ids, promote_tracking=.80,
                                      demote_tracking=.50,
                                      promote_progress_fraction=.70,
                                      demote_progress_fraction=.35,
                                      minimum_commanded_distance_m=1.0):
    
    terrain = env.scene.terrain
    if terrain is None or terrain.terrain_levels is None:
        raise RuntimeError('Generated terrain is required for terrain curriculum')
    b = getattr(env, '_policy_runtime', None)
    if b is None:  
        return terrain.terrain_levels.float().mean()
    ids = (torch.arange(b.prev_action.shape[0], device=b.prev_action.device)
           if isinstance(env_ids, slice) else torch.as_tensor(env_ids, device=b.prev_action.device, dtype=torch.long))
    if ids.numel() == 0:
        return terrain.terrain_levels.float().mean()
    tracking = b.episode_tracking_sum[ids] / b.episode_moving_steps[ids].clamp_min(1)
    progress = b.episode_progress_m[ids]
    expected = b.episode_expected_m[ids]
    terminated = env.termination_manager.terminated[ids].bool()
    up, down = terrain_promotion_flags(
        tracking, progress, expected, terminated,
        promote_tracking=promote_tracking, demote_tracking=demote_tracking,
        promote_progress_fraction=promote_progress_fraction,
        demote_progress_fraction=demote_progress_fraction,
        min_expected=minimum_commanded_distance_m,
        demote_on_any_termination=b.config['terrain'].get('demote_on_any_termination', True))
    settings = b.config['terrain']
    if settings.get('conservative_curriculum', False):
        required = int(settings.get('promotion_success_episodes', 5))
        direction_distance = float(settings.get('direction_minimum_distance_m', .5))
        if required < 2 or not math.isfinite(direction_distance) or direction_distance <= 0:
            raise ValueError('Conservative curriculum needs >=2 successes and positive direction distance')
        survived = env.episode_length_buf[ids] >= .95 * env.max_episode_length
        success = up & survived
        
        
        for total_name, episode_name in (
            ('promotion_direction_tracking', 'direction_tracking'),
            ('promotion_direction_steps', 'direction_steps'),
            ('promotion_direction_expected', 'direction_expected'),
        ):
            total = getattr(b, total_name)
            total[ids] = torch.where(success[:, None], total[ids] + getattr(b, episode_name)[ids], 0.)
        direction_score = b.promotion_direction_tracking[ids] / b.promotion_direction_steps[ids].clamp_min(1)
        balanced = ((b.promotion_direction_expected[ids] >= direction_distance) &
                    (direction_score >= promote_tracking)).all(-1)
        if not settings.get('require_direction_balance', True):
            balanced = torch.ones_like(balanced)
        b.promotion_streak[ids] = torch.where(success, b.promotion_streak[ids] + 1, 0)
        up = success & balanced & (b.promotion_streak[ids] >= required)
        if settings.get('demote_on_any_termination', True):
            down = terminated | down
        b.promotion_streak[ids] = torch.where(up | down, 0, b.promotion_streak[ids])
        for name in ('promotion_direction_tracking', 'promotion_direction_steps', 'promotion_direction_expected'):
            total = getattr(b, name)
            total[ids] = torch.where((up | down)[:, None], 0., total[ids])
        
        
        up &= terrain.terrain_levels[ids] < terrain.max_terrain_level - 1
    if settings.get('reserved_flat_fraction') is not None:
        flat, _ = reserved_terrain_assignment(b.prev_action.shape[0], settings, b.prev_action.device)
        up &= ~flat[ids]
        down &= ~flat[ids]
    terrain.update_env_origins(ids, up, down)
    b.terrain_up_count += up.sum()
    b.terrain_down_count += down.sum()
    return terrain.terrain_levels.float().mean()


from .environment import NewtonFlatAdapter


class NewtonTerrainAdapter(NewtonFlatAdapter):
    
    def __init__(self, env, context, config, hardware, n, device):
        super().__init__(env, context, config, hardware, n, device)
        self.terrain = self.env.unwrapped.scene.terrain
        if self.terrain is None or self.terrain.terrain_levels is None:
            raise RuntimeError('Newton did not create generated terrain levels')
        if config['terrain'].get('reserved_flat_fraction') is not None:
            flat, types = reserved_terrain_assignment(n, config['terrain'], device)
            self.terrain.terrain_types.copy_(types)
            self.terrain.terrain_levels.zero_()
            self.terrain.env_origins[:] = self.terrain.terrain_origins[self.terrain.terrain_levels, types]
            
        if self.terrain.terrain_levels.shape != (self.n,):
            raise RuntimeError('Terrain level tensor does not match environment count')

    def curriculum_state_dict(self):
        return {
            'stage': 'terrain_v1',
            'levels': self.terrain.terrain_levels.detach().cpu().clone(),
            'types': self.terrain.terrain_types.detach().cpu().clone(),
            'conservative': {name: getattr(self.runtime, name).detach().cpu().clone()
                             for name in ('promotion_streak', 'promotion_direction_tracking',
                                          'promotion_direction_steps', 'promotion_direction_expected')},
        }

    def load_curriculum_state_dict(self, state):
        if state.get('stage') != 'terrain_v1':
            raise ValueError('Incompatible terrain stage checkpoint')
        levels = torch.as_tensor(state['levels'], dtype=torch.long, device=self.device)
        types = torch.as_tensor(state['types'], dtype=torch.long, device=self.device)
        if tuple(levels.shape) != (self.n,) or tuple(types.shape) != (self.n,):
            raise ValueError('Terrain state has different environment count')
        if not bool(((levels >= 0) & (levels < self.terrain.max_terrain_level)).all()):
            raise ValueError('Invalid saved terrain levels')
        if not bool(((types >= 0) & (types < self.terrain.terrain_origins.shape[1])).all()):
            raise ValueError('Invalid saved terrain types')
        if self.config['terrain'].get('reserved_flat_fraction') is not None:
            flat, assigned = reserved_terrain_assignment(self.n, self.config['terrain'], self.device)
            if not torch.equal(types, assigned) or (levels[flat] != 0).any():
                raise ValueError('Saved terrain state violates permanent flat allocation')
        if self.config['terrain'].get('conservative_curriculum', False):
            saved = state.get('conservative')
            if not isinstance(saved, dict):
                raise ValueError('Conservative curriculum checkpoint lacks promotion evidence')
            for name in ('promotion_streak', 'promotion_direction_tracking',
                         'promotion_direction_steps', 'promotion_direction_expected'):
                target = getattr(self.runtime, name)
                value = torch.as_tensor(saved[name], device=self.device, dtype=target.dtype)
                if value.shape != target.shape or not torch.isfinite(value).all() or (value < 0).any():
                    raise ValueError('Invalid conservative curriculum state: ' + name)
                target.copy_(value)
        self.terrain.terrain_levels.copy_(levels)
        self.terrain.terrain_types.copy_(types)
        self.terrain.env_origins[:] = self.terrain.terrain_origins[levels, types]

    def curriculum_metrics(self):
        levels = self.terrain.terrain_levels.float()
        b = self.runtime
        metrics = {
            'curriculum/terrain_stage': float(levels.mean().item()),
            'curriculum/terrain_max_level': float(levels.max().item()),
            'curriculum/terrain_top_fraction': float((levels >= self.terrain.max_terrain_level - 2).float().mean().item()),
            'curriculum/promotions_since_last': float(b.terrain_up_count.item()),
            'curriculum/demotions_since_last': float(b.terrain_down_count.item()),
        }
        b.terrain_up_count.zero_(); b.terrain_down_count.zero_()
        
        t = b.config['terrain']
        if t.get('catalog_mode') == 'quadruped_comprehensive_v1':
            names = list(t['catalog'])
            bounds = torch.tensor([v['proportion'] for v in t['catalog'].values()],
                                  dtype=torch.float64).cumsum(0)
            cols = torch.arange(self.terrain.terrain_origins.shape[1], dtype=torch.float64)
            family_of_col = torch.searchsorted(bounds, cols / len(cols) + .001, right=True)
            family = family_of_col.to(self.terrain.terrain_types.device)[self.terrain.terrain_types]
            for i, name in enumerate(names):
                m = family == i
                if m.any():
                    metrics[f'curriculum/level/{name}'] = float(levels[m].mean().item())
                    metrics[f'curriculum/top/{name}'] = float(
                        (levels[m] >= self.terrain.max_terrain_level - 2).float().mean().item())
        return metrics
