







from __future__ import annotations

import math
from collections.abc import Mapping


KIND_PARAMETERS = {
    'MeshPlaneTerrainCfg': frozenset(),
    'HfPyramidSlopedTerrainCfg': frozenset(('slope_range', 'platform_width')),
    'HfInvertedPyramidSlopedTerrainCfg': frozenset(('slope_range', 'platform_width')),
    'HfRandomUniformTerrainCfg': frozenset(('noise_range', 'noise_step', 'downsampled_scale', 'border_width')),
    'HfWaveTerrainCfg': frozenset(('amplitude_range', 'num_waves')),
    'MeshRandomGridTerrainCfg': frozenset(('grid_width', 'grid_height_range', 'platform_width', 'holes')),
    'MeshBoxTerrainCfg': frozenset(('box_height_range', 'platform_width', 'double_box')),
    'MeshPitTerrainCfg': frozenset(('pit_depth_range', 'platform_width', 'double_pit')),
    'MeshPyramidStairsTerrainCfg': frozenset(('step_height_range', 'step_width', 'platform_width', 'border_width', 'holes')),
    'MeshInvertedPyramidStairsTerrainCfg': frozenset(('step_height_range', 'step_width', 'platform_width', 'border_width', 'holes')),
}
TUPLE_FIELDS = frozenset((
    'slope_range', 'noise_range', 'amplitude_range', 'grid_height_range',
    'box_height_range', 'pit_depth_range', 'step_height_range',
))


def validate_catalog_config(terrain: Mapping) -> dict:
    
    if terrain.get('catalog_mode') != 'quadruped_comprehensive_v1':
        raise ValueError('Expected terrain.catalog_mode=quadruped_comprehensive_v1')
    if terrain.get('sand_physics') != 'rigid_dune_proxy':
        raise ValueError('Granular MPM sand is not implemented by MJWarp terrain generator')
    if terrain.get('mode') != 'curriculum':
        raise ValueError('Expanded terrain requires curriculum mode')
    cols = int(terrain.get('columns', 0))
    rows = int(terrain.get('levels', 0))
    if not 13 <= cols <= 40 or not 2 <= rows <= 32:
        raise ValueError('Use 13..40 columns and 2..32 difficulty rows')
    for name, lo, hi in (('horizontal_scale_m', 0.05, 0.25), ('vertical_scale_m', 0.002, 0.02)):
        v = float(terrain.get(name, 0))
        if not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f'{name} must be in [{lo}, {hi}]')
    catalog = terrain.get('catalog')
    if not isinstance(catalog, Mapping) or len(catalog) < 10:
        raise ValueError('Expected at least 10 real terrain families in terrain.catalog')
    if 'sand_dunes_rigid' not in catalog:
        raise ValueError('Explicit sand_dunes_rigid proxy entry is required')
    w = []
    for name, spec in catalog.items():
        if not isinstance(name, str) or not name or not isinstance(spec, Mapping):
            raise ValueError('Each terrain requires a nonblank name and mapping')
        kind = spec.get('kind')
        if kind not in KIND_PARAMETERS:
            raise ValueError(f'Unsupported terrain kind for {name}: {kind!r}')
        p = float(spec.get('proportion', -1))
        if not math.isfinite(p) or p <= 0:
            raise ValueError(f'Invalid proportion for {name}: {p}')
        extra = set(spec) - {'kind', 'proportion'} - KIND_PARAMETERS[kind]
        if extra:
            raise ValueError(f'Unknown parameters for {name}: {sorted(extra)}')
        for fld in TUPLE_FIELDS & set(spec):
            pair = spec[fld]
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f'{name}.{fld} must be a numeric length-2 range')
            low, high = (float(v) for v in pair)
            if not math.isfinite(low) or not math.isfinite(high) or low < 0 or high < low:
                raise ValueError(f'Invalid range for {name}.{fld}: {pair}')
        w.append(p)
    total = sum(w)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f'Terrain proportions must sum to 1.0; got {total:.8f}')
    
    
    assigned = []
    boundaries = []
    s = 0.0
    for p in w:
        s += p / total
        boundaries.append(s)
    for col in range(cols):
        x = col / cols + .001
        chosen = next((i for i, end in enumerate(boundaries) if x < end), None)
        if chosen is None:
            raise ValueError('Terrain column fell outside cumulative distribution')
        assigned.append(chosen)
    missing = [name for i, name in enumerate(catalog) if i not in assigned]
    if missing:
        raise ValueError(f'No terrain column allocated to {missing}; increase columns or fractions')
    return {'rows': rows, 'columns': cols, 'types': list(catalog),
            'assigned_columns': {name: assigned.count(i) for i, name in enumerate(catalog)}}


def build_catalog(terrain_lib, terrain: Mapping) -> dict:
    
    validate_catalog_config(terrain)
    out = {}
    for name, spec in terrain['catalog'].items():
        cls = getattr(terrain_lib, spec['kind'])
        kwargs = {k: tuple(v) if k in TUPLE_FIELDS else v
                  for k, v in spec.items() if k not in ('kind', 'proportion')}
        kwargs['proportion'] = float(spec['proportion'])
        out[name] = cls(**kwargs)
    return out
