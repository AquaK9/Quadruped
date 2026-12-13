





from __future__ import annotations

import math
from collections.abc import Mapping
import torch

MODE_NAMES = ("stand", "forward", "backward", "left", "right", "yaw", "combined")
DEFAULT_MODE_WEIGHTS = {
    "stand": 0.20, "forward": 0.12, "backward": 0.12,
    "left": 0.12, "right": 0.12, "yaw": 0.12, "combined": 0.20,
}


def validate_mixed_commands(weights: Mapping, ranges: Mapping,
                            min_linear_m_s: float, min_yaw_rad_s: float):
    
    if set(weights) != set(MODE_NAMES):
        raise ValueError(f"Command weights must contain exactly: {MODE_NAMES}")
    values = [float(weights[k]) for k in MODE_NAMES]
    if not all(math.isfinite(x) and x >= 0 for x in values) or sum(values) <= 0:
        raise ValueError("Command mode weights must be nonnegative finite with positive total")
    for name, limits in ranges.items():
        if name not in ("lin_x", "lin_y", "yaw"):
            raise ValueError(f"Unknown velocity axis {name}")
        if len(limits) != 2 or not all(math.isfinite(float(v)) for v in limits):
            raise ValueError(f"Bad velocity range for {name}")
        lo, hi = map(float, limits)
        if not lo <= 0 <= hi:
            raise ValueError(f"Velocity range for {name} must span zero")
    if set(ranges) != {"lin_x", "lin_y", "yaw"}:
        raise ValueError("Expected lin_x, lin_y and yaw velocity ranges")
    if not (math.isfinite(min_linear_m_s) and math.isfinite(min_yaw_rad_s) and
            0 < min_linear_m_s <= 1e3 and 0 < min_yaw_rad_s <= 1e3):
        raise ValueError("Minimum nonzero speeds must be finite and positive")
    for key, active_modes, minimum in (
        ("lin_x", ("forward", "backward", "combined"), min_linear_m_s),
        ("lin_y", ("left", "right", "combined"), min_linear_m_s),
        ("yaw", ("yaw", "combined"), min_yaw_rad_s),
    ):
        if any(float(weights[m]) > 0 for m in active_modes):
            lo, hi = map(float, ranges[key])
            if lo > -minimum or hi < minimum:
                raise ValueError(f"{key} must support +/-{minimum} for enabled direction modes")
    return [v / sum(values) for v in values]



SPEED_BAND_NAMES = ("slow", "medium", "fast")
DEFAULT_SPEED_BAND_WEIGHTS = {"slow": 0.30, "medium": 0.40, "fast": 0.30}
DEFAULT_LINEAR_BANDS = {"slow": (0.15, 0.35), "medium": (0.35, 0.65), "fast": (0.65, 1.00)}
DEFAULT_YAW_BANDS = {"slow": (0.15, 0.35), "medium": (0.35, 0.65), "fast": (0.65, 1.00)}


def validate_speed_bands(weights, linear_bands, yaw_bands, ranges, min_linear, min_yaw):
    
    if set(weights) != set(SPEED_BAND_NAMES):
        raise ValueError("speed_band_weights needs slow, medium, fast")
    w = [float(weights[k]) for k in SPEED_BAND_NAMES]
    if not all(math.isfinite(v) and v >= 0 for v in w) or sum(w) <= 0:
        raise ValueError("Speed-band weights must be finite, nonnegative, and have positive sum")
    for label, bands, minimum, keys in (
        ("linear", linear_bands, min_linear, ("lin_x", "lin_y")),
        ("yaw", yaw_bands, min_yaw, ("yaw",)),
    ):
        if set(bands) != set(SPEED_BAND_NAMES):
            raise ValueError(f"{label} bands must define slow, medium, fast")
        previous_high = None
        for name in SPEED_BAND_NAMES:
            band = bands[name]
            if len(band) != 2 or not all(math.isfinite(float(v)) for v in band):
                raise ValueError(f"Invalid {label} band {name}")
            low, high = map(float, band)
            if not 0 <= low < high:
                raise ValueError(f"{label} {name} band must have 0 <= low < high")
            if w[SPEED_BAND_NAMES.index(name)] > 0 and low < minimum - 1e-8:
                raise ValueError(f"{label} {name} band begins below nonzero command minimum")
            if previous_high is not None and low < previous_high - 1e-8:
                raise ValueError(f"Overlapping {label} speed bands")
            previous_high = high
            for axis in keys:
                lo, hi = map(float, ranges[axis])
                if w[SPEED_BAND_NAMES.index(name)] > 0 and (lo > -high + 1e-8 or hi < high - 1e-8):
                    raise ValueError(f"{label} {name} band exceeds configured {axis} velocity limits")
    return [v / sum(w) for v in w]


def _stratified_magnitude(n, device, weights, bands):
    prob = torch.tensor([float(weights[k]) for k in SPEED_BAND_NAMES],
                        device=device, dtype=torch.float32)
    prob /= prob.sum()
    bins = torch.multinomial(prob, n, replacement=True)
    lows = torch.tensor([float(bands[k][0]) for k in SPEED_BAND_NAMES], device=device)[bins]
    highs = torch.tensor([float(bands[k][1]) for k in SPEED_BAND_NAMES], device=device)[bins]
    return lows + (highs - lows) * torch.rand(n, device=device)


def sample_mixed_commands(n: int, *, device: torch.device | str, weights: Mapping,
                          ranges: Mapping, min_linear_m_s: float = 0.15,
                          min_yaw_rad_s: float = 0.15,
                          speed_band_weights: Mapping | None = None,
                          linear_speed_bands_m_s: Mapping | None = None,
                          yaw_speed_bands_rad_s: Mapping | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    





    probs = validate_mixed_commands(weights, ranges, min_linear_m_s, min_yaw_rad_s)
    if n < 0:
        raise ValueError("n must be nonnegative")
    supplied = [speed_band_weights, linear_speed_bands_m_s, yaw_speed_bands_rad_s]
    if any(v is not None for v in supplied) and not all(v is not None for v in supplied):
        raise ValueError("Supply all three speed-band parameters or none")
    banded = all(v is not None for v in supplied)
    if banded:
        validate_speed_bands(speed_band_weights, linear_speed_bands_m_s,
                             yaw_speed_bands_rad_s, ranges, min_linear_m_s,
                             min_yaw_rad_s)
    p = torch.tensor(probs, dtype=torch.float32, device=device)
    mode = torch.multinomial(p, n, replacement=True)
    cmd = torch.zeros(n, 3, dtype=torch.float32, device=device)

    def magnitude(axis, bounds, minimum, positive=True):
        if banded:
            bands = yaw_speed_bands_rad_s if axis == 'yaw' else linear_speed_bands_m_s
            return _stratified_magnitude(n, device, speed_band_weights, bands)
        limit = float(bounds[1] if positive else -bounds[0])
        return minimum + (limit - minimum) * torch.rand(n, device=device)

    def positive(axis, bounds, minimum):
        return magnitude(axis, bounds, minimum, True)

    def negative(axis, bounds, minimum):
        return -magnitude(axis, bounds, minimum, False)

    def signed(axis, bounds, minimum):
        return torch.where(torch.rand(n, device=device) < .5,
                           positive(axis, bounds, minimum),
                           negative(axis, bounds, minimum))

    
    for idx, axis, column, sampler, minimum in (
        (1, 'lin_x', 0, positive, min_linear_m_s),
        (2, 'lin_x', 0, negative, min_linear_m_s),
        (3, 'lin_y', 1, positive, min_linear_m_s),
        (4, 'lin_y', 1, negative, min_linear_m_s),
        (5, 'yaw',   2, signed,   min_yaw_rad_s),
    ):
        mask = mode == idx
        cmd[:, column] = torch.where(mask, sampler(axis, ranges[axis], minimum), cmd[:, column])
    mask = mode == 6
    for column, axis, minimum in ((0, 'lin_x', min_linear_m_s),
                                  (1, 'lin_y', min_linear_m_s),
                                  (2, 'yaw', min_yaw_rad_s)):
        cmd[:, column] = torch.where(mask, signed(axis, ranges[axis], minimum), cmd[:, column])
    return cmd, mode
