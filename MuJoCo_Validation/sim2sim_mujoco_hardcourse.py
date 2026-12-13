







from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from datetime import datetime
import csv
import json
import math
from pathlib import Path
import queue
import re
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch

from .checkpoints import DEFAULT_CHECKPOINT, read_checkpoint, verify_playback_architecture
from .network import StateEstimationEncoderActorCritic
from .observations import NewestFirstHistory, one_step_observation

TERRAINS = (
    "flat", "pyramid_up", "pyramid_inverted", "boxy_grid", "random_rough",
    "mountain_up", "mountain_down", "rolling_hills", "sand_dunes_rigid",
    "box_climb_up", "box_step_down", "stairs_up", "stairs_down", "mixed_gauntlet",
)




COURSE_SECTIONS = (
    ("launch", 0.0, 3.0),
    ("uneven_ridges", 3.0, 12.0),
    ("tall_rigid_dunes", 12.0, 22.0),
    ("large_box_field", 22.0, 31.0),
    ("stairs_up_and_down", 31.0, 43.0),
    ("steep_ridge", 43.0, 53.0),
    ("rockfield", 53.0, 64.0),
    ("novel_compound_obstacles", 64.0, 86.0),
)


def course_section(x):
    for name, a, b in COURSE_SECTIONS:
        if a <= x < b:
            return name
    return "finish" if x >= 86 else "launch"


def _smooth01(x):
    x = np.clip(x, 0.0, 1.0)
    return x*x*(3.0-2.0*x)


def _section_window(x, a, b, ramp=0.65):
    return _smooth01((x-a)/ramp)*_smooth01((b-x)/ramp)


def _mixed_ground_height(x, y, seed=57001):
    
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    phase = (int(seed) % 997) * 0.01013
    h = np.zeros_like(x)
    
    w = _section_window(x, 3, 12)
    h += w*(0.045 + 0.032*np.sin(8.3*x+1.8*y+phase)
            + 0.017*np.sin(15.7*x-6.1*y+phase*0.7))
    
    w = _section_window(x, 12, 22, 1.0)
    h += w*(0.065 + 0.09*np.sin(2.1*x+0.7*np.sin(1.7*y+phase))
            + 0.026*np.sin(6.0*x-1.6*y+phase))
    
    
    t = x-31
    up = np.clip(np.floor(t / 0.80)+1, 0, 6)
    down = np.clip(np.floor((t-6.0) / 0.80)+1, 0, 6)
    h += np.where((x >= 31)&(x < 43), 0.075 * np.where(t<4.8, up, 6-down), 0.0)
    
    w = _section_window(x, 43, 53, 1.2)
    h += w*(0.31*np.sin(np.pi*(x-43)/10)**2 + 0.032*np.sin(5.4*x+2.4*y+phase))
    
    w = _section_window(x, 53, 64)
    h += w*(0.045 + 0.045*np.sin(8.0*x+5.1*y+phase)
            + 0.028*np.cos(12.1*x-8.8*y-phase))
    
    w = _section_window(x, 64, 86, 1.5)
    h += w*(0.095 + 0.09*np.sin(2.5*x + 0.9*np.sin(3.2*y+phase))
            + 0.035*np.sin(10.7*x-4.3*y+phase)
            + 0.028*np.cos(15.1*x+10.7*y+phase*0.3))
    return h


@lru_cache(maxsize=16)
def _course_boxes(seed=57001):
    
    rng = np.random.default_rng(int(seed))
    
    boxes = [
        
        (23.5, -0.55, 0.43, 0.54, 0.10),
        (25.5,  0.65, 0.58, 0.50, 0.12),
        (27.6, -0.12, 0.42, 0.65, 0.13),
        (29.3,  1.05, 0.58, 0.68, 0.15),
        (30.0, -1.35, 0.42, 0.50, 0.11),
    ]
    
    for a, b, count, hmin, hmax in ((54, 63, 9, 0.10, 0.15),
                                    (66, 84, 16, 0.10, 0.15)):
        for _ in range(count):
            cx = float(rng.uniform(a, b))
            cy = float(rng.uniform(-2.7, 2.7))
            hx = float(rng.uniform(0.16, 0.49))
            hy = float(rng.uniform(0.18, 0.48))
            ht = float(rng.uniform(hmin, hmax))
            boxes.append((cx,cy,hx,hy,ht))
    return tuple(boxes)




@lru_cache(maxsize=16)
def _course_mounds(seed=57001):
    




    rng = np.random.default_rng(int(seed) + 22037)
    anchors = (
        (14.2, -0.9, 1.75, 0.28),
        (19.4,  0.9, 1.65, 0.33),
        (46.6, -0.6, 2.00, 0.40),
        (51.2,  0.8, 1.50, 0.30),
        (70.6, -1.1, 1.80, 0.35),
        (79.0,  1.0, 1.90, 0.38),
    )
    
    return tuple((float(x), float(y + rng.uniform(-0.10, 0.10)),
                  float(radius * rng.uniform(0.97, 1.03)), float(height))
                 for x, y, radius, height in anchors)


def terrain_surface_height(terrain, x, y, seed=57001):
    
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    ground = terrain_height(terrain, x, y, seed=seed)
    if terrain == 'mixed_gauntlet':
        for cx,cy,hx,hy,ht in _course_boxes(seed):
            top = float(_mixed_ground_height(cx,cy,seed)) + ht
            over = (np.abs(x-cx) <= hx) & (np.abs(y-cy) <= hy)
            ground = np.where(over, np.maximum(ground, top), ground)
        
        
        for cx, cy, radius, height in _course_mounds(seed):
            base = float(_mixed_ground_height(cx, cy, seed))
            radial_sq = ((x - cx) / radius)**2 + ((y - cy) / radius)**2
            inside = radial_sq <= 1.0
            dome_top = base + height * np.sqrt(np.maximum(0.0, 1.0 - radial_sq))
            ground = np.where(inside, np.maximum(ground, dome_top), ground)
    return ground


def ease5(s: float) -> float:
    s = max(0.0, min(1.0, float(s)))
    return s ** 3 * (10.0 - 15.0 * s + 6.0 * s * s)


def terrain_height(terrain: str, x, y, seed: int = 57001):
    
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    
    s = np.clip((x - 0.75) / 0.60, 0.0, 1.0)
    progress = np.maximum(x - 0.75, 0.0)
    if terrain == "mixed_gauntlet":
        h = _mixed_ground_height(x, y, seed)
    elif terrain == "flat":
        h = np.zeros(np.broadcast_shapes(x.shape, y.shape), dtype=float)
    elif terrain in ("pyramid_up", "mountain_up"):
        grade = 0.14 if terrain == "pyramid_up" else 0.26
        h = grade * progress
    elif terrain in ("pyramid_inverted", "mountain_down"):
        grade = 0.14 if terrain == "pyramid_inverted" else 0.26
        h = -grade * progress
    elif terrain == "rolling_hills":
        h = s * 0.095 * (np.sin(2.8 * x) + 0.35 * np.sin(3.1 * y))
    elif terrain == "sand_dunes_rigid":
        h = s * 0.075 * (np.sin(5.0 * x + 0.6 * np.sin(2.0 * y))
                           + 0.25 * np.sin(2.3 * y))
    elif terrain == "random_rough":
        h = s * 0.038 * (np.sin(9.1 * x + 3.3 * y)
                            + 0.55 * np.sin(14.7 * x - 8.1 * y)
                            + 0.35 * np.cos(8.0 * y + 2.5 * x))
    elif terrain == "boxy_grid":
        gx = np.floor((x - 0.7) / 0.55)
        gy = np.floor(y / 0.55)
        blocks = ((np.sin(gx * 11.6 + gy * 6.12) * 15943.1) % 1.0)
        h = s * np.where(blocks > 0.52, 0.10 + 0.08 * blocks, 0.0)
    elif terrain == "box_climb_up":
        h = np.where(x >= 1.15, 0.14, 0.0) + np.where(x >= 2.3, 0.10, 0.0)
    elif terrain == "box_step_down":
        h = np.where(x >= 1.15, -0.12, 0.0) + np.where(x >= 2.3, -0.10, 0.0)
    elif terrain in ("stairs_up", "stairs_down"):
        steps = np.floor(np.maximum(x - 0.9, 0.0) / 0.45)
        sign = 1.0 if terrain == "stairs_up" else -1.0
        h = sign * 0.065 * np.minimum(steps, 6.0)
    else:
        raise ValueError(f"Unknown terrain: {terrain}")
    return h + np.zeros(np.broadcast_shapes(x.shape, y.shape))


def _fingerprint_warning(ckpt):
    
    names = ckpt["config"]["robot"]["joint_order"]
    if len(names) != 12 or len(set(names)) != 12:
        raise ValueError("Checkpoint must contain exactly twelve distinct joints")
    if list(ckpt.get("joint_order", [])) != list(names):
        raise ValueError("Checkpoint joint_order differs from its saved config")
    return list(names)


def _joint_property(value, joint_names, what):
    
    if isinstance(value, (int, float)):
        return np.full(len(joint_names), float(value), dtype=np.float64)
    if not isinstance(value, dict):
        raise ValueError(f"{what} must be scalar or joint-name mapping, got {type(value)}")
    out = []
    for name in joint_names:
        if name in value:
            out.append(float(value[name])); continue
        matches = [v for pattern, v in value.items() if re.fullmatch(pattern, name)]
        if len(matches) != 1:
            raise ValueError(f"{what}: {name} matches {len(matches)} patterns")
        out.append(float(matches[0]))
    return np.asarray(out, dtype=np.float64)


@dataclass
class Stage:
    model: object
    data: object
    root_id: int
    qpos_addr: np.ndarray
    qvel_addr: np.ndarray
    foot_body_ids: dict
    ground_geom_id: int
    collision_geom_ids: frozenset


def build_mujoco_stage(ckpt, mjcf: Path, terrain: str, *, friction: float, course_seed: int = 57001):
    
    import mujoco
    original = mjcf.resolve(strict=True)
    root = ET.parse(str(original)).getroot()
    if root.tag != "mujoco":
        raise ValueError(f"Expected MJCF <mujoco> root, got <{root.tag}>")
    names = _fingerprint_warning(ckpt)
    
    
    for node in list(root.findall("actuator")):
        root.remove(node)
    
    
    for node in list(root.findall("keyframe")):
        root.remove(node)
    actuators = ET.SubElement(root, "actuator")
    for name in names:
        ET.SubElement(actuators, "motor", name="sim2sim_" + name,
                      joint=name, gear="1", ctrllimited="true",
                      ctrlrange="-100000 100000")
    world = root.find("worldbody")
    if world is None:
        world = ET.SubElement(root, "worldbody")
    terrain_min = 0.0
    box_names = []
    mound_names = []
    values = None
    if terrain == "flat":
        ET.SubElement(world, "geom", name="sim2sim_terrain", type="plane",
                      size="20 20 0.1", pos="0 0 0",
                      friction=f"{friction} 0.005 0.0001",
                      rgba="0.58 0.48 0.34 1")
    else:
        if terrain == "mixed_gauntlet":
            ncol, nrow = 1901, 201  
            xs, ys = np.linspace(-5, 90, ncol), np.linspace(-5, 5, nrow)
        else:
            ncol, nrow = 641, 201  
            xs, ys = np.linspace(-16, 16, ncol), np.linspace(-5, 5, nrow)
        xx, yy = np.meshgrid(xs, ys)
        raw = terrain_height(terrain, xx, yy, seed=course_seed)
        terrain_min, terrain_max = float(raw.min()), float(raw.max())
        amplitude = max(0.001, terrain_max - terrain_min)
        values = np.clip((raw - terrain_min) / amplitude, 0.0, 1.0)
        asset = root.find("asset")
        if asset is None:
            asset = ET.Element("asset")
            root.insert(0, asset)
        half_x, half_y = (47.5, 5) if terrain == "mixed_gauntlet" else (16, 5)
        ET.SubElement(asset, "hfield", name="sim2sim_hfield", nrow=str(nrow),
                      ncol=str(ncol), size=f"{half_x} {half_y} {amplitude:.8f} 0.10")
        ET.SubElement(world, "geom", name="sim2sim_terrain", type="hfield",
                      hfield="sim2sim_hfield",
                      pos=f"{42.5 if terrain == 'mixed_gauntlet' else 0.0} 0 {terrain_min:.8f}",
                      friction=f"{friction} 0.005 0.0001",
                      rgba="0.60 0.48 0.31 1")
    if terrain == "mixed_gauntlet":
        for index, (cx,cy,hx,hy,ht) in enumerate(_course_boxes(course_seed)):
            base = float(_mixed_ground_height(cx,cy,course_seed))
            name = f"sim2sim_course_block_{index:03d}"
            box_names.append(name)
            
            ET.SubElement(world, "geom", name=name, type="box",
                          size=f"{hx:.6f} {hy:.6f} {ht/2:.6f}",
                          pos=f"{cx:.6f} {cy:.6f} {base+ht/2:.6f}",
                          friction=f"{friction} 0.005 0.0001",
                          contype="1", conaffinity="1",
                          rgba=f"{0.47+(index%3)*0.08:.3f} 0.43 0.36 1")
    if terrain == "mixed_gauntlet":
        for index, (cx, cy, radius, height) in enumerate(_course_mounds(course_seed)):
            base = float(_mixed_ground_height(cx, cy, course_seed))
            name = f"sim2sim_round_mound_{index:03d}"
            mound_names.append(name)
            
            
            ET.SubElement(world, "geom", name=name, type="ellipsoid",
                          size=f"{radius:.6f} {radius:.6f} {height:.6f}",
                          pos=f"{cx:.6f} {cy:.6f} {base:.6f}",
                          contype="1", conaffinity="1",
                          friction=f"{friction} 0.005 0.0001",
                          rgba="0.33 0.46 0.30 1")
    
    with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", prefix=".sim2sim_",
                                     dir=str(original.parent), delete=False) as temp:
        temporary = Path(temp.name)
        ET.ElementTree(root).write(temp, encoding="unicode", xml_declaration=False)
    try:
        model = mujoco.MjModel.from_xml_path(str(temporary))
    finally:
        temporary.unlink(missing_ok=True)
    if terrain != "flat":
        hfid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_HFIELD, "sim2sim_hfield")
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "sim2sim_terrain")
        if hfid < 0 or gid < 0:
            raise RuntimeError("Temporary hfield was not compiled")
        start = int(model.hfield_adr[hfid]); count = int(model.hfield_nrow[hfid] * model.hfield_ncol[hfid])
        assert values is not None and count == values.size
        model.hfield_data[start:start+count] = values.ravel()
    else:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "sim2sim_terrain")
        if gid < 0: raise RuntimeError("Flat ground plane was not compiled")
    collision_geoms = {gid}
    for name in (*box_names, *mound_names):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if bid < 0:
            raise RuntimeError(f"Missing generated course collision geom {name}")
        collision_geoms.add(bid)
    
    
    for i in range(model.ngeom):
        if int(model.geom_bodyid[i]) == 0 and i not in collision_geoms:
            model.geom_contype[i] = 0
            model.geom_conaffinity[i] = 0
            model.geom_rgba[i, 3] = 0.0
    h = ckpt["config"]["robot"]
    joints = []
    qpos, qvel = [], []
    for i, name in enumerate(names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"Missing exact policy joint in MJCF: {name}")
        if int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError(f"Policy joint is not a hinge: {name}")
        qpos.append(int(model.jnt_qposadr[jid]))
        qvel.append(int(model.jnt_dofadr[jid]))
        joints.append(jid)
        
        model.jnt_limited[jid] = 1
        model.jnt_range[jid, :] = (float(h["joint_lower"][i]), float(h["joint_upper"][i]))
    if len(set(qpos)) != 12 or len(set(qvel)) != 12:
        raise RuntimeError("MuJoCo joints have overlapping qpos or DoF addresses")
    if int(model.nu) != 12:
        raise ValueError(f"Expected exactly 12 torque actuators; MJCF has {model.nu}. Remove included actuators.")
    for i, name in enumerate(names):
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "sim2sim_" + name)
        if aid != i:
            raise RuntimeError(f"Actuator order mismatch: {name}, expected {i}, received {aid}")
        if (int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT)
                or int(model.actuator_trnid[aid, 0]) != joints[i]
                or abs(float(model.actuator_gear[aid, 0]) - 1.0) > 1e-8):
            raise RuntimeError(f"Torque transmission not one-to-one: {name}")
    phys = h["physical_model"]
    armature = _joint_property(phys["armature"], names, "armature")
    viscous = _joint_property(phys["viscous_friction"], names, "viscous_friction")
    coulomb = _joint_property(phys["friction"], names, "friction")
    if np.any(armature < 0) or np.any(viscous < 0) or np.any(coulomb < 0):
        raise ValueError("PACE actuator properties must be nonnegative")
    for i, j in enumerate(qvel):
        
        model.dof_armature[j] = armature[i]
        model.dof_damping[j] = viscous[i]
        model.dof_frictionloss[j] = coulomb[i]
    model.opt.timestep = float(ckpt["config"]["control"]["physics_dt_s"])
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    root_name = h.get("root_body_name", "base_link")
    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_name)
    if root_id < 0:
        raise ValueError(f"Root body {root_name!r} not in MuJoCo XML")
    free = [j for j in range(model.njnt) if
            int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
            and int(model.jnt_bodyid[j]) == root_id]
    if len(free) != 1:
        raise ValueError(f"Expected free joint on root body {root_name}, found {len(free)}")
    foot_body_ids = {}
    for leg in ("BL", "BR", "FL", "FR"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, leg + "_foot")
        if bid >= 0: foot_body_ids[leg] = bid
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    free_adr = int(model.jnt_qposadr[free[0]])
    data.qpos[free_adr:free_adr+3] = (0.0, 0.0, float(h["spawn_height_m"]))
    data.qpos[free_adr+3:free_adr+7] = (1.0, 0.0, 0.0, 0.0)
    for i, addr in enumerate(qpos):
        data.qpos[addr] = float(h["stand_q"][i])
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)
    
    if not np.isfinite(data.qpos).all():
        raise FloatingPointError("Nonfinite starting MuJoCo state")
    print(f"SIM2SIM_MODEL terrain={terrain} nq={model.nq} nv={model.nv} nu={model.nu} "
          f"mass_kg={float(model.body_mass.sum()):.4f} dt={model.opt.timestep} "
          f"root={root_name} feet={list(foot_body_ids)}", flush=True)
    print("SIM2SIM_PACE joint | armature | viscous | dry | q_lower | q_upper", flush=True)
    for i, name in enumerate(names):
        print(f"  {name:17s} {armature[i]:.6f} {viscous[i]:.6f} {coulomb[i]:.6f} "
              f"{float(h['joint_lower'][i]):+.4f} {float(h['joint_upper'][i]):+.4f}", flush=True)
    if terrain == "mixed_gauntlet":
        print(f"MIXED_COURSE seed={course_seed} sections={len(COURSE_SECTIONS)} "
              f"colliding_blocks={len(box_names)} round_mounds={len(mound_names)} length_m=90", flush=True)
        for name, lo, hi in COURSE_SECTIONS:
            print(f"  COURSE {lo:5.1f}-{hi:5.1f} m {name}", flush=True)
    return Stage(model, data, root_id, np.asarray(qpos), np.asarray(qvel), foot_body_ids,
                 gid, frozenset(collision_geoms))


class X11HeldNumpad:
    






    KEYSYMS = {"kp8": 0xffb8, "kp2": 0xffb2, "kp4": 0xffb4,
               "kp6": 0xffb6, "kp7": 0xffb7, "kp9": 0xffb9}
    FALLBACK_KEYSYMS = {"kp8": 0xff97, "kp2": 0xff99, "kp4": 0xff96,
                        "kp6": 0xff98, "kp7": 0xff95, "kp9": 0xff9a}

    def __init__(self):
        import ctypes
        import ctypes.util
        import os
        self.ct = ctypes
        self.os = os
        libname = ctypes.util.find_library("X11")
        if not libname:
            raise RuntimeError("libX11 not installed: numpad key-release polling needs X11/XWayland")
        self.x = ctypes.CDLL(libname)
        voidp = ctypes.c_void_p
        ulong = ctypes.c_ulong
        self.x.XOpenDisplay.argtypes = [ctypes.c_char_p]
        self.x.XOpenDisplay.restype = voidp
        self.x.XCloseDisplay.argtypes = [voidp]
        self.x.XDefaultRootWindow.argtypes = [voidp]
        self.x.XDefaultRootWindow.restype = ulong
        self.x.XInternAtom.argtypes = [voidp, ctypes.c_char_p, ctypes.c_int]
        self.x.XInternAtom.restype = ulong
        self.x.XKeysymToKeycode.argtypes = [voidp, ulong]
        self.x.XKeysymToKeycode.restype = ctypes.c_uint
        self.x.XQueryKeymap.argtypes = [voidp, voidp]
        self.x.XQueryKeymap.restype = ctypes.c_int
        self.x.XGetWindowProperty.argtypes = [voidp, ulong, ulong, ctypes.c_long,
                                              ctypes.c_long, ctypes.c_int, ulong,
                                              ctypes.POINTER(ulong), ctypes.POINTER(ctypes.c_int),
                                              ctypes.POINTER(ulong), ctypes.POINTER(ulong),
                                              ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte))]
        self.x.XGetWindowProperty.restype = ctypes.c_int
        self.x.XFree.argtypes = [voidp]
        self.dpy = self.x.XOpenDisplay(None)
        if not self.dpy:
            raise RuntimeError("XOpenDisplay failed. Run from local X11/XWayland desktop session, not SSH without display")
        self.root = self.x.XDefaultRootWindow(self.dpy)
        self.atom_active = self.x.XInternAtom(self.dpy, b"_NET_ACTIVE_WINDOW", 0)
        self.atom_pid = self.x.XInternAtom(self.dpy, b"_NET_WM_PID", 0)
        self.codes = {}
        for key, keysym in self.KEYSYMS.items():
            code = int(self.x.XKeysymToKeycode(self.dpy, keysym))
            if not code:
                code = int(self.x.XKeysymToKeycode(self.dpy, self.FALLBACK_KEYSYMS[key]))
            if not 8 <= code <= 255:
                raise RuntimeError(f"Physical numpad key {key} is not mapped on this X display")
            self.codes[key] = code
        if self._prop(self.root, self.atom_active) is None:
            print("KEYBOARD_NOTICE no active X11 window yet; click the MuJoCo viewer to enable controls", flush=True)
        print("KEYBOARD X11_HOLD_READY " + str(self.codes), flush=True)

    def _prop(self, window, atom):
        c = self.ct
        typ, fmt, num, after = c.c_ulong(), c.c_int(), c.c_ulong(), c.c_ulong()
        ret = c.POINTER(c.c_ubyte)()
        status = self.x.XGetWindowProperty(self.dpy, int(window), int(atom),
                                            0, 1, 0, 0,
                                            c.byref(typ), c.byref(fmt),
                                            c.byref(num), c.byref(after), c.byref(ret))
        try:
            if status != 0 or fmt.value != 32 or num.value < 1 or not ret:
                return None
            return int(c.cast(ret, c.POINTER(c.c_ulong))[0])
        finally:
            if ret:
                self.x.XFree(ret)

    def viewer_focused(self):
        active = self._prop(self.root, self.atom_active)
        if not active:
            return False
        pid = self._prop(active, self.atom_pid)
        return pid == self.os.getpid()

    def pressed(self):
        if not self.viewer_focused():
            return set()
        buf = self.ct.create_string_buffer(32)
        self.x.XQueryKeymap(self.dpy, buf)
        raw = buf.raw
        return {key for key, code in self.codes.items()
                if raw[code >> 3] & (1 << (code & 7))}

    def close(self):
        if getattr(self, "dpy", None):
            self.x.XCloseDisplay(self.dpy)
            self.dpy = None


class Commands:
    
    DRIVE_KEYS = frozenset(("kp8", "kp2", "kp4", "kp6", "kp7", "kp9"))

    def __init__(self, initial_speed: float):
        self.speed = float(initial_speed)
        self.events = queue.SimpleQueue()
        self.keys = set()
        self.keyboard = None

    def callback(self, keycode):
        
        
        try:
            keycode = int(keycode)
            key = chr(keycode).lower()
        except (ValueError, TypeError):
            return
        if key in ("u", "j", "0", "c", "1", " "):
            self.events.put(key)

    def start_held_keys(self):
        self.keyboard = X11HeldNumpad()

    def stop_held_keys(self):
        if self.keyboard is not None:
            self.keyboard.close()
            self.keyboard = None

    def update_held_keys(self):
        self.keys = self.keyboard.pressed() if self.keyboard is not None else set()

    def read(self):
        pending = []
        while True:
            try:
                pending.append(self.events.get_nowait())
            except queue.Empty:
                break
        return pending

    def handle_drive_key(self, key):
        if key == "u":
            self.speed = min(1.5, round(self.speed + 0.1, 10))
        elif key == "j":
            self.speed = max(0.0, round(self.speed - 0.1, 10))
        elif key == "0":
            self.keys.clear()

    def command(self):
        vec = np.array([
            int("kp8" in self.keys)-int("kp2" in self.keys),
            int("kp4" in self.keys)-int("kp6" in self.keys),
            int("kp7" in self.keys)-int("kp9" in self.keys),
        ], dtype=float)
        norm = max(1.0, math.hypot(vec[0], vec[1]))
        vec[:2] /= norm
        return self.speed * vec


class StateEstimationEncoderController:
    def __init__(self, checkpoint, model, stage: Stage, device: str, args):
        self.ckpt = checkpoint
        self.net = model
        self.stage = stage
        self.args = args
        self.device = torch.device(device)
        self.cfg = checkpoint["config"]
        self.names = checkpoint["joint_order"]
        self.h = checkpoint["config"]["robot"]
        self.stand = np.asarray(self.h["stand_q"], dtype=np.float64)
        self.crouch = np.asarray(self.h["crouch_q"], dtype=np.float64)
        self.lo = np.asarray(self.h["joint_lower"], dtype=np.float64)
        self.hi = np.asarray(self.h["joint_upper"], dtype=np.float64)
        self.kp = np.asarray(self.h["kp"], dtype=np.float64)
        self.kd = np.asarray(self.h["kd"], dtype=np.float64)
        self.effort = np.asarray(self.h["torque_limit"], dtype=np.float64)
        self.scale = float(self.h["action_scale"])
        phys = self.h["physical_model"]
        self.saturation = _joint_property(phys["saturation_effort"], self.names, "saturation_effort")
        self.velocity_limit = _joint_property(phys["velocity_limit"], self.names, "velocity_limit")
        if np.any(self.saturation <= 0) or np.any(self.velocity_limit <= 0):
            raise ValueError("Invalid DC motor curve values")
        
        lo_delay, hi_delay = (int(x) for x in phys["command_delay_physics_steps"])
        if not lo_delay <= args.delay_steps <= hi_delay:
            raise ValueError(f"Requested delay {args.delay_steps} not in trained [{lo_delay},{hi_delay}]")
        self.delayed = deque([self.stand.copy() for _ in range(args.delay_steps+1)],
                             maxlen=args.delay_steps+1)
        self.hist = NewestFirstHistory(1, device=self.device)
        self.prev_action = np.zeros(12, dtype=np.float32)
        self.target = self.stand.copy()
        self.mode = "POLICY"
        self.phase_t = 0.0
        self.phase_start = self.stand.copy()
        self.phase_goal = self.stand.copy()
        self.last_target = self.stand.copy()
        self.last_action = np.zeros(12, dtype=float)
        self.command = np.zeros(3, dtype=float)
        self.last_torque = np.zeros(12, dtype=float)
        self.latest_clipping = np.zeros(12, dtype=bool)
        self.last_contact_count = 0
        self._observe_and_push()

    def qdq(self):
        d = self.stage.data
        return d.qpos[self.stage.qpos_addr].copy(), d.qvel[self.stage.qvel_addr].copy()

    def body_velocity(self):
        import mujoco
        velocity = np.zeros(6, dtype=np.float64)
        
        mujoco.mj_objectVelocity(self.stage.model, self.stage.data,
                                 mujoco.mjtObj.mjOBJ_XBODY, self.stage.root_id,
                                 velocity, 1)
        return velocity[:3].copy(), velocity[3:].copy()

    def projected_gravity(self):
        R = self.stage.data.xmat[self.stage.root_id].reshape((3, 3))
        return R.T @ np.array([0.0, 0.0, -1.0])

    def _observe_and_push(self):
        q, dq = self.qdq()
        ang, _ = self.body_velocity()
        cmd = torch.as_tensor(self.command.reshape(1,3), device=self.device, dtype=torch.float32)
        x = one_step_observation(
            cmd,
            torch.as_tensor(ang.reshape(1,3), device=self.device, dtype=torch.float32),
            torch.as_tensor(self.projected_gravity().reshape(1,3), device=self.device, dtype=torch.float32),
            torch.as_tensor(q.reshape(1,12), device=self.device, dtype=torch.float32),
            torch.as_tensor(dq.reshape(1,12), device=self.device, dtype=torch.float32),
            torch.as_tensor(self.stand, device=self.device, dtype=torch.float32),
            torch.as_tensor(self.prev_action.reshape(1,12), device=self.device, dtype=torch.float32),
            training=False, noise=False, config=self.cfg)
        self.hist.push(x)

    def start_pose(self, kind):
        q, _ = self.qdq()
        self.mode = "CROUCH" if kind == "c" else "STAND"
        self.phase_t = 0.0
        self.phase_start = q.copy()
        self.phase_goal = np.clip(self.crouch if kind == "c" else self.stand, self.lo, self.hi)
        self.last_target = q.copy()
        self.command[:] = 0.0
        print(f"MODE {self.mode}: quintic trajectory {self.args.pose_seconds:.2f}s", flush=True)

    def start_policy(self):
        q, _ = self.qdq()
        self.mode = "TAKEOVER"
        self.phase_t = 0.0
        self.phase_start = q.copy()
        self.last_target = q.copy()
        print(f"MODE TAKEOVER: blend to policy {self.args.takeover_seconds:.2f}s", flush=True)

    @torch.inference_mode()
    def update(self, cmd):
        self.command = np.array(cmd if self.mode in ("POLICY", "TAKEOVER") else (0,0,0), dtype=float)
        
        
        cmd_scaled = self.command * np.asarray(self.cfg["observation"]["commands_scale"])
        self.hist.history[:, :3] = torch.as_tensor(cmd_scaled.reshape(1, 3),
                                                   device=self.device, dtype=torch.float32)
        self.phase_t += float(self.cfg["control"]["policy_dt_s"])
        was_blending_or_manual = self.mode != "POLICY"
        if self.mode in ("POLICY", "TAKEOVER"):
            action = self.net.act_inference(self.hist.history).detach().cpu().numpy()[0]
            if not np.isfinite(action).all():
                raise FloatingPointError("Nonfinite 12-DoF state estimation policy output")
            desired = self.stand + self.scale * action
            
            if self.args.clamp_targets:
                desired = np.clip(desired, self.lo, self.hi)
            if self.mode == "TAKEOVER":
                b = ease5(self.phase_t / self.args.takeover_seconds)
                desired = self.phase_start + b * (desired - self.phase_start)
                if self.phase_t >= self.args.takeover_seconds:
                    self.mode = "POLICY"
            self.prev_action = action.astype(np.float32)
        else:
            desired = self.phase_goal
            if self.mode in ("CROUCH", "STAND"):
                b = ease5(self.phase_t / self.args.pose_seconds)
                desired = self.phase_start + b * (self.phase_goal - self.phase_start)
                if self.phase_t >= self.args.pose_seconds:
                    self.mode = "HOLD"
            self.prev_action = ((desired - self.stand)/self.scale).astype(np.float32)
        
        if was_blending_or_manual:
            step = self.args.max_joint_speed * float(self.cfg["control"]["policy_dt_s"])
            desired = self.last_target + np.clip(desired - self.last_target, -step, step)
        self.last_target = desired.copy()
        self.target = desired.copy()
        self.last_action = self.prev_action.copy()

    def apply_motor(self):
        q, dq = self.qdq()
        
        self.delayed.append(self.target.copy())
        target = self.delayed[0]
        tau_des = self.kp * (target - q) - self.kd * dq
        
        corner_v = self.velocity_limit * (1.0 + self.effort/self.saturation)
        velocity = np.clip(dq, -corner_v, corner_v)
        upper = np.minimum(self.saturation*(1.0 - velocity/self.velocity_limit), self.effort)
        lower = np.maximum(self.saturation*(-1.0 - velocity/self.velocity_limit), -self.effort)
        tau = np.minimum(np.maximum(tau_des, lower), upper)
        self.last_torque = tau.copy()
        self.latest_clipping = np.abs(tau - tau_des) > 1e-4
        self.stage.data.ctrl[:12] = tau

    def step_physics(self):
        import mujoco
        self.apply_motor()
        mujoco.mj_step(self.stage.model, self.stage.data)
        if not np.isfinite(self.stage.data.qpos).all() or not np.isfinite(self.stage.data.qvel).all():
            raise FloatingPointError("MuJoCo nonfinite state; aborting validation")

    def snapshot(self, terrain, course_seed=57001):
        d = self.stage.data
        root = self.stage.root_id
        R = d.xmat[root].reshape(3, 3)
        roll = math.atan2(R[2,1], R[2,2])
        pitch = math.asin(np.clip(-R[2,0], -1, 1))
        ang, lin = self.body_velocity()
        q, dq = self.qdq()
        ground = float(terrain_surface_height(terrain, d.xpos[root,0], d.xpos[root,1], seed=course_seed))
        contact_count = int(d.ncon)
        foot_contact = {leg: False for leg in self.stage.foot_body_ids}
        collision_geoms = self.stage.collision_geom_ids
        
        
        for k in range(contact_count):
            con = d.contact[k]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in collision_geoms:
                other_geom = g2
            elif g2 in collision_geoms:
                other_geom = g1
            else:
                continue
            owner = int(self.stage.model.geom_bodyid[other_geom])
            for leg, foot_id in self.stage.foot_body_ids.items():
                body = owner
                while body > 0 and body != foot_id:
                    body = int(self.stage.model.body_parentid[body])
                if body == foot_id:
                    foot_contact[leg] = True
        foot_heights = {"contact_" + leg: int(touched) for leg, touched in foot_contact.items()}
        for leg, bid in self.stage.foot_body_ids.items():
            pos = d.xpos[bid]
            foot_heights["foot_" + leg + "_body_z_minus_ground_m"] = float(
                pos[2] - terrain_surface_height(terrain, pos[0], pos[1], seed=course_seed))
        row = {
            "sim_t_s": float(d.time), "terrain": terrain, "mode": self.mode,
            "course_section": course_section(float(d.xpos[root, 0])) if terrain == "mixed_gauntlet" else terrain,
            "base_x_w_m": float(d.xpos[root, 0]), "base_y_w_m": float(d.xpos[root, 1]),
            "cmd_vx_m_s": float(self.command[0]), "cmd_vy_m_s": float(self.command[1]),
            "cmd_yaw_rad_s": float(self.command[2]), "actual_vx_b_m_s": float(lin[0]),
            "actual_vy_b_m_s": float(lin[1]), "actual_yaw_b_rad_s": float(ang[2]),
            "base_z_w_m": float(d.xpos[root,2]),
            "base_height_above_terrain_m": float(d.xpos[root,2]-ground),
            "roll_deg": math.degrees(roll), "pitch_deg": math.degrees(pitch),
            "contacts_total": contact_count,
            "feet_in_ground_contact": int(sum(foot_contact.values())),
            "max_abs_joint_vel_rad_s": float(np.max(np.abs(dq))),
            "max_abs_tau_Nm": float(np.max(np.abs(self.last_torque))),
            "torque_clipped_joints": int(self.latest_clipping.sum()),
            "joint_limit_violations": int(np.logical_or(q < self.lo-1e-3, q > self.hi+1e-3).sum()),
            **foot_heights,
        }
        return row




def _quadruped_speed_sidebar(viewer_obj, row):
    




    import mujoco
    import math

    vx_c = float(row["cmd_vx_m_s"])
    vy_c = float(row["cmd_vy_m_s"])
    yaw_c = float(row["cmd_yaw_rad_s"])
    vx_a = float(row["actual_vx_b_m_s"])
    vy_a = float(row["actual_vy_b_m_s"])
    yaw_a = float(row["actual_yaw_b_rad_s"])
    planar_c = math.hypot(vx_c, vy_c)
    planar_a = math.hypot(vx_a, vy_a)

    labels = (
        "QUADRUPED | BODY-FRAME SPEED\n"
        "Mode\n"
        "Forward vx (m/s)\n"
        "Lateral vy (m/s)\n"
        "Planar |v| (m/s)\n"
        "Yaw (rad/s)\n"
        "vx error: cmd-act (m/s)\n"
        "Sim time (s)"
    )
    values = (
        "COMMAND / ACTUAL\n"
        f"{row['mode']}\n"
        f"{vx_c:+.2f} / {vx_a:+.2f}\n"
        f"{vy_c:+.2f} / {vy_a:+.2f}\n"
        f"{planar_c:.2f} / {planar_a:.2f}\n"
        f"{yaw_c:+.2f} / {yaw_a:+.2f}\n"
        f"{vx_c - vx_a:+.2f}\n"
        f"{float(row['sim_t_s']):.1f}"
    )
    
    viewer_obj.set_texts((
        mujoco.mjtFontScale.mjFONTSCALE_150.value,
        mujoco.mjtGridPos.mjGRID_TOPRIGHT.value,
        labels,
        values,
    ))


def run_scenario(ckpt, net, mjcf, terrain, args, out_csv: Path, show_viewer: bool):
    import mujoco
    stage = build_mujoco_stage(ckpt, mjcf, terrain, friction=args.ground_friction,
                               course_seed=args.course_seed)
    controller = StateEstimationEncoderController(ckpt, net, stage, args.device, args)
    commands = Commands(args.speed)
    if args.command is not None:
        fixed_command = np.asarray(args.command, dtype=float)
    else:
        fixed_command = np.zeros(3)
    if not show_viewer:
        commands.axes = [0,0,0]
    viewer_obj = None
    if show_viewer:
        import mujoco.viewer
        viewer_obj = mujoco.viewer.launch_passive(stage.model, stage.data,
                                                   key_callback=commands.callback,
                                                   show_left_ui=False,
                                                   show_right_ui=False)
        try:
            commands.start_held_keys()
        except Exception:
            viewer_obj.close()
            raise
        
        
        if not callable(getattr(viewer_obj, "set_texts", None)):
            commands.stop_held_keys()
            viewer_obj.close()
            raise RuntimeError(
                "Installed MuJoCo viewer has no Handle.set_texts API; "
                "speed sidebar needs a viewer version that supports native text overlays. "
                "Check: python -c 'import mujoco, mujoco.viewer; "
                "print(mujoco.__version__, hasattr(mujoco.viewer.Handle, \"set_texts\"))'"
            )
        
        with viewer_obj.lock():
            viewer_obj.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer_obj.cam.trackbodyid = stage.root_id
            viewer_obj.cam.distance = 4.5 if terrain == "mixed_gauntlet" else 2.5
            viewer_obj.cam.elevation = -18
            viewer_obj.cam.azimuth = 130
        viewer_obj.sync()
        if stage.ground_geom_id >= 0 and hasattr(viewer_obj, "update_hfield"):
            hfid = mujoco.mj_name2id(stage.model, mujoco.mjtObj.mjOBJ_HFIELD, "sim2sim_hfield")
            viewer_obj.update_hfield(hfid)
        print("HELD CONTROLS: hold NumPad 8/2 forward/back, 4/6 lateral, 7/9 yaw"
              " | RELEASE to stop | U/J speed | 0 stop"
              " | C crouch | SPACE stand | 1 policy", flush=True)
        print("Use your local Ubuntu X11/XWayland session and focus the MuJoCo viewer.", flush=True)
    policy_dt = float(ckpt["config"]["control"]["policy_dt_s"])
    physics_dt = float(stage.model.opt.timestep)
    decimation = int(ckpt["config"]["control"]["decimation"])
    if abs(policy_dt - physics_dt * decimation) > 1e-8:
        raise ValueError(f"Physics/policy timing mismatch: {policy_dt} vs {physics_dt}*{decimation}")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    last_section = None
    t_wall = time.monotonic()
    nsteps = int(math.ceil(args.seconds / policy_dt))
    try:
        with out_csv.open("w", newline="") as stream:
            writer = None
            for k in range(nsteps):
                if viewer_obj and not viewer_obj.is_running(): break
                if viewer_obj:
                    for key in commands.read():
                        if key == "c": controller.start_pose("c")
                        elif key == " ": controller.start_pose("space")
                        elif key == "1": controller.start_policy()
                        else: commands.handle_drive_key(key)
                    commands.update_held_keys()
                    if commands.keys and controller.mode not in ("POLICY", "TAKEOVER"):
                        controller.start_policy()
                    cmd = commands.command()
                else:
                    cmd = fixed_command
                controller.update(cmd)
                for _ in range(decimation): controller.step_physics()
                controller._observe_and_push()
                row = controller.snapshot(terrain, course_seed=args.course_seed)
                if terrain == "mixed_gauntlet" and row["course_section"] != last_section:
                    last_section = row["course_section"]
                    print(f"COURSE_ENTRY section={last_section} x={row['base_x_w_m']:.2f}m", flush=True)
                rows.append(row)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
                if viewer_obj:
                    
                    if k % 5 == 0:
                        _quadruped_speed_sidebar(viewer_obj, row)
                    viewer_obj.sync()
                    
                    remaining = t_wall + (k+1)*policy_dt - time.monotonic()
                    if remaining > 0: time.sleep(remaining)
                if k % 250 == 0:
                    print(f"SIM2SIM {terrain} t={row['sim_t_s']:.2f}s mode={row['mode']} "
                          f"base_h={row['base_height_above_terrain_m']:.3f}m "
                          f"pitch={row['pitch_deg']:+.1f}deg "
                          f"vx={row['actual_vx_b_m_s']:+.2f}m/s", flush=True)
    finally:
        commands.stop_held_keys()
        if viewer_obj is not None: viewer_obj.close()
    if not rows:
        raise RuntimeError("No MuJoCo transitions generated")
    
    cmd = np.asarray([r["cmd_vx_m_s"] for r in rows])
    act = np.asarray([r["actual_vx_b_m_s"] for r in rows])
    moving = np.abs(cmd) > 0.1
    summary = {
        "checkpoint_iteration": int(ckpt["iteration"]),
        "terrain": terrain, "simulated_seconds": round(float(rows[-1]["sim_t_s"]), 3),
        "mean_abs_pitch_deg": round(float(np.mean(np.abs([r["pitch_deg"] for r in rows]))), 3),
        "mean_height_above_terrain_m": round(float(np.mean([r["base_height_above_terrain_m"] for r in rows])), 4),
        "mean_torque_clipped_joints": round(float(np.mean([r["torque_clipped_joints"] for r in rows])), 3),
        "max_abs_pitch_deg": round(float(max(abs(r["pitch_deg"]) for r in rows)), 3),
        "four_foot_contact_fraction": round(float(np.mean([r["feet_in_ground_contact"] == 4 for r in rows])), 4) if stage.foot_body_ids.keys() >= {"BL", "BR", "FL", "FR"} else None,
        "fraction_joint_limit_violations": round(float(np.mean([r["joint_limit_violations"]>0 for r in rows])), 4),
        "vx_tracking_rmse_m_s": round(float(np.sqrt(np.mean((cmd[moving]-act[moving])**2))), 4) if moving.any() else None,
        "max_x_w_m": round(max(float(r["base_x_w_m"]) for r in rows), 3),
        "course_sections_entered": list(dict.fromkeys(r["course_section"] for r in rows)),
        "csv": str(out_csv),
    }
    print("SIM2SIM_SUMMARY " + json.dumps(summary, sort_keys=True), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description="Validate the state estimation policy in MuJoCo.")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Policy checkpoint path")
    p.add_argument("--mjcf", type=Path, default=None, help="Exact Quadruped MuJoCo XML")
    p.add_argument("--terrain", choices=TERRAINS, default="mixed_gauntlet")
    p.add_argument("--batch", action="store_true", help="Run all terrains headlessly and write summary.json")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--check", action="store_true", help="Validate model/checkpoint and exit without rollout")
    p.add_argument("--device", default="cpu", help="PyTorch inference device (cpu avoids GPU contention)")
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--command", type=float, nargs=3, default=None,
                   metavar=("VX", "VY", "YAW"), help="Headless fixed command")
    p.add_argument("--speed", type=float, default=0.5)
    p.add_argument("--ground-friction", type=float, default=0.8)
    p.add_argument("--course-seed", type=int, default=57001,
                   help="Seed for deterministic unseen obstacle placements on mixed_gauntlet")
    p.add_argument("--delay-steps", type=int, default=1)
    p.add_argument("--pose-seconds", type=float, default=2.5)
    p.add_argument("--takeover-seconds", type=float, default=1.5)
    p.add_argument("--max-joint-speed", type=float, default=2.5)
    p.add_argument("--clamp-targets", action="store_true",
                   help="Opt-in safety override; NOT Newton's raw JointPositionAction semantics")
    p.add_argument("--out-dir", type=Path, default=None)
    a = p.parse_args()
    if a.course_seed < 0:
        p.error("course-seed must be nonnegative")
    if a.seconds <= 0 or a.speed <= 0 or a.ground_friction <= 0 or min(a.pose_seconds,a.takeover_seconds,a.max_joint_speed)<=0:
        p.error("seconds, speed, ground friction and interpolation arguments must be positive")
    try:
        import mujoco
    except ImportError as e:
        p.error("MuJoCo Python is missing from this interpreter; use an environment with mujoco and torch: " + str(e))
    ckpt_path = a.checkpoint.expanduser().resolve(strict=True)
    ckpt = read_checkpoint(ckpt_path)
    _fingerprint_warning(ckpt)
    net = StateEstimationEncoderActorCritic(prototypes=int(ckpt["config"]["model"]["prototypes"]),config=ckpt["config"])
    verify_playback_architecture(ckpt, net)
    net.load_state_dict(ckpt["model"], strict=True)
    net = net.to(a.device).eval()
    root = Path(__file__).resolve().parent
    if a.mjcf is None:
        a.mjcf = root / "assets" / "Quadruped_M2.xml"
    a.mjcf = a.mjcf.expanduser().resolve(strict=True)
    print(f"SIM2SIM_POLICY ckpt={ckpt_path} iteration={ckpt['iteration']} "
          f"mjcf={a.mjcf} device={a.device}", flush=True)
    if int(ckpt["iteration"]) != 8900:
        print("WARNING: Selected policy is NOT iteration 8900", flush=True)
    out = a.out_dir or (root / "runs" / "sim2sim_mujoco" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    if a.check:
        build_mujoco_stage(ckpt, a.mjcf, a.terrain, friction=a.ground_friction,
                           course_seed=a.course_seed)
        print("SIM2SIM_PRECHECK_OK checkpoint architecture, 12 joint/actuator order, "
              "PD/PACE properties, timestep and geometry compiled", flush=True)
        return
    choices = TERRAINS if a.batch else (a.terrain,)
    if a.batch and a.command is None:
        a.command = [0.5, 0.0, 0.0]  
    summaries = []
    for terrain in choices:
        try:
            summaries.append(run_scenario(ckpt, net, a.mjcf, terrain, a,
                                          out / (terrain+".csv"), show_viewer=not(a.headless or a.batch)))
        except Exception as exc:
            if not a.batch: raise
            print(f"SIM2SIM_FAILURE terrain={terrain} {type(exc).__name__}: {exc}", flush=True)
            summaries.append({"terrain": terrain, "error": f"{type(exc).__name__}: {exc}"})
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summaries, indent=2))
    print(f"SIM2SIM_DONE summary={out/'summary.json'}", flush=True)

if __name__ == "__main__":
    main()
