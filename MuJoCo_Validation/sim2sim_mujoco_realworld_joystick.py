







from __future__ import annotations

import argparse
from collections import deque
import errno
import os
import struct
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

TERRAINS = ("realworld",)


COURSE_SECTIONS = (
    ("launch_meadow", -10.0, 15.0),
    ("staircase_1", 15.0, 35.0),
    ("rocky_trail", 35.0, 47.0),
    ("shallow_water_1", 47.0, 59.0),
    ("rolling_mounds", 59.0, 81.0),
    ("staircase_2", 81.0, 99.0),
    ("slippery_meadow", 99.0, 125.0),
    ("staircase_3", 125.0, 144.0),
    ("ridge_and_rocks", 144.0, 175.0),
    ("staircase_4", 175.0, 194.0),
    ("ponds_and_finish", 194.0, 220.0),
)



def course_section(x):
    for name, a, b in COURSE_SECTIONS:
        if a <= x < b:
            return name
    return "finish" if x >= 220 else "launch"


def _smooth01(x):
    x = np.clip(x, 0.0, 1.0)
    return x*x*(3.0-2.0*x)


def _section_window(x, a, b, ramp=0.65):
    return _smooth01((x-a)/ramp)*_smooth01((b-x)/ramp)


def _mixed_ground_height(x, y, seed=57001):
    




    x, y = np.broadcast_arrays(np.asarray(x, dtype=float),
                               np.asarray(y, dtype=float))
    phase = (int(seed) % 1999) * 0.00523
    
    gentle = (0.014*np.sin(0.43*x + 0.31*y + phase)
              + 0.009*np.cos(0.87*x - 0.67*y)
              + 0.006*np.sin(1.6*x + 1.1*y))
    
    outside = _smooth01((np.abs(y) - 3.0)/7.0)
    mountains = (1.15*np.exp(-((np.abs(y)-11.5)/4.4)**2)
                 * (0.72+0.28*np.sin(.09*x+phase)**2)
                 + 0.95*np.exp(-((np.abs(y)-19.0)/4.3)**2)
                 * (0.62+0.38*np.cos(.16*x - phase)**2))
    h = gentle + outside*mountains
    
    h += 0.11*_section_window(x, 58, 80, 2.4)*np.sin(np.pi*(x-58)/22)**2
    h += 0.12*_section_window(x, 144, 175, 3.0)*np.sin(np.pi*(x-144)/31)**2
    
    flat = np.zeros_like(x)
    for a, b in ((18, 34), (46, 59), (83, 99), (109, 119),
                 (127, 144), (178, 194), (202, 214)):
        flat = np.maximum(flat, _section_window(x, a, b, 1.0))
    flat *= 1.0-_smooth01((np.abs(y)-2.7)/1.7)
    h *= (1-flat)
    return h



@lru_cache(maxsize=16)
def _course_boxes(seed=57001):
    
    rng=np.random.default_rng(seed+400)
    boxes=[]
    for a,b,n in ((37,46,8),(60,78,12),(145,174,13),(195,218,10)):
        for _ in range(n):
            cx=float(rng.uniform(a,b));cy=float(rng.uniform(-3.2,3.2))
            if any(abs(cx-t)<4.8 for t in (24,90,134,183)):
                continue
            boxes.append((cx,cy,float(rng.uniform(.16,.42)),
                          float(rng.uniform(.16,.44)),float(rng.uniform(.10,.15))))
    return tuple(boxes)


@lru_cache(maxsize=16)
def _course_stones(seed=57001):
    
    rng=np.random.default_rng(seed+401)
    stones=[]
    for a,b,n in ((10,18,9),(35,45,18),(62,78,16),(100,107,7),
                  (147,171,26),(195,218,15)):
        for _ in range(n):
            cx=float(rng.uniform(a,b));cy=float(rng.uniform(-4.0,4.0))
            sx=float(rng.uniform(.12,.43));sy=float(rng.uniform(.11,.38))
            sz=float(rng.uniform(.055,.17))
            stones.append((cx,cy,sx,sy,sz))
    return tuple(stones)


STAIR_RISERS=(0.15,0.165,0.18,0.20)
STAIR_TREAD=0.60
STAIR_WIDTH=3.60
STAIR_CENTERS=(24.,90.,134.,183.)


@lru_cache(maxsize=16)
def _course_stairs(seed=57001):
    
    del seed
    ups=np.cumsum(STAIR_RISERS)
    tops=tuple(float(v) for v in ups)+tuple(float(v) for v in
              (ups[-1]-STAIR_RISERS[-1],
               ups[-1]-STAIR_RISERS[-1]-STAIR_RISERS[-2],
               ups[0],0.0))
    out=[]
    for ctr in STAIR_CENTERS:
        start=ctr-4*STAIR_TREAD
        for k,top in enumerate(tops):
            
            if top < .01: continue
            cx=start+(k+0.5)*STAIR_TREAD
            out.append((float(cx),0.0,STAIR_TREAD/2,STAIR_WIDTH/2,top))
    return tuple(out)


@lru_cache(maxsize=16)
def _course_water(seed=57001):
    
    del seed
    return ((52.0,-.35,2.05,.105), (207.0,.65,2.35,.12))


@lru_cache(maxsize=16)
def _course_slippery(seed=57001):
    
    del seed
    return ((12.5,.0,1.7,1.65,.13),
            (113.5,.0,2.1,1.65,.09),
            (161.2,-.10,1.85,1.65,.15))


@lru_cache(maxsize=16)
def _course_trees(seed=57001):
    
    rng=np.random.default_rng(seed+403)
    out=[]
    for x in np.linspace(-5,217,82):
        for sign in (-1.,1.):
            if rng.random()<.40: continue
            cx=float(x+rng.uniform(-2.0,2.0))
            cy=float(sign*rng.uniform(5.5,23.0))
            trunk_radius=float(rng.uniform(.085,.17))
            trunk_height=float(rng.uniform(2.0,3.5))
            crown_radius=float(rng.uniform(.8,1.5))
            out.append((cx,cy,trunk_radius,trunk_height,crown_radius))
    return tuple(out)







@lru_cache(maxsize=16)
def _course_mounds(seed=57001):
    rng=np.random.default_rng(seed+404)
    anchors=((8.5,-1.7,1.7,.30),(39.0,1.8,1.4,.25),
             (63.5,-.9,1.8,.37),(76.0,1.1,2.2,.42),
             (104.0,-1.7,2.4,.44),(120.3,1.3,2.2,.48),
             (147.0,1.5,1.9,.42),(156.8,-1.0,2.0,.45),
             (169.4,1.0,2.2,.38),(197.0,-1.8,2.0,.47),
             (216.0,1.8,2.5,.52))
    return tuple((float(x),float(y+rng.uniform(-.12,.12)),
                  float(radius),float(height)) for x,y,radius,height in anchors)





@lru_cache(maxsize=16)
def _cached_terrain_features(seed=57001):
    




    rects = tuple(
        (float(cx), float(cy), float(hx), float(hy),
         float(_mixed_ground_height(cx, cy, seed)) + float(ht))
        for cx, cy, hx, hy, ht in (*_course_boxes(seed), *_course_stairs(seed))
    )
    stones = tuple(
        (float(cx), float(cy), float(sx), float(sy), float(sz),
         float(_mixed_ground_height(cx, cy, seed)))
        for cx, cy, sx, sy, sz in _course_stones(seed)
    )
    mounds = tuple(
        (float(cx), float(cy), float(radius), float(height),
         float(_mixed_ground_height(cx, cy, seed)))
        for cx, cy, radius, height in _course_mounds(seed)
    )
    return rects, stones, mounds


def terrain_surface_height(terrain, x, y, seed=57001):
    





    if terrain != 'realworld':
        return terrain_height(terrain, x, y, seed=seed)

    rectangles, stones, mounds = _cached_terrain_features(seed)

    if np.ndim(x) == 0 and np.ndim(y) == 0:
        px, py = float(x), float(y)
        ground = float(_mixed_ground_height(px, py, seed))
        for cx, cy, hx, hy, top in rectangles:
            if abs(px-cx) <= hx and abs(py-cy) <= hy:
                ground = max(ground, top)
        for cx, cy, sx, sy, sz, base in stones:
            dx = (px-cx)/sx
            if abs(dx) > 1.0:
                continue
            dy = (py-cy)/sy
            r2 = dx*dx + dy*dy
            if r2 <= 1.0:
                ground = max(ground, base+sz*math.sqrt(max(0.0, 1.0-r2)))
        for cx, cy, radius, height, base in mounds:
            dx = (px-cx)/radius
            if abs(dx) > 1.0:
                continue
            dy = (py-cy)/radius
            r2 = dx*dx + dy*dy
            if r2 <= 1.0:
                ground = max(ground, base+height*math.sqrt(max(0.0, 1.0-r2)))
        return ground

    x, y = np.broadcast_arrays(np.asarray(x, dtype=float),
                               np.asarray(y, dtype=float))
    ground = terrain_height(terrain, x, y, seed=seed)
    for cx, cy, hx, hy, top in rectangles:
        over = (np.abs(x-cx) <= hx) & (np.abs(y-cy) <= hy)
        if np.any(over):
            ground = np.where(over, np.maximum(ground, top), ground)
    for cx, cy, sx, sy, sz, base in stones:
        r2 = ((x-cx)/sx)**2 + ((y-cy)/sy)**2
        if np.any(r2 <= 1.0):
            top = base + sz * np.sqrt(np.maximum(0.0, 1-r2))
            ground = np.where(r2 <= 1.0, np.maximum(ground, top), ground)
    for cx, cy, radius, height, base in mounds:
        r2 = ((x-cx)/radius)**2 + ((y-cy)/radius)**2
        if np.any(r2 <= 1.0):
            top = base + height * np.sqrt(np.maximum(0.0, 1-r2))
            ground = np.where(r2 <= 1.0, np.maximum(ground, top), ground)
    return ground



def ease5(s: float) -> float:
    s = max(0.0, min(1.0, float(s)))
    return s ** 3 * (10.0 - 15.0 * s + 6.0 * s * s)


def terrain_height(terrain: str, x, y, seed: int = 57001):
    
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    
    s = np.clip((x - 0.75) / 0.60, 0.0, 1.0)
    progress = np.maximum(x - 0.75, 0.0)
    if terrain == "realworld":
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
    world_names = []
    values = None
    if terrain == "flat":
        ET.SubElement(world, "geom", name="sim2sim_terrain", type="plane",
                      size="20 20 0.1", pos="0 0 0",
                      friction=f"{friction} 0.005 0.0001",
                      rgba="0.58 0.48 0.34 1")
    else:
        if terrain == "realworld":
            ncol, nrow = 1841, 401  
            xs, ys = np.linspace(-10, 220, ncol), np.linspace(-25, 25, nrow)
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
        half_x, half_y = (115, 25) if terrain == "realworld" else (16, 5)
        ET.SubElement(asset, "hfield", name="sim2sim_hfield", nrow=str(nrow),
                      ncol=str(ncol), size=f"{half_x} {half_y} {amplitude:.8f} 0.10")
        ET.SubElement(world, "geom", name="sim2sim_terrain", type="hfield",
                      hfield="sim2sim_hfield",
                      pos=f"{105 if terrain == 'realworld' else 0.0} 0 {terrain_min:.8f}",
                      friction=f"{friction} 0.005 0.0001",
                      rgba="0.60 0.48 0.31 1")
    if terrain == "realworld":
        
        for kind, seq in (("box",_course_boxes(course_seed)),
                          ("stair",_course_stairs(course_seed))):
            for index,(cx,cy,hx,hy,ht) in enumerate(seq):
                base=float(_mixed_ground_height(cx,cy,course_seed))
                name=f"rw_{kind}_{index:03d}";world_names.append(name)
                ET.SubElement(world,"geom",name=name,type="box",
                              size=f"{hx:.5f} {hy:.5f} {ht/2:.5f}",
                              pos=f"{cx:.5f} {cy:.5f} {base+ht/2:.5f}",
                              contype="1",conaffinity="1",
                              friction=f"{friction} .005 .0001",
                              rgba=".45 .40 .32 1" if kind=="box" else ".52 .49 .45 1")
        for index,(cx,cy,sx,sy,sz) in enumerate(_course_stones(course_seed)):
            base=float(_mixed_ground_height(cx,cy,course_seed))
            name=f"rw_stone_{index:03d}";world_names.append(name)
            ET.SubElement(world,"geom",name=name,type="ellipsoid",
                          size=f"{sx:.5f} {sy:.5f} {sz:.5f}",
                          pos=f"{cx:.5f} {cy:.5f} {base:.5f}",
                          contype="1",conaffinity="1",
                          friction=f"{friction} .005 .0001",rgba=".40 .42 .39 1")
        for index,(cx,cy,radius,height) in enumerate(_course_mounds(course_seed)):
            base=float(_mixed_ground_height(cx,cy,course_seed))
            name=f"rw_mound_{index:03d}";world_names.append(name)
            ET.SubElement(world,"geom",name=name,type="ellipsoid",
                          size=f"{radius:.5f} {radius:.5f} {height:.5f}",
                          pos=f"{cx:.5f} {cy:.5f} {base:.5f}",
                          contype="1",conaffinity="1",
                          friction=f"{friction} .005 .0001",rgba=".29 .43 .26 1")
        
        for index,(cx,cy,hx,hy,mu) in enumerate(_course_slippery(course_seed)):
            base=float(_mixed_ground_height(cx,cy,course_seed))
            name=f"rw_ice_{index:03d}";world_names.append(name)
            ET.SubElement(world,"geom",name=name,type="box",
                          size=f"{hx:.4f} {hy:.4f} .012",
                          pos=f"{cx:.4f} {cy:.4f} {base+.012:.4f}",
                          friction=f"{mu:.4f} .001 .0001",
                          contype="1",conaffinity="1",rgba=".50 .71 .74 .87")
        
        
        for index,(cx,cy,radius,depth) in enumerate(_course_water(course_seed)):
            base=float(_mixed_ground_height(cx,cy,course_seed))
            bed=f"rw_pond_bed_{index:03d}";world_names.append(bed)
            ET.SubElement(world,"geom",name=bed,type="cylinder",
                          size=f"{radius:.5f} .012",
                          pos=f"{cx:.5f} {cy:.5f} {base+.012:.5f}",
                          contype="1",conaffinity="1",friction=".26 .003 .0001",
                          rgba=".20 .32 .34 1")
            surf=f"rw_water_surface_{index:03d}";world_names.append(surf)
            ET.SubElement(world,"geom",name=surf,type="cylinder",
                          size=f"{radius:.5f} .004",
                          pos=f"{cx:.5f} {cy:.5f} {base+depth:.5f}",
                          contype="0",conaffinity="0",rgba=".10 .43 .62 .46")
        
        for index,(cx,cy,radius,height,crown) in enumerate(_course_trees(course_seed)):
            base=float(_mixed_ground_height(cx,cy,course_seed))
            trunk=f"rw_tree_trunk_{index:03d}";world_names.append(trunk)
            ET.SubElement(world,"geom",name=trunk,type="cylinder",
                          size=f"{radius:.5f} {height/2:.5f}",
                          pos=f"{cx:.5f} {cy:.5f} {base+height/2:.5f}",
                          contype="1",conaffinity="1",friction=".9 .005 .0001",
                          rgba=".36 .23 .14 1")
            crownname=f"rw_tree_crown_{index:03d}";world_names.append(crownname)
            ET.SubElement(world,"geom",name=crownname,type="ellipsoid",
                          size=f"{crown:.5f} {crown:.5f} {crown*1.1:.5f}",
                          pos=f"{cx:.5f} {cy:.5f} {base+height+crown*.56:.5f}",
                          contype="0",conaffinity="0",rgba=".13 .32 .16 1")
        
        ET.SubElement(world,"light",name="rw_sun",pos="0 0 18",
                      dir="-.25 -.35 -1",directional="true",
                      diffuse=".92 .90 .85",specular=".20 .20 .20")
        asset=root.find("asset")
        if asset is not None and not any(t.get('type')=='skybox' for t in asset.findall('texture')):
            ET.SubElement(asset,'texture',name='rw_sky',type='skybox',builtin='gradient',
                          rgb1='.37 .55 .79',rgb2='.89 .94 .97',width='256',height='256')


    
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
    for name in (*box_names, *mound_names, *world_names):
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
    if terrain == "realworld":
        print(f"MIXED_COURSE seed={course_seed} sections={len(COURSE_SECTIONS)} "
              f"stones={len(_course_stones(course_seed))} boxes={len(_course_boxes(course_seed))} "
              f"stairs={len(_course_stairs(course_seed))} trees={len(_course_trees(course_seed))} "
              f"mounds={len(_course_mounds(course_seed))} ponds={len(_course_water(course_seed))} length_m=230", flush=True)
        for name, lo, hi in COURSE_SECTIONS:
            print(f"  COURSE {lo:5.1f}-{hi:5.1f} m {name}", flush=True)
    return Stage(model, data, root_id, np.asarray(qpos), np.asarray(qvel), foot_body_ids,
                 gid, frozenset(collision_geoms))


class LinuxJoystick:
    




    _EVENT=struct.Struct('IhBB')

    def __init__(self,path, args):
        self.path=path
        self.fd=os.open(path,os.O_RDONLY|os.O_NONBLOCK)
        self.axes={};self.buttons={};self.edges=[]
        self.args=args
        self.base_speed=float(args.speed)
        self.wait_neutral=False  
        self.trigger_rest={}
        self.connected=True
        self.poll()
        for name in ('axis_lt','axis_rt'):
            number=getattr(args,name)
            self.trigger_rest[number]=self.axes.get(number,-1.0)
        print(f'JOYSTICK_CONNECTED path={path} axis_map='
              f'LX:{args.axis_lx} LY:{args.axis_ly} RX:{args.axis_rx} '
              f'LT:{args.axis_lt} RT:{args.axis_rt} '
              f'buttons A:{args.button_a} B:{args.button_b} X:{args.button_x}',flush=True)
        print('NOTE: joystick mappings vary. Run --joystick-test for raw axes and buttons.',flush=True)

    def poll(self):
        self.edges=[]
        while True:
            try:
                packet=os.read(self.fd,self._EVENT.size)
            except BlockingIOError:
                break
            except OSError as e:
                self.connected=False
                raise RuntimeError(f'Joystick disconnected ({e}); simulated motors disabled') from e
            if not packet:
                self.connected=False
                raise RuntimeError('Joystick disconnected; simulated motors disabled')
            if len(packet)!=self._EVENT.size:
                raise RuntimeError('Partial joystick event')
            _ms,value,kind,number=self._EVENT.unpack(packet)
            is_init=bool(kind & 0x80)
            kind &= 0x7F
            if kind==2:
                self.axes[number]=float(np.clip(value/32767.0,-1,1))
            elif kind==1:
                old=self.buttons.get(number,False)
                held=bool(value)
                self.buttons[number]=held
                if held and not old and not is_init:
                    self.edges.append(number)
        return self.edges

    @staticmethod
    def _deadzone(v,dead):
        v=float(np.clip(v,-1,1))
        return math.copysign(max(0.0,(abs(v)-dead)/(1.0-dead)),v)

    def _trigger(self,axis):
        value=self.axes.get(axis,self.trigger_rest.get(axis,-1.0))
        rest=self.trigger_rest.get(axis,-1.0)
        
        if rest < -0.50:
            return float(np.clip((value-rest)/max(.1,1-rest),0,1))
        if rest > .50:
            return float(np.clip((rest-value)/max(.1,rest+1),0,1))
        return float(np.clip(abs(value-rest),0,1))

    def commands(self,dt):
        lt=self._trigger(self.args.axis_lt)
        rt=self._trigger(self.args.axis_rt)
        self.base_speed=float(np.clip(self.base_speed+self.args.speed_change_per_s*dt*(rt-lt),
                                      self.args.min_speed,self.args.max_speed))
        lx=self._deadzone(self.axes.get(self.args.axis_lx,0),self.args.deadzone)
        ly=self._deadzone(self.axes.get(self.args.axis_ly,0),self.args.deadzone)
        rx=self._deadzone(self.axes.get(self.args.axis_rx,0),self.args.deadzone)
        
        vx=-ly;vy=-lx;w=-rx
        norm=max(1.,math.hypot(vx,vy))
        return np.asarray([vx/norm*self.base_speed,vy/norm*self.base_speed,
                           w*self.args.max_yaw],dtype=float)

    def close(self):
        if getattr(self,'fd',None) is not None:
            os.close(self.fd);self.fd=None


def inspect_joystick(path,seconds=12.0):
    
    fd=os.open(path,os.O_RDONLY|os.O_NONBLOCK)
    print(f'JOYSTICK_PROBE {path} — move one stick/trigger at a time and press A,B,X',flush=True)
    end=time.monotonic()+seconds
    last={}
    try:
        while time.monotonic()<end:
            try: raw=os.read(fd,LinuxJoystick._EVENT.size)
            except BlockingIOError:
                time.sleep(.01);continue
            if not raw:raise RuntimeError('Joystick disconnected')
            if len(raw)!=LinuxJoystick._EVENT.size:continue
            ts,value,kind,number=LinuxJoystick._EVENT.unpack(raw)
            if kind & 0x80:continue
            typ='AXIS' if kind&0x7F==2 else 'BUTTON' if kind&0x7F==1 else 'OTHER'
            if typ=='AXIS':
                norm=value/32767.
                if abs(norm-last.get(number,0.))<.08:continue
                last[number]=norm
                print(f'{typ:<6} {number}: {norm:+.2f} raw={value}',flush=True)
            else:
                print(f'{typ:<6} {number}: {value}',flush=True)
    finally:
        os.close(fd)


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
        self.power_enabled = True
        self._water_body_ids = tuple(int(i) for i in range(1,stage.model.nbody)
                                     if any(s in stage.model.body(i).name for s in ("_foot","_calf","_thigh")))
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
        if not self.power_enabled: return
        q, _ = self.qdq()
        self.mode = "CROUCH" if kind == "c" else "STAND"
        self.phase_t = 0.0
        self.phase_start = q.copy()
        self.phase_goal = np.clip(self.crouch if kind == "c" else self.stand, self.lo, self.hi)
        self.last_target = q.copy()
        self.command[:] = 0.0
        print(f"MODE {self.mode}: quintic trajectory {self.args.pose_seconds:.2f}s", flush=True)

    def start_policy(self):
        if not self.power_enabled: return
        q, _ = self.qdq()
        self.mode = "TAKEOVER"
        self.phase_t = 0.0
        self.phase_start = q.copy()
        self.last_target = q.copy()
        print(f"MODE TAKEOVER: blend to policy {self.args.takeover_seconds:.2f}s", flush=True)

    @torch.inference_mode()
    def update(self, cmd):
        if not self.power_enabled:
            self.command[:] = 0.0
            self.prev_action[:] = 0.0
            self.target = self.qdq()[0]
            self.mode = "POWER_OFF"
            return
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

    def toggle_power(self):
        
        self.power_enabled=not self.power_enabled
        self.command[:]=0.0
        self.delayed.clear()
        q,_=self.qdq()
        self.delayed.extend([q.copy() for _ in range(self.args.delay_steps+1)])
        self.target=q.copy();self.last_target=q.copy()
        if not self.power_enabled:
            self.mode='POWER_OFF'
            self.stage.data.ctrl[:]=0.0
            self.last_torque[:]=0.0
            self.latest_clipping[:]=False
            print('SIMULATED_DRIVE_POWER_OFF: zero control torque; free dynamics still active',flush=True)
        else:
            self.mode='HOLD'
            self.start_pose('space')
            print('SIMULATED_DRIVE_POWER_ON: slow stand transition; move stick to walk',flush=True)

    def _apply_shallow_water_forces(self):
        
        import mujoco
        d=self.stage.data
        d.xfrc_applied[:]=0.0
        if self.args.no_water_forces:return
        xroot=float(d.xpos[self.stage.root_id,0])
        nearby=[spec for spec in _course_water(self.args.course_seed)
                if abs(spec[0]-xroot)<3.3+spec[2]]
        if not nearby:return
        vel=np.zeros(6,dtype=np.float64)
        for bid in self._water_body_ids:
            pos=d.xpos[bid]
            for cx,cy,radius,depth in nearby:
                if (pos[0]-cx)**2+(pos[1]-cy)**2>radius**2:continue
                water_z=float(_mixed_ground_height(cx,cy,self.args.course_seed))+depth
                immersion=float(np.clip((water_z-pos[2])/.12,0.0,1.0))
                if immersion<=0:continue
                mujoco.mj_objectVelocity(self.stage.model,d,mujoco.mjtObj.mjOBJ_BODY,bid,vel,0)
                
                force=-self.args.water_linear_drag*immersion*vel[3:]
                force[2]+=self.args.water_buoyancy*immersion
                d.xfrc_applied[bid,3:6]+=force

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
        if self.power_enabled:
            self.apply_motor()
        else:
            self.stage.data.ctrl[:] = 0.0
            self.last_torque[:] = 0.0
            self.latest_clipping[:] = False
        self._apply_shallow_water_forces()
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
            "course_section": course_section(float(d.xpos[root, 0])) if terrain == "realworld" else terrain,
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




def _world_hud(viewer,row,speed,gamepad):
    import mujoco
    if not callable(getattr(viewer,'set_texts',None)):
        return
    labels=("QUADRUPED REAL-WORLD TEST\n"
            "Mode / drive power\n"
            "Forward vx (m/s)\n"
            "Lateral vy (m/s)\n"
            "Yaw (rad/s)\n"
            "Speed limit (m/s)\n"
            "Base height (m)\n"
            "Region\n"
            "Time (s)")
    values=("COMMAND / ACTUAL\n"
            f"{row['mode']}\n"
            f"{row['cmd_vx_m_s']:+.2f} / {row['actual_vx_b_m_s']:+.2f}\n"
            f"{row['cmd_vy_m_s']:+.2f} / {row['actual_vy_b_m_s']:+.2f}\n"
            f"{row['cmd_yaw_rad_s']:+.2f} / {row['actual_yaw_b_rad_s']:+.2f}\n"
            f"{speed:.2f}\n"
            f"{row['base_height_above_terrain_m']:.2f}\n"
            f"{row['course_section']}\n"
            f"{row['sim_t_s']:.1f}")
    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150.value,
                      mujoco.mjtGridPos.mjGRID_TOPRIGHT.value,labels,values))


def run_scenario(ckpt, net, mjcf, terrain, args, out_csv: Path, show_viewer: bool):
    import mujoco
    stage = build_mujoco_stage(ckpt, mjcf, terrain, friction=args.ground_friction,
                               course_seed=args.course_seed)
    controller = StateEstimationEncoderController(ckpt, net, stage, args.device, args)
    commands = Commands(args.speed)
    gamepad = None
    if show_viewer and not args.keyboard_only:
        gamepad = LinuxJoystick(args.joystick,args)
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
                                                   show_left_ui=False)
        if args.keyboard_only:
            try:
                commands.start_held_keys()
            except Exception:
                viewer_obj.close()
                raise
        
        with viewer_obj.lock():
            viewer_obj.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer_obj.cam.trackbodyid = stage.root_id
            viewer_obj.cam.distance = 6.0 if terrain == "realworld" else 2.5
            viewer_obj.cam.elevation = -18
            viewer_obj.cam.azimuth = 130
        viewer_obj.sync()
        if not callable(getattr(viewer_obj, "set_texts", None)):
            print("WARNING: This MuJoCo viewer version lacks set_texts; speed HUD unavailable",flush=True)
        if stage.ground_geom_id >= 0 and hasattr(viewer_obj, "update_hfield"):
            hfid = mujoco.mj_name2id(stage.model, mujoco.mjtObj.mjOBJ_HFIELD, "sim2sim_hfield")
            viewer_obj.update_hfield(hfid)
        print("HELD CONTROLS: hold NumPad 8/2 forward/back, 4/6 lateral, 7/9 yaw"
              " | RELEASE to stop | U/J speed | 0 stop"
              " | C crouch | SPACE stand | 1 policy (optional keyboard)", flush=True)
        if gamepad: print("GAMEPAD: L stick translate | R stick horizontal yaw | A stand | B crouch | "
                         "X simulate torque OFF/ON | LT slow | RT fast",flush=True)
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
                    if gamepad is not None:
                        try:
                            buttons=gamepad.poll()
                        except Exception:
                            controller.power_enabled=False
                            stage.data.ctrl[:]=0.0
                            raise
                        
                        if args.button_x in buttons:
                            controller.toggle_power()
                            gamepad.wait_neutral=True
                        if controller.power_enabled:
                            if args.button_b in buttons:
                                controller.start_pose('c')
                                gamepad.wait_neutral=True
                            if args.button_a in buttons:
                                controller.start_pose('space')
                                gamepad.wait_neutral=True
                        cmd=gamepad.commands(policy_dt)
                        if gamepad.wait_neutral:
                            
                            if np.linalg.norm(cmd)<0.035:
                                gamepad.wait_neutral=False
                            cmd[:]=0.0
                        if controller.power_enabled and np.linalg.norm(cmd)>0.035 \
                                and controller.mode not in ('POLICY','TAKEOVER'):
                            controller.start_policy()
                    else:
                        commands.update_held_keys()
                        if commands.keys and controller.mode not in ('POLICY','TAKEOVER'):
                            controller.start_policy()
                        cmd = commands.command()
                else:
                    cmd = fixed_command
                controller.update(cmd)
                for _ in range(decimation): controller.step_physics()
                controller._observe_and_push()
                row = controller.snapshot(terrain, course_seed=args.course_seed)
                if terrain == "realworld" and row["course_section"] != last_section:
                    last_section = row["course_section"]
                    print(f"COURSE_ENTRY section={last_section} x={row['base_x_w_m']:.2f}m", flush=True)
                rows.append(row)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
                if viewer_obj:
                    if k % 5 == 0:
                        _world_hud(viewer_obj,row,gamepad.base_speed if gamepad else commands.speed,gamepad)
                    if k % args.viewer_sync_every == 0:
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
        if gamepad is not None: gamepad.close()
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
    p.add_argument("--terrain", choices=TERRAINS, default="realworld")
    p.add_argument("--batch", action="store_true", help="Headless benchmark (same world)")
    p.add_argument("--joystick", default="/dev/input/js0")
    p.add_argument("--joystick-test", action="store_true",help="Probe raw joystick axis/button events, then quit")
    p.add_argument("--keyboard-only", action="store_true",help="Use legacy keyboard instead of gamepad")
    p.add_argument("--axis-lx", type=int, default=0)
    p.add_argument("--axis-ly", type=int, default=1)
    p.add_argument("--axis-rx", type=int, default=3)
    p.add_argument("--axis-lt", type=int, default=2)
    p.add_argument("--axis-rt", type=int, default=5)
    p.add_argument("--button-a", type=int, default=0)
    p.add_argument("--button-b", type=int, default=1)
    p.add_argument("--button-x", type=int, default=2)
    p.add_argument("--deadzone", type=float, default=0.12)
    p.add_argument("--min-speed", type=float, default=0.10)
    p.add_argument("--max-speed", type=float, default=1.0)
    p.add_argument("--max-yaw", type=float, default=1.0)
    p.add_argument("--speed-change-per-s", type=float, default=0.65)
    p.add_argument("--no-water-forces", action="store_true",
                   help="Disable approximate shallow-water drag and buoyancy")
    p.add_argument("--water-linear-drag", type=float, default=6.0)
    p.add_argument("--water-buoyancy", type=float, default=8.0)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--check", action="store_true", help="Validate model/checkpoint and exit without rollout")
    p.add_argument("--device", default="cpu", help="PyTorch inference device (cpu avoids GPU contention)")
    p.add_argument("--viewer-sync-every", type=int, default=1,
                   help="Update MuJoCo passive viewer every N policy steps (1=50Hz, 2=25Hz); simulation and joystick remain 50Hz")
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--command", type=float, nargs=3, default=None,
                   metavar=("VX", "VY", "YAW"), help="Headless fixed command")
    p.add_argument("--speed", type=float, default=0.5)
    p.add_argument("--ground-friction", type=float, default=0.8)
    p.add_argument("--course-seed", type=int, default=57001,
                   help="Seed for the 230-m scenic obstacle course")
    p.add_argument("--delay-steps", type=int, default=1)
    p.add_argument("--pose-seconds", type=float, default=2.5)
    p.add_argument("--takeover-seconds", type=float, default=1.5)
    p.add_argument("--max-joint-speed", type=float, default=2.5)
    p.add_argument("--clamp-targets", action="store_true",
                   help="Opt-in safety override; NOT Newton's raw JointPositionAction semantics")
    p.add_argument("--out-dir", type=Path, default=None)
    a = p.parse_args()
    if a.joystick_test:
        inspect_joystick(a.joystick)
        return
    if not (0 <= a.deadzone < 1 and 0 < a.min_speed <= a.speed <= a.max_speed
            and a.max_yaw > 0 and a.speed_change_per_s >= 0):
        p.error('Invalid joystick speed/deadzone settings')
    if a.viewer_sync_every < 1:
        p.error("--viewer-sync-every must be >= 1")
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
