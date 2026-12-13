







from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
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
    "box_climb_up", "box_step_down", "stairs_up", "stairs_down",
)



COURSE_START_X = 1.0
STAIR_TREAD_M, STAIR_WIDTH_M, STAIR_CYCLES = 0.60, 3.0, 18
STAIR_RISERS_M = {                                    
    "stairs_course": (0.15, 0.165, 0.18, 0.20),        
    "stairs25_course": (0.25, 0.25, 0.25, 0.25),       
}
GAUNTLET_BOXES_M = ((0.86, 1.08, 0.27), (1.16, 1.00, 0.38), (0.84, 1.30, 0.30),
                    (1.16, 1.36, 0.43), (0.84, 1.00, 0.23))   
BOX_COURSES_M = {"box_course": GAUNTLET_BOXES_M,
                 "box30_course": tuple(b for b in GAUNTLET_BOXES_M if b[2] <= 0.30)}  
GAUNTLET_GAP_M = 1.5
COURSES = tuple(n + suffix for n in (*STAIR_RISERS_M, *BOX_COURSES_M) for suffix in ("", "_back"))


def _base(terrain: str) -> str:
    return terrain[:-5] if terrain.endswith("_back") else terrain


def _stair_tread_heights(terrain: str = "stairs_course"):
    up = np.cumsum(STAIR_RISERS_M[_base(terrain)])
    return np.concatenate([up, up[-2::-1], [0.0]])     


def course_boxes(terrain: str):
    
    out = []
    if _base(terrain) in STAIR_RISERS_M:
        heights = _stair_tread_heights(terrain)
        for c in range(STAIR_CYCLES):
            for k, h in enumerate(heights):
                if h > 0:
                    x0 = COURSE_START_X + (c * len(heights) + k) * STAIR_TREAD_M
                    out.append((x0, x0 + STAIR_TREAD_M, STAIR_WIDTH_M / 2, float(h)))
    elif _base(terrain) in BOX_COURSES_M:
        x0 = COURSE_START_X
        for length, width, height in BOX_COURSES_M[_base(terrain)]:
            out.append((x0, x0 + length, width / 2, height))
            x0 += length + GAUNTLET_GAP_M
    return out


def course_length(terrain: str) -> float:
    if _base(terrain) in STAIR_RISERS_M:
        return STAIR_CYCLES * len(_stair_tread_heights(terrain)) * STAIR_TREAD_M
    boxes = course_boxes(terrain)
    return boxes[-1][1] - COURSE_START_X + GAUNTLET_GAP_M


def course_height(terrain: str, x, y):
    x = np.asarray(x, dtype=float) * (-1.0 if terrain.endswith("_back") else 1.0)
    y = np.asarray(y, dtype=float)
    h = np.zeros(np.broadcast_shapes(x.shape, y.shape), dtype=float)
    for x0, x1, hw, height in course_boxes(terrain):
        h = np.where((x >= x0) & (x < x1) & (np.abs(y) <= hw), np.maximum(h, height), h)
    return h


class HeadingHold:
    



    GAIN, KI, IMAX, DEADBAND, LIMIT_ERR = 1.5, 0.3, 0.1, math.radians(1.0), math.radians(20.0)

    def __init__(self, turn_max=0.3, turn_min_forward=0.2):
        self.turn_max, self.turn_min_forward = turn_max, turn_min_forward
        self.ref = None
        self.integ = 0.0
        self.wz = 0.0

    @staticmethod
    def wrap(a):
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def __call__(self, cmd, yaw, dt):
        cmd = np.asarray(cmd, dtype=float).copy()
        if abs(cmd[2]) > 1e-6 or (abs(cmd[0]) < 1e-6 and abs(cmd[1]) < 1e-6):
            self.ref, self.integ, self.wz = None, 0.0, 0.0   
            return cmd
        if self.ref is None:
            self.ref = yaw
        err = self.wrap(self.ref - yaw)
        if abs(err) > self.LIMIT_ERR:
            err = math.copysign(self.LIMIT_ERR, err)
            self.ref = yaw + err
        if abs(err) < math.radians(10.0):
            self.integ = float(np.clip(self.integ + err * dt, -self.IMAX / self.KI, self.IMAX / self.KI))
        u = self.GAIN * err + self.KI * self.integ
        wz = 0.0 if (abs(err) < self.DEADBAND and abs(u) < 0.03) else float(np.clip(u, -self.turn_max, self.turn_max))
        if cmd[0] < self.turn_min_forward - 1e-6:
            wz = 0.0
        self.wz += float(np.clip(wz - self.wz, -1.0 * dt, 1.0 * dt))
        cmd[2] = self.wz
        return cmd


def straight_line_stats(rows, settle_s=3.0):
    

    sel = [r for r in rows if r["mode"] == "POLICY" and abs(r["cmd_vy_m_s"]) < 1e-6
           and abs(r["operator_yaw_rad_s"]) < 1e-6 and abs(r["cmd_vx_m_s"]) > 0.05]
    if len(sel) < 10:
        return {}
    t0 = sel[0]["sim_t_s"] + settle_s
    sel = [r for r in sel if r["sim_t_s"] >= t0]
    if len(sel) < 10:
        return {}
    x = np.array([r["world_x_m"] for r in sel]); y = np.array([r["world_y_m"] for r in sel])
    yaw = np.unwrap(np.radians([r["world_yaw_deg"] for r in sel]))
    t = np.array([r["sim_t_s"] for r in sel])
    h0 = yaw[0]
    dx, dy = x - x[0], y - y[0]
    along = dx * math.cos(h0) + dy * math.sin(h0)
    lateral = -dx * math.sin(h0) + dy * math.cos(h0)
    dist = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
    turn = float(math.degrees(yaw[-1] - yaw[0]))
    return {
        "straight_seconds": round(float(t[-1] - t[0]), 2),
        "straight_distance_m": round(dist, 3),
        "straight_progress_m": round(float(along[-1]), 3),
        "straight_heading_change_deg": round(turn, 2),
        "straight_heading_deg_per_m": round(turn / max(dist, 1e-6), 3),
        "straight_mean_yaw_rate_deg_s": round(float(np.mean([r["actual_yaw_b_rad_s"] for r in sel])) * 180 / math.pi, 3),
        "straight_lateral_offset_m": round(float(lateral[-1]), 3),
        "straight_mean_vy_m_s": round(float(np.mean([r["actual_vy_b_m_s"] for r in sel])), 4),
        "straight_mean_cmd_yaw_rad_s": round(float(np.mean([r["cmd_yaw_rad_s"] for r in sel])), 4),
    }


def course_stats(terrain, rows, stuck_at=None):
    
    sign = -1.0 if terrain.endswith("_back") else 1.0
    pol = [r for r in rows if r["mode"] == "POLICY"] or rows
    x = sign * np.array([r["world_x_m"] for r in pol]); y = np.array([r["world_y_m"] for r in pol])
    progress = float(max(0.0, x.max() - COURSE_START_X))
    length = course_length(terrain)
    out = {"course_length_m": round(length, 2), "course_progress_m": round(min(progress, length), 2),
           "course_completed": bool(progress >= length - 0.05),
           "course_stuck_at_s": stuck_at,
           "course_max_abs_lateral_m": round(float(np.max(np.abs(y))), 3),
           "course_final_yaw_deg": round(float(pol[-1]["world_yaw_deg"]), 2),
           "course_mean_vx_m_s": round(float(np.mean([r["actual_vx_b_m_s"] for r in pol])), 3)}
    if _base(terrain) in STAIR_RISERS_M:
        cycle = len(_stair_tread_heights(terrain)) * STAIR_TREAD_M
        out["stairs_cycles_completed"] = int(progress // cycle)
        out["stairs_max_height_m"] = round(float(max(course_height(terrain, r["world_x_m"], r["world_y_m"])
                                                    for r in pol)), 3)
    else:
        out["boxes_cleared"] = int(sum(1 for b in course_boxes(terrain) if progress > b[1] - COURSE_START_X + 0.4))
        out["box_heights_m"] = [b[2] for b in BOX_COURSES_M[_base(terrain)]]
    return out


def ease5(s: float) -> float:
    s = max(0.0, min(1.0, float(s)))
    return s ** 3 * (10.0 - 15.0 * s + 6.0 * s * s)


def terrain_height(terrain: str, x, y):
    
    if terrain in COURSES:
        return course_height(terrain, x, y)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    
    s = np.clip((x - 0.75) / 0.60, 0.0, 1.0)
    progress = np.maximum(x - 0.75, 0.0)
    if terrain == "flat":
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
    ground_geom_ids: frozenset = frozenset()   


def build_mujoco_stage(ckpt, mjcf: Path, terrain: str, *, friction: float):
    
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
    values = None
    if terrain == "flat" or terrain in COURSES:
        size = "20 20 0.1" if terrain == "flat" else f"{course_length(terrain) + 25:.1f} 20 0.1"
        ET.SubElement(world, "geom", name="sim2sim_terrain", type="plane",
                      size=size, pos="0 0 0",
                      friction=f"{friction} 0.005 0.0001",
                      rgba="0.58 0.48 0.34 1")
        sign = -1.0 if terrain.endswith("_back") else 1.0
        for i, (x0, x1, hw, height) in enumerate(course_boxes(terrain)):
            ET.SubElement(world, "geom", name=f"sim2sim_terrain_box_{i}", type="box",
                          size=f"{(x1 - x0) / 2:.4f} {hw:.4f} {height / 2:.4f}",
                          pos=f"{sign * (x0 + x1) / 2:.4f} 0 {height / 2:.4f}",
                          friction=f"{friction} 0.005 0.0001",
                          rgba="0.50 0.52 0.56 1")
    else:
        ncol, nrow = 641, 201  
        xs, ys = np.linspace(-16, 16, ncol), np.linspace(-5, 5, nrow)
        xx, yy = np.meshgrid(xs, ys)
        raw = terrain_height(terrain, xx, yy)
        terrain_min, terrain_max = float(raw.min()), float(raw.max())
        amplitude = max(0.001, terrain_max - terrain_min)
        values = np.clip((raw - terrain_min) / amplitude, 0.0, 1.0)
        asset = root.find("asset")
        if asset is None:
            asset = ET.Element("asset")
            root.insert(0, asset)
        ET.SubElement(asset, "hfield", name="sim2sim_hfield", nrow=str(nrow),
                      ncol=str(ncol), size=f"16 5 {amplitude:.8f} 0.10")
        ET.SubElement(world, "geom", name="sim2sim_terrain", type="hfield",
                      hfield="sim2sim_hfield", pos=f"0 0 {terrain_min:.8f}",
                      friction=f"{friction} 0.005 0.0001",
                      rgba="0.60 0.48 0.31 1")
    
    with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", prefix=".sim2sim_",
                                     dir=str(original.parent), delete=False) as temp:
        temporary = Path(temp.name)
        ET.ElementTree(root).write(temp, encoding="unicode", xml_declaration=False)
    try:
        model = mujoco.MjModel.from_xml_path(str(temporary))
    finally:
        temporary.unlink(missing_ok=True)
    if terrain != "flat" and terrain not in COURSES:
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
    terrain_ids = {gid}
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if name.startswith("sim2sim_terrain_box_"):
            terrain_ids.add(i)
    
    
    for i in range(model.ngeom):
        if int(model.geom_bodyid[i]) == 0 and i not in terrain_ids:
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
    return Stage(model, data, root_id, np.asarray(qpos), np.asarray(qvel), foot_body_ids, gid,
                 frozenset(terrain_ids))


class Commands:
    




    
    
    NUMPAD = {
        328: "kp8", 322: "kp2", 324: "kp4", 326: "kp6",
        327: "kp7", 329: "kp9",
        265: "kp8", 264: "kp2", 263: "kp4", 262: "kp6",
        268: "kp7", 266: "kp9",
    }
    DRIVE_KEYS = frozenset(("kp8", "kp2", "kp4", "kp6", "kp7", "kp9"))

    def __init__(self, initial_speed: float):
        self.speed = float(initial_speed)
        self.axes = [0, 0, 0]
        self.events = queue.SimpleQueue()

    def callback(self, keycode):
        try:
            keycode = int(keycode)
        except (ValueError, TypeError):
            return
        key = self.NUMPAD.get(keycode)
        if key is None:
            try:
                key = chr(keycode).lower()
            except ValueError:
                return
            
            if key not in ("u", "j", "0", "c", "1", " "):
                return
        self.events.put(key)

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
            self.axes = [0, 0, 0]
        elif key in self.DRIVE_KEYS:
            axis, sign = {
                "kp8": (0, 1), "kp2": (0, -1),
                "kp4": (1, 1), "kp6": (1, -1),
                "kp7": (2, 1), "kp9": (2, -1),
            }[key]
            self.axes[axis] = 0 if self.axes[axis] == sign else sign

    def command(self):
        vec = np.asarray(self.axes, dtype=float)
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
            
            tf = self.cfg.get("control", {}).get("target_filter", {})
            if tf.get("enabled", False) and self.mode == "POLICY":
                md = tf["max_delta_rad_per_policy_step"]
                slew = np.array([float(md["hip" if "_hip_" in n else ("thigh" if "_thigh_" in n else "calf")])
                                 for n in self.names])
                desired = np.clip(desired, self.lo, self.hi)
                desired = np.clip(self.last_target + np.clip(desired - self.last_target, -slew, slew),
                                  self.lo, self.hi)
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

    def snapshot(self, terrain):
        d = self.stage.data
        root = self.stage.root_id
        R = d.xmat[root].reshape(3, 3)
        roll = math.atan2(R[2,1], R[2,2])
        pitch = math.asin(np.clip(-R[2,0], -1, 1))
        ang, lin = self.body_velocity()
        q, dq = self.qdq()
        ground = float(terrain_height(terrain, d.xpos[root,0], d.xpos[root,1]))
        contact_count = int(d.ncon)
        foot_contact = {leg: False for leg in self.stage.foot_body_ids}
        ground_ids = self.stage.ground_geom_ids or frozenset((self.stage.ground_geom_id,))
        
        
        for k in range(contact_count):
            con = d.contact[k]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in ground_ids:
                other_geom = g2
            elif g2 in ground_ids:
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
                pos[2] - terrain_height(terrain, pos[0], pos[1]))
        row = {
            "sim_t_s": float(d.time), "terrain": terrain, "mode": self.mode,
            "cmd_vx_m_s": float(self.command[0]), "cmd_vy_m_s": float(self.command[1]),
            "cmd_yaw_rad_s": float(self.command[2]), "actual_vx_b_m_s": float(lin[0]),
            "actual_vy_b_m_s": float(lin[1]), "actual_yaw_b_rad_s": float(ang[2]),
            "base_z_w_m": float(d.xpos[root,2]),
            "world_x_m": float(d.xpos[root,0]), "world_y_m": float(d.xpos[root,1]),
            "world_yaw_deg": math.degrees(math.atan2(R[1,0], R[0,0])),
            "operator_yaw_rad_s": float(getattr(self, "operator_command", self.command)[2]),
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


def run_scenario(ckpt, net, mjcf, terrain, args, out_csv: Path, show_viewer: bool):
    import mujoco
    stage = build_mujoco_stage(ckpt, mjcf, terrain, friction=args.ground_friction)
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
                                                   show_left_ui=False)
        
        with viewer_obj.lock():
            viewer_obj.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer_obj.cam.trackbodyid = stage.root_id
            viewer_obj.cam.distance = 2.5
            viewer_obj.cam.elevation = -18
            viewer_obj.cam.azimuth = 130
        viewer_obj.sync()
        hfid = mujoco.mj_name2id(stage.model, mujoco.mjtObj.mjOBJ_HFIELD, "sim2sim_hfield")
        if hfid >= 0 and hasattr(viewer_obj, "update_hfield"):
            viewer_obj.update_hfield(hfid)
        print("KEYS NUMPAD 8/2 forward/back, 4/6 left/right, 7(Home)/9(PgUp) yaw"
              " (tap to latch, same key cancels) | U/J speed | 0 stop"
              " | C smooth crouch | SPACE smooth stand | 1 policy", flush=True)
        print("MuJoCo's public callback has keypresses only; release-to-stop is NOT available.", flush=True)
    policy_dt = float(ckpt["config"]["control"]["policy_dt_s"])
    physics_dt = float(stage.model.opt.timestep)
    decimation = int(ckpt["config"]["control"]["decimation"])
    if abs(policy_dt - physics_dt * decimation) > 1e-8:
        raise ValueError(f"Physics/policy timing mismatch: {policy_dt} vs {physics_dt}*{decimation}")
    heading_hold = HeadingHold() if getattr(args, "heading_hold", False) else None
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    course = terrain in COURSES
    sign = -1.0 if terrain.endswith("_back") else 1.0
    fell_at, stuck_at, best_x, best_t, bad_since = None, None, -1e9, 0.0, None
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
                        else:
                            if key in commands.DRIVE_KEYS and controller.mode not in ("POLICY", "TAKEOVER"):
                                controller.start_policy()
                            commands.handle_drive_key(key)
                    cmd = commands.command()
                else:
                    cmd = fixed_command
                controller.operator_command = np.asarray(cmd, dtype=float).copy()
                if heading_hold is not None and controller.mode == "POLICY":
                    R = stage.data.xmat[stage.root_id].reshape(3, 3)
                    cmd = heading_hold(cmd, math.atan2(R[1, 0], R[0, 0]), policy_dt)
                controller.update(cmd)
                for _ in range(decimation): controller.step_physics()
                controller._observe_and_push()
                row = controller.snapshot(terrain)
                rows.append(row)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
                if row["mode"] == "POLICY":
                    bad = (row["base_height_above_terrain_m"] < 0.15
                           or abs(row["roll_deg"]) > 60 or abs(row["pitch_deg"]) > 60)
                    bad_since = (bad_since if bad_since is not None else row["sim_t_s"]) if bad else None
                    if bad_since is not None and row["sim_t_s"] - bad_since > 0.5 and not viewer_obj:
                        fell_at = row["sim_t_s"]; break
                    if course:
                        if sign * row["world_x_m"] > best_x + 0.05:
                            best_x, best_t = sign * row["world_x_m"], row["sim_t_s"]
                        elif row["sim_t_s"] - best_t > 15.0 and not viewer_obj:
                            stuck_at = row["sim_t_s"]; break
                if viewer_obj:
                    viewer_obj.sync()
                    
                    remaining = t_wall + (k+1)*policy_dt - time.monotonic()
                    if remaining > 0: time.sleep(remaining)
                if k % 250 == 0:
                    print(f"SIM2SIM {terrain} t={row['sim_t_s']:.2f}s mode={row['mode']} "
                          f"base_h={row['base_height_above_terrain_m']:.3f}m "
                          f"pitch={row['pitch_deg']:+.1f}deg "
                          f"vx={row['actual_vx_b_m_s']:+.2f}m/s", flush=True)
    finally:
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
        "heading_hold": heading_hold is not None,
        "fell_at_s": fell_at,
        **straight_line_stats(rows),
        **(course_stats(terrain, rows, stuck_at) if course else {}),
        "csv": str(out_csv),
    }
    print("SIM2SIM_SUMMARY " + json.dumps(summary, sort_keys=True), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description="Validate the state estimation policy in MuJoCo.")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Policy checkpoint path")
    p.add_argument("--mjcf", type=Path, default=None, help="Exact Quadruped MuJoCo XML")
    p.add_argument("--terrain", choices=TERRAINS + COURSES, default="flat")
    p.add_argument("--batch", action="store_true", help="Run all terrains headlessly and write summary.json")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--check", action="store_true", help="Validate model/checkpoint and exit without rollout")
    p.add_argument("--device", default="cpu", help="PyTorch inference device (cpu avoids GPU contention)")
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--command", type=float, nargs=3, default=None,
                   metavar=("VX", "VY", "YAW"), help="Headless fixed command")
    p.add_argument("--speed", type=float, default=0.5)
    p.add_argument("--ground-friction", type=float, default=0.8)
    p.add_argument("--delay-steps", type=int, default=1)
    p.add_argument("--pose-seconds", type=float, default=2.5)
    p.add_argument("--takeover-seconds", type=float, default=1.5)
    p.add_argument("--max-joint-speed", type=float, default=2.5)
    p.add_argument("--clamp-targets", action="store_true",
                   help="Opt-in safety override; NOT Newton's raw JointPositionAction semantics")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--heading-hold", action="store_true",
                   help="Hold heading on IMU yaw like the robot's CommandShaper (wz command = 0 only)")
    a = p.parse_args()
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
        build_mujoco_stage(ckpt, a.mjcf, a.terrain, friction=a.ground_friction)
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
