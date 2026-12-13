#!/usr/bin/env python3


import argparse
import errno
import math
import socket
import struct
import time
from pathlib import Path

import yaml
from motor_command_layer import (
    mit_can_id,
    motor_management_can_id,
    pack_mit_command,
)

ROOT = Path(__file__).resolve().parents[1]
SOCKET_PATH = "/tmp/quadruped_motor_bridge.sock"

PACKET = struct.Struct("<4sB3x12fQ")
CAN_FRAME = struct.Struct("=IB3x8s")
CAN_EFF_FLAG = 0x80000000


ROUTES = (
    
    ("BL_hip",   "can1", 0x0A, -1),
    ("BR_hip",   "can1", 0x07, -1),
    ("FL_hip",   "can1", 0x04, -1),
    ("FR_hip",   "can1", 0x01, -1),
    ("BL_thigh", "can2", 0x0B, -1),
    ("BR_thigh", "can0", 0x08, -1),
    ("FL_thigh", "can2", 0x05, -1),
    ("FR_thigh", "can0", 0x02, -1),
    ("BL_calf",  "can2", 0x0C, +1),
    ("BR_calf",  "can0", 0x09, +1),
    ("FL_calf",  "can2", 0x06, +1),
    ("FR_calf",  "can0", 0x03, +1),
)


def protocol():
    path = ROOT / "config/mit_motor_control.yaml"
    cfg = yaml.safe_load(path.read_text())

    if cfg["motor"]["command_encoding"] != "official":
        raise RuntimeError("Expected official RS04 encoding")

    proto = dict(cfg["mit_protocol"])
    proto["use_float_to_uint"] = False

    if (
        proto["comm_type_mit_control"],
        proto["comm_type_enable"],
        proto["comm_type_stop"],
        proto["master_id"],
    ) != (1, 3, 4, 0xFD):
        raise RuntimeError("Unexpected RS04 protocol configuration")

    return proto



DAMP_KD = 20.0
DAMP_DURATION_NS = 3_000_000_000
DAMP_PERIOD_NS = 5_000_000


def run_damped_stop(server, send, proto):
    


    damping = build_frames(ord("P"), [0.0]*12, proto)
    disable = build_frames(ord("D"), [0.0]*12, proto)
    end = time.monotonic_ns() + DAMP_DURATION_NS
    next_send = time.monotonic_ns()
    while True:
        now = time.monotonic_ns()
        if now >= end:
            send(disable)
            return
        if now >= next_send:
            send(damping)
            
            next_send = time.monotonic_ns() + DAMP_PERIOD_NS
            continue
        wait_ns = min(next_send, end) - now
        server.settimeout(wait_ns / 1e9)
        try:
            data = server.recv(4096)
        except socket.timeout:
            continue
        if len(data) != PACKET.size:
            continue
        magic, operation, *values = PACKET.unpack(data)
        if (magic == b"GLTR" and operation == ord("D") and
                values[-1] <= time.monotonic_ns() and
                all(v == 0.0 for v in values[:-1])):
            send(disable)
            return
        


def build_frames(operation, torques, proto):
    if operation not in (ord("T"), ord("E"), ord("D"), ord("P")):
        raise ValueError("Unknown operation")

    if len(torques) != 12:
        raise ValueError("Expected 12 torques")

    if any(not math.isfinite(t) or abs(t) > 110 for t in torques):
        raise ValueError("Invalid torque")

    if operation != ord("T") and any(t != 0 for t in torques):
        raise ValueError("Management command requires zero torque")

    payload = pack_mit_command(0, 0, 0, 0, proto)

    if payload[4:] != bytes(4):
        raise RuntimeError("Motor-side Kp/Kd must be zero")
    if operation == ord("P"):
        if not (proto["kd_min"] == 0.0 and proto["kd_max"] == 100.0):
            raise RuntimeError("Unexpected RS04 damping encoding")
        payload = pack_mit_command(0, 0, 0, DAMP_KD, proto)
        if payload[4:6] != bytes(2) or abs(int.from_bytes(payload[6:8], "big") / 65535.0 * 100 - DAMP_KD) > 0.01:
            raise RuntimeError("Invalid damping gain encoding")

    frames = []

    for (name, bus, mid, sign), torque in zip(ROUTES, torques):
        if operation in (ord("T"), ord("P")):
            can_id = mit_can_id(mid, proto, sign * torque)
            data = payload
        else:
            key = (
                "comm_type_enable"
                if operation == ord("E")
                else "comm_type_stop"
            )
            can_id = motor_management_can_id(mid, proto, key)
            data = bytes(8)

        frames.append((name, bus, can_id, data))

    return frames


class CanTx:
    def __init__(self):
        self.sockets = {}

        try:
            for bus in ("can0", "can1", "can2"):
                s = socket.socket(
                    socket.PF_CAN,
                    socket.SOCK_RAW,
                    socket.CAN_RAW
                )
                s.setblocking(False)
                s.bind((bus,))
                self.sockets[bus] = s
        except Exception:
            self.close()
            raise

    def send(self, frames):
        
        deadline = time.monotonic_ns() + 2_000_000  

        for name, bus, can_id, data in frames:
            frame = CAN_FRAME.pack(
                CAN_EFF_FLAG | can_id,
                len(data),
                data
            )

            while True:
                try:
                    written = self.sockets[bus].send(frame)
                    break

                except OSError as exc:
                    temporary = (
                        exc.errno in (
                            errno.ENOBUFS,
                            errno.EAGAIN
                        )
                        or isinstance(exc, socket.timeout)
                    )

                    if not temporary:
                        raise

                    if time.monotonic_ns() >= deadline:
                        raise RuntimeError(
                            f"CAN TX STALLED: {bus} {name}, "
                            f"last error={exc!r}; "
                            "STOP CONTROL AND CHECK CAN BUS"
                        ) from exc

                    time.sleep(0.0002)

            if written != len(frame):
                raise RuntimeError(
                    f"Incomplete CAN transmission: {name}"
                )

    def close(self):
        for s in self.sockets.values():
            s.close()
        self.sockets.clear()


def self_test(proto):
    for operation in ("T", "E", "D", "P"):
        torques = (
            [1.0 if i % 2 else -1.0 for i in range(12)]
            if operation == "T"
            else [0.0] * 12
        )

        frames = build_frames(ord(operation), torques, proto)

        assert len(frames) == 12
        assert len({
            (bus, can_id & 0xFF)
            for _, bus, can_id, _ in frames
        }) == 12
        assert all(len(data) == 8 for _, _, _, data in frames)

    for _, _, can_id, data in build_frames(ord("P"), [0.0]*12, proto):
        assert (can_id >> 24) & 0x1f == 1
        assert (can_id >> 8) & 0xffff == 0x7fff
        assert data[:4] == bytes.fromhex("7fff7fff")
        assert data[4:6] == bytes(2)
        assert abs(int.from_bytes(data[6:8], "big") / 65535.0 * 100 - DAMP_KD) < 0.01
    try:
        build_frames(ord("P"), [1.0]+[0.0]*11, proto)
    except ValueError:
        pass
    else:
        raise AssertionError("Nonzero feed-forward accepted for P")
    print("PASS: damped-stop frame encoding and zero feed-forward")
    assert PACKET.size == 64
    assert CAN_FRAME.size == 16

    print("PASS: 12 RS04 torque/enable/disable frames encoded")
    print("PASS: CAN and IPC packet formats")
    print("NO CAN TRANSMISSION")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--socket-path", default=SOCKET_PATH)
    parser.add_argument(
        "--only-motor",
        choices=[route[0] for route in ROUTES],
        default=None
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "disable-only", "actuation"),
        default="offline"
    )

    parser.add_argument(
        "--single-motor-live-test",
        action="store_true"
    )
    parser.add_argument(
        "--fr-hip-pd",
        action="store_true",
        help="Allow bounded FR_hip PD torque"
    )
    
    parser.add_argument(
        "--four-calf-pulse-test",
        action="store_true",
        help="Guarded one-shot test of a selected calf motor"
    )
    parser.add_argument(
        "--fl-calf-pulse-test",
        action="store_true",
        help="One-shot FL calf: max 1 Nm for 100 ms"
    )
    
    parser.add_argument(
        "--stand-only-test",
        action="store_true",
        help="One-shot supported stand test, max 110 Nm per motor"
    )
    parser.add_argument(
        "--full-body-live-test",
        action="store_true",
        help="Explicit 12-motor actuation mode"
    )
    args = parser.parse_args()

    if args.stand_only_test and (
        args.full_body_live_test
        or args.single_motor_live_test
        or args.only_motor is not None
        or args.fr_hip_pd
        or getattr(args, "fl_calf_pulse_test", False)
        or getattr(args, "four_calf_pulse_test", False)
    ):
        parser.error("Conflicting stand-only actuation options")
    if args.fl_calf_pulse_test and args.four_calf_pulse_test:
        parser.error("Select only one calf pulse mode")
    pulse_test = (
        args.fl_calf_pulse_test or args.four_calf_pulse_test
    )
    if args.mode != "offline" and args.socket_path != SOCKET_PATH:
        parser.error("Custom socket path is allowed only in offline mode")
    if args.mode == "actuation":
        single = (
            args.single_motor_live_test
            and args.only_motor is not None
        )
        full = args.full_body_live_test or args.stand_only_test

        if single == full:
            parser.error(
                "Choose exactly one actuation mode: "
                "--full-body-live-test or "
                "--single-motor-live-test --only-motor"
            )

        if full and (
            args.single_motor_live_test
            or args.only_motor is not None
            or args.fr_hip_pd
            or pulse_test
        ):
            parser.error("Conflicting full-body options")

    elif args.full_body_live_test or args.stand_only_test or args.single_motor_live_test or (
        args.only_motor is not None and args.mode != "offline"
    ):
        parser.error("Invalid actuation mode combination")

    if args.fr_hip_pd:
        if not (
            args.mode == "actuation"
            and args.single_motor_live_test
            and args.only_motor == "FR_hip"
        ):
            parser.error(
                "--fr-hip-pd requires isolated FR_hip actuation mode"
            )

    if pulse_test and not (
        args.mode == "actuation"
        and args.single_motor_live_test
        and (
            (args.fl_calf_pulse_test and
             args.only_motor == "FL_calf")
            or
            (args.four_calf_pulse_test and
             args.only_motor in (
                 "BL_calf", "BR_calf",
                 "FL_calf", "FR_calf"
             ))
        )
        and not args.fr_hip_pd
    ):
        parser.error(
            "--fl-calf-pulse-test requires isolated FL_calf actuation"
        )

    proto = protocol()

    if args.self_test:
        self_test(proto)
        return

    path = Path(args.socket_path)

    if path.exists():
        raise SystemExit(
            "Bridge socket exists. Stop the old bridge first."
        )

    can = CanTx() if args.mode != "offline" else None
    server = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)

    armed = False
    last_torque_ns = 0
    stand_used = False
    stand_started_ns = 0
    fl_calf_enable_used = False
    fl_calf_enabled_at_ns = 0
    count = 0

    try:
        server.bind(args.socket_path)
        path.chmod(0o600)
        server.settimeout(
            0.005 if args.mode == "actuation" else 0.5
        )

        print("QUADRUPED MOTOR BRIDGE:", args.mode.upper())
        print("Socket:", args.socket_path)
        print(
            "CAN:",
            "OFFLINE" if can is None else "can0 + can1 + can2",
            flush=True
        )

        while True:
            if (
                args.stand_only_test and armed and
                time.monotonic_ns() - stand_started_ns >= 20_000_000_000
            ):
                try:
                    can.send(
                        build_frames(ord("D"), [0.0]*12, proto)
                    )
                finally:
                    armed = False

                print(
                    "STAND-ONLY HARD TIMEOUT: disable sent",
                    flush=True
                )
                break
            if pulse_test and armed:
                now_ns = time.monotonic_ns()
                pulse_expired = (
                    now_ns - fl_calf_enabled_at_ns >= 100_000_000
                )
                stream_expired = (
                    now_ns - last_torque_ns >= 15_000_000
                )

                if pulse_expired or stream_expired:
                    try:
                        can.send(
                            build_frames(ord("D"), [0.0]*12, proto)
                        )
                    except Exception:
                        print(
                            "CRITICAL: CAN disable failed; "
                            "use hardware cutoff",
                            flush=True
                        )
                        raise

                    armed = False
                    print(
                        "FL calf test auto-disabled",
                        flush=True
                    )
                    continue

            try:
                data = server.recv(4096)

            except socket.timeout:
                if (
                    armed and
                    time.monotonic_ns() - last_torque_ns > (50_000_000 if args.full_body_live_test else 15_000_000)
                ):
                    try:
                        can.send(
                            build_frames(ord("D"), [0.0]*12, proto)
                        )
                    finally:
                        armed = False
                    print(
                        "Output disabled: command stream interrupted",
                        flush=True
                    )
                continue

            if len(data) != PACKET.size:
                continue

            magic, operation, *values = PACKET.unpack(data)
            torques = values[:-1]
            timestamp = values[-1]
            now = time.monotonic_ns()

            if magic != b"GLTR" or timestamp > now:
                continue

            if (
                operation != ord("D") and
                now - timestamp > 10_000_000
            ):
                continue

            try:
                frames = build_frames(operation, torques, proto)
            except ValueError as e:
                print("REJECT:", e, flush=True)
                continue

            if operation == ord("P"):
                
                if not ((args.mode == "actuation" and args.full_body_live_test and armed) or
                        (args.mode == "offline" and args.only_motor is None)):
                    print("REJECT: P requires armed full-body live or offline mode", flush=True)
                    continue
                print("DAMPED STOP: Kp=0 Kd=20 torque=0 for 3 s; then disable", flush=True)
                
                run_damped_stop(server, can.send if can is not None else lambda frames: None, proto)
                armed = False
                print("Damped stop finished; disable sent" if can is not None else "OFFLINE damped stop finished", flush=True)
                break

            
            
            if (
                args.only_motor is not None
                and operation in (ord("E"), ord("T"))
            ):
                frames = [
                    frame for frame in frames
                    if frame[0] == args.only_motor
                ]

                if len(frames) != 1:
                    raise RuntimeError(
                        "Selected motor route not found"
                    )

            if (
                pulse_test
                and operation == ord("E")
                and fl_calf_enable_used
            ):
                print(
                    "REJECT: FL calf test already enabled once",
                    flush=True
                )
                continue

            if args.stand_only_test:
                if operation == ord("E") and stand_used:
                    print("REJECT: stand-only re-enable", flush=True)
                    continue

                if operation == ord("T") and any(
                    abs(t) > 110.0 for t in torques
                ):
                    print(
                        "REJECT: stand-only torque exceeds 110 Nm",
                        flush=True
                    )
                    continue

            if args.single_motor_live_test and operation == ord("T"):
                index = next(
                    i for i, route in enumerate(ROUTES)
                    if route[0] == args.only_motor
                )

                
                if any(
                    torque != 0.0
                    for i, torque in enumerate(torques)
                    if i != index
                ):
                    print("REJECT: other joint torque", flush=True)
                    continue

                limit = (
                    30.0 if args.fr_hip_pd else
                    1.0 if pulse_test else
                    0.0
                )

                if abs(torques[index]) > limit:
                    print(
                        "REJECT: live torque limit exceeded",
                        flush=True
                    )
                    continue

            
            
            if args.full_body_live_test and operation == ord("T"):
                if any(not (-110.0 <= t <= 110.0) for t in torques):
                    print("REJECT: torque exceeds 110 Nm", flush=True)
                    continue

            if args.mode == "disable-only" and operation != ord("D"):
                print("REJECT: disable-only mode", flush=True)
                continue

            if (
                args.mode == "actuation" and
                operation == ord("T") and not armed
            ):
                print("REJECT: motors not enabled", flush=True)
                continue

            try:
                if can is not None:
                    can.send(frames)

                if args.mode == "actuation":
                    if operation == ord("E"):
                        armed = True
                        last_torque_ns = time.monotonic_ns()
                        if args.stand_only_test:
                            stand_used = True
                            stand_started_ns = last_torque_ns

                        if pulse_test:
                            fl_calf_enable_used = True
                            fl_calf_enabled_at_ns = last_torque_ns
                    elif operation == ord("T"):
                        last_torque_ns = time.monotonic_ns()
                    elif operation == ord("D"):
                        armed = False

            except Exception:
                if can is not None:
                    try:
                        can.send(
                            build_frames(ord("D"), [0.0]*12, proto)
                        )
                    except Exception:
                        pass
                raise

            count += 1

            if count <= 3 or operation != ord("T") or count % 200 == 0:
                label = "OFFLINE" if can is None else "CAN"

                print(
                    f"{label} operation={chr(operation)} "
                    f"count={count} frames={len(frames)} "
                    f"first_id=0x{frames[0][2]:08X}",
                    flush=True
                )

    except KeyboardInterrupt:
        pass

    finally:
        if can is not None and armed:
            try:
                can.send(
                    build_frames(ord("D"), [0.0]*12, proto)
                )
            except Exception as e:
                print("Motor disable transmission failed:", e)

        server.close()
        path.unlink(missing_ok=True)

        if can is not None:
            can.close()

        print("Bridge stopped.")


if __name__ == "__main__":
    main()
