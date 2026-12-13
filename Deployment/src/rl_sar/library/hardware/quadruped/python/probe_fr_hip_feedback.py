#!/usr/bin/env python3


import argparse
import socket
import struct
import time
from motor_bridge import protocol
from motor_command_layer import decode_mit_feedback_frame

FRAME = struct.Struct("=IB3x8s")
EFF_FLAG = 0x80000000
RTR_FLAG = 0x40000000
ERR_FLAG = 0x20000000
EFF_MASK = 0x1FFFFFFF

parser = argparse.ArgumentParser()
parser.add_argument("--duration", type=float, default=5.0)
args = parser.parse_args()

if args.duration <= 0:
    parser.error("Duration must be positive")

counts = {2: 0, 24: 0, 21: 0}
proto = protocol()
latest = None
first_ns = None
last_ns = None
max_gap_ms = 0.0
probe_start_ns = time.monotonic_ns()
long_gaps = []
commands = {"E": [], "T": [], "D": []}

with socket.socket(
    socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW
) as can:
    can.bind(("slcan1",))
    can.settimeout(0.2)

    end = time.monotonic() + args.duration

    while time.monotonic() < end:
        try:
            raw = can.recv(FRAME.size)
        except socket.timeout:
            continue

        if len(raw) != FRAME.size:
            continue

        can_id, length, data = FRAME.unpack(raw)

        if not (can_id & EFF_FLAG):
            continue
        if can_id & (RTR_FLAG | ERR_FLAG):
            continue
        if length != 8:
            continue

        arb = can_id & EFF_MASK
        comm_type = (arb >> 24) & 0x1F
        motor_id = (arb >> 8) & 0xFF
        host_id = arb & 0xFF

        
        
        if (arb & 0xFF) == 0x01:
            if comm_type == 1:
                commands["T"].append(time.monotonic_ns())
            elif comm_type in (3, 4):
                extra = (arb >> 8) & 0xFFFF
                if extra == 0xFD:
                    name = "E" if comm_type == 3 else "D"
                    commands[name].append(time.monotonic_ns())

        if motor_id != 0x01 or host_id != 0xFD:
            continue

        if comm_type not in counts:
            continue

        counts[comm_type] += 1

        if comm_type == 2:
            decoded = decode_mit_feedback_frame(arb, data, proto)
            if decoded is not None:
                latest = decoded
            now_ns = time.monotonic_ns()

            if first_ns is None:
                first_ns = now_ns

            if last_ns is not None:
                gap_ms = (now_ns - last_ns) / 1e6
                max_gap_ms = max(max_gap_ms, gap_ms)

                if gap_ms > 10.0:
                    long_gaps.append((
                        counts[2] - 1,
                        counts[2],
                        last_ns,
                        now_ns,
                        gap_ms
                    ))

            last_ns = now_ns

hz = 0.0
if counts[2] > 1 and last_ns > first_ns:
    hz = (counts[2] - 1) * 1e9 / (last_ns - first_ns)

print("FR_hip | slcan1 | motor 0x01")
print(f"Type-2 feedback: {counts[2]} frames")
print(f"Type-24 active:  {counts[24]} frames")
print(f"Type-21 faults:  {counts[21]} frames")
print(f"Type-2 rate:     {hz:.2f} Hz")
print(f"Maximum gap:     {max_gap_ms:.3f} ms")
print("Probe CAN transmission: NONE")

print(
    f"Observed commands: "
    f"E={len(commands['E'])} "
    f"T={len(commands['T'])} "
    f"D={len(commands['D'])}"
)

print(f"FEEDBACK GAPS >10 ms: {len(long_gaps)}")

for before, after, t0, t1, gap_ms in long_gaps:

    if not commands["T"]:
        phase = "UNKNOWN (MIT commands not observed)"
    elif t1 < commands["T"][0]:
        phase = "STARTUP"
    elif t0 > commands["T"][-1]:
        phase = "SHUTDOWN"
    elif t0 >= commands["T"][0] and t1 <= commands["T"][-1]:
        phase = "DURING MIT STREAM"
    else:
        phase = "COMMAND TRANSITION"

    elapsed_s = (t1 - probe_start_ns) / 1e9

    print(
        f"LONG_GAP frames={before}->{after} "
        f"time={elapsed_s:.6f}s "
        f"gap={gap_ms:.3f}ms "
        f"phase={phase}"
    )

if latest is not None:
    print(f"FR_hip joint q:  {-latest['position']:.5f} rad")
    print(f"FR_hip joint dq: {-latest['velocity']:.5f} rad/s")
    print(f"Temperature:     {latest['temperature_c']:.1f} C")
    print(f"Fault bits:      {latest['fault_bits']}")
else:
    print("No fresh position measurement received")
