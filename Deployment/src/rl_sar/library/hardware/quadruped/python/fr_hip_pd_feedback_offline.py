#!/usr/bin/env python3


import socket
import struct
import time

from motor_bridge import protocol
from motor_command_layer import decode_mit_feedback_frame
from fr_hip_pd_test import (
    DT, MOVE_TIME, HOLD_TIME, Q_TARGET,
    pd_control, send
)

OFFLINE_SOCKET = "/tmp/quadruped_motor_bridge_offline.sock"
FRAME = struct.Struct("=IB3x8s")
EFF = 0x80000000
MASK = 0x1FFFFFFF


def decode(raw, proto):
    if len(raw) != FRAME.size:
        return None

    can_id, length, data = FRAME.unpack(raw)

    if not (can_id & EFF) or length != 8:
        return None

    arb = can_id & MASK

    if (arb & 0xFF) != 0xFD:
        return None

    feedback = decode_mit_feedback_frame(arb, data, proto)

    if feedback is None or feedback["motor_id"] != 0x01:
        return None

    if feedback["fault_bits"]:
        raise RuntimeError("FR_hip motor fault")

    
    return -feedback["position"], -feedback["velocity"]


def trajectory(q_start, t):
    a = min(max(t / MOVE_TIME, 0.0), 1.0)

    s = 10*a**3 - 15*a**4 + 6*a**5
    ds = (30*a**2 - 60*a**3 + 30*a**4) / MOVE_TIME

    delta = Q_TARGET - q_start
    return q_start + s*delta, ds*delta


def main():
    proto = protocol()

    with socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as can:
        can.bind(("slcan1",))
        can.settimeout(0.2)

        
        feedback = None
        deadline = time.monotonic() + 3.0

        while feedback is None and time.monotonic() < deadline:
            try:
                feedback = decode(can.recv(FRAME.size), proto)
            except socket.timeout:
                pass

        if feedback is None:
            raise RuntimeError("No FR_hip feedback received")

        q_start = feedback[0]

        if not -0.7 <= q_start <= 0.7:
            raise RuntimeError("FR_hip outside configured limits")

        print(f"Measured initial q: {q_start:+.5f} rad")
        print(f"Desired final q:   {Q_TARGET:+.5f} rad")
        print("CAN receiving enabled; torque output OFFLINE")

        can.setblocking(False)
        last_feedback_ns = time.monotonic_ns()
        count = 0

        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as ipc:
            ipc.connect(OFFLINE_SOCKET)

            try:
                send(ipc, "E")
                next_ns = time.monotonic_ns()

                steps = round((MOVE_TIME + HOLD_TIME) / DT)

                for i in range(steps):
                    
                    for _ in range(64):
                        try:
                            raw = can.recv(FRAME.size)
                        except BlockingIOError:
                            break

                        result = decode(raw, proto)

                        if result is not None:
                            feedback = result
                            last_feedback_ns = time.monotonic_ns()

                    age_ms = (
                        time.monotonic_ns() - last_feedback_ns
                    ) / 1e6

                    if age_ms > 10.0:
                        raise RuntimeError(
                            f"FR_hip feedback stale: {age_ms:.2f} ms"
                        )

                    q, dq = feedback
                    t = i * DT

                    q_des, dq_des = trajectory(q_start, t)
                    tau = pd_control(q, dq, q_des, dq_des)

                    
                    send(ipc, "T", tau)
                    count += 1

                    if i % 100 == 0:
                        print(
                            f"t={t:.2f}s "
                            f"q_real={q:+.4f} "
                            f"q_des={q_des:+.4f} "
                            f"tau={tau:+.3f} Nm"
                        )

                    next_ns += 5_000_000
                    remaining = (
                        next_ns - time.monotonic_ns()
                    ) / 1e9

                    if remaining > 0:
                        time.sleep(remaining)

            finally:
                send(ipc, "D")

        print(f"Offline torque packets: {count}")
        print("REAL FEEDBACK + OFFLINE CONTROL TEST COMPLETE")


if __name__ == "__main__":
    main()
