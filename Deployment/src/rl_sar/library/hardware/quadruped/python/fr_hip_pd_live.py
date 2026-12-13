#!/usr/bin/env python3


import argparse
import sys
from collections import deque
import math
import socket
import struct
import time

from motor_bridge import protocol
from motor_command_layer import decode_mit_feedback_frame
from fr_hip_pd_test import send

DT = 0.005
MOVE_TIME = 12.0
HOLD_TIME = 1.0

Q_TARGET = -0.600

KP = 250.0
KD = 4.0
TORQUE_LIMIT = 30.0


TORQUE_SLEW = 0.05


def trajectory(q_start, t):
    alpha = min(max(t / MOVE_TIME, 0.0), 1.0)

    s = 3.0 * alpha**2 - 2.0 * alpha**3
    ds = 6.0 * alpha * (1.0 - alpha) / MOVE_TIME

    delta = Q_TARGET - q_start

    q_des = q_start + s * delta
    dq_des = ds * delta

    return q_des, dq_des


def pd_control(q, dq, q_des, dq_des):
    tau = KP * (q_des - q) + KD * (dq_des - dq)

    return max(-TORQUE_LIMIT, min(TORQUE_LIMIT, tau))


SOCKET_PATH = "/tmp/quadruped_motor_bridge.sock"
FRAME = struct.Struct("=IB3x8s")
SO_TIMESTAMPNS = getattr(socket, "SO_TIMESTAMPNS", 35)

CAN_EFF_FLAG = 0x80000000
CAN_RTR_FLAG = 0x40000000
CAN_ERR_FLAG = 0x20000000
CAN_EFF_MASK = 0x1FFFFFFF

PERIOD_NS = 5_000_000
MAX_FEEDBACK_AGE_NS = 10_000_000


TEST_Q_MIN = -0.68
TEST_Q_MAX = 0.68
MAX_VELOCITY = 5.0
MAX_POSITION_ERROR = 0.15
MAX_TEMPERATURE = 55.0


def decode_frame(raw, proto):
    if len(raw) != FRAME.size:
        return None

    can_id, length, data = FRAME.unpack(raw)

    if not (can_id & CAN_EFF_FLAG):
        return None

    if can_id & (CAN_RTR_FLAG | CAN_ERR_FLAG):
        return None

    if length != 8:
        return None

    arb = can_id & CAN_EFF_MASK

    if ((arb >> 24) & 0x1F) != 2:
        return None

    if (arb & 0xFF) != 0xFD:
        return None

    fb = decode_mit_feedback_frame(arb, data, proto)

    if fb is None or fb["motor_id"] != 0x01:
        return None

    if fb["fault_bits"]:
        raise RuntimeError(
            f"FR_hip motor fault: {fb['fault_bits']}"
        )

    if fb["temperature_c"] >= MAX_TEMPERATURE:
        raise RuntimeError("FR_hip temperature limit")

    
    q = -fb["position"]
    dq = -fb["velocity"]

    if not math.isfinite(q) or not math.isfinite(dq):
        raise RuntimeError("Invalid encoder measurement")

    return q, dq, time.monotonic_ns(), -fb["torque"], fb["mode_status"]



def latest_feedback(can, proto, previous=None):
    latest = previous

    for _ in range(64):
        try:
            raw, ancdata, flags, _ = can.recvmsg(
                FRAME.size,
                socket.CMSG_SPACE(16)
            )
        except BlockingIOError:
            break

        if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
            raise RuntimeError("Truncated CAN message")

        result = decode_frame(raw, proto)
        if result is None:
            continue

        kernel_wall_ns = None

        for level, kind, payload in ancdata:
            if (
                level == socket.SOL_SOCKET
                and kind == SO_TIMESTAMPNS
                and len(payload) >= 16
            ):
                sec, nsec = struct.unpack("=qq", payload[:16])
                kernel_wall_ns = sec * 1_000_000_000 + nsec

        if kernel_wall_ns is None:
            raise RuntimeError("Missing CAN kernel timestamp")

        
        now_mono = time.monotonic_ns()
        now_wall = time.time_ns()
        delivery_ns = now_wall - kernel_wall_ns

        if delivery_ns < 0 or delivery_ns > 100_000_000:
            raise RuntimeError("Invalid CAN timestamp conversion")

        kernel_mono_ns = now_mono - delivery_ns

        latest = (
            result[0],
            result[1],
            kernel_mono_ns,
            *result[3:]
        )

    return latest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--confirm-robot-supported",
        action="store_true"
    )
    args = parser.parse_args()

    if not args.confirm_robot_supported:
        parser.error("Robot support confirmation required")

    if TORQUE_LIMIT != 30.0 or Q_TARGET != -0.6:
        raise RuntimeError("Unexpected PD test configuration")

    proto = protocol()

    print("FR_HIP LIVE PD POSITION TEST")
    print(f"Kp={KP} Kd={KD}")
    print(f"Torque limit=+/-{TORQUE_LIMIT} Nm")
    print(f"Target={Q_TARGET:+.5f} rad")
    print(f"Control={1/DT:.0f} Hz")

    with socket.socket(
        socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW
    ) as can, socket.socket(
        socket.AF_UNIX, socket.SOCK_DGRAM
    ) as ipc:

        can.bind(("slcan1",))
        can.setsockopt(
            socket.SOL_SOCKET, SO_TIMESTAMPNS, 1
        )
        can.setblocking(False)
        ipc.connect(SOCKET_PATH)

        enabled = False
        count = 0
        recent = deque(maxlen=120)
        last_cycle_ns = None
        last_feedback_ns = None
        max_cycle_ms = 0.0
        max_feedback_age_ms = 0.0
        max_feedback_gap_ms = 0.0
        previous_tau = 0.0

        try:
            
            send(ipc, "E")
            enabled = True
            enable_ns = time.monotonic_ns()

            feedback = None

            
            while (
                feedback is None
                and time.monotonic_ns() - enable_ns < 12_000_000
            ):
                feedback = latest_feedback(
                    can, proto, feedback
                )
                if feedback is None:
                    time.sleep(0.0005)

            if feedback is None:
                raise RuntimeError(
                    "No initial Type-2 feedback after enable"
                )

            q_start, dq_start, received_ns, tau_fb, mode = feedback

            if not TEST_Q_MIN <= q_start <= TEST_Q_MAX:
                raise RuntimeError(
                    f"Initial position outside test range: {q_start}"
                )

            if abs(dq_start) > 0.25:
                raise RuntimeError(
                    "Initial motor velocity too high"
                )

            print(f"Initial q={q_start:+.5f} rad")

            next_ns = time.monotonic_ns()
            start_ns = next_ns
            steps = round((MOVE_TIME + HOLD_TIME) / DT)

            for i in range(steps):
                now_ns = time.monotonic_ns()

                if last_cycle_ns is not None:
                    cycle_ms = (now_ns - last_cycle_ns) / 1e6
                    max_cycle_ms = max(max_cycle_ms, cycle_ms)

                last_cycle_ns = now_ns

                if now_ns - next_ns > 10_000_000:
                    raise RuntimeError("Control scheduling delay")

                feedback = latest_feedback(
                    can, proto, feedback
                )

                q, dq, received_ns, tau_fb, mode = feedback

                age_ms = (
                    time.monotonic_ns() - received_ns
                ) / 1e6

                max_feedback_age_ms = max(
                    max_feedback_age_ms, age_ms
                )

                if (
                    last_feedback_ns is not None
                    and received_ns > last_feedback_ns
                ):
                    gap_ms = (
                        received_ns - last_feedback_ns
                    ) / 1e6

                    max_feedback_gap_ms = max(
                        max_feedback_gap_ms, gap_ms
                    )

                if (
                    last_feedback_ns is None
                    or received_ns > last_feedback_ns
                ):
                    last_feedback_ns = received_ns

                if age_ms > 10:
                    raise RuntimeError(
                        f"Stale motor feedback: {age_ms:.2f} ms"
                    )

                if not TEST_Q_MIN <= q <= TEST_Q_MAX:
                    raise RuntimeError("Joint outside test envelope")

                if abs(dq) > MAX_VELOCITY:
                    raise RuntimeError("Excessive joint velocity")

                t = (now_ns - start_ns) / 1e9
                q_des, dq_des = trajectory(q_start, t)

                recent.append((
                    t, q, q_des, dq, dq_des,
                    previous_tau, tau_fb, age_ms
                ))

                if abs(q_des - q) > MAX_POSITION_ERROR:
                    raise RuntimeError(
                        f"Excessive position error "
                        f"t={t:.4f}s "
                        f"q={q:+.5f} "
                        f"q_des={q_des:+.5f} "
                        f"error={q_des-q:+.5f} "
                        f"dq={dq:+.5f} "
                        f"dq_des={dq_des:+.5f} "
                        f"tau_prev={previous_tau:+.3f} "
                        f"tau_fb={tau_fb:+.3f} "
                        f"kernel_age={age_ms:.3f}ms "
                        f"feedback_gap_max={max_feedback_gap_ms:.3f}ms "
                        f"cycle_max={max_cycle_ms:.3f}ms"
                    )

                tau_requested = pd_control(
                    q, dq, q_des, dq_des
                )

                
                tau = max(
                    previous_tau - TORQUE_SLEW,
                    min(previous_tau + TORQUE_SLEW, tau_requested)
                )

                previous_tau = tau

                if not math.isfinite(tau) or abs(tau) > 30.0:
                    raise RuntimeError("Invalid torque command")

                send(ipc, "T", tau)
                count += 1

                if i % 100 == 0:
                    print(
                        f"t={t:.2f}s "
                        f"q={q:+.4f} "
                        f"target={q_des:+.4f} "
                        f"dq={dq:+.4f} "
                        f"tau_cmd={tau:+.3f} tau_fb={tau_fb:+.3f} mode={mode} "
                        f"kernel_age={age_ms:.2f}ms "
                        f"cycle_max={max_cycle_ms:.2f}ms "
                        f"feedback_gap_max={max_feedback_gap_ms:.2f}ms",
                        flush=True
                    )

                next_ns += PERIOD_NS
                remaining = (
                    next_ns - time.monotonic_ns()
                ) / 1e9

                if remaining > 0:
                    time.sleep(remaining)

            print(f"Final measured q={feedback[0]:+.5f}")
            print(f"Torque commands submitted={count}")

        finally:
            print(
                f"SYNC max_feedback_age="
                f"{max_feedback_age_ms:.3f} ms "
                f"max_feedback_gap="
                f"{max_feedback_gap_ms:.3f} ms "
                f"max_control_interval="
                f"{max_cycle_ms:.3f} ms",
                flush=True
            )

            if enabled:
                send(ipc, "D")
                print("Motor disable requested", flush=True)

            if sys.exc_info()[0] is not None and recent:
                print("LAST 120 CONTROL SAMPLES:", flush=True)

                for sample in recent:
                    t, q, q_des, dq, dq_des, tau, tau_fb, age = sample
                    print(
                        f"TRACE t={t:.4f} "
                        f"q={q:+.5f} q_des={q_des:+.5f} "
                        f"dq={dq:+.4f} dq_des={dq_des:+.4f} "
                        f"tau={tau:+.3f} tau_fb={tau_fb:+.3f} "
                        f"age={age:.3f}ms"
                    )


if __name__ == "__main__":
    main()
