#!/usr/bin/env python3


import socket
import struct
import time

SOCKET_PATH = "/tmp/quadruped_motor_bridge_offline.sock"
PACKET = struct.Struct("<4sB3x12fQ")

FR_HIP_INDEX = 3  

DT = 0.005
MOVE_TIME = 2.0
HOLD_TIME = 1.0

Q_START = 0.47325
Q_TARGET = 0.40000

KP = 8.0
KD = 1.2
TORQUE_LIMIT = 2.0


def trajectory(t):
    a = min(max(t / MOVE_TIME, 0.0), 1.0)

    
    s = 10*a**3 - 15*a**4 + 6*a**5
    ds = (30*a**2 - 60*a**3 + 30*a**4) / MOVE_TIME

    delta = Q_TARGET - Q_START

    q_des = Q_START + s * delta
    dq_des = ds * delta

    return q_des, dq_des


def pd_control(q, dq, q_des, dq_des):
    error = q_des - q
    velocity_error = dq_des - dq

    torque = KP * error + KD * velocity_error

    torque = max(
        -TORQUE_LIMIT,
        min(TORQUE_LIMIT, torque)
    )

    return torque


def send(sock, op, torque=0.0):
    torques = [0.0] * 12
    torques[FR_HIP_INDEX] = torque

    packet = PACKET.pack(
        b"GLTR",
        ord(op),
        *torques,
        time.monotonic_ns()
    )

    sock.send(packet)


def main():
    
    
    q = Q_START
    dq = 0.0

    inertia = 0.20
    damping = 0.35

    steps = round((MOVE_TIME + HOLD_TIME) / DT)
    period_ns = 5_000_000
    max_torque = 0.0

    print("FR_HIP PD TEST — OFFLINE ONLY")
    print(f"Start: {Q_START:.5f} rad")
    print(f"Target: {Q_TARGET:.5f} rad")
    print(f"Control: {1.0 / DT:.0f} Hz")
    print(f"Torque limit: +/-{TORQUE_LIMIT:.1f} Nm")

    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.connect(SOCKET_PATH)

        next_ns = time.monotonic_ns()
        count = 0

        try:
            send(sock, "E")

            for i in range(steps):
                t = i * DT

                q_des, dq_des = trajectory(t)

                torque = pd_control(
                    q, dq, q_des, dq_des
                )

                max_torque = max(max_torque, abs(torque))

                
                
                send(sock, "T", torque)
                count += 1

                
                ddq = (torque - damping*dq) / inertia
                dq += ddq * DT
                q += dq * DT

                if i % 100 == 0:
                    print(
                        f"t={t:.2f}s "
                        f"q={q:+.4f} "
                        f"target={q_des:+.4f} "
                        f"tau={torque:+.3f} Nm"
                    )

                next_ns += period_ns
                remaining = (
                    next_ns - time.monotonic_ns()
                ) / 1e9

                if remaining > 0:
                    time.sleep(remaining)

        finally:
            send(sock, "D")

    print(f"Final simulated q: {q:+.5f} rad")
    print(f"Maximum commanded torque: {max_torque:.3f} Nm")
    print(f"Torque packets submitted: {count}")
    print("OFFLINE TEST COMPLETE — NO CAN TRANSMISSION")


if __name__ == "__main__":
    main()
