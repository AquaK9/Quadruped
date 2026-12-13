#!/usr/bin/env python3


import argparse
import socket
import struct
import time

SOCKET_PATH = "/tmp/quadruped_motor_bridge.sock"
PACKET = struct.Struct("<4sB3x12fQ")

def send(sock, operation):
    torques = [0.0] * 12
    packet = PACKET.pack(
        b"GLTR",
        ord(operation),
        *torques,
        time.monotonic_ns()
    )
    sock.send(packet)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--confirm-robot-supported",
        action="store_true"
    )
    args = parser.parse_args()

    if not args.confirm_robot_supported:
        parser.error(
            "Live test requires mechanical support "
            "and explicit confirmation"
        )

    count = 0

    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.connect(SOCKET_PATH)

        try:
            send(sock, "E")
            print("Enable request submitted")

            period_ns = 5_000_000
            next_ns = time.monotonic_ns()

            for _ in range(400):
                send(sock, "T")
                count += 1

                next_ns += period_ns
                remaining = (next_ns - time.monotonic_ns()) / 1e9

                if remaining > 0:
                    time.sleep(remaining)

        finally:
            send(sock, "D")
            print("Disable request submitted")

    print(f"Torque packets submitted: {count}")
    print("Offline IPC test complete")

if __name__ == "__main__":
    main()
