#!/usr/bin/env python3

import errno
import importlib.util
import pathlib
import sys
import time
from collections import Counter
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "motor_bridge",
    ROOT / "motor_bridge.py"
)
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


class FakeSocket:
    def __init__(self, bus, failures=0):
        self.bus = bus
        self.failures = failures
        self.sent = []

    def setblocking(self, value):
        pass

    def bind(self, address):
        assert address[0] == self.bus

    def send(self, frame):
        if self.failures:
            self.failures -= 1
            raise OSError(errno.EAGAIN, "simulated congestion")

        self.sent.append(frame)
        return len(frame)

    def close(self):
        pass


def main():
    sockets = {}

    def socket_factory(*args):
        bus = ("can0", "can1", "can2")[len(sockets)]
        sockets[bus] = FakeSocket(bus)
        return sockets[bus]

    can = None

    try:
        with patch.object(bridge.socket, "socket", socket_factory):
            can = bridge.CanTx()

        frames = []
        for name, bus, motor_id, sign in bridge.ROUTES:
            frames.append((
                name,
                bus,
                motor_id,
                bytes(8)
            ))

        assert len(frames) == 12

        counts = Counter(frame[1] for frame in frames)
        assert counts == {"can0": 4, "can1": 4, "can2": 4}

        start = time.monotonic_ns()
        can.send(frames)
        elapsed_ms = (time.monotonic_ns() - start) / 1e6

        for bus in ("can0", "can1", "can2"):
            assert len(sockets[bus].sent) == 4

        print("PASS: 12 frames delivered to three fake sockets")
        print("PASS: 4 frames per bus")
        print(f"Fake TX elapsed: {elapsed_ms:.4f} ms")
        print("NOTE: fake sockets do not measure physical CAN latency")

    finally:
        if can is not None:
            can.close()


if __name__ == "__main__":
    main()
