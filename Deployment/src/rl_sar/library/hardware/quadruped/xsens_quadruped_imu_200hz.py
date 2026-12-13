#!/usr/bin/env python3

















import argparse
import collections
import math
import os
import statistics
import struct
import sys
import time

import serial
import socket






DEFAULT_PORT = (
    "/dev/serial/by-id/"
    "usb-Xsens_Motion_Tracker_Dev._Board_DBAKOXU0-if00-port0"
)

OUTPUT_RATE_HZ = 400


BAUD_SCAN_RATES = (
    921600,
    460800,
    230400,
    115200,
    1000000,
    2000000,
    76800,
    57600,
    38400,
    28800,
    19200,
    14400,
    9600,
    4800,
)






R_BASE_FROM_SENSOR = (
    (1.0,  0.0,  0.0),
    (0.0, -1.0,  0.0),
    (0.0,  0.0, -1.0),
)






PREAMBLE = 0xFA
BID = 0xFF

MID_GOTO_CONFIG = 0x30
MID_GOTO_CONFIG_ACK = 0x31

MID_GOTO_MEASUREMENT = 0x10
MID_GOTO_MEASUREMENT_ACK = 0x11

MID_SET_STRING_OUTPUT_TYPE = 0x8E
MID_SET_STRING_OUTPUT_TYPE_ACK = 0x8F

MID_SET_OUTPUT_CONFIG = 0xC0
MID_SET_OUTPUT_CONFIG_ACK = 0xC1

MID_MTDATA2 = 0x36
MID_ERROR = 0x42
MID_WARNING = 0x43

XDI_SAMPLE_TIME_FINE = 0x1060
XDI_QUATERNION = 0x2010
XDI_RATE_OF_TURN = 0x8020






def build_xbus_message(mid, payload=b""):

    if len(payload) >= 255:
        raise ValueError("Outgoing Xbus payload too long")

    body = bytes((
        BID,
        mid,
        len(payload)
    )) + payload

    checksum = (-sum(body)) & 0xFF

    return (
        bytes([PREAMBLE])
        + body
        + bytes([checksum])
    )






class XbusReader:

    def __init__(self, ser):

        self.ser = ser

        self.buffer = bytearray()
        self.preview = bytearray()

        self.total_bytes = 0
        self.bad_checksums = 0

        self.seen_mids = collections.Counter()

    def _extract(self):

        while True:

            start = self.buffer.find(b"\xFA")

            if start < 0:
                self.buffer.clear()
                return None

            if start:
                del self.buffer[:start]

            if len(self.buffer) < 5:
                return None

            if self.buffer[1] != BID:
                del self.buffer[0]
                continue

            length = self.buffer[3]

            if length == 0xFF:

                if len(self.buffer) < 7:
                    return None

                length = (
                    (self.buffer[4] << 8)
                    | self.buffer[5]
                )

                total = 7 + length
                start_payload = 6

            else:

                total = 5 + length
                start_payload = 4

            if total > 4096:
                del self.buffer[0]
                continue

            if len(self.buffer) < total:
                return None

            checksum_data = self.buffer[1:total]

            if (sum(checksum_data) & 0xFF) != 0:

                self.bad_checksums += 1

                del self.buffer[0]
                continue

            mid = self.buffer[2]

            payload = bytes(
                self.buffer[start_payload:total - 1]
            )

            del self.buffer[:total]

            self.seen_mids[mid] += 1

            return mid, payload

    def recv(self, timeout):

        deadline = time.monotonic() + timeout

        while True:

            message = self._extract()

            if message is not None:
                return message

            if time.monotonic() >= deadline:
                return None

            read_count = min(
                max(self.ser.in_waiting, 1),
                4096
            )

            incoming = self.ser.read(read_count)

            if incoming:

                self.total_bytes += len(incoming)

                if len(self.preview) < 96:

                    remaining = 96 - len(self.preview)

                    self.preview.extend(
                        incoming[:remaining]
                    )

                self.buffer.extend(incoming)

    def summary(self):

        mids = ", ".join(
            f"0x{k:02X}:{v}"
            for k, v in sorted(self.seen_mids.items())
        ) or "none"

        return (
            f"bytes={self.total_bytes}; "
            f"Xbus MIDs={mids}; "
            f"invalid_checksums={self.bad_checksums}; "
            f"first_bytes={self.preview.hex(' ') or 'none'}"
        )






def send_command(ser, mid, payload=b""):

    message = build_xbus_message(
        mid,
        payload
    )

    ser.write(message)
    ser.flush()






def wait_for_ack(reader, wanted_mid, timeout=1.5):

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        remaining = deadline - time.monotonic()

        message = reader.recv(
            min(0.2, remaining)
        )

        if message is None:
            continue

        mid, payload = message

        if mid == wanted_mid:
            return payload

        if mid == MID_ERROR:

            error_code = (
                payload[0] if payload else None
            )

            raise RuntimeError(
                "Xsens reported Xbus error "
                f"0x42, code={error_code}"
            )

        if mid == MID_WARNING:

            print(
                "[WARNING] Xsens warning: "
                f"{payload.hex()}",
                file=sys.stderr
            )

    raise TimeoutError(
        f"No Xbus ACK 0x{wanted_mid:02X}; "
        + reader.summary()
    )






def detect_baud_rate(ser):

    print(
        "\n[BAUD] Starting automatic baud detection...\n",
        file=sys.stderr
    )

    summaries = []

    for baud in BAUD_SCAN_RATES:

        ser.baudrate = baud

        ser.reset_input_buffer()

        reader = XbusReader(ser)

        for attempt in range(1, 3):

            send_command(
                ser,
                MID_GOTO_CONFIG
            )

            try:

                wait_for_ack(
                    reader,
                    MID_GOTO_CONFIG_ACK,
                    timeout=0.75
                )

                print(
                    f"\n[BAUD] DETECTED {baud} bps",
                    file=sys.stderr
                )

                print(
                    "[BAUD] Valid Xbus GoToConfig "
                    "ACK (0x31) received.",
                    file=sys.stderr
                )

                return baud, reader

            except TimeoutError:
                continue

            except RuntimeError as exc:

                raise RuntimeError(
                    f"Valid Xbus error at {baud} bps: {exc}"
                ) from exc

        summaries.append(
            f"{baud}: "
            f"{reader.total_bytes} bytes, "
            f"{sum(reader.seen_mids.values())} frames"
        )

        print(
            f"[BAUD] {baud} bps: "
            "no valid GoToConfig ACK; "
            f"{reader.total_bytes} bytes received",
            file=sys.stderr
        )

    raise RuntimeError(
        "No valid Xbus response at any tested baud rate.\n"
        "Check sensor power, USB connection, "
        "development-board switch settings, "
        "and competing serial processes.\n"
        + "; ".join(summaries)
    )






def configure_xsens(
    ser,
    reader,
    rate,
    already_in_config=False
):

    if already_in_config:

        print(
            "[CONFIG] Sensor already in Config mode.",
            file=sys.stderr
        )

    else:

        for attempt in range(1, 4):

            send_command(
                ser,
                MID_GOTO_CONFIG
            )

            try:

                wait_for_ack(
                    reader,
                    MID_GOTO_CONFIG_ACK
                )

                print(
                    "[CONFIG] GoToConfig ACK received.",
                    file=sys.stderr
                )

                break

            except TimeoutError:

                print(
                    f"[CONFIG] Attempt {attempt}/3: "
                    "no ACK.",
                    file=sys.stderr
                )

        else:

            raise TimeoutError(
                "Unable to enter Xsens Config mode. "
                + reader.summary()
            )

    
    
    

    send_command(
        ser,
        MID_SET_STRING_OUTPUT_TYPE,
        struct.pack(">IH", 0, 0)
    )

    wait_for_ack(
        reader,
        MID_SET_STRING_OUTPUT_TYPE_ACK
    )

    
    
    

    fields = (
        (XDI_SAMPLE_TIME_FINE, 0xFFFF),
        (XDI_QUATERNION, rate),
        (XDI_RATE_OF_TURN, rate),
    )

    config_payload = b"".join(
        struct.pack(">HH", data_id, frequency)
        for data_id, frequency in fields
    )

    send_command(
        ser,
        MID_SET_OUTPUT_CONFIG,
        config_payload
    )

    accepted_payload = wait_for_ack(
        reader,
        MID_SET_OUTPUT_CONFIG_ACK
    )

    if (
        not accepted_payload
        or len(accepted_payload) % 4 != 0
    ):

        raise RuntimeError(
            "Malformed output configuration ACK: "
            + accepted_payload.hex()
        )

    accepted = {}

    for i in range(0, len(accepted_payload), 4):

        data_id, frequency = struct.unpack(
            ">HH",
            accepted_payload[i:i + 4]
        )

        accepted[data_id] = frequency

    quaternion_hz = accepted.get(
        XDI_QUATERNION
    )

    gyro_hz = accepted.get(
        XDI_RATE_OF_TURN
    )

    timestamp_hz = accepted.get(
        XDI_SAMPLE_TIME_FINE
    )

    print(
        f"[CONFIG] Quaternion: {quaternion_hz} Hz",
        file=sys.stderr
    )

    print(
        f"[CONFIG] Gyroscope: {gyro_hz} Hz",
        file=sys.stderr
    )

    print(
        f"[CONFIG] SampleTimeFine: {timestamp_hz}",
        file=sys.stderr
    )

    if (
        quaternion_hz is None
        or quaternion_hz < 200
        or gyro_hz is None
        or gyro_hz < 200
        or timestamp_hz != 0xFFFF
    ):

        raise RuntimeError(
            "Xsens did not accept the required "
            "200 Hz output configuration."
        )

    
    
    

    send_command(
        ser,
        MID_GOTO_MEASUREMENT
    )

    wait_for_ack(
        reader,
        MID_GOTO_MEASUREMENT_ACK
    )

    print(
        "[CONFIG] Measurement mode enabled.",
        file=sys.stderr
    )






def parse_mtdata2(payload):

    sample_time = None
    quaternion = None
    gyro = None

    offset = 0

    while offset + 3 <= len(payload):

        data_id, size = struct.unpack_from(
            ">HB",
            payload,
            offset
        )

        offset += 3

        if offset + size > len(payload):
            return None, None, None

        if (
            data_id == XDI_SAMPLE_TIME_FINE
            and size == 4
        ):

            sample_time, = struct.unpack_from(
                ">I",
                payload,
                offset
            )

        elif (
            data_id == XDI_QUATERNION
            and size == 16
        ):

            quaternion = struct.unpack_from(
                ">ffff",
                payload,
                offset
            )

        elif (
            data_id == XDI_RATE_OF_TURN
            and size == 12
        ):

            gyro = struct.unpack_from(
                ">fff",
                payload,
                offset
            )

        offset += size

    return sample_time, quaternion, gyro






def rotate_to_base(vector):

    return tuple(
        sum(
            R_BASE_FROM_SENSOR[i][j] * vector[j]
            for j in range(3)
        )
        for i in range(3)
    )






def projected_gravity(quaternion):

    norm = math.sqrt(
        sum(v * v for v in quaternion)
    )

    if norm < 1e-12:
        raise ValueError("Invalid zero quaternion")

    w, x, y, z = (
        v / norm for v in quaternion
    )

    gravity_sensor = (
        -2.0 * (x * z - w * y),
        -2.0 * (y * z + w * x),
        -(w*w - x*x - y*y + z*z),
    )

    gravity_base = rotate_to_base(
        gravity_sensor
    )

    return gravity_base






def probe_serial(ser, reader, duration):

    start = time.monotonic()

    while time.monotonic() - start < duration:
        reader.recv(0.15)

    print(
        "[PROBE] " + reader.summary()
    )

    if reader.total_bytes == 0:

        print(
            "[PROBE] No spontaneous serial output."
        )

    elif not reader.seen_mids:

        print(
            "[PROBE] Bytes received, but no valid "
            "Xbus packets."
        )






def read_imu(
    ser,
    reader,
    duration,
    rate,
    print_every,
    udp_sock=None,
    udp_port=0
):

    expected_ticks = int(10000 / rate)

    first_rx = None
    last_rx = None

    previous_tick = None
    first_tick = None
    last_tick = None

    valid_samples = 0
    missing_samples = 0
    duplicate_samples = 0
    incomplete_samples = 0
    startup_incomplete_samples = 0

    sensor_gaps = []

    max_host_gap_ms = 0.0
    host_gap_events = 0

    start = time.monotonic()

    last_report = start
    report_count = 0

    print(
        "\n[READ] Receiving Xsens IMU measurements...",
        file=sys.stderr
    )

    while time.monotonic() - start < duration:

        message = reader.recv(0.1)

        if message is None:
            continue

        mid, payload = message

        if mid == MID_ERROR:

            raise RuntimeError(
                "Xsens device error: "
                + payload.hex()
            )

        if mid != MID_MTDATA2:
            continue

        sensor_time, quaternion, gyro = (
            parse_mtdata2(payload)
        )

        if (
            sensor_time is None
            or quaternion is None
            or gyro is None
        ):

            if valid_samples == 0:
                startup_incomplete_samples += 1
                continue
            incomplete_samples += 1

            if incomplete_samples <= 8:
                print(
                    f"[INCOMPLETE] "
                    f"timestamp={sensor_time is not None} "
                    f"quaternion={quaternion is not None} "
                    f"gyro={gyro is not None} "
                    f"raw={payload.hex(' ')}",
                    file=sys.stderr
                )

            continue

        rx_time = time.monotonic()

        
        
        

        if previous_tick is not None:

            delta_ticks = (
                sensor_time - previous_tick
            ) & 0xFFFFFFFF

            if delta_ticks == 0:

                duplicate_samples += 1
                continue

            if delta_ticks > 10000:

                raise RuntimeError(
                    "Unusually large sensor timestamp gap: "
                    f"{delta_ticks} ticks."
                )

            estimated_missing = max(
                0,
                round(
                    delta_ticks / expected_ticks
                ) - 1
            )

            missing_samples += estimated_missing

            sensor_gaps.append(delta_ticks)

            if last_rx is not None:

                host_gap_ms = (
                    rx_time - last_rx
                ) * 1000.0

                if host_gap_ms > 10.0:
                    host_gap_events += 1

                    if host_gap_events <= 12:
                        print(
                            f"[HOST-GAP] "
                            f"gap={host_gap_ms:.3f}ms "
                            f"observation={valid_samples + 1} "
                            f"sensor_delta_ticks={delta_ticks} "
                            f"serial_pending={ser.in_waiting}",
                            file=sys.stderr
                        )

                max_host_gap_ms = max(
                    max_host_gap_ms,
                    host_gap_ms
                )

        else:

            first_tick = sensor_time
            first_rx = rx_time

        previous_tick = sensor_time

        last_tick = sensor_time
        last_rx = rx_time

        valid_samples += 1
        report_count += 1

        
        
        

        base_ang_vel = rotate_to_base(
            gyro
        )

        base_projected_gravity = (
            projected_gravity(quaternion)
        )

        
        
        
        if udp_sock is not None:
            packet = struct.pack(
                "<QII10f",
                time.monotonic_ns(),
                sensor_time,
                valid_samples & 0xFFFFFFFF,
                *quaternion,
                *base_ang_vel,
                *base_projected_gravity
            )
            udp_sock.sendto(
                packet,
                ("127.0.0.1", udp_port)
            )

        
        

        if (
            print_every > 0
            and valid_samples % print_every == 0
        ):

            print(
                "base_ang_vel=["
                + ", ".join(
                    f"{v:+.5f}"
                    for v in base_ang_vel
                )
                + "] projected_gravity=["
                + ", ".join(
                    f"{v:+.5f}"
                    for v in base_projected_gravity
                )
                + "]"
            )

        
        
        

        if rx_time - last_report >= 5.0:

            elapsed = rx_time - last_report

            window_hz = (
                report_count / elapsed
            )

            print(
                f"[WINDOW] Receive rate: "
                f"{window_hz:.2f} Hz | "
                f"Missing: {missing_samples}",
                file=sys.stderr
            )

            last_report = rx_time
            report_count = 0

    
    
    

    if valid_samples >= 2:

        sensor_seconds = (
            (last_tick - first_tick) & 0xFFFFFFFF
        ) / 10000.0

        host_seconds = last_rx - first_rx

    else:

        sensor_seconds = 0.0
        host_seconds = 0.0

    sensor_effective_hz = (
        (valid_samples - 1) / sensor_seconds
        if sensor_seconds > 0
        else 0.0
    )

    host_effective_hz = (
        (valid_samples - 1) / host_seconds
        if host_seconds > 0
        else 0.0
    )

    regular_ticks = [
        gap
        for gap in sensor_gaps
        if 0 < gap <= expected_ticks * 1.25
    ]

    sensor_cadence_hz = (
        10000.0 / statistics.median(regular_ticks)
        if regular_ticks
        else 0.0
    )

    print()
    print("=" * 55)
    print("XSENS MTi-630 IMU FREQUENCY VERIFICATION")
    print("=" * 55)

    print(
        f"Configured output       : {rate} Hz"
    )

    print(
        f"Complete observations   : {valid_samples}"
    )

    print(
        f"Sensor cadence          : "
        f"{sensor_cadence_hz:.3f} Hz"
    )

    print(
        f"Delivered sensor rate   : "
        f"{sensor_effective_hz:.3f} Hz"
    )

    print(
        f"Host receive rate       : "
        f"{host_effective_hz:.3f} Hz"
    )

    print(
        f"Max host arrival gap    : "
        f"{max_host_gap_ms:.3f} ms"
    )

    print(
        f"Missing samples         : {missing_samples}"
    )

    print(
        f"Duplicate samples       : {duplicate_samples}"
    )

    print(
        f"Incomplete samples      : {incomplete_samples}"
    )

    print(
        f"Bad checksums           : {reader.bad_checksums}"
    )

    passed = (
        valid_samples >= max(2, int(rate * min(duration, 1.0) * 0.9))
        and missing_samples == 0
        and duplicate_samples == 0
        and incomplete_samples == 0
        and reader.bad_checksums == 0
        and sensor_cadence_hz >= rate * 0.99
        and sensor_effective_hz >= rate * 0.99
        and host_effective_hz >= rate * 0.99
    )

    if passed:

        print()
        print(f"[PASS] {rate} Hz IMU requirement verified.")

    else:

        print()
        print(f"[FAIL] {rate} Hz requirement not verified.")

    print("=" * 55)

    if not passed:

        raise RuntimeError(
            "IMU frequency verification failed."
        )






def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--port",
        default=DEFAULT_PORT
    )

    parser.add_argument(
        "--baud",
        default="auto"
    )

    parser.add_argument(
        "--rate",
        type=int,
        choices=(200, 400),
        default=OUTPUT_RATE_HZ
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=float("inf")
    )

    parser.add_argument(
        "--print-every",
        type=int,
        default=20
    )

    parser.add_argument(
        "--probe",
        action="store_true"
    )

    parser.add_argument(
        "--udp-port",
        type=int,
        default=0
    )

    args = parser.parse_args()

    if not os.path.exists(args.port):

        parser.error(
            "Xsens serial port not found: "
            + args.port
        )

    if args.duration <= 0:

        parser.error(
            "Duration must be positive."
        )

    if args.print_every < 0:

        parser.error(
            "print-every must be >= 0."
        )

    
    
    

    if args.baud == "auto":

        selected_baud = None

    else:

        try:

            selected_baud = int(args.baud)

            if selected_baud <= 0:
                raise ValueError()

        except ValueError:

            parser.error(
                "Invalid baud rate."
            )

    print(
        f"[OPEN] {args.port}",
        file=sys.stderr
    )

    
    
    

    with serial.Serial(
        port=args.port,
        baudrate=selected_baud or 115200,
        timeout=0.02,
        write_timeout=1.0
    ) as ser:

        ser.reset_input_buffer()

        
        
        

        if args.probe:

            if selected_baud is None:

                for baud in BAUD_SCAN_RATES:

                    ser.baudrate = baud

                    ser.reset_input_buffer()

                    reader = XbusReader(ser)

                    probe_serial(
                        ser,
                        reader,
                        min(args.duration, 1.0)
                    )

                    if reader.seen_mids:

                        print(
                            f"[BAUD] Spontaneous Xbus "
                            f"stream at {baud} bps"
                        )

                        break

                else:

                    print(
                        "[BAUD] No spontaneous Xbus "
                        "stream detected. Run without "
                        "--probe for ACK-based detection."
                    )

            else:

                reader = XbusReader(ser)

                probe_serial(
                    ser,
                    reader,
                    min(args.duration, 5.0)
                )

            return

        
        
        

        if selected_baud is None:

            detected_baud, reader = (
                detect_baud_rate(ser)
            )

            already_in_config = True

        else:

            detected_baud = selected_baud

            reader = XbusReader(ser)

            already_in_config = False

        print(
            f"[BAUD] USING {detected_baud} bps",
            file=sys.stderr
        )

        if (
            args.rate == 400
            and detected_baud < 460800
        ):

            raise RuntimeError(
                "400 Hz requires a faster configured "
                "serial connection."
            )

        
        
        

        configure_xsens(
            ser,
            reader,
            args.rate,
            already_in_config=already_in_config
        )

        
        
        

        udp_sock = (
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            if args.udp_port else None
        )

        try:
            read_imu(
                ser,
                reader,
                args.duration,
                args.rate,
                args.print_every,
                udp_sock,
                args.udp_port
            )
        finally:
            if udp_sock is not None:
                udp_sock.close()






if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print(
            "\nStopped by user.",
            file=sys.stderr
        )

    except Exception as exc:

        print(
            f"\nERROR: {exc}",
            file=sys.stderr
        )

        sys.exit(1)