#!/usr/bin/env python3


import os
import subprocess
from pathlib import Path

from robstride_can_interface import ATUsbCan, SocketCan

try:
    import yaml
except ImportError as exc:
    raise ImportError("Install PyYAML first: pip3 install pyyaml") from exc


CAN_TOPOLOGY_BUS_NAMES = {
    1: ("can0",),
    2: ("front", "back"),
    3: ("can0", "can1", "can2"),
    4: ("FR", "FL", "BR", "BL"),
}


def add_can_topology_args(
    parser,
    default_port="slcan0",
    default_can_count=1,
    default_backend="socketcan",
):
    parser.add_argument(
        "--can-count",
        type=int,
        choices=sorted(CAN_TOPOLOGY_BUS_NAMES),
        default=int(default_can_count),
        help=(
            "number of RobStride CAN networks: "
            "1=single, 2=front/back, 3=explicit can0/can1/can2, 4=FR/FL/BR/BL"
        ),
    )
    parser.add_argument(
        "--can-ports",
        nargs="*",
        default=None,
        help=(
            "ordered CAN ports/channels. Order: 1 CAN -> can0; "
            "2 CAN -> front back; 3 CAN -> can0 can1 can2; 4 CAN -> FR FL BR BL"
        ),
    )
    parser.add_argument(
        "--can-backend",
        choices=("auto", "socketcan", "serial-at"),
        default=str(default_backend),
        help=(
            "CAN transport: auto selects serial-at for /dev/tty* and "
            "SocketCAN otherwise"
        ),
    )
    parser.add_argument(
        "--can-bitrate",
        type=int,
        default=1_000_000,
        help="SocketCAN bitrate (the channel must already be configured)",
    )
    parser.add_argument(
        "--can-routing-config",
        default=None,
        help=(
            "YAML file that assigns logical CAN buses to interfaces and joints; "
            "when supplied, it overrides inferred front/back joint routing and "
            "--can-ports"
        ),
    )
    parser.add_argument(
        "--port",
        default=default_port,
        help="legacy fallback CAN port/channel used when topology-specific values are not given",
    )
    parser.add_argument(
        "--port-can0",
        default=None,
        help="CAN port/channel for one-CAN topology",
    )
    parser.add_argument(
        "--port-can1",
        default=None,
        help="generic second USB-CAN port fallback",
    )
    parser.add_argument(
        "--port-can2",
        default=None,
        help="generic third USB-CAN port fallback",
    )
    parser.add_argument(
        "--port-can3",
        default=None,
        help="generic fourth USB-CAN port fallback",
    )
    parser.add_argument(
        "--port-front",
        default=None,
        help="CAN port/channel for front legs in two-CAN topology; overrides --port",
    )
    parser.add_argument(
        "--port-back",
        default=None,
        help="CAN port/channel for back legs in two-CAN topology; overrides --port",
    )
    parser.add_argument(
        "--port-fr",
        default=None,
        help="USB-CAN port for FR leg in four-CAN topology",
    )
    parser.add_argument(
        "--port-fl",
        default=None,
        help="USB-CAN port for FL leg in four-CAN topology",
    )
    parser.add_argument(
        "--port-br",
        default=None,
        help="USB-CAN port for BR leg in four-CAN topology",
    )
    parser.add_argument(
        "--port-bl",
        default=None,
        help="USB-CAN port for BL leg in four-CAN topology",
    )


def bus_names_for_count(can_count):
    can_count = int(can_count)
    if can_count not in CAN_TOPOLOGY_BUS_NAMES:
        raise ValueError(f"Unsupported CAN count {can_count}; expected 1, 2, 3, or 4")
    return list(CAN_TOPOLOGY_BUS_NAMES[can_count])


def joint_leg(joint_name):
    return str(joint_name).split("_", 1)[0]


def joint_bus_for_count(joint_name, can_count):
    leg = joint_leg(joint_name)
    if can_count == 1:
        return "can0"
    if can_count == 2:
        if leg in ("FR", "FL"):
            return "front"
        if leg in ("BR", "BL"):
            return "back"
    if can_count == 3:
        
        
        joint = str(joint_name)
        if joint.endswith("_hip_joint"):
            return "can1"
        if joint in ("FL_thigh_joint", "FL_calf_joint", "BL_thigh_joint", "BL_calf_joint"):
            return "can0"
        if joint in ("FR_thigh_joint", "FR_calf_joint", "BR_thigh_joint", "BR_calf_joint"):
            return "can2"
    if can_count == 4 and leg in ("FR", "FL", "BR", "BL"):
        return leg
    raise ValueError(f"Cannot infer CAN bus for joint '{joint_name}' with can_count={can_count}")


def load_can_routing_config(path):
    path = Path(path).expanduser()
    with path.open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError(f"CAN routing file {path} must contain a mapping")

    routing = document.get("can_routing", document)
    if not isinstance(routing, dict):
        raise ValueError(f"can_routing in {path} must be a mapping")
    buses = routing.get("buses")
    joint_can_bus = routing.get("joint_can_bus")
    if not isinstance(buses, dict) or not buses:
        raise ValueError(f"can_routing.buses in {path} must be a non-empty mapping")
    if not isinstance(joint_can_bus, dict) or not joint_can_bus:
        raise ValueError(
            f"can_routing.joint_can_bus in {path} must be a non-empty mapping"
        )

    port_by_bus = {}
    for bus_name, port in buses.items():
        bus_name = str(bus_name).strip()
        port = str(port).strip()
        if not bus_name or not port:
            raise ValueError(f"CAN routing bus names and interfaces in {path} cannot be empty")
        port_by_bus[bus_name] = port

    resolved_joint_can_bus = {
        str(joint_name).strip(): str(bus_name).strip()
        for joint_name, bus_name in joint_can_bus.items()
    }
    unknown_bus_assignments = {
        joint_name: bus_name
        for joint_name, bus_name in resolved_joint_can_bus.items()
        if bus_name not in port_by_bus
    }
    if unknown_bus_assignments:
        details = ", ".join(
            f"{joint_name}->{bus_name}"
            for joint_name, bus_name in sorted(unknown_bus_assignments.items())
        )
        raise ValueError(
            f"CAN routing file {path} assigns joints to undefined buses: {details}"
        )
    return port_by_bus, resolved_joint_can_bus


def resolve_joint_can_bus(policy_order, can_count, routing_config=None):
    if routing_config:
        port_by_bus, configured = load_can_routing_config(routing_config)
        expected = set(policy_order)
        configured_joints = set(configured)
        missing = sorted(expected - configured_joints)
        unknown = sorted(configured_joints - expected)
        if missing or unknown:
            details = []
            if missing:
                details.append("missing joints: " + ", ".join(missing))
            if unknown:
                details.append("unknown joints: " + ", ".join(unknown))
            raise ValueError(
                f"CAN routing joint map is incomplete ({'; '.join(details)})"
            )
        if len(port_by_bus) != int(can_count):
            raise ValueError(
                f"--can-count {can_count} does not match the {len(port_by_bus)} "
                "bus(es) in the CAN routing YAML"
            )
        return {joint_name: configured[joint_name] for joint_name in policy_order}
    return {
        joint_name: joint_bus_for_count(joint_name, int(can_count))
        for joint_name in policy_order
    }


def _ports_from_ordered_list(can_count, can_ports):
    if can_ports is None:
        return None
    ports = [str(port) for port in can_ports if str(port).strip()]
    bus_names = bus_names_for_count(can_count)
    if len(ports) != len(bus_names):
        raise ValueError(
            f"--can-count {can_count} requires exactly {len(bus_names)} --can-ports "
            f"({', '.join(bus_names)}), got {len(ports)}"
        )
    return dict(zip(bus_names, ports))


def resolve_port_by_bus(args):
    can_count = int(args.can_count)
    routing_config = getattr(args, "can_routing_config", None)
    if routing_config:
        port_by_bus, _ = load_can_routing_config(routing_config)
        if len(port_by_bus) != can_count:
            raise ValueError(
                f"--can-count {can_count} does not match the {len(port_by_bus)} "
                "bus(es) in the CAN routing YAML"
            )
        return port_by_bus
    ordered = _ports_from_ordered_list(can_count, getattr(args, "can_ports", None))
    if ordered is not None:
        return ordered

    port = str(getattr(args, "port", "/dev/ttyUSB0"))
    if can_count == 1:
        return {
            "can0": getattr(args, "port_can0", None) or port,
        }
    if can_count == 2:
        return {
            "front": getattr(args, "port_front", None) or getattr(args, "port_can0", None) or port,
            "back": getattr(args, "port_back", None) or getattr(args, "port_can1", None) or port,
        }
    if can_count == 3:
        
        
        if str(getattr(args, "can_backend", "socketcan")) == "serial-at" and not getattr(args, "can_ports", None):
            raise ValueError("3-CAN serial-at mode requires three explicit --can-ports")
        return {
            "can0": getattr(args, "port_can0", None) or "can0",
            "can1": getattr(args, "port_can1", None) or "can1",
            "can2": getattr(args, "port_can2", None) or "can2",
        }
    if can_count == 4:
        front_fallback = getattr(args, "port_front", None) or port
        back_fallback = getattr(args, "port_back", None) or port
        return {
            "FR": getattr(args, "port_fr", None) or getattr(args, "port_can0", None) or front_fallback,
            "FL": getattr(args, "port_fl", None) or getattr(args, "port_can1", None) or front_fallback,
            "BR": getattr(args, "port_br", None) or getattr(args, "port_can2", None) or back_fallback,
            "BL": getattr(args, "port_bl", None) or getattr(args, "port_can3", None) or back_fallback,
        }
    raise ValueError(f"Unsupported CAN count {can_count}; expected 1, 2, 3, or 4")


def ports_for_active_joints(port_by_bus, joint_can_bus, active_joints):
    used_bus_names = {
        joint_can_bus[joint_name]
        for joint_name in active_joints
        if joint_name in joint_can_bus
    }
    return {
        bus_name: port
        for bus_name, port in port_by_bus.items()
        if bus_name in used_bus_names
    }


def physical_port_identity(port):
    
    return os.path.realpath(str(port))


def backend_for_port(port, backend):
    
    selected_backend = str(backend)
    if selected_backend == "auto":
        selected_backend = "serial-at" if str(port).startswith("/dev/tty") else "socketcan"
    if selected_backend not in ("socketcan", "serial-at"):
        raise ValueError(f"Unsupported CAN backend: {selected_backend}")
    return selected_backend


def socketcan_preflight(channel, require_exists=True):
    
    channel = str(channel)
    sysfs = Path("/sys/class/net") / channel
    if not sysfs.exists():
        message = (
            f"SocketCAN interface {channel!r} does not exist. Attach the SLCAN "
            "adapter before running, for example with slcand/slcan_attach, then "
            f"verify it using: ip -details -statistics link show {channel}"
        )
        if require_exists:
            raise RuntimeError(message)
        print("WARNING:", message)
        return {
            "interface": channel,
            "exists": False,
            "operstate": None,
            "mtu": None,
            "tx_queue_len": None,
            "bus_off": None,
        }

    def read_text(name, default=None):
        try:
            return (sysfs / name).read_text(encoding="utf-8").strip()
        except OSError:
            return default

    operstate = read_text("operstate", "unknown").lower()
    mtu_text = read_text("mtu", None)
    txq_text = read_text("tx_queue_len", None)
    mtu = int(mtu_text) if mtu_text and mtu_text.isdigit() else None
    tx_queue_len = int(txq_text) if txq_text and txq_text.isdigit() else None

    if operstate not in ("up", "unknown"):
        raise RuntimeError(
            f"SocketCAN interface {channel} is not usable: operstate={operstate!r}. "
            f"Bring it up before running the controller."
        )

    details = ""
    bus_off = False
    try:
        result = subprocess.run(
            ["ip", "-details", "-statistics", "link", "show", channel],
            check=False,
            capture_output=True,
            text=True,
            timeout=1.0,
        )
        details = (result.stdout or "") + "\n" + (result.stderr or "")
        bus_off = "BUS-OFF" in details.upper() or "BUS_OFF" in details.upper()
    except (OSError, subprocess.SubprocessError):
        details = ""
        bus_off = False

    if bus_off:
        raise RuntimeError(
            f"SocketCAN interface {channel} appears BUS-OFF. Reset the CAN "
            "adapter/link before enabling motors."
        )

    print(
        "SocketCAN preflight:",
        f"interface={channel}",
        f"mtu={mtu if mtu is not None else 'unknown'}",
        f"state={operstate}",
        f"tx_queue_len={tx_queue_len if tx_queue_len is not None else 'unknown'}",
    )
    if tx_queue_len is not None and tx_queue_len < 16:
        print(
            f"WARNING: {channel} txqueuelen={tx_queue_len} is below 16 and can "
            "reject a complete 12-motor command set. Recommended command: "
            f"sudo ip link set {channel} txqueuelen 32"
        )
    else:
        print(f"SocketCAN txqueuelen recommendation: sudo ip link set {channel} txqueuelen 32")

    return {
        "interface": channel,
        "exists": True,
        "operstate": operstate,
        "mtu": mtu,
        "tx_queue_len": tx_queue_len,
        "bus_off": bus_off,
        "details": details,
    }


def validate_unique_motor_ids_per_physical_bus(
    motor_ids,
    joint_can_bus,
    active_joints,
    port_by_bus,
):
    






    seen = {}
    conflicts = []

    for joint_name in active_joints:
        if joint_name not in motor_ids:
            continue
        bus_name = joint_can_bus.get(joint_name)
        if bus_name is None:
            continue
        port = port_by_bus.get(bus_name)
        if port is None:
            continue

        key = (physical_port_identity(port), int(motor_ids[joint_name]))
        if key in seen:
            other_joint, other_bus, other_port = seen[key]
            conflicts.append(
                f"{other_joint} [{other_bus}:{other_port}] and "
                f"{joint_name} [{bus_name}:{port}] both use motor_id=0x{key[1]:02X}"
            )
        else:
            seen[key] = (joint_name, bus_name, port)

    if conflicts:
        raise ValueError(
            "Duplicate RobStride motor IDs share the same physical CAN adapter. "
            "Use unique IDs on one CAN bus, or put reused IDs on separate adapters. "
            "Conflicts: " + "; ".join(conflicts)
        )


def open_can_buses(
    port_by_bus,
    baud=921600,
    timeout=None,
    backend="auto",
    bitrate=1_000_000,
    socketcan_tx_retry_count=None,
):
    buses = {}
    opened_by_port = {}
    try:
        for bus_name, port in port_by_bus.items():
            if port in opened_by_port:
                buses[bus_name] = opened_by_port[port]
                continue

            selected_backend = backend_for_port(port, backend)

            if selected_backend == "socketcan":
                kwargs = {
                    "channel": port,
                    "bitrate": int(bitrate),
                }
                if timeout is not None:
                    kwargs["timeout"] = timeout
                if socketcan_tx_retry_count is not None:
                    kwargs["tx_retry_count"] = int(socketcan_tx_retry_count)
                adapter = SocketCan(**kwargs).open()
            elif selected_backend == "serial-at":
                kwargs = {"port": port, "baud": baud}
                if timeout is not None:
                    kwargs["timeout"] = timeout
                adapter = ATUsbCan(**kwargs).open()
            else:
                raise ValueError(f"Unsupported CAN backend: {selected_backend}")
            opened_by_port[port] = adapter
            buses[bus_name] = adapter
    except Exception:
        close_can_buses(buses)
        raise
    return buses


def close_can_buses(buses):
    closed_ids = set()
    for bus in buses.values():
        if id(bus) in closed_ids:
            continue
        bus.close()
        closed_ids.add(id(bus))


def topology_lines(can_count, port_by_bus):
    lines = [f"CAN topology: {int(can_count)} adapter(s)"]
    standard_order = bus_names_for_count(can_count)
    ordered_names = [name for name in standard_order if name in port_by_bus]
    ordered_names.extend(name for name in port_by_bus if name not in ordered_names)
    for bus_name in ordered_names:
        lines.append(f"  {bus_name:5s} -> {port_by_bus[bus_name]}")
    return lines
