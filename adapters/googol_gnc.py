"""SafeVisionTwin adapter for the Googol GNC controller family.

This module deliberately defines a project-side bridge contract instead of
guessing vendor SDK symbols. The final vendor binding only needs to implement
the methods used by ``GncMotionAdapter`` and ``GncIoAdapter``.
"""

from __future__ import annotations

import importlib
import json
import os
import time
from threading import RLock
from typing import Dict, Iterable

from safevision_twin.devices.adapters import MotionControllerAdapter, PlcIoAdapter
from safevision_twin.devices.contracts import AxisMoveCommand, MotionCommand, PositionTriggerConfig


_BRIDGE = None
_BRIDGE_LOCK = RLock()


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _load_shared_bridge():
    global _BRIDGE
    with _BRIDGE_LOCK:
        if _BRIDGE is not None:
            return _BRIDGE
        spec = os.getenv("SAFEVISION_GNC_BRIDGE", "").strip()
        if not spec:
            return None
        if ":" not in spec:
            raise RuntimeError("invalid_gnc_bridge_spec")
        module_name, class_name = spec.split(":", 1)
        _BRIDGE = getattr(importlib.import_module(module_name), class_name)()
        return _BRIDGE


def _axis_map_from_environment(defaults: Dict[str, int]) -> Dict[str, int]:
    raw = os.getenv("SAFEVISION_AXIS_MAP", "").strip()
    if not raw:
        return defaults
    try:
        payload = json.loads(raw)
        return {str(key).upper(): int(value) for key, value in payload.items()}
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid_axis_map:{error}") from error


class GncMotionAdapter(MotionControllerAdapter):
    """Maps logical X/Y/Z/THETA commands to five physical GNC axes."""

    def __init__(self, bridge=None) -> None:
        self._bridge = bridge if bridge is not None else _load_shared_bridge()
        self._configuration: Dict[str, object] = {}
        self._axes: Dict[str, Dict[str, object]] = {}
        self._connected = False
        self._last_error = ""
        self._last_feedback_at = 0.0
        self._lock = RLock()

    def configure(self, configuration: Dict[str, object]) -> None:
        self._configuration = dict(configuration)
        axes_config = configuration.get("axes", {})
        axes_config = axes_config if isinstance(axes_config, dict) else {}
        configured_axes = axes_config.get("axes", {})
        configured_axes = configured_axes if isinstance(configured_axes, dict) else {}
        defaults = {str(name).upper(): int(values.get("axis_id")) for name, values in configured_axes.items()}
        axis_ids = _axis_map_from_environment(defaults)
        self._axes = {}
        for name, values in configured_axes.items():
            axis = str(name).upper()
            item = dict(values)
            item["axis_id"] = axis_ids.get(axis, item.get("axis_id"))
            self._axes[axis] = item
        required = {"X", "Y1", "Y2", "Z", "THETA"}
        if set(self._axes) != required or any(self._axes[name].get("axis_id") is None for name in required):
            raise RuntimeError("gnc_axis_configuration_incomplete")
        if self._bridge is not None and hasattr(self._bridge, "configure"):
            self._bridge.configure(configuration)

    def _require_bridge(self):
        if self._bridge is None:
            raise RuntimeError("gnc_sdk_bridge_not_configured")
        return self._bridge

    def connect(self) -> None:
        bridge = self._require_bridge()
        try:
            already_connected = bool(dict(bridge.controller_status()).get("connected"))
        except Exception:
            already_connected = False
        if not already_connected:
            bridge.connect()
        self._connected = True
        self._last_error = ""

    def disconnect(self) -> None:
        if self._bridge is not None:
            self._bridge.disconnect()
        self._connected = False

    def _mechanical_value(self, axis: str, raw: float) -> float:
        return float(raw) * float(self._axes[axis].get("positive_direction", 1.0))

    def _drive_value(self, axis: str, mechanical: float) -> float:
        return float(mechanical) / float(self._axes[axis].get("positive_direction", 1.0))

    def _read_state(self, axis: str) -> Dict[str, object]:
        state = dict(self._require_bridge().read_axis_state(int(self._axes[axis]["axis_id"])))
        if "position" not in state:
            raise RuntimeError(f"gnc_axis_position_missing:{axis}")
        return state

    def _disconnected_status(self, error: str = "") -> Dict[str, object]:
        zeros = {axis.lower(): 0.0 for axis in ("X", "Y1", "Y2", "Z", "THETA")}
        zeros["y"] = 0.0
        return {
            "connected": False,
            "status": "DISCONNECTED",
            "process_stage": "DISABLED",
            "position": zeros,
            "command_position": dict(zeros),
            "velocity": dict(zeros),
            "in_position": {axis: False for axis in self._axes},
            "homed": {axis: False for axis in self._axes},
            "servo_on": {axis: False for axis in self._axes},
            "alarms": {axis: None for axis in self._axes},
            "gantry_error_mm": 0.0,
            "last_error": error or self._last_error or "gnc_not_connected",
        }

    def status(self) -> Dict[str, object]:
        if not self._connected:
            return self._disconnected_status()
        try:
            controller = dict(self._require_bridge().controller_status())
            states = {axis: self._read_state(axis) for axis in self._axes}
            position = {axis.lower(): self._mechanical_value(axis, state["position"]) for axis, state in states.items()}
            command_position = {
                axis.lower(): self._mechanical_value(axis, state.get("command_position", state["position"]))
                for axis, state in states.items()
            }
            velocity = {
                axis.lower(): self._mechanical_value(axis, state.get("velocity", 0.0))
                for axis, state in states.items()
            }
            position["y"] = (position["y1"] + position["y2"]) / 2.0
            command_position["y"] = (command_position["y1"] + command_position["y2"]) / 2.0
            velocity["y"] = (velocity["y1"] + velocity["y2"]) / 2.0
            alarms = {axis: state.get("alarm") or None for axis, state in states.items()}
            in_position = {axis: bool(state.get("in_position", False)) for axis, state in states.items()}
            homed = {axis: bool(state.get("homed", False)) for axis, state in states.items()}
            servo_on = {axis: bool(state.get("servo_on", False)) for axis, state in states.items()}
            connected = bool(controller.get("connected", True))
            self._last_feedback_at = time.monotonic()
            self._last_error = ""
            return {
                "connected": connected,
                "status": str(controller.get("status", "IN_POSITION" if all(in_position.values()) else "MOVING")),
                "process_stage": str(controller.get("process_stage", "READY")),
                "position": position,
                "command_position": command_position,
                "velocity": velocity,
                "in_position": in_position,
                "homed": homed,
                "servo_on": servo_on,
                "alarms": alarms,
                "servo_ready": bool(controller.get("servo_ready", all(servo_on.values()))),
                "gantry_error_mm": abs(position["y1"] - position["y2"]),
                "communication_age_ms": 0.0,
                "last_error": "",
            }
        except Exception as error:
            self._last_error = str(error)
            self._connected = False
            return self._disconnected_status(str(error))

    def _axis_targets(self, axis: str) -> tuple[str, ...]:
        normalized = axis.upper()
        if normalized == "Y":
            return ("Y1", "Y2")
        if normalized not in self._axes:
            raise KeyError(f"unknown_axis:{axis}")
        return (normalized,)

    def _validate_target(self, axis: str, target: float) -> None:
        limits = self._axes[axis].get("soft_limit")
        if isinstance(limits, list) and len(limits) == 2 and not float(limits[0]) <= target <= float(limits[1]):
            raise RuntimeError(f"soft_limit_exceeded:{axis}:{target}")

    def _ensure_gantry_commissioned(self, axes: Iterable[str]) -> None:
        if "Y2" in axes and bool(self._axes["Y2"].get("direction_requires_commissioning")):
            if not _truthy(os.getenv("SAFEVISION_Y2_DIRECTION_CONFIRMED")):
                raise RuntimeError("y2_direction_not_commissioned")

    def _move_group(self, requests: list[Dict[str, object]]) -> Dict[str, object]:
        axes = [str(item["axis"]) for item in requests]
        self._ensure_gantry_commissioned(axes)
        payload = []
        for item in requests:
            axis = str(item["axis"])
            payload.append(
                {
                    "axis_id": int(self._axes[axis]["axis_id"]),
                    "position": self._drive_value(axis, float(item["position"])),
                    "velocity": abs(self._drive_value(axis, float(item["velocity"]))),
                    "acceleration": abs(self._drive_value(axis, float(item["acceleration"]))),
                    "relative": bool(item.get("relative", False)),
                }
            )
        response = self._require_bridge().move_group(payload)
        return {"ack": bool(dict(response or {}).get("ack", True)), "axes": axes, "bridge_response": dict(response or {})}

    def move(self, command: AxisMoveCommand) -> Dict[str, object]:
        if not self._connected:
            raise RuntimeError("motion_controller_not_connected")
        current = self.status()["position"]
        requests = []
        for axis in self._axis_targets(command.axis):
            current_value = float(current[axis.lower()])
            target = current_value + command.position if command.relative else command.position
            self._validate_target(axis, target)
            requests.append(
                {
                    "axis": axis,
                    "position": command.position if command.relative else target,
                    "velocity": command.velocity,
                    "acceleration": command.acceleration,
                    "relative": command.relative,
                }
            )
        return self._move_group(requests)

    def execute_relative(self, command: MotionCommand) -> Dict[str, object]:
        if not self._connected:
            raise RuntimeError("motion_controller_not_connected")
        current = self.status()["position"]
        linear_velocity = float(os.getenv("SAFEVISION_COMPENSATION_SPEED_MM_S", "30"))
        linear_acceleration = float(os.getenv("SAFEVISION_COMPENSATION_ACCEL_MM_S2", "200"))
        theta_velocity = float(os.getenv("SAFEVISION_THETA_SPEED_DEG_S", "30"))
        requests = []
        deltas = {"X": command.dx, "Y1": command.dy, "Y2": command.dy, "THETA": command.dtheta_deg}
        for axis, delta in deltas.items():
            self._validate_target(axis, float(current[axis.lower()]) + float(delta))
            requests.append(
                {
                    "axis": axis,
                    "position": float(delta),
                    "velocity": theta_velocity if axis == "THETA" else linear_velocity,
                    "acceleration": linear_acceleration,
                    "relative": True,
                }
            )
        response = self._move_group(requests)
        response["command_id"] = command.command_id
        return response

    def stop(self) -> None:
        if self._bridge is not None:
            self._bridge.stop_all(immediate=False)

    def emergency_stop(self) -> None:
        self._require_bridge().stop_all(immediate=True)

    def servo_on(self, axis: str) -> None:
        for target in self._axis_targets(axis):
            self._require_bridge().servo(int(self._axes[target]["axis_id"]), True)

    def servo_off(self, axis: str) -> None:
        for target in self._axis_targets(axis):
            self._require_bridge().servo(int(self._axes[target]["axis_id"]), False)

    def clear_alarm(self, axis: str | None = None) -> None:
        targets = self._axes if axis is None else self._axis_targets(axis)
        axis_ids = [int(self._axes[target]["axis_id"]) for target in targets]
        self._require_bridge().clear_alarm(axis_ids)

    def home(self, axis: str) -> None:
        targets = self._axis_targets(axis)
        self._ensure_gantry_commissioned(targets)
        self._require_bridge().home_axes([int(self._axes[target]["axis_id"]) for target in targets], synchronized=len(targets) > 1)

    def home_all(self) -> None:
        if not _truthy(os.getenv("SAFEVISION_HOME_SEQUENCE_CONFIRMED")):
            raise RuntimeError("home_sequence_not_commissioned")
        try:
            sequence = [str(axis).upper() for axis in json.loads(os.getenv("SAFEVISION_HOME_SEQUENCE", "[]"))]
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise RuntimeError(f"invalid_home_sequence:{error}") from error
        if len(sequence) != 4 or set(sequence) != {"X", "Y", "Z", "THETA"}:
            raise RuntimeError("home_sequence_must_contain_X_Y_Z_THETA_once")
        for axis in sequence:
            self.home(axis)

    def configure_position_trigger(self, config: PositionTriggerConfig) -> Dict[str, object]:
        axis = "Y1" if config.axis.upper() == "Y" else config.axis.upper()
        self._validate_target(axis, float(config.position))
        response = self._require_bridge().configure_position_trigger(
            axis_id=int(self._axes[axis]["axis_id"]),
            position=self._drive_value(axis, config.position),
            camera_output=config.camera_output,
            light_output=config.light_output,
        )
        return {"configured": True, **config.to_dict(), "bridge_response": dict(response or {})}


class GncIoAdapter(PlcIoAdapter):
    """Maps GNC local/extended IO addresses to stable logical signal names."""

    def __init__(self, bridge=None) -> None:
        self._bridge = bridge if bridge is not None else _load_shared_bridge()
        self._inputs: Dict[str, Dict[str, object]] = {}
        self._outputs: Dict[str, Dict[str, object]] = {}
        self._connected = False
        self._last_error = ""

    def configure(self, configuration: Dict[str, object]) -> None:
        io_config = configuration.get("io", {})
        io_config = io_config if isinstance(io_config, dict) else {}
        self._inputs = {str(address): dict(item) for address, item in dict(io_config.get("inputs", {})).items()}
        self._outputs = {str(address): dict(item) for address, item in dict(io_config.get("outputs", {})).items()}
        if self._bridge is not None and hasattr(self._bridge, "configure"):
            self._bridge.configure(configuration)

    def _require_bridge(self):
        if self._bridge is None:
            raise RuntimeError("gnc_sdk_bridge_not_configured")
        return self._bridge

    def connect(self) -> None:
        bridge = self._require_bridge()
        try:
            already_connected = bool(dict(bridge.controller_status()).get("connected"))
        except Exception:
            already_connected = False
        if not already_connected:
            bridge.connect()
        self._connected = True
        self._last_error = ""

    def disconnect(self) -> None:
        if self._bridge is not None:
            self._bridge.disconnect()
        self._connected = False

    def read_inputs(self) -> Dict[str, bool]:
        if not self._connected:
            values = {str(item.get("name")): False for item in self._inputs.values()}
            values["plc_connected"] = False
            return values
        try:
            raw = dict(self._require_bridge().read_inputs(list(self._inputs)))
            values = {str(item.get("name")): bool(raw.get(address, False)) for address, item in self._inputs.items()}
            values["x_limit_ok"] = values.get("x_positive_limit_ok", False) and values.get("x_negative_limit_ok", False)
            values["y1_limit_ok"] = values.get("y1_positive_limit_ok", False) and values.get("y1_negative_limit_ok", False)
            values["y2_limit_ok"] = values.get("y2_positive_limit_ok", False) and values.get("y2_negative_limit_ok", False)
            values["z_limit_ok"] = values.get("z_positive_limit_ok", False) and values.get("z_negative_limit_ok", False)
            controller = dict(self._require_bridge().controller_status())
            values["servo_ready"] = bool(controller.get("servo_ready", False))
            values["theta_limit_ok"] = bool(controller.get("theta_limit_ok", True))
            values["plc_connected"] = bool(controller.get("connected", True))
            self._last_error = ""
            return values
        except Exception as error:
            self._connected = False
            self._last_error = str(error)
            values = {str(item.get("name")): False for item in self._inputs.values()}
            values["plc_connected"] = False
            return values

    def read_outputs(self) -> Dict[str, bool]:
        if not self._connected:
            return {str(item.get("name")): False for item in self._outputs.values()}
        try:
            raw = dict(self._require_bridge().read_outputs(list(self._outputs)))
            return {str(item.get("name")): bool(raw.get(address, False)) for address, item in self._outputs.items()}
        except Exception as error:
            self._connected = False
            self._last_error = str(error)
            return {str(item.get("name")): False for item in self._outputs.values()}

    def write_output(self, name: str, value: bool) -> None:
        if not self._connected:
            raise RuntimeError("plc_not_connected")
        address = next((address for address, item in self._outputs.items() if item.get("name") == name), None)
        if address is None:
            raise KeyError(f"unknown_output:{name}")
        self._require_bridge().write_output(address, bool(value))
