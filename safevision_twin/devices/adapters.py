from __future__ import annotations

from abc import ABC, abstractmethod
from threading import Lock
from typing import Dict

from .contracts import AxisMoveCommand, MotionCommand, PositionTriggerConfig

PHYSICAL_AXES = ("X", "Y1", "Y2", "Z", "THETA")


class MotionControllerAdapter(ABC):
    def configure(self, configuration: Dict[str, object]) -> None:
        """Receive the project device configuration before connect()."""

        return

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def status(self) -> Dict[str, object]: ...

    @abstractmethod
    def execute_relative(self, command: MotionCommand) -> Dict[str, object]: ...

    @abstractmethod
    def stop(self) -> None: ...

    def servo_on(self, axis: str) -> None:
        raise NotImplementedError("servo_on_not_supported")

    def servo_off(self, axis: str) -> None:
        raise NotImplementedError("servo_off_not_supported")

    def clear_alarm(self, axis: str | None = None) -> None:
        raise NotImplementedError("clear_alarm_not_supported")

    def home(self, axis: str) -> None:
        raise NotImplementedError("home_not_supported")

    def home_all(self) -> None:
        for axis in PHYSICAL_AXES:
            self.home(axis)

    def move(self, command: AxisMoveCommand) -> Dict[str, object]:
        raise NotImplementedError("axis_move_not_supported")

    def move_xy_absolute(self, x: float, y: float, velocity: float, acceleration: float) -> Dict[str, object]:
        self.move(AxisMoveCommand("X", x, velocity, acceleration))
        return self.move(AxisMoveCommand("Y", y, velocity, acceleration))

    def emergency_stop(self) -> None:
        self.stop()

    def get_position(self, axis: str) -> float:
        return float(self.status().get("position", {}).get(axis.lower(), 0.0))

    def is_in_position(self, axis: str) -> bool:
        return bool(self.status().get("in_position", {}).get(axis.upper(), False))

    def is_homed(self, axis: str) -> bool:
        return bool(self.status().get("homed", {}).get(axis.upper(), False))

    def get_alarm(self, axis: str) -> str | None:
        return self.status().get("alarms", {}).get(axis.upper())

    def configure_position_trigger(self, config: PositionTriggerConfig) -> Dict[str, object]:
        raise NotImplementedError("position_trigger_not_supported")


class PlcIoAdapter(ABC):
    def configure(self, configuration: Dict[str, object]) -> None:
        """Receive the project device configuration before connect()."""

        return

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def read_inputs(self) -> Dict[str, bool]: ...

    @abstractmethod
    def read_outputs(self) -> Dict[str, bool]: ...

    @abstractmethod
    def write_output(self, name: str, value: bool) -> None: ...


class DisabledMotionController(MotionControllerAdapter):
    def connect(self) -> None:
        return

    def disconnect(self) -> None:
        return

    def status(self) -> Dict[str, object]:
        return {"connected": False, "status": "DISABLED", "process_stage": "DISABLED", "position": {"x": 0.0, "y1": 0.0, "y2": 0.0, "y": 0.0, "z": 0.0, "theta": 0.0}}

    def execute_relative(self, command: MotionCommand) -> Dict[str, object]:
        raise RuntimeError("motion_controller_disabled")

    def stop(self) -> None:
        return


class DisabledPlcIo(PlcIoAdapter):
    def connect(self) -> None:
        return

    def disconnect(self) -> None:
        return

    def read_inputs(self) -> Dict[str, bool]:
        return {
            "estop_ok": False,
            "door_closed": False,
            "servo_ready": False,
            "air_pressure_ok": False,
        }

    def read_outputs(self) -> Dict[str, bool]:
        return {}

    def write_output(self, name: str, value: bool) -> None:
        raise RuntimeError("plc_io_disabled")


class SimulatedMotionController(MotionControllerAdapter):
    def __init__(self) -> None:
        self._connected = False
        self._position = {"x": 0.0, "y1": 0.0, "y2": 0.0, "y": 0.0, "z": 0.0, "theta": 0.0}
        self._servo = {axis: False for axis in PHYSICAL_AXES}
        self._homed = {axis: False for axis in PHYSICAL_AXES}
        self._alarms = {axis: None for axis in PHYSICAL_AXES}
        self._position_trigger: Dict[str, object] | None = None
        self._status = "DISCONNECTED"
        self._process_stage = "LOADING"
        self._lock = Lock()

    def connect(self) -> None:
        with self._lock:
            self._connected = True
            self._status = "READY"

    def disconnect(self) -> None:
        with self._lock:
            self._connected = False
            self._status = "DISCONNECTED"

    def status(self) -> Dict[str, object]:
        with self._lock:
            return {
                "connected": self._connected,
                "status": self._status,
                "process_stage": self._process_stage,
                "position": dict(self._position),
                "command_position": dict(self._position),
                "velocity": {axis.lower(): 0.0 for axis in PHYSICAL_AXES},
                "servo_on": dict(self._servo),
                "homed": dict(self._homed),
                "in_position": {axis: self._status == "IN_POSITION" for axis in PHYSICAL_AXES},
                "alarms": dict(self._alarms),
                "gantry_error_mm": abs(self._position["y1"] - self._position["y2"]),
                "position_trigger": dict(self._position_trigger) if self._position_trigger else None,
            }

    def execute_relative(self, command: MotionCommand) -> Dict[str, object]:
        with self._lock:
            if not self._connected:
                raise RuntimeError("motion_controller_not_connected")
            self._status = "MOVING"
            self._process_stage = "STAGE_COMPENSATING"
            self._position["x"] += command.dx
            self._position["y1"] += command.dy
            self._position["y2"] += command.dy
            self._position["y"] = (self._position["y1"] + self._position["y2"]) / 2.0
            self._position["theta"] += command.dtheta_deg
            self._status = "IN_POSITION"
            self._process_stage = "COMPENSATION_DONE"
            return {"ack": True, "command_id": command.command_id, "position": dict(self._position)}

    def stop(self) -> None:
        with self._lock:
            self._status = "STOPPED"

    def _physical_axis(self, axis: str) -> str:
        normalized = axis.upper()
        if normalized not in (*PHYSICAL_AXES, "Y"):
            raise KeyError(f"unknown_axis:{axis}")
        return normalized

    def servo_on(self, axis: str) -> None:
        with self._lock:
            normalized = self._physical_axis(axis)
            targets = ("Y1", "Y2") if normalized == "Y" else (normalized,)
            for target in targets:
                self._servo[target] = True

    def servo_off(self, axis: str) -> None:
        with self._lock:
            normalized = self._physical_axis(axis)
            targets = ("Y1", "Y2") if normalized == "Y" else (normalized,)
            for target in targets:
                self._servo[target] = False

    def clear_alarm(self, axis: str | None = None) -> None:
        with self._lock:
            targets = PHYSICAL_AXES if axis is None else (("Y1", "Y2") if axis.upper() == "Y" else (self._physical_axis(axis),))
            for target in targets:
                self._alarms[target] = None

    def home(self, axis: str) -> None:
        with self._lock:
            normalized = self._physical_axis(axis)
            targets = ("Y1", "Y2") if normalized == "Y" else (normalized,)
            for target in targets:
                self._position[target.lower()] = 0.0
                self._homed[target] = True
            if normalized == "Y":
                self._position["y"] = 0.0
            self._status = "IN_POSITION"

    def move(self, command: AxisMoveCommand) -> Dict[str, object]:
        with self._lock:
            axis = self._physical_axis(command.axis)
            targets = ("Y1", "Y2") if axis == "Y" else (axis,)
            self._status = "MOVING"
            for target in targets:
                key = target.lower()
                self._position[key] = self._position[key] + command.position if command.relative else command.position
            if axis == "Y":
                self._position["y"] = (self._position["y1"] + self._position["y2"]) / 2.0
            self._status = "IN_POSITION"
            return {"ack": True, "axis": axis, "position": dict(self._position)}

    def configure_position_trigger(self, config: PositionTriggerConfig) -> Dict[str, object]:
        with self._lock:
            self._physical_axis(config.axis)
            self._position_trigger = config.to_dict()
            return {"configured": True, **self._position_trigger}

    def emergency_stop(self) -> None:
        with self._lock:
            self._status = "EMERGENCY_STOPPED"
            self._process_stage = "ALARM_LOCKED"


class SimulatedPlcIo(PlcIoAdapter):
    def __init__(self) -> None:
        self._connected = False
        self._inputs = {
            "estop_ok": True, "door_closed": True, "servo_ready": True, "air_pressure_ok": True,
            "vacuum_pressure_ok": True, "chip_present": True, "camera_exposure_done": True,
            "ng_bin_full": False, "x_limit_ok": True, "y1_limit_ok": True, "y2_limit_ok": True,
            "z_limit_ok": True, "theta_limit_ok": True,
        }
        self._outputs = {
            "vacuum_valve": False, "vacuum_release": False, "z_brake_release": False,
            "alarm_reset": False, "cycle_enable": False, "tower_green": False,
            "tower_yellow": True, "tower_red": False, "buzzer": False,
            "camera_trigger": False, "light_trigger": False,
        }
        self._lock = Lock()

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def read_inputs(self) -> Dict[str, bool]:
        values = dict(self._inputs)
        values["plc_connected"] = self._connected
        return values

    def read_outputs(self) -> Dict[str, bool]:
        return dict(self._outputs)

    def write_output(self, name: str, value: bool) -> None:
        if not self._connected:
            raise RuntimeError("plc_not_connected")
        if name not in self._outputs:
            raise KeyError(f"unknown_output:{name}")
        self._outputs[name] = bool(value)

    def set_input_for_test(self, name: str, value: bool) -> None:
        if name not in self._inputs:
            raise KeyError(f"unknown_input:{name}")
        self._inputs[name] = bool(value)
