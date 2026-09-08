from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .contracts import MotionCommand


@dataclass(frozen=True)
class MotionLimits:
    max_dx_mm: float = 3.0
    max_dy_mm: float = 3.0
    max_dtheta_deg: float = 3.0


class SafetyInterlock:
    REQUIRED_INPUTS = ("estop_ok", "door_closed", "servo_ready", "air_pressure_ok", "plc_connected")

    def __init__(self, limits: MotionLimits | None = None, required_inputs: tuple[str, ...] | None = None, gantry_max_error_mm: float = 0.05) -> None:
        self.limits = limits or MotionLimits()
        self.required_inputs = required_inputs or self.REQUIRED_INPUTS
        self.gantry_max_error_mm = float(gantry_max_error_mm)
        self.alarm_latched = False
        self.alarm_code = ""

    def evaluate_inputs(self, inputs: Dict[str, bool], motion_connected: bool, gantry_error_mm: float = 0.0) -> List[str]:
        failures = [name for name in self.required_inputs if not bool(inputs.get(name, False))]
        if not motion_connected:
            failures.append("motion_connected")
        if abs(float(gantry_error_mm)) > self.gantry_max_error_mm:
            failures.append("gantry_position_error_exceeded")
        if failures:
            self.alarm_latched = True
            self.alarm_code = "INTERLOCK_OPEN"
        return failures

    def validate_command(self, command: MotionCommand, inputs: Dict[str, bool], motion_connected: bool, gantry_error_mm: float = 0.0) -> List[str]:
        failures = self.evaluate_inputs(inputs, motion_connected, gantry_error_mm)
        if command.linear_unit != "mm":
            failures.append("calibration_required_for_motion")
        if abs(command.dx) > self.limits.max_dx_mm:
            failures.append("dx_limit_exceeded")
        if abs(command.dy) > self.limits.max_dy_mm:
            failures.append("dy_limit_exceeded")
        if abs(command.dtheta_deg) > self.limits.max_dtheta_deg:
            failures.append("dtheta_limit_exceeded")
        if self.alarm_latched and not failures:
            failures.append("latched_alarm_requires_reset")
        if failures:
            self.alarm_latched = True
            self.alarm_code = "COMMAND_REJECTED"
        return failures

    def reset(self, inputs: Dict[str, bool], motion_connected: bool, gantry_error_mm: float = 0.0) -> bool:
        raw_failures = [name for name in self.required_inputs if not bool(inputs.get(name, False))]
        if not motion_connected:
            raw_failures.append("motion_connected")
        if abs(float(gantry_error_mm)) > self.gantry_max_error_mm:
            raw_failures.append("gantry_position_error_exceeded")
        if raw_failures:
            return False
        self.alarm_latched = False
        self.alarm_code = ""
        return True

    def snapshot(self) -> Dict[str, object]:
        return {
            "alarm_latched": self.alarm_latched,
            "alarm_code": self.alarm_code,
            "limits": {
                "max_dx_mm": self.limits.max_dx_mm,
                "max_dy_mm": self.limits.max_dy_mm,
                "max_dtheta_deg": self.limits.max_dtheta_deg,
            },
            "gantry_max_position_error_mm": self.gantry_max_error_mm,
            "required_inputs": list(self.required_inputs),
        }
