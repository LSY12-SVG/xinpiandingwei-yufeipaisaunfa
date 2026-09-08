from __future__ import annotations

import importlib
import os
import time
from threading import Lock
from typing import Dict, Tuple

from .adapters import (
    DisabledMotionController,
    DisabledPlcIo,
    MotionControllerAdapter,
    PlcIoAdapter,
    SimulatedMotionController,
    SimulatedPlcIo,
)
from .audit import AuditLog
from .camera import CameraAdapter, DisabledCamera, SimulatedCamera
from .configuration import load_device_configuration
from .contracts import DeviceSnapshot, MotionCommand, PositionTriggerConfig
from .safety import MotionLimits, SafetyInterlock


def _load_adapter(spec: str, expected_type, configuration: Dict[str, object]):
    module_name, class_name = spec.split(":", 1)
    adapter = getattr(importlib.import_module(module_name), class_name)()
    if not isinstance(adapter, expected_type):
        raise TypeError(f"invalid_adapter_type:{spec}")
    if isinstance(adapter, (MotionControllerAdapter, PlcIoAdapter)):
        adapter.configure(configuration)
    return adapter


class DeviceRuntime:
    """Coordinates device adapters with fail-safe arming and interlocks."""

    def __init__(
        self,
        mode: str = "DISABLED",
        motion: MotionControllerAdapter | None = None,
        plc: PlcIoAdapter | None = None,
        camera: CameraAdapter | None = None,
        configuration: Dict[str, object] | None = None,
        audit_path: str = "data/results/device_audit.jsonl",
    ) -> None:
        self.mode = mode.upper()
        self.configuration = configuration or {}
        if motion is not None and plc is not None:
            self.motion, self.plc = motion, plc
            self.camera = camera or DisabledCamera()
        elif self.mode == "SIMULATION":
            self.motion, self.plc = SimulatedMotionController(), SimulatedPlcIo()
            self.camera = SimulatedCamera()
        elif self.mode == "REAL":
            motion_spec = os.getenv("SAFEVISION_MOTION_ADAPTER", "")
            plc_spec = os.getenv("SAFEVISION_PLC_ADAPTER", "")
            camera_spec = os.getenv("SAFEVISION_CAMERA_ADAPTER", "")
            self.motion = _load_adapter(motion_spec, MotionControllerAdapter, self.configuration) if motion_spec else DisabledMotionController()
            self.plc = _load_adapter(plc_spec, PlcIoAdapter, self.configuration) if plc_spec else DisabledPlcIo()
            self.camera = _load_adapter(camera_spec, CameraAdapter, self.configuration) if camera_spec else DisabledCamera()
        else:
            self.mode = "DISABLED"
            self.motion, self.plc = DisabledMotionController(), DisabledPlcIo()
            self.camera = DisabledCamera()
        safety_config = self.configuration.get("safety", {}) if isinstance(self.configuration.get("safety"), dict) else {}
        limit_config = safety_config.get("compensation_limits", {}) if isinstance(safety_config.get("compensation_limits"), dict) else {}
        self.safety = SafetyInterlock(
            MotionLimits(
                max_dx_mm=float(limit_config.get("max_dx_mm", 3.0)),
                max_dy_mm=float(limit_config.get("max_dy_mm", 3.0)),
                max_dtheta_deg=float(limit_config.get("max_dtheta_deg", 3.0)),
            ),
            tuple(safety_config.get("required_inputs", ())) or None,
            float(safety_config.get("gantry_max_position_error_mm", 0.05)),
        )
        self.audit = AuditLog(audit_path)
        self._armed_by = ""
        self._armed_until = 0.0
        self._executed_ids: Dict[str, Dict[str, object]] = {}
        self._lock = Lock()
        self._connection_error = ""
        if self.mode != "DISABLED":
            try:
                self.connect()
            except Exception as error:
                self._connection_error = str(error)
                self.audit.append("system", "system", "DEVICE_CONNECT", "FAILED", {"error": self._connection_error})

    @staticmethod
    def _environment_confirmed(name: str) -> bool:
        return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}

    def _require_axis_commissioning(self, require_homed: bool = False) -> None:
        if self.mode != "REAL":
            return
        if not self._environment_confirmed("SAFEVISION_AXIS_PARAMETERS_CONFIRMED"):
            raise RuntimeError("axis_parameters_not_commissioned")
        if require_homed:
            homed = {str(key).upper(): bool(value) for key, value in dict(self.motion.status().get("homed", {})).items()}
            required = {"X", "Y1", "Y2", "Z", "THETA"}
            if not required.issubset(homed) or not all(homed[axis] for axis in required):
                raise RuntimeError("axes_not_homed")

    def connect(self) -> None:
        self.motion.connect()
        self.plc.connect()
        camera_managed_by_stream = self.mode == "REAL" and os.getenv("SAFEVISION_CAMERA_MANAGED_BY_STREAM", "1").strip().lower() in {"1", "true", "yes", "on"}
        if not camera_managed_by_stream:
            self.camera.connect()
            camera_settings = self.configuration.get("camera", {})
            if isinstance(camera_settings, dict) and camera_settings:
                self.camera.configure(camera_settings)
        self._connection_error = ""

    def reconnect(self, actor: str, role: str) -> Dict[str, object]:
        if role not in {"engineer", "admin"}:
            raise PermissionError("engineer_role_required")
        try:
            self.motion.disconnect()
            self.plc.disconnect()
            camera_managed_by_stream = self.mode == "REAL" and os.getenv("SAFEVISION_CAMERA_MANAGED_BY_STREAM", "1").strip().lower() in {"1", "true", "yes", "on"}
            if not camera_managed_by_stream:
                self.camera.disconnect()
        except Exception:
            pass
        try:
            self.connect()
        except Exception as error:
            self._connection_error = str(error)
            self.audit.append(actor, role, "DEVICE_RECONNECT", "FAILED", {"error": self._connection_error})
            raise
        self.audit.append(actor, role, "DEVICE_RECONNECT", "SUCCESS", {})
        return self.snapshot(actor)

    def status(self) -> DeviceSnapshot:
        motion = self.motion.status()
        inputs = self.plc.read_inputs()
        outputs = self.plc.read_outputs()
        failures = self.safety.evaluate_inputs(inputs, bool(motion.get("connected")), float(motion.get("gantry_error_mm", 0.0)))
        axis_alarms = {str(key).upper(): value for key, value in dict(motion.get("alarms", {})).items()}
        active_axis_alarms = {axis: alarm for axis, alarm in axis_alarms.items() if alarm not in (None, "", 0, "0")}
        if active_axis_alarms:
            self.safety.alarm_latched = True
            self.safety.alarm_code = "AXIS_ALARM"
        position = {str(key).lower(): float(value) for key, value in dict(motion.get("position", {})).items()}
        command_position = {
            str(key).lower(): float(value)
            for key, value in dict(motion.get("command_position", motion.get("target_position", position))).items()
        }
        following_error = {
            axis: float(command_position.get(axis, actual)) - float(actual)
            for axis, actual in position.items()
        }
        reported_error = motion.get("following_error", {})
        if isinstance(reported_error, dict):
            following_error.update({str(key).lower(): float(value) for key, value in reported_error.items()})
        return DeviceSnapshot(
            mode=self.mode,
            connected=not failures and not active_axis_alarms,
            motion_status=str(motion.get("status", "UNKNOWN")),
            position=position,
            io_inputs=inputs,
            io_outputs=outputs,
            alarm_code=self.safety.alarm_code,
            command_position=command_position,
            velocity={str(key).lower(): float(value) for key, value in dict(motion.get("velocity", {})).items()},
            following_error=following_error,
            in_position={str(key).upper(): bool(value) for key, value in dict(motion.get("in_position", {})).items()},
            homed={str(key).upper(): bool(value) for key, value in dict(motion.get("homed", {})).items()},
            servo_on={str(key).upper(): bool(value) for key, value in dict(motion.get("servo_on", {})).items()},
            axis_alarms=axis_alarms,
            telemetry_source=str(motion.get("telemetry_source", "")),
            telemetry_connected=bool(motion.get("connected", False)),
            telemetry_fresh=bool(motion.get("telemetry_fresh", False)),
            telemetry_complete=bool(motion.get("telemetry_complete", False)),
            telemetry_read_only=bool(motion.get("read_only", False)),
            telemetry_device_id=str(motion.get("device_id", "")),
            telemetry_topic=str(motion.get("topic", "")),
            telemetry_data_age_ms=motion.get("data_age_ms"),
            telemetry_missing_fields=[str(item) for item in motion.get("missing_fields", [])],
            telemetry_axis_order=[str(item).lower() for item in motion.get("axis_order", [])],
            telemetry_metadata=dict(motion.get("telemetry_metadata", {})),
        )

    def arm(self, actor: str, role: str, duration_s: int = 30) -> Dict[str, object]:
        if role not in {"operator", "engineer", "admin"}:
            raise PermissionError("role_not_allowed_to_arm")
        if bool(self.motion.status().get("read_only", False)):
            raise RuntimeError("motion_adapter_is_read_only")
        self._require_axis_commissioning(require_homed=True)
        snapshot = self.status()
        if not snapshot.connected or self.safety.alarm_latched:
            raise RuntimeError("interlock_not_ready")
        duration_s = max(5, min(int(duration_s), 60))
        self._armed_by = actor
        self._armed_until = time.monotonic() + duration_s
        self.audit.append(actor, role, "DEVICE_ARM", "SUCCESS", {"duration_s": duration_s})
        return {"armed": True, "armed_by": actor, "expires_in_s": duration_s}

    def disarm(self, actor: str, role: str, reason: str = "manual") -> None:
        self._armed_by = ""
        self._armed_until = 0.0
        self.audit.append(actor, role, "DEVICE_DISARM", "SUCCESS", {"reason": reason})

    def is_armed(self, actor: str) -> bool:
        return bool(self._armed_by == actor and time.monotonic() < self._armed_until)

    def execute(self, command: MotionCommand, actor: str, role: str) -> Dict[str, object]:
        with self._lock:
            if command.command_id in self._executed_ids:
                return dict(self._executed_ids[command.command_id])
            if role not in {"operator", "engineer", "admin"}:
                raise PermissionError("role_not_allowed_to_execute")
            self._require_axis_commissioning(require_homed=True)
            if not self.is_armed(actor):
                raise PermissionError("device_not_armed_for_actor")
            motion = self.motion.status()
            inputs = self.plc.read_inputs()
            failures = self.safety.validate_command(command, inputs, bool(motion.get("connected")), float(motion.get("gantry_error_mm", 0.0)))
            if failures:
                self.motion.stop()
                self.disarm(actor, role, reason="interlock_rejected")
                self.audit.append(actor, role, "MOTION_EXECUTE", "REJECTED", {"command": command.to_dict(), "failures": failures})
                raise RuntimeError(";".join(failures))
            try:
                response = self.motion.execute_relative(command)
                if not bool(response.get("ack", False)):
                    raise RuntimeError("motion_command_not_acknowledged")
                timeout_ms = float(
                    self.configuration.get("safety", {}).get("timeouts_ms", {}).get("axis_in_position", 5000)
                )
                deadline = time.monotonic() + max(0.1, timeout_ms / 1000.0)
                target_axes = ("X", "Y1", "Y2", "THETA")
                while time.monotonic() < deadline:
                    motion_after = self.motion.status()
                    in_position = {str(key).upper(): bool(value) for key, value in dict(motion_after.get("in_position", {})).items()}
                    if str(motion_after.get("status", "")) == "IN_POSITION" or all(in_position.get(axis, False) for axis in target_axes):
                        break
                    if motion_after.get("alarms") and any(motion_after.get("alarms", {}).values()):
                        raise RuntimeError("axis_alarm_during_motion")
                    time.sleep(0.01)
                else:
                    raise RuntimeError("axis_in_position_timeout")
            except Exception as error:
                self.safety.alarm_latched = True
                self.safety.alarm_code = "MOTION_EXECUTION_FAILED"
                self.motion.stop()
                self.audit.append(actor, role, "MOTION_EXECUTE", "FAILED", {"command": command.to_dict(), "error": str(error)})
                raise
            motion_after = self.motion.status()
            normalized_response = dict(response)
            normalized_response.update(
                {
                    "command_sent": True,
                    "command_accepted": bool(response.get("ack", False)),
                    "actual_position": dict(motion_after.get("position", {})),
                    "in_position": str(motion_after.get("status", "")) == "IN_POSITION",
                    "motion_status": str(motion_after.get("status", "UNKNOWN")),
                }
            )
            self._executed_ids[command.command_id] = dict(normalized_response)
            self.disarm(actor, role, reason="single_command_complete")
            self.audit.append(actor, role, "MOTION_EXECUTE", "SUCCESS", {"command": command.to_dict(), "response": normalized_response})
            return normalized_response

    def reset_alarm(self, actor: str, role: str) -> Dict[str, object]:
        if role not in {"engineer", "admin"}:
            raise PermissionError("engineer_role_required")
        try:
            self.motion.clear_alarm()
        except NotImplementedError:
            pass
        try:
            self.plc.write_output("drive_alarm_reset", True)
            time.sleep(0.05)
            self.plc.write_output("drive_alarm_reset", False)
        except (KeyError, NotImplementedError, RuntimeError):
            pass
        motion = self.motion.status()
        inputs = self.plc.read_inputs()
        active_axis_alarms = {
            str(axis): alarm
            for axis, alarm in dict(motion.get("alarms", {})).items()
            if alarm not in (None, "", 0, "0")
        }
        if active_axis_alarms:
            self.audit.append(actor, role, "SAFETY_RESET", "REJECTED", {"axis_alarms": active_axis_alarms})
            raise RuntimeError("axis_alarms_remain")
        if not self.safety.reset(inputs, bool(motion.get("connected")), float(motion.get("gantry_error_mm", 0.0))):
            self.audit.append(actor, role, "SAFETY_RESET", "REJECTED", {"inputs": inputs})
            raise RuntimeError("unsafe_conditions_remain")
        self.audit.append(actor, role, "SAFETY_RESET", "SUCCESS", {})
        return self.safety.snapshot()

    def home_all(self, actor: str, role: str) -> Dict[str, object]:
        if role not in {"engineer", "admin"}:
            raise PermissionError("engineer_role_required")
        self._require_axis_commissioning()
        snapshot = self.status()
        if not snapshot.connected:
            raise RuntimeError("interlock_not_ready")
        self.motion.home_all()
        response = {"homed": True, "position": self.motion.status().get("position", {})}
        self.audit.append(actor, role, "HOME_ALL", "SUCCESS", response)
        return response

    def configure_fly_trigger(self, actor: str, role: str, axis: str, position: float) -> Dict[str, object]:
        if role not in {"engineer", "admin"}:
            raise PermissionError("engineer_role_required")
        self._require_axis_commissioning(require_homed=True)
        config = PositionTriggerConfig(axis=axis, position=float(position), camera_output="PSO0", light_output="PSO1")
        response = self.motion.configure_position_trigger(config)
        self.audit.append(actor, role, "CONFIGURE_PSO", "SUCCESS", config.to_dict())
        return response

    def set_output(self, actor: str, role: str, name: str, value: bool) -> Dict[str, object]:
        if role not in {"engineer", "admin"}:
            raise PermissionError("engineer_role_required")
        self.plc.write_output(name, bool(value))
        response = {"name": name, "value": bool(value)}
        self.audit.append(actor, role, "WRITE_OUTPUT", "SUCCESS", response)
        return response

    def snapshot(self, actor: str = "") -> Dict[str, object]:
        status = self.status().to_dict()
        motion = self.motion.status()
        inputs = status.get("io_inputs", {})
        outputs = status.get("io_outputs", {})
        process_stage = str(motion.get("process_stage", "UNKNOWN"))
        read_only_motion = bool(motion.get("read_only", False))
        if read_only_motion:
            process_stage = process_stage if process_stage not in {"", "READY"} else "UNKNOWN"
        elif not bool(inputs.get("estop_ok", True)) or status.get("alarm_code"):
            process_stage = "ALARM_LOCKED"
        elif process_stage in {"", "UNKNOWN", "READY"}:
            if bool(outputs.get("vacuum_valve")) and not bool(inputs.get("vacuum_pressure_ok", False)):
                process_stage = "LOADING"
            elif bool(inputs.get("vacuum_pressure_ok", False)) and str(motion.get("status", "")) == "MOVING":
                process_stage = "LIFTING"
            elif bool(outputs.get("camera_trigger")) and not bool(inputs.get("camera_exposure_done", False)):
                process_stage = "FLY_CAPTURE"
            elif bool(inputs.get("camera_exposure_done", False)) and not bool(inputs.get("vision_result_ready", False)):
                process_stage = "MARK_DETECTION"
            elif bool(inputs.get("vision_result_ready", False)):
                process_stage = "DECISION"
            else:
                process_stage = "LOADING"
        pose_map = {
            "LOADING": "pick",
            "LIFTING": "lift",
            "FLY_CAPTURE": "inspect",
            "MARK_DETECTION": "inspect",
            "POSE_SOLVING": "inspect",
            "STAGE_COMPENSATING": "inspect",
            "COMPENSATION_DONE": "inspect",
            "MATERIAL_PASSED": "good",
            "ALARM_LOCKED": "bad",
            "RECAPTURE_REQUIRED": "bad",
        }
        status["twin"] = {
            "process_stage": process_stage,
            "model_pose": motion.get("model_pose") or pose_map.get(process_stage),
            "coordinate_map": self.configuration.get("twin_coordinates", {}),
        }
        status["telemetry"] = {
            "commanded": status.get("command_position", {}),
            "actual": status.get("position", {}),
            "velocity": status.get("velocity", {}),
            "following_error": status.get("following_error", {}),
            "in_position": status.get("in_position", {}),
            "homed": status.get("homed", {}),
            "servo_on": status.get("servo_on", {}),
            "axis_alarms": status.get("axis_alarms", {}),
            "io": {"inputs": status.get("io_inputs", {}), "outputs": status.get("io_outputs", {})},
            "timestamp": status.get("timestamp"),
            "source": status.get("telemetry_source") or (
                "controller_feedback" if self.mode == "REAL" and bool(motion.get("connected"))
                else "simulation" if self.mode == "SIMULATION"
                else "unavailable"
            ),
            "connected": bool(status.get("telemetry_connected")),
            "fresh": bool(status.get("telemetry_fresh")),
            "complete": bool(status.get("telemetry_complete")),
            "read_only": bool(status.get("telemetry_read_only")),
            "device_id": status.get("telemetry_device_id", ""),
            "topic": status.get("telemetry_topic", ""),
            "data_age_ms": status.get("telemetry_data_age_ms"),
            "missing_fields": status.get("telemetry_missing_fields", []),
            "axis_order": status.get("telemetry_axis_order", []),
            "metadata": status.get("telemetry_metadata", {}),
            "safety_ready": bool(status.get("connected")),
        }
        status["camera"] = self.camera.status()
        status["configuration"] = {
            "controller": self.configuration.get("axes", {}).get("controller") if isinstance(self.configuration.get("axes"), dict) else None,
            "logical_axes": self.configuration.get("axes", {}).get("logical_axes", []) if isinstance(self.configuration.get("axes"), dict) else [],
            "camera_model": self.configuration.get("camera", {}).get("model") if isinstance(self.configuration.get("camera"), dict) else None,
        }
        status["safety"] = self.safety.snapshot()
        status["authorization"] = {
            "armed": bool(self._armed_by and time.monotonic() < self._armed_until),
            "armed_by": self._armed_by if actor == self._armed_by else "",
            "remaining_s": max(0.0, self._armed_until - time.monotonic()),
        }
        status["connection_error"] = self._connection_error
        return status


def build_runtime(project_root: str) -> DeviceRuntime:
    return DeviceRuntime(
        mode=os.getenv("SAFEVISION_DEVICE_MODE", "DISABLED"),
        configuration=load_device_configuration(project_root),
        audit_path=os.path.join(project_root, "data", "results", "device_audit.jsonl"),
    )
