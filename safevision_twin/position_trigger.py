from __future__ import annotations

import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from threading import Event, RLock, Thread
from typing import Callable, Dict

import numpy as np


TelemetryProvider = Callable[[], Dict[str, object]]
TriggerCallback = Callable[[str, str, Dict[str, object]], Dict[str, object]]


@dataclass(frozen=True)
class LocalPositionTriggerConfig:
    enabled: bool = False
    auto_arm: bool = False
    axis: str = "conveyor"
    position: float = 0.0
    direction: str = "POSITIVE"
    hysteresis: float = 0.05
    activation_window: float = 0.05
    rearm_distance: float = 0.20
    lead_time_ms: float = 0.0
    minimum_speed: float = 0.0
    maximum_telemetry_age_ms: float = 100.0
    poll_interval_ms: float = 10.0
    cooldown_ms: float = 250.0
    material_prefix: str = "wafer"

    @classmethod
    def from_dict(cls, values: Dict[str, object] | None) -> "LocalPositionTriggerConfig":
        values = dict(values or {})
        enabled_value = values.get("enabled", False)
        enabled = (
            enabled_value.strip().lower() in {"1", "true", "yes", "on"}
            if isinstance(enabled_value, str)
            else bool(enabled_value)
        )
        auto_arm_value = values.get("auto_arm", False)
        auto_arm = (
            auto_arm_value.strip().lower() in {"1", "true", "yes", "on"}
            if isinstance(auto_arm_value, str)
            else bool(auto_arm_value)
        )
        direction = str(values.get("direction", "POSITIVE")).strip().upper()
        if direction not in {"POSITIVE", "NEGATIVE", "ANY"}:
            raise ValueError("position_trigger_direction_invalid")
        axis = str(values.get("axis", "conveyor")).strip().lower()
        if not axis:
            raise ValueError("position_trigger_axis_required")
        hysteresis = max(0.0, float(values.get("hysteresis", 0.05)))
        activation_window = max(
            0.0,
            float(values.get("activation_window", hysteresis)),
        )
        rearm_distance = max(
            activation_window,
            float(values.get("rearm_distance", max(activation_window * 4.0, hysteresis))),
        )
        material_prefix = str(values.get("material_prefix", "wafer")).strip() or "wafer"
        config = cls(
            enabled=enabled,
            auto_arm=auto_arm,
            axis=axis,
            position=float(values.get("position", 0.0)),
            direction=direction,
            hysteresis=hysteresis,
            activation_window=activation_window,
            rearm_distance=rearm_distance,
            lead_time_ms=max(0.0, float(values.get("lead_time_ms", 0.0))),
            minimum_speed=max(0.0, float(values.get("minimum_speed", 0.0))),
            maximum_telemetry_age_ms=max(10.0, float(values.get("maximum_telemetry_age_ms", 100.0))),
            poll_interval_ms=max(2.0, float(values.get("poll_interval_ms", 10.0))),
            cooldown_ms=max(0.0, float(values.get("cooldown_ms", 250.0))),
            material_prefix=material_prefix,
        )
        for name in (
            "position",
            "hysteresis",
            "activation_window",
            "rearm_distance",
            "lead_time_ms",
            "minimum_speed",
        ):
            if not np.isfinite(float(getattr(config, name))):
                raise ValueError(f"position_trigger_{name}_invalid")
        return config

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class PositionTriggerCoordinator:
    """Issues one local camera trigger when fresh read-only telemetry crosses a point."""

    def __init__(
        self,
        telemetry_provider: TelemetryProvider,
        trigger_callback: TriggerCallback,
        configuration: Dict[str, object] | None = None,
    ) -> None:
        self.telemetry_provider = telemetry_provider
        self.trigger_callback = trigger_callback
        self._config = LocalPositionTriggerConfig.from_dict(configuration)
        self._lock = RLock()
        self._stop = Event()
        self._thread: Thread | None = None
        self._armed = False
        self._material_id = ""
        self._trigger_id = ""
        self._previous_predicted: float | None = None
        self._source_side = ""
        self._zone_latched = False
        self._auto_sequence = 0
        self._last_trigger_monotonic = 0.0
        self._trigger_durations_ms: deque[float] = deque(maxlen=240)
        self._status: Dict[str, object] = {
            "running": False,
            "state": "DISABLED" if not self._config.enabled else "IDLE",
            "armed": False,
            "triggers_issued": 0,
            "triggers_failed": 0,
            "telemetry_rejections": 0,
            "last_error": "",
            "last_sample": None,
            "last_trigger": None,
            "zone_latched": False,
        }

    def _idle_state(self) -> str:
        if not self._config.enabled:
            return "DISABLED"
        return "WAITING_POSITION" if self._config.auto_arm else "IDLE"

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self._status["running"] = True
            self._status["state"] = self._idle_state()
        self._thread = Thread(target=self._run, name="position-trigger", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            self._status.update({"running": False, "armed": False, "state": "STOPPED"})
            self._armed = False
            self._zone_latched = False

    def configure(self, values: Dict[str, object]) -> Dict[str, object]:
        config = LocalPositionTriggerConfig.from_dict(values)
        with self._lock:
            if self._armed:
                raise RuntimeError("position_trigger_disarm_before_reconfigure")
            self._config = config
            self._previous_predicted = None
            self._source_side = ""
            self._zone_latched = False
            self._status.update(
                {
                    "state": self._idle_state(),
                    "last_error": "",
                    "zone_latched": False,
                }
            )
        return self.status()

    @staticmethod
    def _telemetry_view(snapshot: Dict[str, object]) -> Dict[str, object]:
        telemetry = snapshot.get("telemetry")
        return dict(telemetry) if isinstance(telemetry, dict) else dict(snapshot)

    def _read_sample(self) -> Dict[str, object]:
        telemetry = self._telemetry_view(self.telemetry_provider())
        config = self._config
        actual = telemetry.get("actual", {})
        velocity = telemetry.get("velocity", {})
        actual = actual if isinstance(actual, dict) else {}
        velocity = velocity if isinstance(velocity, dict) else {}
        if not bool(telemetry.get("connected")):
            raise RuntimeError("position_trigger_telemetry_disconnected")
        if not bool(telemetry.get("fresh")):
            raise RuntimeError("position_trigger_telemetry_stale")
        if "complete" in telemetry and not bool(telemetry.get("complete")):
            raise RuntimeError("position_trigger_telemetry_incomplete")
        age_ms = telemetry.get("data_age_ms")
        if age_ms is not None and float(age_ms) > config.maximum_telemetry_age_ms:
            raise RuntimeError("position_trigger_telemetry_age_exceeded")
        if config.axis not in actual:
            raise RuntimeError(f"position_trigger_axis_missing:{config.axis}")
        position = float(actual[config.axis])
        axis_velocity = float(velocity.get(config.axis, 0.0))
        if not np.isfinite(position) or not np.isfinite(axis_velocity):
            raise RuntimeError("position_trigger_sample_not_finite")
        predicted = position + axis_velocity * config.lead_time_ms / 1000.0
        return {
            "axis": config.axis,
            "position": position,
            "velocity": axis_velocity,
            "predicted_position": predicted,
            "target_position": config.position,
            "position_error": position - config.position,
            "telemetry_timestamp": telemetry.get("timestamp"),
            "telemetry_data_age_ms": age_ms,
            "telemetry_source": telemetry.get("source"),
            "controller_position": dict(actual),
            "controller_velocity": dict(velocity),
            "observed_at": time.time(),
        }

    def _set_source_side(self, predicted: float) -> None:
        config = self._config
        if config.direction == "POSITIVE" and predicted <= config.position - config.hysteresis:
            self._source_side = "BELOW"
        elif config.direction == "NEGATIVE" and predicted >= config.position + config.hysteresis:
            self._source_side = "ABOVE"
        elif config.direction == "ANY":
            if predicted <= config.position - config.hysteresis:
                self._source_side = "BELOW"
            elif predicted >= config.position + config.hysteresis:
                self._source_side = "ABOVE"

    def arm(self, material_id: str, trigger_id: str = "") -> Dict[str, object]:
        material_id = str(material_id).strip()
        trigger_id = str(trigger_id).strip() or f"local:{uuid.uuid4().hex}"
        if not material_id or material_id == "UNASSIGNED":
            raise ValueError("position_trigger_material_id_required")
        with self._lock:
            if not self._config.enabled:
                raise RuntimeError("position_trigger_disabled")
            if self._armed:
                raise RuntimeError("position_trigger_already_armed")
            cooldown_s = self._config.cooldown_ms / 1000.0
            if time.monotonic() - self._last_trigger_monotonic < cooldown_s:
                raise RuntimeError("position_trigger_cooldown_active")
        sample = self._read_sample()
        with self._lock:
            self._armed = True
            self._material_id = material_id
            self._trigger_id = trigger_id
            self._previous_predicted = float(sample["predicted_position"])
            self._source_side = ""
            self._set_source_side(self._previous_predicted)
            self._status.update(
                {
                    "armed": True,
                    "state": "ARMED",
                    "last_error": "",
                    "last_sample": sample,
                }
            )
        return self.status()

    def disarm(self, reason: str = "manual") -> Dict[str, object]:
        with self._lock:
            self._armed = False
            self._material_id = ""
            self._trigger_id = ""
            self._previous_predicted = None
            self._source_side = ""
            self._status.update(
                {
                    "armed": False,
                    "state": self._idle_state(),
                    "last_error": "" if reason == "manual" else str(reason),
                }
            )
        return self.status()

    def _crossed(self, current: float, velocity: float) -> bool:
        config = self._config
        if abs(velocity) < config.minimum_speed:
            return False
        if config.direction == "POSITIVE":
            return self._source_side == "BELOW" and current >= config.position and velocity >= 0.0
        if config.direction == "NEGATIVE":
            return self._source_side == "ABOVE" and current <= config.position and velocity <= 0.0
        return (
            (self._source_side == "BELOW" and current >= config.position and velocity >= 0.0)
            or (self._source_side == "ABOVE" and current <= config.position and velocity <= 0.0)
        )

    def evaluate_once(self) -> Dict[str, object]:
        with self._lock:
            if not self._config.enabled or (not self._armed and not self._config.auto_arm):
                return self.status()
        try:
            sample = self._read_sample()
        except Exception as error:
            with self._lock:
                self._status["state"] = "WAITING_TELEMETRY"
                self._status["last_error"] = str(error)
                self._status["telemetry_rejections"] = int(self._status["telemetry_rejections"]) + 1
            return self.status()

        should_trigger = False
        with self._lock:
            current = float(sample["predicted_position"])
            self._set_source_side(current)
            self._status["last_sample"] = sample
            self._status["last_error"] = ""
            velocity = float(sample["velocity"])
            if self._config.auto_arm and not self._armed:
                distance = abs(current - self._config.position)
                if self._zone_latched:
                    if distance >= self._config.rearm_distance:
                        self._zone_latched = False
                        self._source_side = ""
                        self._set_source_side(current)
                        self._status.update(
                            {
                                "state": "WAITING_POSITION",
                                "zone_latched": False,
                            }
                        )
                    else:
                        self._status["state"] = "POSITION_LATCHED"
                    self._previous_predicted = current
                    return self.status()

                cooldown_s = self._config.cooldown_ms / 1000.0
                if time.monotonic() - self._last_trigger_monotonic < cooldown_s:
                    self._status["state"] = "COOLDOWN"
                    self._previous_predicted = current
                    return self.status()

                speed_allowed = abs(velocity) >= self._config.minimum_speed
                inside_window = distance <= self._config.activation_window
                should_trigger = speed_allowed and (inside_window or self._crossed(current, velocity))
                self._status["state"] = "TRIGGERING" if should_trigger else "WAITING_POSITION"
                if should_trigger:
                    self._auto_sequence += 1
                    identity = f"{int(time.time() * 1000)}-{self._auto_sequence:06d}"
                    material_id = f"{self._config.material_prefix}:{identity}"
                    trigger_id = f"position:{identity}"
                    self._zone_latched = True
                    self._status["zone_latched"] = True
            else:
                self._status["state"] = "ARMED"
                should_trigger = self._crossed(current, velocity)
                if should_trigger:
                    material_id = self._material_id
                    trigger_id = self._trigger_id
                    self._armed = False
                    self._status.update({"armed": False, "state": "TRIGGERING"})
            self._previous_predicted = current
            if not should_trigger:
                return self.status()

        started = time.perf_counter()
        try:
            response = self.trigger_callback(trigger_id, material_id, sample)
            duration_ms = (time.perf_counter() - started) * 1000.0
            trigger_record = {
                **sample,
                "trigger_id": trigger_id,
                "material_id": material_id,
                "issued_at": time.time(),
                "trigger_call_ms": duration_ms,
                "response": dict(response or {}),
            }
            with self._lock:
                self._last_trigger_monotonic = time.monotonic()
                self._trigger_durations_ms.append(duration_ms)
                self._status.update(
                    {
                        "state": "TRIGGERED",
                        "triggers_issued": int(self._status["triggers_issued"]) + 1,
                        "last_trigger": trigger_record,
                        "last_error": "",
                    }
                )
        except Exception as error:
            with self._lock:
                self._last_trigger_monotonic = time.monotonic()
                self._status.update(
                    {
                        "state": "TRIGGER_ERROR",
                        "triggers_failed": int(self._status["triggers_failed"]) + 1,
                        "last_error": str(error),
                    }
                )
        return self.status()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.evaluate_once()
            with self._lock:
                interval_s = self._config.poll_interval_ms / 1000.0
            self._stop.wait(interval_s)

    def status(self) -> Dict[str, object]:
        with self._lock:
            status = dict(self._status)
            config = self._config.to_dict()
            status.update(
                {
                    "configuration": config,
                    "armed": self._armed,
                    "monitoring": bool(self._config.enabled and (self._config.auto_arm or self._armed)),
                    "zone_latched": self._zone_latched,
                    "material_id": self._material_id if self._armed else "",
                    "trigger_id": self._trigger_id if self._armed else "",
                }
            )
            durations = tuple(self._trigger_durations_ms)
        status["trigger_latency"] = {
            "p50_ms": None if not durations else float(np.percentile(durations, 50)),
            "p95_ms": None if not durations else float(np.percentile(durations, 95)),
            "p99_ms": None if not durations else float(np.percentile(durations, 99)),
        }
        return status
