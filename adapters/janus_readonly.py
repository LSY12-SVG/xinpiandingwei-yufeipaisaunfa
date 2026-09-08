"""Read-only Janus/Triton telemetry adapter.

This adapter subscribes to the Janus STOMP-over-WebSocket stream and exposes
axis feedback through the existing MotionControllerAdapter contract. It never
sends motion, homing, servo, reset, IO, or trigger commands.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Callable, Dict, Iterable
from urllib.parse import urlparse

from safevision_twin.devices.adapters import MotionControllerAdapter
from safevision_twin.devices.contracts import AxisMoveCommand, MotionCommand, PositionTriggerConfig


def _float_or_none(value: object) -> float | None:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _bool_value(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "on", "done", "homed"}


def _collect_data_fields(payload: object) -> Dict[str, object]:
    """Accept current Janus payloads and common list/key/value variants."""

    if isinstance(payload, (bytes, bytearray)):
        payload = payload.decode("utf-8", errors="replace")
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            return {}
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return {}

    fields: Dict[str, object] = {}
    if isinstance(payload, dict):
        key_name = payload.get("key") or payload.get("name") or payload.get("id")
        if isinstance(key_name, str) and key_name.startswith("data_") and "value" in payload:
            fields[key_name] = payload.get("value")
        for key, value in payload.items():
            if isinstance(key, str) and key.startswith("data_") and not isinstance(value, (dict, list)):
                fields[key] = value
            elif isinstance(value, (dict, list)):
                fields.update(_collect_data_fields(value))
            elif key in {"data", "payload", "body", "values"} and isinstance(value, str):
                fields.update(_collect_data_fields(value))
    elif isinstance(payload, list):
        for item in payload:
            fields.update(_collect_data_fields(item))
    return fields


def _stomp_bodies(message: str | bytes) -> Iterable[str]:
    if isinstance(message, bytes):
        message = message.decode("utf-8", errors="replace")
    for frame in message.split("\x00"):
        frame = frame.lstrip("\r\n")
        if not frame or frame.startswith("CONNECTED") or frame.startswith("RECEIPT"):
            continue
        if frame.startswith("ERROR"):
            raise RuntimeError(frame.replace("\r", " ").replace("\n", " ")[:500])
        if frame.startswith("MESSAGE"):
            separator = "\r\n\r\n" if "\r\n\r\n" in frame else "\n\n"
            parts = frame.split(separator, 1)
            if len(parts) == 2:
                yield parts[1]
        elif frame.startswith("{") or frame.startswith("["):
            yield frame


class JanusReadOnlyMotionAdapter(MotionControllerAdapter):
    """Passive telemetry client for an EasyAutoSystem/Triton Janus project."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        start_transport: bool = True,
    ) -> None:
        self._clock = clock
        self._start_transport = start_transport
        self._configuration: Dict[str, object] = {}
        self._axes: Dict[str, Dict[str, object]] = {}
        self._required_axes: list[str] = []
        self._required_fields: list[str] = []
        self._controller_export_required: list[str] = []
        self._observed_process_fields: list[str] = []
        self._state_field = ""
        self._state_values: Dict[str, Dict[str, str]] = {}
        self._fields: Dict[str, object] = {}
        self._last_sample_at: float | None = None
        self._last_message_timestamp = ""
        self._transport_connected = False
        self._running = False
        self._thread: threading.Thread | None = None
        self._socket = None
        self._last_error = ""
        self._lock = threading.RLock()
        self.ws_url = "ws://127.0.0.1/websocket"
        self.device_id = ""
        self.topic = ""
        self.stale_after_seconds = 1.0
        self.reconnect_seconds = 3.0

    def configure(self, configuration: Dict[str, object]) -> None:
        raw = configuration.get("janus_telemetry", {})
        raw = raw if isinstance(raw, dict) else {}
        self._configuration = dict(raw)
        self.device_id = os.getenv("SAFEVISION_JANUS_DEVICE_ID", str(raw.get("device_id", ""))).strip()
        self.ws_url = os.getenv("SAFEVISION_JANUS_WS_URL", str(raw.get("ws_url", self.ws_url))).strip()
        default_topic = str(raw.get("topic") or f"/websocket/deviceData/{self.device_id}")
        self.topic = os.getenv("SAFEVISION_JANUS_TOPIC", default_topic).strip()
        self.stale_after_seconds = max(
            0.2,
            float(os.getenv("SAFEVISION_JANUS_STALE_SECONDS", str(raw.get("stale_after_seconds", 1.0)))),
        )
        self.reconnect_seconds = max(
            0.2,
            float(os.getenv("SAFEVISION_JANUS_RECONNECT_SECONDS", str(raw.get("reconnect_seconds", 3.0)))),
        )
        axes = raw.get("axes", {})
        axes = axes if isinstance(axes, dict) else {}
        self._axes = {
            str(name).lower(): dict(spec)
            for name, spec in axes.items()
            if isinstance(spec, dict) and spec.get("enabled", True) is not False
        }
        configured_required = raw.get("required_axes", [])
        self._required_axes = [
            str(axis).lower()
            for axis in configured_required
            if str(axis).lower() in self._axes
        ]
        if not self._required_axes:
            self._required_axes = list(self._axes)
        configured_fields = raw.get("continuous_feedback_required", [])
        self._required_fields = [str(field) for field in configured_fields if str(field)]
        if not self._required_fields:
            self._required_fields = [
                str(self._axes[axis].get("position_field"))
                for axis in self._required_axes
                if self._axes[axis].get("position_field")
            ]
        export_fields = raw.get("controller_export_required", [])
        self._controller_export_required = [str(field) for field in export_fields if str(field)]
        process_fields = raw.get("observed_process_fields", [])
        self._observed_process_fields = [str(field) for field in process_fields if str(field)]
        state_mapping = raw.get("model_state_mapping", {})
        state_mapping = state_mapping if isinstance(state_mapping, dict) else {}
        self._state_field = os.getenv(
            "SAFEVISION_JANUS_STATE_FIELD",
            str(state_mapping.get("source_field", "")),
        ).strip()
        raw_state_values = state_mapping.get("values", {})
        environment_state_values = os.getenv("SAFEVISION_JANUS_STATE_MAP", "").strip()
        if environment_state_values:
            try:
                raw_state_values = json.loads(environment_state_values)
            except json.JSONDecodeError as error:
                raise ValueError("invalid_safevision_janus_state_map") from error
        raw_state_values = raw_state_values if isinstance(raw_state_values, dict) else {}
        self._state_values = {}
        for raw_value, mapping in raw_state_values.items():
            if isinstance(mapping, str):
                self._state_values[str(raw_value)] = {"model_pose": mapping, "process_stage": "UNKNOWN"}
            elif isinstance(mapping, dict):
                self._state_values[str(raw_value)] = {
                    "model_pose": str(mapping.get("model_pose", "")),
                    "process_stage": str(mapping.get("process_stage", "UNKNOWN")),
                    "label": str(mapping.get("label", "")),
                }
        if self._state_field and self._state_values and self._state_field not in self._required_fields:
            self._required_fields.append(self._state_field)

    def connect(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._last_error = ""
        if self._start_transport:
            self._thread = threading.Thread(target=self._transport_loop, name="janus-telemetry", daemon=True)
            self._thread.start()

    def disconnect(self) -> None:
        with self._lock:
            self._running = False
            socket = self._socket
            self._socket = None
            self._transport_connected = False
        if socket is not None:
            try:
                socket.close()
            except Exception:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None

    def ingest_payload(self, payload: object, received_at: float | None = None) -> int:
        """Merge one Janus payload. Exposed for replay tests and commissioning."""

        fields = _collect_data_fields(payload)
        if not fields:
            return 0
        timestamp = ""
        if isinstance(payload, dict):
            timestamp = str(payload.get("time") or payload.get("timestamp") or "")
        with self._lock:
            self._fields.update(fields)
            self._last_sample_at = self._clock() if received_at is None else float(received_at)
            self._last_message_timestamp = timestamp
            self._last_error = ""
        return len(fields)

    def status(self) -> Dict[str, object]:
        with self._lock:
            fields = dict(self._fields)
            last_sample_at = self._last_sample_at
            transport_connected = self._transport_connected
            last_error = self._last_error
            message_timestamp = self._last_message_timestamp

        age_ms = None if last_sample_at is None else max(0.0, (self._clock() - last_sample_at) * 1000.0)
        fresh = age_ms is not None and age_ms <= self.stale_after_seconds * 1000.0
        missing_fields = [field for field in self._required_fields if field not in fields]
        missing_export_fields = [
            field for field in self._controller_export_required if field not in fields
        ]
        complete = not missing_fields and last_sample_at is not None

        position: Dict[str, float] = {}
        velocity: Dict[str, float] = {}
        homed: Dict[str, bool] = {}
        status_words: Dict[str, float] = {}
        planned_pulses: Dict[str, float] = {}
        encoder_pulses: Dict[str, float] = {}
        following_error_pulses: Dict[str, float] = {}
        axis_labels: Dict[str, str] = {}
        for axis, spec in self._axes.items():
            axis_labels[axis] = str(spec.get("name", axis))
            for target, key_name in (
                (position, "position_field"),
                (velocity, "velocity_field"),
                (status_words, "status_field"),
                (planned_pulses, "planned_pulse_field"),
                (encoder_pulses, "encoder_pulse_field"),
                (following_error_pulses, "following_error_pulse_field"),
            ):
                field = str(spec.get(key_name, ""))
                value = _float_or_none(fields.get(field))
                if field and value is not None:
                    target[axis] = value
            homed_field = str(spec.get("homed_field", ""))
            if homed_field and homed_field in fields:
                homed[axis.upper()] = _bool_value(fields[homed_field])

        raw_state = fields.get(self._state_field) if self._state_field else None
        state_key = str(raw_state)
        if isinstance(raw_state, float) and raw_state.is_integer():
            state_key = str(int(raw_state))
        resolved_state = self._state_values.get(state_key, {})
        process_stage = str(resolved_state.get("process_stage", "UNKNOWN"))
        model_pose = str(resolved_state.get("model_pose", ""))

        if not transport_connected:
            motion_status = "DISCONNECTED"
        elif last_sample_at is None:
            motion_status = "AWAITING_DATA"
        elif not fresh:
            motion_status = "STALE"
        elif not complete:
            motion_status = "INCOMPLETE"
        elif any(abs(value) > 1e-6 for value in velocity.values()):
            motion_status = "MOVING"
        else:
            motion_status = "READY"

        return {
            "connected": transport_connected,
            "status": motion_status,
            "process_stage": process_stage,
            "model_pose": model_pose or None,
            "position": position,
            "command_position": {},
            "velocity": velocity,
            "following_error": {},
            "in_position": {axis.upper(): False for axis in self._axes},
            "homed": homed,
            "servo_on": {},
            "alarms": {},
            "gantry_error_mm": 0.0,
            "read_only": True,
            "telemetry_source": "janus_readonly",
            "telemetry_fresh": fresh,
            "telemetry_complete": complete,
            "data_age_ms": age_ms,
            "missing_fields": missing_fields,
            "missing_controller_export_fields": missing_export_fields,
            "observed_fields": sorted(fields),
            "device_id": self.device_id,
            "topic": self.topic,
            "axis_order": list(self._axes),
            "telemetry_metadata": {
                "axis_labels": axis_labels,
                "status_words": status_words,
                "planned_pulses": planned_pulses,
                "encoder_pulses": encoder_pulses,
                "following_error_pulses": following_error_pulses,
                "last_message_timestamp": message_timestamp,
                "last_error": last_error,
                "controller_export_required": list(self._controller_export_required),
                "missing_controller_export_fields": missing_export_fields,
                "process_values": {
                    field: fields[field]
                    for field in self._observed_process_fields
                    if field in fields
                },
                "required_feedback_period_ms": round(self.stale_after_seconds * 500.0),
                "process_node": {
                    "source_field": self._state_field,
                    "raw_value": raw_state,
                    "key": state_key if raw_state is not None else "",
                    "label": resolved_state.get("label", ""),
                    "model_pose": model_pose or None,
                    "process_stage": process_stage,
                    "mapped": bool(resolved_state),
                },
            },
        }

    @staticmethod
    def _read_only_error() -> RuntimeError:
        return RuntimeError("janus_adapter_is_read_only")

    def execute_relative(self, command: MotionCommand) -> Dict[str, object]:
        raise self._read_only_error()

    def stop(self) -> None:
        raise self._read_only_error()

    def servo_on(self, axis: str) -> None:
        raise self._read_only_error()

    def servo_off(self, axis: str) -> None:
        raise self._read_only_error()

    def clear_alarm(self, axis: str | None = None) -> None:
        raise self._read_only_error()

    def home(self, axis: str) -> None:
        raise self._read_only_error()

    def move(self, command: AxisMoveCommand) -> Dict[str, object]:
        raise self._read_only_error()

    def configure_position_trigger(self, config: PositionTriggerConfig) -> Dict[str, object]:
        raise self._read_only_error()

    def _transport_loop(self) -> None:
        while True:
            with self._lock:
                if not self._running:
                    return
            try:
                self._run_transport_session()
            except Exception as error:
                with self._lock:
                    self._last_error = str(error)
                    self._transport_connected = False
                    self._socket = None
            deadline = self._clock() + self.reconnect_seconds
            while self._clock() < deadline:
                with self._lock:
                    if not self._running:
                        return
                time.sleep(min(0.2, max(0.01, deadline - self._clock())))

    def _run_transport_session(self) -> None:
        try:
            import websocket
        except ImportError as error:
            raise RuntimeError("websocket_client_not_installed") from error

        parsed = urlparse(self.ws_url)
        host = parsed.hostname or "localhost"
        socket = websocket.create_connection(
            self.ws_url,
            timeout=5,
            subprotocols=["v12.stomp", "v11.stomp", "v10.stomp"],
        )
        with self._lock:
            if not self._running:
                socket.close()
                return
            self._socket = socket
        socket.send(
            "CONNECT\n"
            "accept-version:1.2,1.1,1.0\n"
            f"host:{host}\n"
            "heart-beat:10000,10000\n\n\x00"
        )
        connected = False
        deadline = self._clock() + 5.0
        while self._clock() < deadline:
            response = socket.recv()
            if isinstance(response, bytes):
                response = response.decode("utf-8", errors="replace")
            if str(response).lstrip().startswith("CONNECTED"):
                connected = True
                break
            if str(response).lstrip().startswith("ERROR"):
                raise RuntimeError(str(response)[:500])
        if not connected:
            raise RuntimeError("janus_stomp_connect_timeout")

        socket.send(
            "SUBSCRIBE\n"
            "id:safevision-telemetry-0\n"
            f"destination:{self.topic}\n"
            "ack:auto\n\n\x00"
        )
        socket.settimeout(1.0)
        with self._lock:
            self._transport_connected = True
            self._last_error = ""

        while True:
            with self._lock:
                if not self._running:
                    return
            try:
                message = socket.recv()
            except websocket.WebSocketTimeoutException:
                socket.send("\n")
                continue
            if not message:
                raise RuntimeError("janus_websocket_closed")
            for body in _stomp_bodies(message):
                self.ingest_payload(body)
