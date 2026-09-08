from __future__ import annotations

import json
import os
import queue
import time
import uuid
from collections import deque
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Callable, Dict

import cv2
import numpy as np

from .devices.camera import CameraAdapter


FrameProcessor = Callable[[np.ndarray, Dict[str, object]], Dict[str, object]]


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _atomic_write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _jpeg(image: np.ndarray, quality: int) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("camera_jpeg_encode_failed")
    return encoded.tobytes()


class CameraStreamService:
    """Latest-frame camera pipeline with acquisition and processing workers."""

    def __init__(
        self,
        camera: CameraAdapter,
        processor: FrameProcessor,
        output_dir: str | Path,
        camera_settings: Dict[str, object] | None = None,
        capture_fps_limit: float = 10.0,
        reconnect_seconds: float = 3.0,
        archive_ng: bool = True,
        ng_archive_interval_s: float = 5.0,
        capture_context_ttl_s: float = 2.0,
    ) -> None:
        self.camera = camera
        self.processor = processor
        self.output_dir = Path(output_dir)
        self.camera_settings = dict(camera_settings or {})
        self.capture_fps_limit = max(0.5, float(capture_fps_limit))
        self.reconnect_seconds = max(0.2, float(reconnect_seconds))
        self.archive_ng = bool(archive_ng)
        self.ng_archive_interval_s = max(0.5, float(ng_archive_interval_s))
        self.capture_context_ttl_s = max(0.2, float(capture_context_ttl_s))
        self.stream_session_id = uuid.uuid4().hex
        self._stop = Event()
        self._lock = Lock()
        self._frames: queue.Queue[tuple[np.ndarray, Dict[str, object]]] = queue.Queue(maxsize=1)
        self._capture_thread: Thread | None = None
        self._processing_thread: Thread | None = None
        self._raw_jpeg: bytes | None = None
        self._result_jpeg: bytes | None = None
        self._twin_state: Dict[str, object] | None = None
        self._camera_status: Dict[str, object] = {}
        self._capture_times: deque[float] = deque(maxlen=60)
        self._processing_times: deque[float] = deque(maxlen=60)
        self._processing_durations_ms: deque[float] = deque(maxlen=240)
        self._end_to_end_durations_ms: deque[float] = deque(maxlen=240)
        self._capture_contexts: deque[Dict[str, object]] = deque(maxlen=128)
        self._recent_trigger_ids: deque[str] = deque(maxlen=512)
        self._last_ng_archive_at = 0.0
        self._last_ng_archive_key = ""
        self._status: Dict[str, object] = {
            "enabled": True,
            "running": False,
            "connected": False,
            "status": "STOPPED",
            "frame_sequence": 0,
            "result_sequence": 0,
            "frames_captured": 0,
            "frames_processed": 0,
            "dropped_frames": 0,
            "capture_fps": 0.0,
            "processing_fps": 0.0,
            "processing_time_ms": None,
            "last_capture_at": None,
            "last_result_at": None,
            "last_error": "",
            "stream_session_id": self.stream_session_id,
            "ng_archived": 0,
            "pending_capture_contexts": 0,
            "expired_capture_contexts": 0,
            "rejected_capture_contexts": 0,
            "software_triggers_issued": 0,
            "software_triggers_failed": 0,
            "last_software_trigger": None,
        }

    def start(self) -> None:
        with self._lock:
            if self._status["running"]:
                return
            self._stop.clear()
            self._status.update({"running": True, "status": "STARTING", "last_error": ""})
        self._capture_thread = Thread(target=self._capture_loop, name="camera-acquisition", daemon=True)
        self._processing_thread = Thread(target=self._processing_loop, name="camera-processing", daemon=True)
        self._processing_thread.start()
        self._capture_thread.start()

    def stop(self) -> None:
        self._stop.set()
        for thread in (self._capture_thread, self._processing_thread):
            if thread and thread.is_alive():
                thread.join(timeout=3.0)
        with self._lock:
            self._status.update({"running": False, "connected": False, "status": "STOPPED"})

    @staticmethod
    def _rate(samples: deque[float]) -> float:
        if len(samples) < 2:
            return 0.0
        duration = samples[-1] - samples[0]
        return 0.0 if duration <= 0 else (len(samples) - 1) / duration

    def _replace_pending_frame(self, item: tuple[np.ndarray, Dict[str, object]]) -> None:
        try:
            self._frames.put_nowait(item)
            return
        except queue.Full:
            pass
        try:
            self._frames.get_nowait()
        except queue.Empty:
            pass
        with self._lock:
            self._status["dropped_frames"] = int(self._status["dropped_frames"]) + 1
        self._frames.put_nowait(item)

    def set_capture_context(
        self,
        trigger_id: str,
        material_id: str,
        controller_position: Dict[str, object] | None = None,
        association_source: str = "EXTERNAL_CONTEXT",
        context_metadata: Dict[str, object] | None = None,
    ) -> Dict[str, object]:
        trigger_id = str(trigger_id).strip()
        material_id = str(material_id).strip()
        if not trigger_id or not material_id or material_id == "UNASSIGNED":
            raise ValueError("capture_context_identity_required")
        now = time.time()
        with self._lock:
            pending_ids = {str(item.get("trigger_id")) for item in self._capture_contexts}
            if trigger_id in pending_ids or trigger_id in self._recent_trigger_ids:
                self._status["rejected_capture_contexts"] = int(self._status["rejected_capture_contexts"]) + 1
                raise ValueError("duplicate_trigger_id")
            context = {
                "trigger_id": trigger_id,
                "material_id": material_id,
                "controller_position": dict(controller_position or {}),
                "armed_at": now,
                "expires_at": now + self.capture_context_ttl_s,
                "expected_sequence": int(self._status["frame_sequence"]) + 1,
                "association_source": str(association_source).strip().upper(),
                "context_metadata": dict(context_metadata or {}),
            }
            self._capture_contexts.append(context)
            self._status["pending_capture_contexts"] = len(self._capture_contexts)
            return dict(context)

    def cancel_capture_context(self, trigger_id: str) -> bool:
        trigger_id = str(trigger_id).strip()
        with self._lock:
            for index, context in enumerate(self._capture_contexts):
                if str(context.get("trigger_id")) == trigger_id:
                    del self._capture_contexts[index]
                    self._status["pending_capture_contexts"] = len(self._capture_contexts)
                    return True
        return False

    def issue_software_trigger(
        self,
        trigger_id: str,
        material_id: str,
        controller_position: Dict[str, object],
        trigger_metadata: Dict[str, object] | None = None,
    ) -> Dict[str, object]:
        with self._lock:
            if not bool(self._status.get("running")):
                raise RuntimeError("camera_stream_not_running")
            if not bool(self._status.get("connected")):
                raise RuntimeError("camera_stream_not_connected")
            if self._capture_contexts:
                raise RuntimeError("camera_capture_context_pending")
            camera_mode = str(
                self._camera_status.get("mode") or self._camera_status.get("camera_mode") or ""
            ).upper()
        if camera_mode not in {"SOFTWARE", "SOFTWARE_TRIGGER"}:
            raise RuntimeError(f"camera_not_in_software_trigger_mode:{camera_mode or 'UNKNOWN'}")
        context = self.set_capture_context(
            trigger_id,
            material_id,
            controller_position,
            association_source="LOCAL_SOFTWARE_TRIGGER",
            context_metadata=trigger_metadata,
        )
        requested_at = time.time()
        try:
            self.camera.trigger()
        except Exception:
            self.cancel_capture_context(trigger_id)
            with self._lock:
                self._status["software_triggers_failed"] = int(self._status["software_triggers_failed"]) + 1
            raise
        trigger_record = {
            "trigger_id": trigger_id,
            "material_id": material_id,
            "requested_at": requested_at,
            "controller_position": dict(controller_position),
            "metadata": dict(trigger_metadata or {}),
        }
        with self._lock:
            self._status["software_triggers_issued"] = int(self._status["software_triggers_issued"]) + 1
            self._status["last_software_trigger"] = trigger_record
            self._status["status"] = "TRIGGER_ISSUED"
        return {"status": "TRIGGER_ISSUED", "capture_context": context, **trigger_record}

    def _consume_capture_context_locked(
        self,
        metadata: Dict[str, object],
        captured_at: float,
        sequence: int,
    ) -> Dict[str, object] | None:
        while self._capture_contexts and captured_at > float(self._capture_contexts[0]["expires_at"]):
            self._capture_contexts.popleft()
            self._status["expired_capture_contexts"] = int(self._status["expired_capture_contexts"]) + 1
        reported_trigger = str(metadata.get("trigger_id", "")).strip()
        context = None
        if reported_trigger:
            for index, candidate in enumerate(self._capture_contexts):
                if str(candidate.get("trigger_id")) == reported_trigger:
                    context = candidate
                    del self._capture_contexts[index]
                    break
            if context is None:
                self._status["rejected_capture_contexts"] = int(self._status["rejected_capture_contexts"]) + 1
        elif self._capture_contexts:
            context = self._capture_contexts.popleft()
        self._status["pending_capture_contexts"] = len(self._capture_contexts)
        if context is None:
            return None
        if sequence < int(context["expected_sequence"]) or captured_at < float(context["armed_at"]):
            self._status["rejected_capture_contexts"] = int(self._status["rejected_capture_contexts"]) + 1
            return None
        self._recent_trigger_ids.append(str(context["trigger_id"]))
        return context

    @staticmethod
    def _percentile(samples: deque[float], percentile: float) -> float | None:
        if not samples:
            return None
        return float(np.percentile(np.asarray(samples, dtype=np.float64), percentile))

    def _is_expected_trigger_wait_timeout(self, error: Exception) -> bool:
        with self._lock:
            mode = str(self._camera_status.get("mode") or self._camera_status.get("camera_mode") or "").upper()
        return mode in {"SOFTWARE", "SOFTWARE_TRIGGER", "LINE0", "HARDWARE_TRIGGER", "TRIGGER"} and (
            "mvs_get_image_buffer_failed:0x80000007" in str(error).lower()
            or isinstance(error, TimeoutError)
        )

    def _archive_ng_result(
        self,
        frame: np.ndarray,
        result_jpeg: bytes,
        twin_state: Dict[str, object],
        metadata: Dict[str, object],
    ) -> None:
        if not self.archive_ng:
            return
        decision = twin_state.get("decision", {})
        decision = decision if isinstance(decision, dict) else {}
        level = str(decision.get("level", "UNKNOWN"))
        if level == "OK":
            return
        archive_key = f"{level}:{decision.get('action')}:{decision.get('reason')}"
        now = time.monotonic()
        if archive_key == self._last_ng_archive_key and now - self._last_ng_archive_at < self.ng_archive_interval_s:
            return
        capture_id = str(metadata.get("capture_id", "capture")).replace(":", "-")
        day = time.strftime("%Y%m%d")
        folder = self.output_dir / "ng" / day / capture_id
        raw_jpeg = _jpeg(frame, 94)
        _atomic_write_bytes(folder / "raw.jpg", raw_jpeg)
        _atomic_write_bytes(folder / "result.jpg", result_jpeg)
        _atomic_write_json(folder / "twin_state.json", twin_state)
        self._last_ng_archive_key = archive_key
        self._last_ng_archive_at = now
        with self._lock:
            self._status["ng_archived"] = int(self._status["ng_archived"]) + 1

    def _capture_loop(self) -> None:
        interval = 1.0 / self.capture_fps_limit
        try:
            while not self._stop.is_set():
                try:
                    self.camera.connect()
                    self.camera.configure(self.camera_settings)
                    with self._lock:
                        self._camera_status = dict(self.camera.status())
                        camera_mode = str(
                            self._camera_status.get("mode") or self._camera_status.get("camera_mode") or ""
                        ).upper()
                        waiting = camera_mode in {
                            "SOFTWARE",
                            "SOFTWARE_TRIGGER",
                            "LINE0",
                            "HARDWARE_TRIGGER",
                            "TRIGGER",
                        }
                        self._status.update(
                            {
                                "connected": True,
                                "status": "WAITING_FOR_TRIGGER" if waiting else "STREAMING",
                                "last_error": "",
                            }
                        )
                    while not self._stop.is_set():
                        started = time.monotonic()
                        try:
                            frame, metadata = self.camera.grab_frame(timeout_ms=1500)
                        except Exception as error:
                            if self._is_expected_trigger_wait_timeout(error):
                                with self._lock:
                                    self._status.update(
                                        {
                                            "connected": True,
                                            "status": "WAITING_FOR_TRIGGER",
                                            "last_error": "",
                                        }
                                    )
                                continue
                            raise
                        captured_at = time.time()
                        raw_jpeg = _jpeg(frame, 90)
                        with self._lock:
                            sequence = int(self._status["frame_sequence"]) + 1
                            metadata = dict(metadata)
                            context = self._consume_capture_context_locked(metadata, captured_at, sequence)
                            capture_id = f"{self.stream_session_id}:{sequence:08d}"
                            camera_mode = str(self._camera_status.get("mode") or self._camera_status.get("camera_mode") or "").upper()
                            association_source = str(context.get("association_source", "")) if context else ""
                            association_status = (
                                "VERIFIED"
                                if context and camera_mode in {"LINE0", "HARDWARE_TRIGGER", "TRIGGER"}
                                else "VERIFIED_SOFTWARE_TRIGGER"
                                if context
                                and camera_mode in {"SOFTWARE", "SOFTWARE_TRIGGER"}
                                and association_source == "LOCAL_SOFTWARE_TRIGGER"
                                else "ORDERED_UNVERIFIED" if context else "UNASSIGNED"
                            )
                            context_metadata = context.get("context_metadata", {}) if context else {}
                            context_metadata = context_metadata if isinstance(context_metadata, dict) else {}
                            metadata.update(
                                {
                                    "sequence": sequence,
                                    "capture_id": capture_id,
                                    "trigger_id": context.get("trigger_id") if context else f"continuous:{sequence:08d}",
                                    "material_id": context.get("material_id") if context else "UNASSIGNED",
                                    "controller_position": context.get("controller_position", {}) if context else {},
                                    "association_status": association_status,
                                    "context_armed_at": context.get("armed_at") if context else None,
                                    "context_age_ms": (captured_at - float(context["armed_at"])) * 1000.0 if context else None,
                                    "expected_sequence": context.get("expected_sequence") if context else None,
                                    "association_source": association_source or None,
                                    "telemetry_sample_at": context_metadata.get("telemetry_timestamp"),
                                    "trigger_observed_at": context_metadata.get("observed_at"),
                                    "trigger_axis": context_metadata.get("axis"),
                                    "trigger_target_position": context_metadata.get("target_position"),
                                    "trigger_position_error": context_metadata.get("position_error"),
                                    "captured_at": captured_at,
                                    "captured_at_ns": time.time_ns(),
                                }
                            )
                            self._raw_jpeg = raw_jpeg
                            self._capture_times.append(time.monotonic())
                            self._status.update(
                                {
                                    "frame_sequence": sequence,
                                    "frames_captured": int(self._status["frames_captured"]) + 1,
                                    "capture_fps": self._rate(self._capture_times),
                                    "last_capture_at": captured_at,
                                }
                            )
                        _atomic_write_bytes(self.output_dir / "latest.jpg", raw_jpeg)
                        self._replace_pending_frame((frame, metadata))
                        remaining = interval - (time.monotonic() - started)
                        if remaining > 0:
                            self._stop.wait(remaining)
                except Exception as error:
                    with self._lock:
                        self._status.update(
                            {
                                "connected": False,
                                "status": "RECONNECTING",
                                "last_error": str(error),
                            }
                        )
                    try:
                        self.camera.disconnect()
                    except Exception:
                        pass
                    self._stop.wait(self.reconnect_seconds)
        finally:
            try:
                self.camera.disconnect()
            except Exception:
                pass

    def _processing_loop(self) -> None:
        while not self._stop.is_set():
            try:
                frame, metadata = self._frames.get(timeout=0.25)
            except queue.Empty:
                continue
            started = time.perf_counter()
            try:
                result = self.processor(frame, metadata)
                result_jpeg = result.get("result_jpeg")
                result_image = result.get("result_image")
                if not isinstance(result_jpeg, (bytes, bytearray)):
                    if not isinstance(result_image, np.ndarray):
                        raise RuntimeError("camera_processor_result_image_missing")
                    result_jpeg = _jpeg(result_image, 88)
                twin_state = result.get("twin_state")
                if not isinstance(twin_state, dict):
                    raise RuntimeError("camera_processor_twin_state_missing")
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                now = time.time()
                twin_state["latency_ms"] = elapsed_ms
                end_to_end_ms = max(0.0, (now - float(metadata.get("captured_at", now))) * 1000.0)
                performance = twin_state.setdefault("performance", {})
                if isinstance(performance, dict):
                    performance.update({"processing_time_ms": elapsed_ms, "end_to_end_latency_ms": end_to_end_ms})
                trace = twin_state.setdefault("trace", {})
                if isinstance(trace, dict):
                    trace.update(
                        {
                            "stream_session_id": self.stream_session_id,
                            "capture_id": metadata.get("capture_id"),
                            "trigger_id": metadata.get("trigger_id"),
                            "material_id": metadata.get("material_id"),
                            "camera_frame_id": metadata.get("frame_id"),
                            "controller_position_at_capture": metadata.get("controller_position", {}),
                            "association_status": metadata.get("association_status", "UNASSIGNED"),
                            "context_armed_at": metadata.get("context_armed_at"),
                            "context_age_ms": metadata.get("context_age_ms"),
                            "expected_sequence": metadata.get("expected_sequence"),
                            "association_source": metadata.get("association_source"),
                            "telemetry_sample_at": metadata.get("telemetry_sample_at"),
                            "trigger_observed_at": metadata.get("trigger_observed_at"),
                            "trigger_axis": metadata.get("trigger_axis"),
                            "trigger_target_position": metadata.get("trigger_target_position"),
                            "trigger_position_error": metadata.get("trigger_position_error"),
                        }
                    )
                with self._lock:
                    camera_mode = str(
                        self._camera_status.get("mode") or self._camera_status.get("camera_mode") or ""
                    ).upper()
                    next_status = (
                        "WAITING_FOR_TRIGGER"
                        if camera_mode in {
                            "SOFTWARE",
                            "SOFTWARE_TRIGGER",
                            "LINE0",
                            "HARDWARE_TRIGGER",
                            "TRIGGER",
                        }
                        else "STREAMING"
                    )
                    self._result_jpeg = bytes(result_jpeg)
                    self._twin_state = dict(twin_state)
                    self._processing_times.append(time.monotonic())
                    self._processing_durations_ms.append(elapsed_ms)
                    self._end_to_end_durations_ms.append(end_to_end_ms)
                    self._status.update(
                        {
                            "status": next_status,
                            "result_sequence": int(metadata.get("sequence", 0)),
                            "frames_processed": int(self._status["frames_processed"]) + 1,
                            "processing_fps": self._rate(self._processing_times),
                            "processing_time_ms": elapsed_ms,
                            "last_result_at": now,
                            "last_error": "",
                        }
                    )
                _atomic_write_bytes(self.output_dir / "result.jpg", bytes(result_jpeg))
                _atomic_write_json(self.output_dir / "twin_state.json", twin_state)
                self._archive_ng_result(frame, bytes(result_jpeg), twin_state, metadata)
            except Exception as error:
                with self._lock:
                    self._status.update({"status": "PROCESSING_ERROR", "last_error": str(error)})

    def status(self) -> Dict[str, object]:
        with self._lock:
            status = dict(self._status)
            camera = dict(self._camera_status)
            processing_durations = deque(self._processing_durations_ms)
            end_to_end_durations = deque(self._end_to_end_durations_ms)
        now = time.time()
        last_capture = status.get("last_capture_at")
        last_result = status.get("last_result_at")
        status["last_capture_age_ms"] = None if last_capture is None else max(0.0, (now - float(last_capture)) * 1000.0)
        status["last_result_age_ms"] = None if last_result is None else max(0.0, (now - float(last_result)) * 1000.0)
        waiting_for_trigger = status.get("status") in {"WAITING_FOR_TRIGGER", "TRIGGER_ISSUED"}
        status["stale"] = bool(
            status.get("running")
            and not waiting_for_trigger
            and (status["last_capture_age_ms"] is None or status["last_capture_age_ms"] > max(2000.0, 3000.0 / self.capture_fps_limit))
        )
        status["latency"] = {
            "processing_p50_ms": self._percentile(processing_durations, 50),
            "processing_p95_ms": self._percentile(processing_durations, 95),
            "processing_p99_ms": self._percentile(processing_durations, 99),
            "end_to_end_p50_ms": self._percentile(end_to_end_durations, 50),
            "end_to_end_p95_ms": self._percentile(end_to_end_durations, 95),
            "end_to_end_p99_ms": self._percentile(end_to_end_durations, 99),
        }
        device = camera.get("device", {}) if isinstance(camera.get("device"), dict) else {}
        status.update(
            {
                "model": device.get("model") or camera.get("model"),
                "serial_number": device.get("serial_number"),
                "ip_address": device.get("ip_address"),
                "camera_mode": camera.get("mode"),
            }
        )
        return status

    def raw_jpeg(self) -> tuple[bytes | None, int]:
        with self._lock:
            return self._raw_jpeg, int(self._status["frame_sequence"])

    def result_jpeg(self) -> tuple[bytes | None, int]:
        with self._lock:
            return self._result_jpeg, int(self._status["result_sequence"])

    def latest_twin_state(self) -> Dict[str, object] | None:
        with self._lock:
            return None if self._twin_state is None else dict(self._twin_state)
