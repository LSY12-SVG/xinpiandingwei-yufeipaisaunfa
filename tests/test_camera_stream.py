import time
from threading import Event

import numpy as np
import pytest

from safevision_twin.camera_stream import CameraStreamService
from safevision_twin.devices.camera import CameraAdapter


class FakeCamera(CameraAdapter):
    def __init__(self):
        self.connected = False
        self.frame_id = 0

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def configure(self, settings):
        return None

    def trigger(self):
        return None

    def grab_frame(self, timeout_ms=1000):
        if not self.connected:
            raise RuntimeError("not_connected")
        self.frame_id += 1
        image = np.full((24, 32, 3), self.frame_id % 255, dtype=np.uint8)
        return image, {"frame_id": self.frame_id}

    def status(self):
        return {
            "connected": self.connected,
            "status": "READY",
            "mode": "CONTINUOUS",
            "device": {
                "model": "MV-CS050-90GC",
                "serial_number": "TEST001",
                "ip_address": "192.168.1.20",
            },
        }


class FakeSoftwareTriggerCamera(FakeCamera):
    def __init__(self):
        super().__init__()
        self.trigger_event = Event()
        self.trigger_count = 0

    def trigger(self):
        if not self.connected:
            raise RuntimeError("not_connected")
        self.trigger_count += 1
        self.trigger_event.set()

    def grab_frame(self, timeout_ms=1000):
        if not self.connected:
            raise RuntimeError("not_connected")
        if not self.trigger_event.wait(0.05):
            raise RuntimeError("mvs_get_image_buffer_failed:0x80000007")
        self.trigger_event.clear()
        return super().grab_frame(timeout_ms)

    def status(self):
        status = super().status()
        status["mode"] = "SOFTWARE_TRIGGER"
        return status


def test_camera_stream_keeps_latest_frame_and_updates_twin_state(tmp_path):
    def process(frame, metadata):
        return {
            "result_image": frame,
            "twin_state": {
                "frame_id": f"camera:{metadata['sequence']}",
                "timestamp": "test",
                "process_stage": "DECISION",
                "pose": {},
                "quality": {},
                "decision": {},
                "device": {},
                "fsm": {},
                "events": [],
            },
        }

    service = CameraStreamService(FakeCamera(), process, tmp_path, capture_fps_limit=20)
    service.set_capture_context("trigger-001", "material-001", {"x": 12.5, "y": 3.0})
    service.start()
    deadline = time.time() + 2.0
    while time.time() < deadline and service.status()["frames_processed"] < 2:
        time.sleep(0.02)
    service.stop()

    status = service.status()
    raw, raw_sequence = service.raw_jpeg()
    result, result_sequence = service.result_jpeg()
    state = service.latest_twin_state()

    assert status["frames_captured"] >= 2
    assert status["frames_processed"] >= 2
    assert status["serial_number"] == "TEST001"
    assert raw and result
    assert raw_sequence >= result_sequence >= 1
    assert state["frame_id"] == f"camera:{result_sequence}"
    assert state["trace"]["stream_session_id"] == status["stream_session_id"]
    assert state["trace"]["capture_id"]
    assert status["latency"]["processing_p95_ms"] is not None
    assert (tmp_path / "latest.jpg").exists()
    assert (tmp_path / "result.jpg").exists()
    assert (tmp_path / "twin_state.json").exists()


def test_camera_stream_archives_non_ok_results(tmp_path):
    def process(frame, metadata):
        return {
            "result_image": frame,
            "twin_state": {
                "frame_id": f"camera:{metadata['sequence']}",
                "timestamp": "test",
                "process_stage": "DECISION",
                "pose": {},
                "quality": {},
                "decision": {"level": "ALARM", "action": "alarm_no_compensation", "reason": "dark"},
                "device": {},
                "fsm": {},
                "events": [],
            },
        }

    service = CameraStreamService(FakeCamera(), process, tmp_path, capture_fps_limit=10, ng_archive_interval_s=30)
    service.start()
    deadline = time.time() + 2.0
    while time.time() < deadline and service.status()["ng_archived"] < 1:
        time.sleep(0.02)
    service.stop()

    assert service.status()["ng_archived"] == 1
    assert list((tmp_path / "ng").rglob("raw.jpg"))
    assert list((tmp_path / "ng").rglob("result.jpg"))
    assert list((tmp_path / "ng").rglob("twin_state.json"))


def test_trigger_context_is_unique_and_hardware_frame_is_verified(tmp_path):
    camera = FakeCamera()

    def hardware_status():
        status = FakeCamera.status(camera)
        status["mode"] = "LINE0"
        return status

    camera.status = hardware_status

    def process(frame, metadata):
        return {
            "result_image": frame,
            "twin_state": {"frame_id": metadata["sequence"], "decision": {"level": "OK"}},
        }

    service = CameraStreamService(camera, process, tmp_path, capture_fps_limit=5)
    context = service.set_capture_context("trigger-001", "material-001", {"x": 10.0})
    assert context["expected_sequence"] == 1
    with pytest.raises(ValueError, match="duplicate_trigger_id"):
        service.set_capture_context("trigger-001", "material-002", {})
    service.start()
    deadline = time.time() + 2.0
    while time.time() < deadline and service.status()["frames_processed"] < 1:
        time.sleep(0.02)
    service.stop()

    trace = service.latest_twin_state()["trace"]
    assert trace["trigger_id"] == "trigger-001"
    assert trace["material_id"] == "material-001"
    assert trace["association_status"] == "VERIFIED"


def test_expired_trigger_context_is_not_bound_to_a_later_frame(tmp_path):
    def process(frame, metadata):
        return {"result_image": frame, "twin_state": {"frame_id": metadata["sequence"], "decision": {"level": "OK"}}}

    service = CameraStreamService(FakeCamera(), process, tmp_path, capture_fps_limit=5, capture_context_ttl_s=0.2)
    service.set_capture_context("trigger-expired", "material-old", {})
    time.sleep(0.25)
    service.start()
    deadline = time.time() + 2.0
    while time.time() < deadline and service.status()["frames_processed"] < 1:
        time.sleep(0.02)
    service.stop()

    trace = service.latest_twin_state()["trace"]
    assert trace["material_id"] == "UNASSIGNED"
    assert trace["association_status"] == "UNASSIGNED"
    assert service.status()["expired_capture_contexts"] == 1


def test_local_software_trigger_is_concurrently_captured_and_verified(tmp_path):
    camera = FakeSoftwareTriggerCamera()

    def process(frame, metadata):
        return {
            "result_image": frame,
            "twin_state": {"frame_id": metadata["sequence"], "decision": {"level": "OK"}},
        }

    service = CameraStreamService(camera, process, tmp_path, capture_fps_limit=20)
    service.start()
    deadline = time.time() + 1.0
    while time.time() < deadline and not service.status()["connected"]:
        time.sleep(0.01)

    response = service.issue_software_trigger(
        "local-trigger-001",
        "chip-001",
        {"conveyor": 125.01},
        {"axis": "conveyor", "target_position": 125.0, "position_error": 0.01},
    )
    deadline = time.time() + 2.0
    while time.time() < deadline and service.status()["frames_processed"] < 1:
        time.sleep(0.01)
    service.stop()

    trace = service.latest_twin_state()["trace"]
    assert response["status"] == "TRIGGER_ISSUED"
    assert camera.trigger_count == 1
    assert trace["trigger_id"] == "local-trigger-001"
    assert trace["material_id"] == "chip-001"
    assert trace["association_status"] == "VERIFIED_SOFTWARE_TRIGGER"
    assert trace["association_source"] == "LOCAL_SOFTWARE_TRIGGER"
    assert trace["trigger_axis"] == "conveyor"
    assert service.status()["software_triggers_issued"] == 1
