from __future__ import annotations

from pathlib import Path

import pytest

from adapters.janus_readonly import JanusReadOnlyMotionAdapter, _collect_data_fields, _stomp_bodies
from safevision_twin.devices.adapters import DisabledPlcIo
from safevision_twin.devices.configuration import load_device_configuration
from safevision_twin.devices.contracts import MotionCommand
from safevision_twin.devices.runtime import DeviceRuntime


def _configuration():
    return {
        "janus_telemetry": {
            "device_id": "5088-7D42-7906-A8E0",
            "ws_url": "ws://127.0.0.1/websocket",
            "topic": "/websocket/deviceData/5088-7D42-7906-A8E0",
            "stale_after_seconds": 1.0,
            "required_axes": ["feed", "conveyor", "sort"],
            "continuous_feedback_required": ["data_10401", "data_10402", "data_10403"],
            "axes": {
                "feed": {
                    "name": "推料轴",
                    "position_field": "data_10401",
                    "velocity_field": "data_10501",
                    "planned_pulse_field": "data_10101",
                    "encoder_pulse_field": "data_10201",
                },
                "conveyor": {
                    "name": "流水线轴",
                    "position_field": "data_10402",
                    "velocity_field": "data_10502",
                    "planned_pulse_field": "data_10102",
                    "encoder_pulse_field": "data_10202",
                },
                "sort": {
                    "name": "分料轴",
                    "position_field": "data_10403",
                    "velocity_field": "data_10503",
                    "planned_pulse_field": "data_10103",
                    "encoder_pulse_field": "data_10203",
                },
            },
        }
    }


def test_collects_current_and_list_payload_variants():
    payload = {
        "time": "2026-07-23T10:00:00",
        "data": {
            "data_10401": 12.5,
            "items": [
                {"key": "data_10402", "value": "43.081"},
                {"name": "data_10403", "value": -2},
            ],
        },
    }
    assert _collect_data_fields(payload) == {
        "data_10401": 12.5,
        "data_10402": "43.081",
        "data_10403": -2,
    }


def test_stomp_message_body_is_extracted():
    frame = 'MESSAGE\nsubscription:0\ndestination:/topic\n\n{"data":{"data_10401":1}}\x00'
    assert list(_stomp_bodies(frame)) == ['{"data":{"data_10401":1}}']


def test_axis_feedback_is_complete_then_becomes_stale():
    now = [100.0]
    adapter = JanusReadOnlyMotionAdapter(clock=lambda: now[0], start_transport=False)
    adapter.configure(_configuration())
    adapter.connect()
    adapter.ingest_payload(
        {
            "time": "2026-07-23T10:00:00",
            "data": {
                "data_10401": 10.25,
                "data_10402": 43.081,
                "data_10403": -7.5,
                "data_10501": 0,
                "data_10502": 2.5,
                "data_10503": 0,
                "data_10102": 43081,
                "data_10202": 43081,
            },
        }
    )
    status = adapter.status()
    assert status["position"] == {"feed": 10.25, "conveyor": 43.081, "sort": -7.5}
    assert status["telemetry_complete"] is True
    assert status["telemetry_fresh"] is True
    assert status["missing_fields"] == []
    assert status["telemetry_metadata"]["planned_pulses"]["conveyor"] == 43081

    now[0] += 1.1
    assert adapter.status()["telemetry_fresh"] is False


def test_missing_continuous_feedback_is_reported():
    adapter = JanusReadOnlyMotionAdapter(start_transport=False)
    adapter.configure(_configuration())
    adapter.ingest_payload({"data": {"data_10402": 43.081}})
    status = adapter.status()
    assert status["telemetry_complete"] is False
    assert status["missing_fields"] == ["data_10401", "data_10403"]


def test_all_motion_commands_are_rejected():
    adapter = JanusReadOnlyMotionAdapter(start_transport=False)
    adapter.configure(_configuration())
    command = MotionCommand("cmd-1", "session-1", 1.0, 2.0, 0.1, "mm", "test")
    with pytest.raises(RuntimeError, match="janus_adapter_is_read_only"):
        adapter.execute_relative(command)
    with pytest.raises(RuntimeError, match="janus_adapter_is_read_only"):
        adapter.stop()
    with pytest.raises(RuntimeError, match="janus_adapter_is_read_only"):
        adapter.home("feed")


def test_discrete_process_node_maps_to_one_assembly_state(tmp_path):
    configuration = _configuration()
    configuration["janus_telemetry"]["model_state_mapping"] = {
        "source_field": "data_4050",
        "values": {
            "1": {"label": "吸取晶圆", "process_stage": "LOADING", "model_pose": "pick"},
            "2": {"label": "抬起", "process_stage": "LIFTING", "model_pose": "lift"},
        },
    }
    adapter = JanusReadOnlyMotionAdapter(start_transport=False)
    adapter.configure(configuration)
    adapter.ingest_payload(
        {
            "data": {
                "data_10401": 10,
                "data_10402": 20,
                "data_10403": 30,
                "data_4050": 2,
            }
        }
    )
    status = adapter.status()
    assert status["process_stage"] == "LIFTING"
    assert status["model_pose"] == "lift"
    assert status["telemetry_metadata"]["process_node"]["mapped"] is True

    runtime = DeviceRuntime(
        mode="REAL",
        motion=adapter,
        plc=DisabledPlcIo(),
        configuration=configuration,
        audit_path=str(tmp_path / "audit.jsonl"),
    )
    snapshot = runtime.snapshot()
    assert snapshot["twin"]["process_stage"] == "LIFTING"
    assert snapshot["twin"]["model_pose"] == "lift"


def test_read_only_unknown_node_does_not_fall_back_to_alarm_model(tmp_path):
    configuration = _configuration()
    adapter = JanusReadOnlyMotionAdapter(start_transport=False)
    adapter.configure(configuration)
    runtime = DeviceRuntime(
        mode="REAL",
        motion=adapter,
        plc=DisabledPlcIo(),
        configuration=configuration,
        audit_path=str(tmp_path / "audit.jsonl"),
    )
    snapshot = runtime.snapshot()
    assert snapshot["twin"]["process_stage"] == "UNKNOWN"
    assert snapshot["twin"]["model_pose"] is None


def test_project_configuration_contains_latest_janus_mapping():
    project_root = Path(__file__).resolve().parents[1]
    configuration = load_device_configuration(str(project_root))
    janus = configuration["janus_telemetry"]
    assert janus["device_id"]
    assert janus["topic"].endswith(janus["device_id"])
    assert janus["axes"]["feed"]["position_field"] == "data_10401"
    assert janus["axes"]["conveyor"]["position_field"] == "data_10402"
    assert janus["axes"]["sort"]["position_field"] == "data_10403"
    assert janus["model_state_mapping"]["mode"] == "DISCRETE_SNAPSHOT"
