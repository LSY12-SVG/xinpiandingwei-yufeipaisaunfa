import pytest

from safevision_twin.devices import AxisMoveCommand, DeviceRuntime, MotionCommand
from safevision_twin.devices.configuration import load_device_configuration


def command(command_id="cmd-1", unit="mm", dx=1.0):
    return MotionCommand(
        command_id=command_id,
        session_id="session-1",
        dx=dx,
        dy=-0.5,
        dtheta_deg=0.25,
        linear_unit=unit,
        created_by="operator-1",
    )


def test_device_runtime_is_disabled_by_default(tmp_path):
    runtime = DeviceRuntime(audit_path=str(tmp_path / "audit.jsonl"))

    snapshot = runtime.snapshot()

    assert snapshot["mode"] == "DISABLED"
    assert snapshot["connected"] is False


def test_simulation_requires_arm_and_executes_once(tmp_path):
    runtime = DeviceRuntime(mode="SIMULATION", audit_path=str(tmp_path / "audit.jsonl"))

    with pytest.raises(PermissionError, match="device_not_armed"):
        runtime.execute(command(), "operator-1", "operator")

    runtime.arm("operator-1", "operator")
    first = runtime.execute(command(), "operator-1", "operator")
    runtime.arm("operator-1", "operator")
    duplicate = runtime.execute(command(), "operator-1", "operator")

    assert first == duplicate
    assert runtime.motion.status()["position"]["x"] == 1.0
    assert first["command_sent"] is True
    assert first["command_accepted"] is True
    assert first["in_position"] is True
    assert first["actual_position"]["x"] == 1.0


def test_uncalibrated_command_is_rejected_and_alarm_can_be_reset(tmp_path):
    runtime = DeviceRuntime(mode="SIMULATION", audit_path=str(tmp_path / "audit.jsonl"))
    runtime.arm("operator-1", "operator")

    with pytest.raises(RuntimeError, match="calibration_required"):
        runtime.execute(command(unit="px"), "operator-1", "operator")

    assert runtime.safety.snapshot()["alarm_latched"] is True
    reset = runtime.reset_alarm("engineer-1", "engineer")
    assert reset["alarm_latched"] is False


def test_motion_limit_rejects_oversized_command(tmp_path):
    runtime = DeviceRuntime(mode="SIMULATION", audit_path=str(tmp_path / "audit.jsonl"))
    runtime.arm("operator-1", "operator")

    with pytest.raises(RuntimeError, match="dx_limit_exceeded"):
        runtime.execute(command(dx=3.5), "operator-1", "operator")


def test_audit_records_authorization_and_execution(tmp_path):
    runtime = DeviceRuntime(mode="SIMULATION", audit_path=str(tmp_path / "audit.jsonl"))
    runtime.arm("operator-1", "operator")
    runtime.execute(command(), "operator-1", "operator")

    actions = [item["action"] for item in runtime.audit.recent()]
    assert "DEVICE_ARM" in actions
    assert "MOTION_EXECUTE" in actions


def test_simulated_logical_y_keeps_gantry_axes_synchronized(tmp_path):
    runtime = DeviceRuntime(mode="SIMULATION", audit_path=str(tmp_path / "audit.jsonl"))

    runtime.motion.move(AxisMoveCommand("Y", 25.0, 30.0, 200.0))
    position = runtime.motion.status()["position"]

    assert position["y"] == 25.0
    assert position["y1"] == 25.0
    assert position["y2"] == 25.0
    assert runtime.motion.status()["gantry_error_mm"] == 0.0


def test_gantry_position_error_blocks_arming(tmp_path):
    runtime = DeviceRuntime(mode="SIMULATION", audit_path=str(tmp_path / "audit.jsonl"))
    runtime.motion.move(AxisMoveCommand("Y1", 0.1, 10.0, 100.0))

    with pytest.raises(RuntimeError, match="interlock_not_ready"):
        runtime.arm("operator-1", "operator")

    assert runtime.safety.snapshot()["alarm_code"] == "INTERLOCK_OPEN"


def test_real_device_configuration_matches_parameter_package():
    configuration = load_device_configuration(str(__import__("pathlib").Path(__file__).resolve().parents[1]))

    assert configuration["axes"]["axes"]["Y2"]["gantry_slave_of"] == "Y1"
    assert configuration["axes"]["axes"]["Z"]["has_brake"] is True
    assert configuration["camera"]["model"] == "MV-CS050-90GC"
    assert configuration["camera"]["interface"] == "GigE"
    assert configuration["twin_coordinates"]["version"] == "model-map-v1"


def test_snapshot_exposes_command_feedback_and_twin_mapping(tmp_path):
    coordinate_map = {
        "version": "test-map",
        "validated": True,
        "axis_vectors": {"x": [1, 0, 0], "y": [0, 0, -1], "z": [0, 1, 0]},
    }
    runtime = DeviceRuntime(
        mode="SIMULATION",
        configuration={"twin_coordinates": coordinate_map},
        audit_path=str(tmp_path / "audit.jsonl"),
    )
    runtime.motion.move(AxisMoveCommand("X", 12.5, 30.0, 200.0))

    snapshot = runtime.snapshot()

    assert snapshot["telemetry"]["actual"]["x"] == 12.5
    assert snapshot["telemetry"]["commanded"]["x"] == 12.5
    assert snapshot["telemetry"]["following_error"]["x"] == 0.0
    assert snapshot["telemetry"]["source"] == "simulation"
    assert snapshot["twin"]["coordinate_map"]["version"] == "test-map"


def test_real_runtime_cannot_arm_before_axis_parameters_are_confirmed(tmp_path, monkeypatch):
    monkeypatch.delenv("SAFEVISION_AXIS_PARAMETERS_CONFIRMED", raising=False)
    simulation = DeviceRuntime(mode="SIMULATION", audit_path=str(tmp_path / "sim-audit.jsonl"))
    runtime = DeviceRuntime(
        mode="REAL",
        motion=simulation.motion,
        plc=simulation.plc,
        audit_path=str(tmp_path / "real-audit.jsonl"),
    )

    with pytest.raises(RuntimeError, match="axis_parameters_not_commissioned"):
        runtime.arm("operator-1", "operator")
