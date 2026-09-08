import pytest

from safevision_twin.position_trigger import PositionTriggerCoordinator


def _telemetry(position=0.0, velocity=1.0, *, fresh=True, connected=True, age_ms=5.0):
    return {
        "telemetry": {
            "connected": connected,
            "fresh": fresh,
            "data_age_ms": age_ms,
            "source": "test",
            "timestamp": "2026-07-24T12:00:00.000",
            "actual": {"conveyor": position},
            "velocity": {"conveyor": velocity},
        }
    }


def test_positive_crossing_issues_exactly_one_trigger():
    sample = _telemetry(position=9.0, velocity=2.0)
    calls = []

    def provider():
        return sample

    def trigger(trigger_id, material_id, telemetry):
        calls.append((trigger_id, material_id, telemetry))
        return {"status": "TRIGGER_ISSUED"}

    coordinator = PositionTriggerCoordinator(
        provider,
        trigger,
        {
            "enabled": True,
            "axis": "conveyor",
            "position": 10.0,
            "direction": "POSITIVE",
            "hysteresis": 0.2,
        },
    )
    coordinator.arm("chip-001", "trigger-001")
    sample = _telemetry(position=9.95, velocity=2.0)
    coordinator.evaluate_once()
    assert calls == []

    sample = _telemetry(position=10.02, velocity=2.0)
    status = coordinator.evaluate_once()
    coordinator.evaluate_once()

    assert len(calls) == 1
    assert calls[0][0:2] == ("trigger-001", "chip-001")
    assert status["state"] == "TRIGGERED"
    assert status["triggers_issued"] == 1
    assert status["armed"] is False


def test_negative_crossing_and_lead_prediction():
    sample = _telemetry(position=12.0, velocity=-4.0)
    calls = []
    coordinator = PositionTriggerCoordinator(
        lambda: sample,
        lambda trigger_id, material_id, telemetry: calls.append(telemetry) or {"ok": True},
        {
            "enabled": True,
            "axis": "conveyor",
            "position": 10.0,
            "direction": "NEGATIVE",
            "hysteresis": 0.1,
            "lead_time_ms": 50.0,
        },
    )
    coordinator.arm("chip-002")
    sample = _telemetry(position=10.15, velocity=-4.0)
    coordinator.evaluate_once()

    assert len(calls) == 1
    assert calls[0]["predicted_position"] == pytest.approx(9.95)


def test_stale_telemetry_blocks_trigger_without_disarming():
    sample = _telemetry(position=9.0, velocity=2.0)
    calls = []
    coordinator = PositionTriggerCoordinator(
        lambda: sample,
        lambda *_: calls.append(True) or {},
        {
            "enabled": True,
            "axis": "conveyor",
            "position": 10.0,
            "maximum_telemetry_age_ms": 50.0,
        },
    )
    coordinator.arm("chip-003")
    sample = _telemetry(position=10.2, velocity=2.0, age_ms=75.0)
    status = coordinator.evaluate_once()

    assert calls == []
    assert status["state"] == "WAITING_TELEMETRY"
    assert status["armed"] is True
    assert status["last_error"] == "position_trigger_telemetry_age_exceeded"


def test_disabled_trigger_cannot_be_armed():
    coordinator = PositionTriggerCoordinator(lambda: _telemetry(), lambda *_: {}, {"enabled": False})
    try:
        coordinator.arm("chip-004")
    except RuntimeError as error:
        assert str(error) == "position_trigger_disabled"
    else:
        raise AssertionError("disabled coordinator unexpectedly armed")


def test_auto_arm_triggers_once_inside_window_and_rearms_after_exit():
    sample = _telemetry(position=8.0, velocity=0.0)
    calls = []
    coordinator = PositionTriggerCoordinator(
        lambda: sample,
        lambda trigger_id, material_id, telemetry: calls.append(
            (trigger_id, material_id, telemetry)
        )
        or {"status": "TRIGGER_ISSUED"},
        {
            "enabled": True,
            "auto_arm": True,
            "axis": "conveyor",
            "position": 10.0,
            "direction": "ANY",
            "activation_window": 0.1,
            "rearm_distance": 0.5,
            "cooldown_ms": 0,
        },
    )

    assert coordinator.evaluate_once()["state"] == "WAITING_POSITION"
    sample = _telemetry(position=10.05, velocity=0.0)
    first = coordinator.evaluate_once()
    coordinator.evaluate_once()

    assert first["state"] == "TRIGGERED"
    assert len(calls) == 1
    assert calls[0][0].startswith("position:")
    assert calls[0][1].startswith("wafer:")
    assert coordinator.status()["zone_latched"] is True

    sample = _telemetry(position=10.6, velocity=0.0)
    released = coordinator.evaluate_once()
    assert released["state"] == "WAITING_POSITION"
    assert released["zone_latched"] is False

    sample = _telemetry(position=9.98, velocity=0.0)
    coordinator.evaluate_once()
    assert len(calls) == 2


def test_auto_arm_rejects_incomplete_telemetry_without_triggering():
    sample = _telemetry(position=10.0, velocity=0.0)
    sample["telemetry"]["complete"] = False
    calls = []
    coordinator = PositionTriggerCoordinator(
        lambda: sample,
        lambda *_: calls.append(True) or {},
        {
            "enabled": True,
            "auto_arm": True,
            "position": 10.0,
            "activation_window": 0.1,
        },
    )

    status = coordinator.evaluate_once()
    assert status["state"] == "WAITING_TELEMETRY"
    assert status["last_error"] == "position_trigger_telemetry_incomplete"
    assert calls == []
