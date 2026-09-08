from safevision_twin.safety_fsm import (
    ALARM_LOCKED,
    MANUAL_CHECK_REQUIRED,
    NORMAL,
    RECATURE_REQUIRED,
    RECOVERING,
    TwinSafetyFSM,
)


def test_recapture_escalates_to_recature_required():
    fsm = TwinSafetyFSM()
    first = fsm.step("slowdown_recapture", 0.8, 0.955)
    second = fsm.step("slowdown_recapture", 0.82, 0.955)
    assert first["fsm_state"] == RECOVERING
    assert second["fsm_state"] == RECATURE_REQUIRED
    assert second["effective_decision"] == "slowdown_recapture"


def test_generic_alarm_requires_manual_check_then_lock():
    fsm = TwinSafetyFSM()
    first = fsm.step("alarm_no_compensation", 0.2, 0.955)
    second = fsm.step("alarm_no_compensation", 0.1, 0.955)
    assert first["fsm_state"] == MANUAL_CHECK_REQUIRED
    assert second["fsm_state"] == ALARM_LOCKED


def test_hard_alarm_latches_until_reset():
    fsm = TwinSafetyFSM()
    locked = fsm.step("alarm_loading_anomaly", 0.99, 0.955)
    held = fsm.step("execute_compensation", 0.99, 0.955)
    reset = fsm.step("execute_compensation", 0.99, 0.955, reset=True)
    assert locked["fsm_state"] == ALARM_LOCKED
    assert held["fsm_state"] == ALARM_LOCKED
    assert held["effective_decision"] == "alarm_no_compensation"
    assert reset["fsm_state"] == NORMAL


def test_recovery_needs_multiple_good_execute_frames():
    fsm = TwinSafetyFSM(recovery_execute_frames=2)
    fsm.step("slowdown_recapture", 0.8, 0.955)
    first = fsm.step("execute_compensation", 0.99, 0.955)
    second = fsm.step("execute_compensation", 0.99, 0.955)
    assert first["fsm_state"] == RECOVERING
    assert first["effective_decision"] == "slowdown_recapture"
    assert second["fsm_state"] == NORMAL
    assert second["effective_decision"] == "execute_compensation"
