"""
TwinSafetyFSM: multi-frame safety escalation on top of single-frame decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


NORMAL = "NORMAL"
RECOVERING = "RECOVERING"
RECATURE_REQUIRED = "RECATURE_REQUIRED"
ALARM_LOCKED = "ALARM_LOCKED"
MANUAL_CHECK_REQUIRED = "MANUAL_CHECK_REQUIRED"

EXECUTE_DECISION = "execute_compensation"
RECAPTURE_DECISION = "slowdown_recapture"
GENERIC_ALARM = "alarm_no_compensation"
HARD_ALARMS = {"alarm_loading_anomaly", "alarm_rotation_anomaly"}


@dataclass
class TwinSafetyFSM:
    recapture_escalation: int = 2
    anomaly_lock_threshold: int = 2
    recovery_execute_frames: int = 2
    state: str = NORMAL
    recapture_count: int = 0
    anomaly_count: int = 0
    healthy_execute_count: int = 0

    def reset(self, reason: str = "manual_reset") -> Dict[str, object]:
        self.state = NORMAL
        self.recapture_count = 0
        self.anomaly_count = 0
        self.healthy_execute_count = 0
        return self.snapshot(reason=reason, effective_decision=EXECUTE_DECISION)

    def snapshot(self, reason: str, effective_decision: str) -> Dict[str, object]:
        return {
            "fsm_state": self.state,
            "fsm_reason": reason,
            "recapture_count": self.recapture_count,
            "anomaly_count": self.anomaly_count,
            "healthy_execute_count": self.healthy_execute_count,
            "effective_decision": effective_decision,
        }

    def _locked_decision(self, base_decision: str) -> str:
        if base_decision in HARD_ALARMS:
            return base_decision
        return GENERIC_ALARM

    def step(
        self,
        base_decision: str,
        quality_score: float,
        execute_threshold: float,
        reset: bool = False,
        replay_manual_release: bool = False,
    ) -> Dict[str, object]:
        if reset or replay_manual_release:
            return self.reset(reason="manual_reset_release")

        if self.state == ALARM_LOCKED:
            return self.snapshot(
                reason="latched_alarm_requires_reset",
                effective_decision=self._locked_decision(base_decision),
            )

        if base_decision in HARD_ALARMS:
            self.state = ALARM_LOCKED
            self.anomaly_count += 1
            self.recapture_count = 0
            self.healthy_execute_count = 0
            return self.snapshot(
                reason="hard_anomaly_lock",
                effective_decision=base_decision,
            )

        if base_decision == GENERIC_ALARM:
            self.anomaly_count += 1
            self.recapture_count = 0
            self.healthy_execute_count = 0
            if self.anomaly_count >= self.anomaly_lock_threshold:
                self.state = ALARM_LOCKED
                return self.snapshot(
                    reason="repeated_alarm_lock",
                    effective_decision=GENERIC_ALARM,
                )
            self.state = MANUAL_CHECK_REQUIRED
            return self.snapshot(
                reason="generic_alarm_manual_check",
                effective_decision=GENERIC_ALARM,
            )

        if base_decision == RECAPTURE_DECISION:
            self.recapture_count += 1
            self.anomaly_count = 0
            self.healthy_execute_count = 0
            if self.recapture_count >= self.recapture_escalation:
                self.state = RECATURE_REQUIRED
                return self.snapshot(
                    reason="repeated_recapture_escalation",
                    effective_decision=RECAPTURE_DECISION,
                )
            self.state = RECOVERING
            return self.snapshot(
                reason="single_recapture_recovering",
                effective_decision=RECAPTURE_DECISION,
            )

        if base_decision == EXECUTE_DECISION and quality_score >= execute_threshold:
            self.recapture_count = 0
            self.anomaly_count = 0
            self.healthy_execute_count += 1
            if self.state in {RECOVERING, RECATURE_REQUIRED, MANUAL_CHECK_REQUIRED} and (
                self.healthy_execute_count < self.recovery_execute_frames
            ):
                self.state = RECOVERING
                return self.snapshot(
                    reason="recovery_confirmation_pending",
                    effective_decision=RECAPTURE_DECISION,
                )
            self.state = NORMAL
            return self.snapshot(
                reason="stable_execute_normal",
                effective_decision=EXECUTE_DECISION,
            )

        self.state = NORMAL
        self.recapture_count = 0
        self.anomaly_count = 0
        self.healthy_execute_count = 0
        return self.snapshot(reason="fallback_normal", effective_decision=base_decision)
