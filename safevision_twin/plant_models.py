"""
Virtual plant models for SafeVisionTwin.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict

import numpy as np


@dataclass
class PlantConfig:
    mode: str = "ideal"
    servo_gain_error: float = -0.02
    axis_coupling: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                [1.0, 0.015, 0.006],
                [0.012, 1.0, -0.005],
                [0.004, -0.003, 1.0],
            ],
            dtype=np.float32,
        )
    )
    command_delay_frames: int = 0
    command_saturation_mm: float = 2.5
    command_saturation_deg: float = 2.0


class VirtualPlantModel:
    def __init__(self, config: PlantConfig | None = None):
        self.config = config or PlantConfig()
        self._delay_queue: Deque[np.ndarray] = deque()

    def reset(self) -> None:
        self._delay_queue.clear()

    def _raw_vector(self, command: Dict[str, float]) -> np.ndarray:
        return np.array(
            [
                float(command.get("dx_command_mm", 0.0)),
                float(command.get("dy_command_mm", 0.0)),
                float(command.get("dtheta_command_deg", 0.0)),
            ],
            dtype=np.float32,
        )

    def _apply_delay(self, vector: np.ndarray, execute: bool) -> tuple[np.ndarray, int]:
        if self.config.mode != "realistic" or not execute or self.config.command_delay_frames <= 0:
            return vector.copy(), 0
        self._delay_queue.append(vector.copy())
        if len(self._delay_queue) <= self.config.command_delay_frames:
            return np.zeros(3, dtype=np.float32), len(self._delay_queue)
        delayed = self._delay_queue.popleft()
        return delayed, self.config.command_delay_frames

    def _apply_realistic_model(self, vector: np.ndarray) -> tuple[np.ndarray, bool]:
        if self.config.mode != "realistic":
            return vector.copy(), False

        effective = vector * (1.0 + float(self.config.servo_gain_error))
        effective = self.config.axis_coupling @ effective

        saturation_triggered = False
        clipped = effective.copy()
        for axis in (0, 1):
            if abs(clipped[axis]) > self.config.command_saturation_mm:
                saturation_triggered = True
                clipped[axis] = float(np.clip(clipped[axis], -self.config.command_saturation_mm, self.config.command_saturation_mm))
        if abs(clipped[2]) > self.config.command_saturation_deg:
            saturation_triggered = True
            clipped[2] = float(np.clip(clipped[2], -self.config.command_saturation_deg, self.config.command_saturation_deg))
        return clipped, saturation_triggered

    def apply(
        self,
        pose_reference: Dict[str, float],
        command: Dict[str, float],
        execute: bool,
    ) -> Dict[str, object]:
        raw_vector = self._raw_vector(command)
        if not execute:
            zeros = {"dx_command_mm": 0.0, "dy_command_mm": 0.0, "dtheta_command_deg": 0.0}
            return {
                "plant_mode": self.config.mode,
                "command_raw": {
                    "dx_command_mm": float(raw_vector[0]),
                    "dy_command_mm": float(raw_vector[1]),
                    "dtheta_command_deg": float(raw_vector[2]),
                },
                "command_applied": zeros,
                "actuator_delay": 0,
                "saturation_triggered": False,
                "after_pose": None,
                "residual_after_mm": None,
            }

        delayed_vector, actuator_delay = self._apply_delay(raw_vector, execute=True)
        applied_vector, saturation_triggered = self._apply_realistic_model(delayed_vector)

        after_dx = float(pose_reference["dx_mm"] + applied_vector[0])
        after_dy = float(pose_reference["dy_mm"] + applied_vector[1])
        after_dtheta = float(pose_reference["dtheta_deg"] + applied_vector[2])
        residual_after = float(np.hypot(after_dx, after_dy))
        return {
            "plant_mode": self.config.mode,
            "command_raw": {
                "dx_command_mm": float(raw_vector[0]),
                "dy_command_mm": float(raw_vector[1]),
                "dtheta_command_deg": float(raw_vector[2]),
            },
            "command_applied": {
                "dx_command_mm": float(applied_vector[0]),
                "dy_command_mm": float(applied_vector[1]),
                "dtheta_command_deg": float(applied_vector[2]),
            },
            "actuator_delay": actuator_delay,
            "saturation_triggered": bool(saturation_triggered),
            "after_pose": {
                "dx_mm": round(after_dx, 6),
                "dy_mm": round(after_dy, 6),
                "dtheta_deg": round(after_dtheta, 6),
                "position_error_mm": round(residual_after, 6),
            },
            "residual_after_mm": round(residual_after, 6),
        }
