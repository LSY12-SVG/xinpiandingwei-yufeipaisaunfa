from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Dict, List


def now_timestamp() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class MotionCommand:
    command_id: str
    session_id: str
    dx: float
    dy: float
    dtheta_deg: float
    linear_unit: str
    created_by: str
    created_at: str = field(default_factory=now_timestamp)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AxisMoveCommand:
    axis: str
    position: float
    velocity: float
    acceleration: float
    relative: bool = False

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PositionTriggerConfig:
    axis: str
    position: float
    camera_output: str = "PSO0"
    light_output: str = "PSO1"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class DeviceSnapshot:
    mode: str
    connected: bool
    motion_status: str
    position: Dict[str, float]
    io_inputs: Dict[str, bool]
    io_outputs: Dict[str, bool]
    alarm_code: str = ""
    command_position: Dict[str, float] = field(default_factory=dict)
    velocity: Dict[str, float] = field(default_factory=dict)
    following_error: Dict[str, float] = field(default_factory=dict)
    in_position: Dict[str, bool] = field(default_factory=dict)
    homed: Dict[str, bool] = field(default_factory=dict)
    servo_on: Dict[str, bool] = field(default_factory=dict)
    axis_alarms: Dict[str, str | None] = field(default_factory=dict)
    telemetry_source: str = ""
    telemetry_connected: bool = False
    telemetry_fresh: bool = False
    telemetry_complete: bool = False
    telemetry_read_only: bool = False
    telemetry_device_id: str = ""
    telemetry_topic: str = ""
    telemetry_data_age_ms: float | None = None
    telemetry_missing_fields: List[str] = field(default_factory=list)
    telemetry_axis_order: List[str] = field(default_factory=list)
    telemetry_metadata: Dict[str, object] = field(default_factory=dict)
    timestamp: str = field(default_factory=now_timestamp)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)
