from __future__ import annotations

import importlib
import os
import time
from abc import ABC, abstractmethod
from threading import Lock
from typing import Dict

import numpy as np


class CameraAdapter(ABC):
    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def configure(self, settings: Dict[str, object]) -> None: ...

    @abstractmethod
    def trigger(self) -> None: ...

    @abstractmethod
    def grab_frame(self, timeout_ms: int = 1000) -> tuple[np.ndarray, Dict[str, object]]: ...

    @abstractmethod
    def status(self) -> Dict[str, object]: ...


class DisabledCamera(CameraAdapter):
    def connect(self) -> None: return
    def disconnect(self) -> None: return
    def configure(self, settings: Dict[str, object]) -> None: return
    def trigger(self) -> None: raise RuntimeError("camera_disabled")
    def grab_frame(self, timeout_ms: int = 1000) -> tuple[np.ndarray, Dict[str, object]]:
        raise RuntimeError("camera_disabled")
    def status(self) -> Dict[str, object]:
        return {"connected": False, "status": "DISABLED", "model": "MV-CS050-90GC"}


class SimulatedCamera(CameraAdapter):
    def __init__(self) -> None:
        self._connected = False
        self._frame_id = 0
        self._settings: Dict[str, object] = {"pixel_format": "BGR8", "trigger_source": "Software"}
        self._lock = Lock()

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def configure(self, settings: Dict[str, object]) -> None:
        self._settings.update(settings)

    def trigger(self) -> None:
        if not self._connected:
            raise RuntimeError("camera_not_connected")

    def grab_frame(self, timeout_ms: int = 1000) -> tuple[np.ndarray, Dict[str, object]]:
        if not self._connected:
            raise RuntimeError("camera_not_connected")
        with self._lock:
            self._frame_id += 1
            frame = np.zeros((2048, 2448, 3), dtype=np.uint8)
            metadata = {"frame_id": self._frame_id, "timestamp_ns": time.time_ns(), "simulated": True}
            return frame, metadata

    def status(self) -> Dict[str, object]:
        return {"connected": self._connected, "status": "READY" if self._connected else "DISCONNECTED", "model": "MV-CS050-90GC", "settings": dict(self._settings)}


class HikrobotGigECameraAdapter(CameraAdapter):
    """Delegates to an MVS bridge supplied after the vendor SDK is installed.

    The bridge boundary prevents this project from guessing vendor DLL function
    names before the exact installed MVS SDK and Python sample are available.
    """

    def __init__(self) -> None:
        bridge_spec = os.getenv("SAFEVISION_MVS_BRIDGE", "adapters.hikrobot_mvs:MvsCameraBridge")
        module_name, class_name = bridge_spec.split(":", 1)
        self._bridge = getattr(importlib.import_module(module_name), class_name)()

    def connect(self) -> None: self._bridge.connect()
    def disconnect(self) -> None: self._bridge.disconnect()
    def configure(self, settings: Dict[str, object]) -> None: self._bridge.configure(settings)
    def trigger(self) -> None: self._bridge.trigger()
    def grab_frame(self, timeout_ms: int = 1000) -> tuple[np.ndarray, Dict[str, object]]:
        frame, metadata = self._bridge.grab_frame(timeout_ms)
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise RuntimeError("mvs_bridge_must_return_bgr8_frame")
        return frame, dict(metadata)
    def status(self) -> Dict[str, object]: return dict(self._bridge.status())
