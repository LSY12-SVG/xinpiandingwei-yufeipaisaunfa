from __future__ import annotations

import os
import sys
import time
from ctypes import POINTER, byref, c_ubyte, cast, memset, sizeof
from pathlib import Path
from threading import RLock
from typing import Any, Dict, Iterable

import numpy as np


DEFAULT_MODEL = "MV-CS050-90GC"
DEFAULT_MVS_ROOT = Path(r"D:\MVS")
DEFAULT_RUNTIME = Path(r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64")


def _decode_c_string(value: Any) -> str:
    raw = memoryview(value).tobytes().split(b"\x00", 1)[0]
    for encoding in ("utf-8", "gbk", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _format_error(operation: str, code: int) -> RuntimeError:
    return RuntimeError(f"mvs_{operation}_failed:0x{int(code) & 0xFFFFFFFF:08X}")


def choose_device_index(
    devices: Iterable[Dict[str, object]],
    serial_number: str = "",
    model: str = DEFAULT_MODEL,
) -> int:
    items = list(devices)
    if serial_number:
        matches = [item for item in items if str(item.get("serial_number", "")) == serial_number]
        if len(matches) != 1:
            raise RuntimeError(f"mvs_camera_serial_not_unique:{serial_number}:matches={len(matches)}")
        return int(matches[0]["index"])

    matches = [item for item in items if str(item.get("model", "")) == model]
    if len(matches) == 1:
        return int(matches[0]["index"])
    if not matches:
        raise RuntimeError(f"mvs_camera_model_not_found:{model}")
    raise RuntimeError(f"mvs_camera_model_ambiguous:{model}:matches={len(matches)}:set_SAFEVISION_CAMERA_SERIAL")


class MvsCameraBridge:
    """HIKROBOT MVS bridge returning copied OpenCV-compatible BGR8 frames."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._sdk = self._load_sdk()
        self._camera = None
        self._device = None
        self._connected = False
        self._grabbing = False
        self._sdk_initialized = False
        self._settings: Dict[str, object] = {}
        self._mode = os.getenv("SAFEVISION_CAMERA_MODE", "CONTINUOUS").strip().upper()
        self._last_frame: Dict[str, object] = {}

    @staticmethod
    def _load_sdk():
        root = Path(os.getenv("SAFEVISION_MVS_ROOT", str(DEFAULT_MVS_ROOT)))
        import_dir = Path(
            os.getenv(
                "SAFEVISION_MVS_PYTHON_PATH",
                str(root / "Development" / "Samples" / "Python" / "MvImport"),
            )
        )
        runtime_dir = Path(os.getenv("SAFEVISION_MVS_RUNTIME", str(DEFAULT_RUNTIME)))
        wrapper = import_dir / "MvCameraControl_class.py"
        dll = runtime_dir / "MvCameraControl.dll"
        if not wrapper.exists():
            raise RuntimeError(f"mvs_python_wrapper_not_found:{wrapper}")
        if not dll.exists():
            raise RuntimeError(f"mvs_runtime_not_found:{dll}")

        if str(import_dir) not in sys.path:
            sys.path.insert(0, str(import_dir))
        os.environ["PATH"] = str(runtime_dir) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            # The handle must remain alive for dependent DLL resolution.
            MvsCameraBridge._dll_directory = os.add_dll_directory(str(runtime_dir))

        import MvCameraControl_class as sdk

        return sdk

    def _initialize_sdk(self) -> None:
        if self._sdk_initialized:
            return
        ret = self._sdk.MvCamera.MV_CC_Initialize()
        if ret != 0:
            raise _format_error("initialize", ret)
        self._sdk_initialized = True

    def _finalize_sdk(self) -> None:
        if self._sdk_initialized:
            self._sdk.MvCamera.MV_CC_Finalize()
            self._sdk_initialized = False

    def _enumerate(self):
        device_list = self._sdk.MV_CC_DEVICE_INFO_LIST()
        layer_type = self._sdk.MV_GIGE_DEVICE | self._sdk.MV_USB_DEVICE
        ret = self._sdk.MvCamera.MV_CC_EnumDevices(layer_type, device_list)
        if ret != 0:
            raise _format_error("enumerate", ret)

        records = []
        for index in range(int(device_list.nDeviceNum)):
            info = cast(
                device_list.pDeviceInfo[index], POINTER(self._sdk.MV_CC_DEVICE_INFO)
            ).contents
            if info.nTLayerType == self._sdk.MV_GIGE_DEVICE:
                details = info.SpecialInfo.stGigEInfo
                ip_value = int(details.nCurrentIp)
                ip_address = ".".join(str((ip_value >> shift) & 0xFF) for shift in (24, 16, 8, 0))
                interface = "GigE"
            elif info.nTLayerType == self._sdk.MV_USB_DEVICE:
                details = info.SpecialInfo.stUsb3VInfo
                ip_address = ""
                interface = "USB3"
            else:
                continue
            device_info = self._sdk.MV_CC_DEVICE_INFO.from_buffer_copy(bytes(info))
            records.append(
                {
                    "index": index,
                    "model": _decode_c_string(details.chModelName),
                    "serial_number": _decode_c_string(details.chSerialNumber),
                    "user_name": _decode_c_string(details.chUserDefinedName),
                    "interface": interface,
                    "ip_address": ip_address,
                    "_info": device_info,
                }
            )
        return records

    def list_devices(self) -> list[Dict[str, object]]:
        with self._lock:
            initialized_here = not self._sdk_initialized
            self._initialize_sdk()
            try:
                return [
                    {key: value for key, value in item.items() if key != "_info"}
                    for item in self._enumerate()
                ]
            finally:
                if initialized_here and not self._connected:
                    self._finalize_sdk()

    def connect(self) -> None:
        with self._lock:
            if self._connected:
                return
            self._initialize_sdk()
            try:
                records = self._enumerate()
                public_records = [{key: value for key, value in item.items() if key != "_info"} for item in records]
                index = choose_device_index(
                    public_records,
                    os.getenv("SAFEVISION_CAMERA_SERIAL", "").strip(),
                    os.getenv("SAFEVISION_CAMERA_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
                )
                selected = next(item for item in records if int(item["index"]) == index)
                camera = self._sdk.MvCamera()
                ret = camera.MV_CC_CreateHandle(selected["_info"])
                if ret != 0:
                    raise _format_error("create_handle", ret)
                self._camera = camera
                ret = camera.MV_CC_OpenDevice(self._sdk.MV_ACCESS_Exclusive, 0)
                if ret != 0:
                    raise _format_error("open_device", ret)

                if selected["interface"] == "GigE":
                    packet_size = int(camera.MV_CC_GetOptimalPacketSize())
                    if packet_size > 0:
                        camera.MV_CC_SetIntValue("GevSCPSPacketSize", packet_size)

                self._device = {key: value for key, value in selected.items() if key != "_info"}
                self._connected = True
                self._apply_acquisition_mode(self._mode)
                ret = camera.MV_CC_StartGrabbing()
                if ret != 0:
                    raise _format_error("start_grabbing", ret)
                self._grabbing = True
            except Exception:
                self._cleanup_camera()
                self._finalize_sdk()
                raise

    def _apply_acquisition_mode(self, mode: str) -> None:
        if not self._camera:
            return
        mode = mode.upper()
        if mode == "CONTINUOUS":
            ret = self._camera.MV_CC_SetEnumValue("TriggerMode", self._sdk.MV_TRIGGER_MODE_OFF)
        elif mode in {"SOFTWARE", "SOFTWARE_TRIGGER"}:
            ret = self._camera.MV_CC_SetEnumValue("TriggerMode", self._sdk.MV_TRIGGER_MODE_ON)
            if ret == 0:
                ret = self._camera.MV_CC_SetEnumValueByString("TriggerSource", "Software")
        elif mode == "LINE0":
            ret = self._camera.MV_CC_SetEnumValue("TriggerMode", self._sdk.MV_TRIGGER_MODE_ON)
            if ret == 0:
                ret = self._camera.MV_CC_SetEnumValueByString("TriggerSource", "Line0")
            if ret == 0:
                ret = self._camera.MV_CC_SetEnumValueByString("TriggerActivation", "RisingEdge")
        else:
            raise ValueError(f"unsupported_camera_mode:{mode}")
        if ret != 0:
            raise _format_error("configure_trigger", ret)
        self._mode = mode

    def _set_enum_string(self, key: str, value: str) -> None:
        ret = self._camera.MV_CC_SetEnumValueByString(key, str(value))
        if ret != 0:
            raise _format_error(f"set_{key}", ret)

    def _set_float(self, key: str, value: object) -> None:
        ret = self._camera.MV_CC_SetFloatValue(key, float(value))
        if ret != 0:
            raise _format_error(f"set_{key}", ret)

    def _set_int(self, key: str, value: object) -> None:
        ret = self._camera.MV_CC_SetIntValue(key, int(value))
        if ret != 0:
            raise _format_error(f"set_{key}", ret)

    def _read_float(self, key: str) -> float | None:
        value = self._sdk.MVCC_FLOATVALUE()
        ret = self._camera.MV_CC_GetFloatValue(key, value)
        return None if ret != 0 else float(value.fCurValue)

    def _read_enum(self, key: str) -> int | None:
        value = self._sdk.MVCC_ENUMVALUE()
        ret = self._camera.MV_CC_GetEnumValue(key, value)
        return None if ret != 0 else int(value.nCurValue)

    def _apply_camera_settings(self, settings: Dict[str, object]) -> None:
        acquisition = settings.get("acquisition", {})
        acquisition = acquisition if isinstance(acquisition, dict) else {}
        roi = settings.get("roi", {})
        roi = roi if isinstance(roi, dict) else {}

        if "exposure_auto" in acquisition:
            self._set_enum_string("ExposureAuto", "Continuous" if bool(acquisition["exposure_auto"]) else "Off")
        if not bool(acquisition.get("exposure_auto", False)) and acquisition.get("exposure_time_us") is not None:
            self._set_float("ExposureTime", acquisition["exposure_time_us"])
        if "gain_auto" in acquisition:
            self._set_enum_string("GainAuto", "Continuous" if bool(acquisition["gain_auto"]) else "Off")
        if not bool(acquisition.get("gain_auto", False)) and acquisition.get("gain_db") is not None:
            self._set_float("Gain", acquisition["gain_db"])
        if acquisition.get("frame_rate_limit_fps") is not None:
            ret = self._camera.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
            if ret != 0:
                raise _format_error("enable_AcquisitionFrameRate", ret)
            self._set_float("AcquisitionFrameRate", acquisition["frame_rate_limit_fps"])
        white_balance = str(acquisition.get("white_balance_auto", "")).strip().lower()
        if white_balance:
            mode = {"off": "Off", "once": "Once", "oncethenfixed": "Once", "continuous": "Continuous"}.get(white_balance)
            if mode is None:
                raise ValueError(f"unsupported_white_balance_auto:{white_balance}")
            self._set_enum_string("BalanceWhiteAuto", mode)

        if roi:
            # Reset offsets before expanding the ROI, then apply the requested origin.
            self._set_int("OffsetX", 0)
            self._set_int("OffsetY", 0)
            for key, feature in (("width", "Width"), ("height", "Height")):
                if roi.get(key) is not None:
                    self._set_int(feature, roi[key])
            self._set_int("OffsetX", roi.get("offset_x", 0))
            self._set_int("OffsetY", roi.get("offset_y", 0))

        self._settings = dict(settings)
        self._settings["readback"] = {
            "exposure_time_us": self._read_float("ExposureTime"),
            "gain_db": self._read_float("Gain"),
            "frame_rate_fps": self._read_float("AcquisitionFrameRate"),
            "exposure_auto": self._read_enum("ExposureAuto"),
            "gain_auto": self._read_enum("GainAuto"),
        }

    def configure(self, settings: Dict[str, object]) -> None:
        with self._lock:
            requested_mode = os.getenv("SAFEVISION_CAMERA_MODE", "CONTINUOUS").strip().upper()
            if not self._connected:
                self._settings = dict(settings)
                return
            if self._grabbing:
                ret = self._camera.MV_CC_StopGrabbing()
                if ret != 0:
                    raise _format_error("stop_for_configuration", ret)
                self._grabbing = False
            if requested_mode != self._mode:
                self._apply_acquisition_mode(requested_mode)
            self._apply_camera_settings(settings)
            ret = self._camera.MV_CC_StartGrabbing()
            if ret != 0:
                raise _format_error("restart_grabbing", ret)
            self._grabbing = True

    def trigger(self) -> None:
        with self._lock:
            if not self._connected:
                raise RuntimeError("camera_not_connected")
            if self._mode not in {"SOFTWARE", "SOFTWARE_TRIGGER"}:
                raise RuntimeError(f"camera_not_in_software_trigger_mode:{self._mode}")
            ret = self._camera.MV_CC_SetCommandValue("TriggerSoftware")
            if ret != 0:
                raise _format_error("software_trigger", ret)

    def grab_frame(self, timeout_ms: int = 1000) -> tuple[np.ndarray, Dict[str, object]]:
        # GetImageBuffer blocks while a triggered camera is waiting for a frame.
        # Keep the lifecycle check under the lock, then release it so another
        # thread can issue TriggerSoftware on the same open handle.
        with self._lock:
            if not self._connected or not self._grabbing:
                raise RuntimeError("camera_not_grabbing")
            camera = self._camera
            sdk = self._sdk
            device = dict(self._device or {})
        frame_out = sdk.MV_FRAME_OUT()
        memset(byref(frame_out), 0, sizeof(frame_out))
        ret = camera.MV_CC_GetImageBuffer(frame_out, max(1, int(timeout_ms)))
        if ret != 0 or not frame_out.pBufAddr:
            raise _format_error("get_image_buffer", ret)
        try:
            info = frame_out.stFrameInfo
            output_size = int(info.nWidth) * int(info.nHeight) * 3
            destination = (c_ubyte * output_size)()
            params = sdk.MV_CC_PIXEL_CONVERT_PARAM_EX()
            memset(byref(params), 0, sizeof(params))
            params.nWidth = info.nWidth
            params.nHeight = info.nHeight
            params.pSrcData = frame_out.pBufAddr
            params.nSrcDataLen = info.nFrameLen
            params.enSrcPixelType = info.enPixelType
            params.enDstPixelType = sdk.PixelType_Gvsp_BGR8_Packed
            params.pDstBuffer = destination
            params.nDstBufferSize = output_size
            ret = camera.MV_CC_ConvertPixelTypeEx(params)
            if ret != 0:
                raise _format_error("convert_bgr8", ret)
            frame = np.ctypeslib.as_array(destination)[: int(params.nDstLen)].copy()
            frame = frame.reshape((int(info.nHeight), int(info.nWidth), 3))
            metadata: Dict[str, object] = {
                "frame_id": int(info.nFrameNum),
                "timestamp_ns": time.time_ns(),
                "width": int(info.nWidth),
                "height": int(info.nHeight),
                "source_pixel_type": int(info.enPixelType),
                "output_pixel_format": "BGR8",
                "camera": device,
                "simulated": False,
            }
            with self._lock:
                self._last_frame = dict(metadata)
            return frame, metadata
        finally:
            camera.MV_CC_FreeImageBuffer(frame_out)

    def _cleanup_camera(self) -> None:
        if self._camera is not None:
            if self._grabbing:
                self._camera.MV_CC_StopGrabbing()
            if self._connected:
                self._camera.MV_CC_CloseDevice()
            self._camera.MV_CC_DestroyHandle()
        self._camera = None
        self._connected = False
        self._grabbing = False

    def disconnect(self) -> None:
        with self._lock:
            self._cleanup_camera()
            self._finalize_sdk()

    def status(self) -> Dict[str, object]:
        with self._lock:
            return {
                "connected": self._connected,
                "status": "READY" if self._connected and self._grabbing else "DISCONNECTED",
                "mode": self._mode,
                "device": dict(self._device or {}),
                "settings": dict(self._settings),
                "last_frame": dict(self._last_frame),
                "sdk_version": f"0x{int(self._sdk.MvCamera.MV_CC_GetSDKVersion()):08X}",
            }

    def sdk_info(self) -> Dict[str, object]:
        return {
            "sdk_version": f"0x{int(self._sdk.MvCamera.MV_CC_GetSDKVersion()):08X}",
            "mvs_root": os.getenv("SAFEVISION_MVS_ROOT", str(DEFAULT_MVS_ROOT)),
            "runtime": os.getenv("SAFEVISION_MVS_RUNTIME", str(DEFAULT_RUNTIME)),
        }

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.disconnect()
