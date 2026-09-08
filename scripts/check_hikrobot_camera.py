from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters.hikrobot_mvs import MvsCameraBridge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enumerate and safely test a HIKROBOT MVS camera.")
    parser.add_argument("--grab-one", action="store_true", help="Open the selected camera and acquire one frame.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "hikrobot_camera_check.jpg")
    parser.add_argument("--timeout-ms", type=int, default=2000)
    parser.add_argument("--serial", default="", help="Select the exact camera serial number.")
    parser.add_argument("--mode", choices=("CONTINUOUS", "SOFTWARE_TRIGGER"), default="CONTINUOUS")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.serial:
        os.environ["SAFEVISION_CAMERA_SERIAL"] = args.serial
    os.environ["SAFEVISION_CAMERA_MODE"] = args.mode

    bridge = MvsCameraBridge()
    devices = bridge.list_devices()
    print(
        json.dumps(
            {"sdk": bridge.sdk_info(), "device_count": len(devices), "devices": devices},
            ensure_ascii=False,
            indent=2,
        )
    )
    if not devices:
        print("No camera found. Check power, GigE cable, NIC IP and MVS visibility.", file=sys.stderr)
        return 2
    if not args.grab_one:
        return 0

    try:
        bridge.connect()
        if args.mode == "SOFTWARE_TRIGGER":
            bridge.trigger()
        frame, metadata = bridge.grab_frame(args.timeout_ms)
        import cv2

        args.output.parent.mkdir(parents=True, exist_ok=True)
        extension = args.output.suffix or ".jpg"
        encoded, image_buffer = cv2.imencode(extension, frame)
        if not encoded:
            raise RuntimeError(f"failed_to_write_image:{args.output}")
        image_buffer.tofile(str(args.output))
        print(json.dumps({"saved": str(args.output), "metadata": metadata}, ensure_ascii=False, indent=2))
        return 0
    finally:
        bridge.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
