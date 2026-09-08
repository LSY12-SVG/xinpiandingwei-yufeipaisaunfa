from __future__ import annotations

import argparse
import json
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from adapters.janus_readonly import JanusReadOnlyMotionAdapter
from safevision_twin.devices.configuration import load_device_configuration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check the read-only Janus axis telemetry stream.")
    parser.add_argument("--url", help="Janus WebSocket URL, for example ws://192.168.1.20/websocket")
    parser.add_argument("--device-id", help="Triton device serial")
    parser.add_argument("--topic", help="STOMP subscription destination")
    parser.add_argument("--timeout", type=float, default=12.0, help="Maximum wait time in seconds")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.url:
        os.environ["SAFEVISION_JANUS_WS_URL"] = args.url
    if args.device_id:
        os.environ["SAFEVISION_JANUS_DEVICE_ID"] = args.device_id
    if args.topic:
        os.environ["SAFEVISION_JANUS_TOPIC"] = args.topic

    adapter = JanusReadOnlyMotionAdapter()
    adapter.configure(load_device_configuration(PROJECT_ROOT))
    adapter.connect()
    deadline = time.monotonic() + max(1.0, args.timeout)
    last_status = adapter.status()
    try:
        while time.monotonic() < deadline:
            last_status = adapter.status()
            if (
                last_status.get("connected")
                and last_status.get("telemetry_fresh")
                and last_status.get("telemetry_complete")
            ):
                print(json.dumps(last_status, ensure_ascii=False, indent=2))
                return 0
            time.sleep(0.2)
    finally:
        adapter.disconnect()

    print(json.dumps(last_status, ensure_ascii=False, indent=2))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
