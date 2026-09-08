"""Read-only commissioning report for the SafeVisionTwin device stack."""

from __future__ import annotations

import argparse
import json
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def get_json(url: str) -> dict:
    request = Request(url, headers={"Accept": "application/json"})
    with urlopen(request, timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Check controller, PLC, camera, calibration, and trigger readiness.")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    try:
        report = get_json(f"{base}/api/device/preflight")
    except (HTTPError, URLError, TimeoutError, ValueError) as error:
        print(f"SafeVisionTwin preflight unavailable: {error}", file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"SafeVisionTwin real-device preflight: {report.get('status')}")
        for item in report.get("checks", []):
            print(f"[{item.get('status', 'UNKNOWN'):7}] {item.get('id')}: {item.get('detail')}")
        print("Stages:")
        for name, stage in report.get("stages", {}).items():
            print(f"  {name:12} {'READY' if stage.get('ready') else 'BLOCKED'}")
    return 0 if report.get("stages", {}).get("closed_loop", {}).get("ready") else 1


if __name__ == "__main__":
    raise SystemExit(main())
