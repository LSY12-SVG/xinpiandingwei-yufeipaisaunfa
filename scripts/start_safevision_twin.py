"""One-command launcher for the production SafeVisionTwin dashboard."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser

import uvicorn


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST_INDEX = os.path.join(PROJECT_ROOT, "twin_web", "dist", "index.html")


def load_env_file(path: str) -> None:
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                raise ValueError(f"invalid_env_line:{line_number}")
            key, value = line.split("=", 1)
            key = key.strip()
            if not key or not key.replace("_", "").isalnum():
                raise ValueError(f"invalid_env_key:{line_number}")
            os.environ[key] = value.strip().strip('"').strip("'")


def main() -> None:
    parser = argparse.ArgumentParser(description="Start SafeVisionTwin with one FastAPI server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--env-file", help="Load device configuration from an environment file before server startup.")
    parser.add_argument("--camera-off", action="store_true", help="Keep camera acquisition disabled for this run.")
    args = parser.parse_args()

    if args.env_file:
        env_path = os.path.abspath(args.env_file)
        if not os.path.exists(env_path):
            raise FileNotFoundError(f"Environment file missing: {env_path}")
        load_env_file(env_path)
    if args.camera_off:
        os.environ["SAFEVISION_CAMERA_STREAM_ENABLED"] = "0"

    if not os.path.exists(DIST_INDEX):
        raise FileNotFoundError("Frontend build missing. Run `npm run build` in twin_web first.")
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)

    url = f"http://{args.host}:{args.port}/"
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"SafeVisionTwin: {url}")
    print(f"Health check: {url}health")
    uvicorn.run("scripts.twin_state_server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
