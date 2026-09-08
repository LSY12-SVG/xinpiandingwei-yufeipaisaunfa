"""
Run quasi-realtime SafeVisionTwin state stream.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from safevision_twin.runtime import (
    TwinRuntimeEngine,
    TwinRecord,
    build_offline_bundle,
    load_real_image_records,
    select_demo_records,
    write_frame_state_bundle,
)
from decision_policy import load_policy


def _load_records(source: str, image_dir: str | None, engine: TwinRuntimeEngine):
    if source == "synthetic_demo":
        return select_demo_records(engine.project_root, engine.policy, engine.template_path)
    if source == "real_images":
        if not image_dir:
            raise ValueError("--image_dir is required when --source real_images")
        records = load_real_image_records(image_dir)
        if not records:
            raise ValueError(f"No images found in {image_dir}")
        return records
    raise ValueError(f"Unsupported source: {source}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SafeVisionTwin realtime state stream.")
    parser.add_argument("--fps", type=float, default=1.0, help="Streaming FPS.")
    parser.add_argument("--loop", action="store_true", help="Loop over the source sequence.")
    parser.add_argument("--source", choices=["synthetic_demo", "real_images"], default="synthetic_demo")
    parser.add_argument("--image_dir", type=str, default="", help="Image directory for real_images mode.")
    parser.add_argument("--plant-mode", choices=["ideal", "realistic"], default="realistic")
    parser.add_argument("--delay-frames", type=int, default=0, help="Realistic plant command delay.")
    parser.add_argument("--servo-gain-error", type=float, default=-0.02, help="Realistic plant gain error.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional max frame count for finite runs.")
    parser.add_argument("--append-history", action="store_true", help="Append to existing live history instead of resetting it.")
    parser.add_argument(
        "--reset-flag",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "results", "digital_twin", "reset.flag"),
        help="File path that triggers FSM reset when present.",
    )
    parser.add_argument(
        "--plant-mode-flag",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "results", "digital_twin", "plant_mode.flag"),
        help="File path containing ideal or realistic to switch plant mode.",
    )
    args = parser.parse_args()

    os.makedirs(os.path.join(PROJECT_ROOT, "data", "results", "digital_twin"), exist_ok=True)
    policy = load_policy(os.path.join(PROJECT_ROOT, "data", "results"))
    engine = TwinRuntimeEngine(
        project_root=PROJECT_ROOT,
        plant_mode=args.plant_mode,
        source_type=args.source,
        policy=policy,
    )
    engine.plant.config.command_delay_frames = max(args.delay_frames, 0)
    engine.plant.config.servo_gain_error = float(args.servo_gain_error)

    if args.source == "synthetic_demo":
        build_offline_bundle(project_root=PROJECT_ROOT, plant_mode=args.plant_mode, regenerate=False)

    records = _load_records(args.source, args.image_dir or None, engine)
    output_dir = os.path.join(PROJECT_ROOT, "data", "results", "digital_twin")
    if not args.append_history:
        for path in [
            os.path.join(output_dir, "frame_log.csv"),
            os.path.join(output_dir, "frame_state.json"),
        ]:
            if os.path.exists(path):
                os.remove(path)
    frame_id = 1
    index = 0
    start_timestamp = datetime.now()
    frame_period = 1.0 / max(args.fps, 0.001)

    print(f"SafeVisionTwin stream started: source={args.source}, plant_mode={args.plant_mode}, fps={args.fps:.2f}")
    try:
        while True:
            tick_start = time.perf_counter()
            if index >= len(records):
                if not args.loop:
                    break
                index = 0

            record = records[index]
            reset_requested = False
            if args.reset_flag and os.path.exists(args.reset_flag):
                reset_requested = True
                os.remove(args.reset_flag)
            if args.plant_mode_flag and os.path.exists(args.plant_mode_flag):
                with open(args.plant_mode_flag, "r", encoding="utf-8") as handle:
                    requested_mode = handle.read().strip()
                if requested_mode in {"ideal", "realistic"}:
                    engine.plant.config.mode = requested_mode
                os.remove(args.plant_mode_flag)

            frame_state = engine.process_record(
                record,
                frame_id=frame_id,
                timestamp=start_timestamp,
                reset_fsm=reset_requested,
                write_visuals=True,
            )
            write_frame_state_bundle(frame_state, output_dir=output_dir, append_history=True, write_state_file=True)

            print(
                f"[F{frame_id:04d}] {frame_state['source_type']} {frame_state['decision']} "
                f"fsm={frame_state['fsm_state']} Q={frame_state['Q']:.3f} "
                f"latency={frame_state['latency_ms']:.2f}ms"
            )

            frame_id += 1
            index += 1
            start_timestamp = datetime.now()
            if args.max_frames > 0 and frame_id > args.max_frames:
                break

            elapsed = time.perf_counter() - tick_start
            if elapsed < frame_period:
                time.sleep(frame_period - elapsed)
    except KeyboardInterrupt:
        print("Stream interrupted by user.")

    print(f"SafeVisionTwin stream finished at frame {frame_id - 1}.")


if __name__ == "__main__":
    main()
