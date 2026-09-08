"""
Run a deterministic SafeVisionTwin demo scenario.

Examples:
    python scripts/run_twin_demo_scenario.py --scenario normal_compensation --loop
    python scripts/run_twin_demo_scenario.py --scenario mark_damage_alarm --fps 2
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from typing import Dict, List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from decision_policy import load_policy
from safevision_twin.runtime import TwinRuntimeEngine, select_demo_records, write_frame_state_bundle
from safevision_twin.twin_state import PROCESS_STAGES, frame_to_twin_state, write_twin_state_schema

SCENARIO_TO_MODE = {
    "normal_compensation": "normal_compensation",
    "low_quality_recapture": "low_quality_recapture",
    "loading_anomaly_alarm": "loading_anomaly_alarm",
    "rotation_anomaly_alarm": "rotation_anomaly_alarm",
    "mark_damage_alarm": "mark_damage_alarm",
}

SCENARIO_STEPS: Dict[str, List[str]] = {
    "normal_compensation": [
        "LOADING",
        "FLY_CAPTURE",
        "MARK_DETECTION",
        "POSE_SOLVING",
        "STAGE_COMPENSATING",
        "COMPENSATION_DONE",
        "DECISION",
        "MATERIAL_PASSED",
    ],
    "low_quality_recapture": [
        "LOADING",
        "FLY_CAPTURE",
        "MARK_DETECTION",
        "POSE_SOLVING",
        "DECISION",
        "RECAPTURE_REQUIRED",
    ],
    "loading_anomaly_alarm": [
        "LOADING",
        "FLY_CAPTURE",
        "MARK_DETECTION",
        "POSE_SOLVING",
        "DECISION",
        "ALARM_LOCKED",
    ],
    "rotation_anomaly_alarm": [
        "LOADING",
        "FLY_CAPTURE",
        "MARK_DETECTION",
        "POSE_SOLVING",
        "DECISION",
        "ALARM_LOCKED",
    ],
    "mark_damage_alarm": [
        "LOADING",
        "FLY_CAPTURE",
        "MARK_DETECTION",
        "DECISION",
        "ALARM_LOCKED",
    ],
}


def _select_record(engine: TwinRuntimeEngine, scenario: str):
    records = select_demo_records(engine.project_root, engine.policy, engine.template_path)
    target_mode = SCENARIO_TO_MODE[scenario]
    for record in records:
        if record.mode == target_mode:
            return record
    available = ", ".join(record.mode for record in records)
    raise RuntimeError(f"Scenario record not found: {target_mode}. Available: {available}")


def _write_state(engine: TwinRuntimeEngine, scenario: str, stage: str, frame_id: int, output_dir: str) -> Dict[str, object]:
    record = _select_record(engine, scenario)
    reset_fsm = stage == "LOADING"
    frame_state = engine.process_record(
        record,
        frame_id=frame_id,
        timestamp=datetime.now(),
        reset_fsm=reset_fsm,
        replay_manual_release=False,
        write_visuals=True,
    )
    frame_state["scenario_name"] = scenario
    frame_state["scenario_process_stage"] = stage
    frame_state["scenario_step_index"] = PROCESS_STAGES.index(stage) if stage in PROCESS_STAGES else 0
    write_frame_state_bundle(frame_state, output_dir=output_dir, append_history=True, write_state_file=True)
    return frame_to_twin_state(frame_state)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a deterministic SafeVisionTwin demo scenario.")
    parser.add_argument("--scenario", choices=sorted(SCENARIO_TO_MODE), default="normal_compensation")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--plant-mode", choices=["ideal", "realistic"], default="realistic")
    parser.add_argument("--max-cycles", type=int, default=0)
    parser.add_argument("--append-history", action="store_true")
    args = parser.parse_args()

    output_dir = os.path.join(PROJECT_ROOT, "data", "results", "digital_twin")
    scenario_flag = os.path.join(output_dir, "scenario.flag")
    os.makedirs(output_dir, exist_ok=True)
    if not args.append_history:
        for name in ["frame_log.csv", "frame_state.json"]:
            path = os.path.join(output_dir, name)
            if os.path.exists(path):
                os.remove(path)

    policy = load_policy(os.path.join(PROJECT_ROOT, "data", "results"))
    engine = TwinRuntimeEngine(project_root=PROJECT_ROOT, plant_mode=args.plant_mode, source_type="scripted_demo", policy=policy)
    write_twin_state_schema(PROJECT_ROOT)

    frame_id = 1
    cycle = 0
    period = 1.0 / max(args.fps, 0.001)
    current_scenario = args.scenario
    steps = SCENARIO_STEPS[current_scenario]
    print(f"SafeVisionTwin scenario started: scenario={current_scenario}, fps={args.fps:.2f}, plant_mode={args.plant_mode}")
    try:
        while True:
            if os.path.exists(scenario_flag):
                with open(scenario_flag, "r", encoding="utf-8") as handle:
                    requested = handle.read().strip()
                os.remove(scenario_flag)
                if requested in SCENARIO_STEPS:
                    current_scenario = requested
                    steps = SCENARIO_STEPS[current_scenario]
                    engine.reset()
                    print(f"Scenario switched: {current_scenario}")
            cycle += 1
            for stage in steps:
                if os.path.exists(scenario_flag):
                    break
                tick = time.perf_counter()
                twin_state = _write_state(engine, current_scenario, stage, frame_id, output_dir)
                print(
                    f"[F{frame_id:04d}] {current_scenario} stage={stage} "
                    f"decision={twin_state['decision']['action']} level={twin_state['decision']['level']}"
                )
                frame_id += 1
                elapsed = time.perf_counter() - tick
                if elapsed < period:
                    time.sleep(period - elapsed)
            if not args.loop:
                break
            if args.max_cycles > 0 and cycle >= args.max_cycles:
                break
    except KeyboardInterrupt:
        print("Scenario interrupted by user.")
    print(f"SafeVisionTwin scenario finished at frame {frame_id - 1}.")


if __name__ == "__main__":
    main()
