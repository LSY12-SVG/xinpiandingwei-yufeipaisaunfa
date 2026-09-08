"""
SafeVisionTwin dashboard with live and replay modes.

Run:
    streamlit run visual_twin_dashboard.py

Build replay assets:
    python visual_twin_dashboard.py --build-only --regenerate
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache
from typing import Dict, List

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import cv2
import pandas as pd

from alignment_common import imread_chinese
from safevision_twin.runtime import build_offline_bundle, load_frame_history, load_latest_frame_state


DIGITAL_TWIN_DIR = os.path.join(PROJECT_ROOT, "data", "results", "digital_twin")
RESET_FLAG_PATH = os.path.join(DIGITAL_TWIN_DIR, "reset.flag")
PLANT_MODE_FLAG_PATH = os.path.join(DIGITAL_TWIN_DIR, "plant_mode.flag")
TWIN_MODEL_ROOT = os.path.join(PROJECT_ROOT, "data", "assets", "twin_models")
TWIN_MODEL_GLB_DIR = os.path.join(TWIN_MODEL_ROOT, "glb")
TWIN_MODEL_MANIFEST_PATH = os.path.join(TWIN_MODEL_ROOT, "manifests", "model_manifest.json")
TWIN_3D_HTML_PATH = os.path.join(SRC_DIR, "twin_3d_viewer.html")
TWIN_3D_JS_PATH = os.path.join(SRC_DIR, "twin_3d_viewer.js")

DECISION_TEXT = {
    "execute_compensation": "执行补偿",
    "slowdown_recapture": "减速重拍",
    "alarm_no_compensation": "禁止补偿",
    "alarm_loading_anomaly": "上料异常报警",
    "alarm_rotation_anomaly": "旋转异常报警",
}

FSM_TEXT = {
    "NORMAL": "正常",
    "RECOVERING": "恢复中",
    "RECATURE_REQUIRED": "需要重拍",
    "ALARM_LOCKED": "报警锁定",
    "MANUAL_CHECK_REQUIRED": "人工复核",
}

MODE_TEXT = {
    "normal_compensation": "正常补偿",
    "low_quality_recapture": "低质量重拍",
    "loading_anomaly_alarm": "上料异常报警",
    "rotation_anomaly_alarm": "旋转异常报警",
    "mark_damage_alarm": "Mark 损伤报警",
}

STATUS_LIGHT_TEXT = {
    "green": "绿色",
    "yellow": "黄色",
    "red": "红色",
    "blue": "蓝色",
    "gray": "灰色",
}


def _cn_decision(value: object) -> str:
    return DECISION_TEXT.get(str(value), str(value))


def _cn_fsm(value: object) -> str:
    return FSM_TEXT.get(str(value), str(value))


def _cn_mode(value: object) -> str:
    return MODE_TEXT.get(str(value), str(value))


def _cn_reason(text: object) -> str:
    value = str(text)
    replacements = [
        ("Q passed execute threshold", "Q 已达到执行阈值"),
        ("pose is within safety limits", "位姿处于安全范围内"),
        ("Q is below execute threshold", "Q 低于执行阈值"),
        ("but above recapture threshold", "但仍高于重拍阈值"),
        ("FSM: recovery_confirmation_pending", "状态机: 等待恢复确认"),
        ("stable_execute_normal", "稳定执行，保持正常状态"),
        ("single_recapture_recovering", "单次重拍，进入恢复中"),
        ("recovery_confirmation_pending", "等待恢复确认"),
        ("hard anomaly latched", "硬异常已锁定"),
        ("loading offset exceeds safety limit", "上料偏移超过安全边界"),
        ("rotation exceeds safety limit", "旋转偏差超过安全边界"),
        ("Q below recapture threshold", "Q 低于重拍阈值"),
    ]
    for source, target in replacements:
        value = value.replace(source, target)
    return value


def _load_image(path: str | None):
    if not path:
        return None
    image = imread_chinese(path)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _json_request(url: str):
    try:
        with urllib.request.urlopen(url, timeout=1.5) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None


def _write_control_flag(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)


def _decision_label(state: Dict[str, object]) -> str:
    return f"{state['frame_id']:02d} | {_cn_mode(state['mode'])} | {_cn_decision(state['decision'])}"


def _status_caption(state: Dict[str, object]) -> str:
    return (
        f"帧号={state.get('frame_id', 'N/A')} | 时间={state.get('timestamp', 'N/A')} | "
        f"Q={float(state.get('Q', 0.0)):.3f} | 决策={_cn_decision(state.get('decision', 'N/A'))} | "
        f"状态机={_cn_fsm(state.get('fsm_state', 'N/A'))}"
    )


def _history_dataframe(history: List[Dict[str, object]]) -> pd.DataFrame:
    if not history:
        return pd.DataFrame(columns=["frame_id", "decision", "fsm_state", "Q", "residual_before_mm", "residual_after_mm"])
    rows = []
    for row in history:
        rows.append(
            {
                "frame_id": int(row.get("frame_id", 0)),
                "decision": _cn_decision(row.get("decision", "")),
                "fsm_state": _cn_fsm(row.get("fsm_state", "")),
                "Q": float(row.get("Q", 0.0)),
                "residual_before_mm": float(row.get("residual_before_mm", 0.0)),
                "residual_after_mm": None if row.get("residual_after_mm", "") in {"", None} else float(row.get("residual_after_mm", 0.0)),
                "anomaly_type": row.get("anomaly_type", ""),
                "latency_ms": float(row.get("latency_ms", 0.0)),
                "source_type": row.get("source_type", ""),
            }
        )
    return pd.DataFrame(rows)


def _escape_for_js_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")


@lru_cache(maxsize=1)
def _load_twin_model_assets() -> Dict[str, str]:
    if not os.path.exists(TWIN_MODEL_MANIFEST_PATH):
        return {}
    with open(TWIN_MODEL_MANIFEST_PATH, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    assets: Dict[str, str] = {}
    for key, item in manifest.get("models", {}).items():
        model_path = item.get("path", "")
        if not model_path or not os.path.exists(model_path):
            fallback_path = os.path.join(TWIN_MODEL_GLB_DIR, f"{key}.glb")
            model_path = fallback_path if os.path.exists(fallback_path) else model_path
        if not model_path or not os.path.exists(model_path):
            continue
        with open(model_path, "rb") as handle:
            encoded = base64.b64encode(handle.read()).decode("ascii")
        assets[key] = f"data:model/gltf-binary;base64,{encoded}"
    return assets


@lru_cache(maxsize=1)
def _load_twin_3d_templates() -> tuple[str, str]:
    with open(TWIN_3D_HTML_PATH, "r", encoding="utf-8") as handle:
        html_template = handle.read()
    with open(TWIN_3D_JS_PATH, "r", encoding="utf-8") as handle:
        js_template = handle.read()
    return html_template, js_template


def _render_twin_3d_view(st, current_state: Dict[str, object]) -> None:
    import streamlit.components.v1 as components

    html_template, js_template = _load_twin_3d_templates()
    assets = _load_twin_model_assets()
    if not assets:
        st.info("当前没有可用的 3D 组件模型，请先在 data/assets/twin_models/glb 下放置 GLB 文件。")
        return

    payload = {
        "frame_id": current_state.get("frame_id"),
        "source_type": current_state.get("source_type"),
        "decision": current_state.get("decision"),
        "fsm_state": current_state.get("fsm_state"),
        "Q": current_state.get("Q", 0.0),
        "dx_mm": current_state.get("dx_mm", 0.0),
        "dy_mm": current_state.get("dy_mm", 0.0),
        "dtheta_deg": current_state.get("dtheta_deg", 0.0),
        "command_applied": current_state.get("command_applied", {}),
        "residual_before_mm": current_state.get("residual_before_mm", 0.0),
        "residual_after_mm": current_state.get("residual_after_mm"),
        "compensation_executed": current_state.get("compensation_executed", False),
        "plant_mode": current_state.get("plant_mode", "ideal"),
    }
    html = html_template.replace("__TWIN_STATE_JSON__", _escape_for_js_string(json.dumps(payload, ensure_ascii=False)))
    html = html.replace("__TWIN_MODEL_ASSETS_JSON__", _escape_for_js_string(json.dumps(assets, ensure_ascii=False)))
    html = html.replace("__TWIN_VIEWER_JS__", _escape_for_js_string(js_template))
    components.html(html, height=430)


def _render_state_view(st, current_state: Dict[str, object], history: List[Dict[str, object]], mode_label: str) -> None:
    st.caption(_status_caption(current_state))

    top_left, top_right = st.columns([1.05, 1.15], gap="large")
    with top_left:
        tab_3d, tab_station = st.tabs(["3D 工位视图", "工位示意图"])
        with tab_3d:
            _render_twin_3d_view(st, current_state)
        with tab_station:
            station_img = _load_image(current_state.get("station_schematic_path"))
            if station_img is not None:
                st.image(station_img, use_container_width=True)
    with top_right:
        st.subheader("当前图像与 Mark 叠加结果")
        overlay_img = _load_image(current_state.get("overlay_image_path"))
        if overlay_img is not None:
            st.image(overlay_img, use_container_width=True)

    lower_left, lower_right = st.columns([1.0, 1.05], gap="large")
    with lower_left:
        st.subheader("位姿 / 残差 / 执行器")
        cols = st.columns(4)
        cols[0].metric("dX 偏差 (mm)", f"{float(current_state.get('dx_mm', 0.0)):.4f}")
        cols[1].metric("dY 偏差 (mm)", f"{float(current_state.get('dy_mm', 0.0)):.4f}")
        cols[2].metric("dTheta 偏差 (deg)", f"{float(current_state.get('dtheta_deg', 0.0)):.4f}")
        cols[3].metric("时延 (ms)", f"{float(current_state.get('latency_ms', 0.0)):.2f}")

        residual_cols = st.columns(4)
        residual_cols[0].metric("补偿前残差", f"{float(current_state.get('residual_before_mm', 0.0)):.4f} mm")
        residual_after = current_state.get("residual_after_mm")
        residual_cols[1].metric("补偿后残差", "未执行" if residual_after is None else f"{float(residual_after):.4f} mm")
        residual_cols[2].metric("执行器模式", "真实模式" if str(current_state.get("plant_mode", "ideal")) == "realistic" else "理想模式")
        residual_cols[3].metric("执行延迟", str(current_state.get("actuator_delay", 0)))

        raw_command = current_state.get("command_raw", {})
        applied_command = current_state.get("command_applied", {})
        command_df = pd.DataFrame(
            [
                {"signal": "dx", "raw": float(raw_command.get("dx_command_mm", 0.0)), "applied": float(applied_command.get("dx_command_mm", 0.0))},
                {"signal": "dy", "raw": float(raw_command.get("dy_command_mm", 0.0)), "applied": float(applied_command.get("dy_command_mm", 0.0))},
                {"signal": "dtheta", "raw": float(raw_command.get("dtheta_command_deg", 0.0)), "applied": float(applied_command.get("dtheta_command_deg", 0.0))},
            ]
        ).set_index("signal")
        st.markdown("**原始指令与实际执行指令对比**")
        st.bar_chart(command_df)

    with lower_right:
        st.subheader("质量评分 / 安全决策 / 状态机")
        score_cols = st.columns(5)
        score_cols[0].metric("模板分数", f"{float(current_state.get('template_score', 0.0)):.3f}")
        score_cols[1].metric("几何分数", f"{float(current_state.get('geometry_score', 0.0)):.3f}")
        score_cols[2].metric("清晰度", f"{float(current_state.get('clarity_score', 0.0)):.3f}")
        score_cols[3].metric("面积一致性", f"{float(current_state.get('area_score', 0.0)):.3f}")
        score_cols[4].metric("综合 Q", f"{float(current_state.get('Q', 0.0)):.3f}")
        st.progress(min(max(float(current_state.get("Q", 0.0)), 0.0), 1.0), text=f"综合质量评分 Q = {float(current_state.get('Q', 0.0)):.3f}")

        fsm_cols = st.columns(4)
        fsm_cols[0].metric("当前决策", _cn_decision(current_state.get("decision", "N/A")))
        fsm_cols[1].metric("状态机状态", _cn_fsm(current_state.get("fsm_state", "N/A")))
        fsm_cols[2].metric("重拍计数", str(current_state.get("recapture_count", 0)))
        fsm_cols[3].metric("异常计数", str(current_state.get("anomaly_count", 0)))

        st.code(
            json.dumps(
                {
                    "决策原因": _cn_reason(current_state.get("decision_reason", "")),
                    "状态机原因": _cn_reason(current_state.get("fsm_reason", "")),
                    "状态灯": STATUS_LIGHT_TEXT.get(str(current_state.get("status_light", "")), str(current_state.get("status_light", ""))),
                    "异常类型": current_state.get("anomaly_type", ""),
                    "数据来源": current_state.get("source_type", ""),
                    "触发饱和限制": bool(current_state.get("saturation_triggered", False)),
                },
                ensure_ascii=False,
                indent=2,
            ),
            language="json",
        )

    st.subheader(f"历史轨迹 / 时间线 / 策略摘要（{mode_label}）")
    history_df = _history_dataframe(history)
    chart_left, chart_mid, chart_right = st.columns([1.05, 1.0, 1.0], gap="large")
    with chart_left:
        if not history_df.empty:
            st.line_chart(history_df.set_index("frame_id")[["residual_before_mm", "residual_after_mm"]])
    with chart_mid:
        if not history_df.empty:
            history_display = history_df[["frame_id", "decision", "fsm_state", "Q", "anomaly_type", "latency_ms"]].rename(
                columns={
                    "frame_id": "帧号",
                    "decision": "当前决策",
                    "fsm_state": "状态机状态",
                    "Q": "Q",
                    "anomaly_type": "异常类型",
                    "latency_ms": "时延(ms)",
                }
            )
            st.dataframe(history_display, use_container_width=True, hide_index=True)
    with chart_right:
        anomaly_df = history_df[history_df["anomaly_type"].astype(str) != "none"] if not history_df.empty else history_df
        st.markdown("**异常回放时间线**")
        if anomaly_df.empty:
            st.info("当前历史中没有异常帧。")
        else:
            anomaly_display = anomaly_df[["frame_id", "decision", "fsm_state", "anomaly_type"]].rename(
                columns={
                    "frame_id": "帧号",
                    "decision": "当前决策",
                    "fsm_state": "状态机状态",
                    "anomaly_type": "异常类型",
                }
            )
            st.dataframe(anomaly_display, use_container_width=True, hide_index=True)

    st.subheader("基线策略与标定策略对比")
    policy_cols = st.columns([1.15, 1.0], gap="large")
    with policy_cols[0]:
        report_img = _load_image(os.path.join(DIGITAL_TWIN_DIR, "visual_twin_report.png"))
        if report_img is not None:
            st.image(report_img, use_container_width=True)
    with policy_cols[1]:
        comparison_path = os.path.join(PROJECT_ROOT, "data", "results", "control_loop_demo", "control_loop_policy_comparison.json")
        comparison = {}
        if os.path.exists(comparison_path):
            with open(comparison_path, "r", encoding="utf-8") as handle:
                comparison = json.load(handle)
        if comparison:
            st.json(comparison, expanded=False)


def _load_replay_bundle(plant_mode: str, regenerate: bool):
    return build_offline_bundle(project_root=PROJECT_ROOT, plant_mode=plant_mode, regenerate=regenerate)


def _load_live_state(local_mode: bool, server_base: str, history_limit: int):
    if local_mode:
        current = load_latest_frame_state(PROJECT_ROOT)
        history = load_frame_history(PROJECT_ROOT, limit=history_limit)
        return current, history
    current = _json_request(f"{server_base.rstrip('/')}/state/latest")
    history_payload = _json_request(
        f"{server_base.rstrip('/')}/state/history?{urllib.parse.urlencode({'limit': history_limit})}"
    )
    history = [] if history_payload is None else history_payload.get("items", [])
    return current, history


def _render_dashboard() -> None:
    import streamlit as st

    st.set_page_config(page_title="SafeVisionTwin", layout="wide")
    st.title("面向芯片封装视觉对位工位的安全感知数字孪生系统")
    st.caption("准实时状态流 + 多帧安全状态机 + 更真实的虚拟执行器")

    mode = st.sidebar.radio("展示模式", ["实时模式", "回放模式"], index=0)
    plant_mode = st.sidebar.selectbox("执行器模式", ["realistic", "ideal"], index=0)

    if mode == "回放模式":
        regenerate = st.sidebar.button("重新生成回放资产")
        bundle = _load_replay_bundle(plant_mode=plant_mode, regenerate=regenerate)
        frames: List[Dict[str, object]] = bundle["frames"]
        labels = [_decision_label(item) for item in frames]
        selected_label = st.sidebar.selectbox("回放帧选择", labels, index=0)
        current_state = frames[labels.index(selected_label)]
        _render_state_view(st, current_state, frames, "回放")
        return

    live_source_mode = st.sidebar.radio("实时数据来源", ["本地文件", "状态服务"], index=0)
    refresh_seconds = st.sidebar.slider("刷新间隔 (秒)", min_value=1, max_value=10, value=2)
    history_limit = st.sidebar.slider("历史帧数量", min_value=10, max_value=500, value=120, step=10)
    server_base = st.sidebar.text_input("服务地址", "http://127.0.0.1:8765")
    control_cols = st.sidebar.columns(2)
    if control_cols[0].button("复位状态机"):
        _write_control_flag(RESET_FLAG_PATH, "reset")
    if control_cols[1].button("应用执行器模式"):
        _write_control_flag(PLANT_MODE_FLAG_PATH, plant_mode)

    view_mode = st.sidebar.radio("实时视图", ["最新帧", "历史回放"], index=0)

    @st.fragment(run_every=f"{refresh_seconds}s")
    def _live_fragment():
        current_state, history = _load_live_state(
            local_mode=(live_source_mode == "本地文件"),
            server_base=server_base,
            history_limit=history_limit,
        )
        if current_state is None:
            st.warning("当前没有实时 frame_state，请先运行 scripts/run_twin_stream.py。")
            return

        if view_mode == "历史回放" and history:
            history_labels = [f"{row.get('frame_id', '0')} | {_cn_decision(row.get('decision', ''))}" for row in history]
            selected = st.selectbox("历史帧选择", history_labels, index=len(history_labels) - 1)
            selected_row = history[history_labels.index(selected)]
            state_path = selected_row.get("state_json_path", "")
            if not state_path:
                state_path = os.path.join(DIGITAL_TWIN_DIR, "states", f"frame_{int(selected_row['frame_id']):06d}.json")
            if os.path.exists(state_path):
                with open(state_path, "r", encoding="utf-8") as handle:
                    current_state = json.load(handle)
        _render_state_view(st, current_state, history, "实时")

    _live_fragment()


def main() -> None:
    parser = argparse.ArgumentParser(description="SafeVisionTwin dashboard entrypoint.")
    parser.add_argument("--build-only", action="store_true", help="Generate replay bundle without launching UI.")
    parser.add_argument("--regenerate", action="store_true", help="Regenerate replay bundle.")
    parser.add_argument("--plant-mode", choices=["ideal", "realistic"], default="realistic")
    args, _unknown = parser.parse_known_args()

    if args.build_only:
        bundle = _load_replay_bundle(plant_mode=args.plant_mode, regenerate=args.regenerate)
        print("SafeVisionTwin replay assets ready.")
        print(f"Frames: {len(bundle['frames'])}")
        print(f"Output: {DIGITAL_TWIN_DIR}")
        return

    if os.environ.get("STREAMLIT_SERVER_PORT") is None:
        bundle = _load_replay_bundle(plant_mode=args.plant_mode, regenerate=args.regenerate)
        print("SafeVisionTwin replay assets ready.")
        print(f"Frames: {len(bundle['frames'])}")
        print("Launch UI with: streamlit run visual_twin_dashboard.py")
        return

    _render_dashboard()


if __name__ == "__main__":
    main()
