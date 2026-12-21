"""UI rendering helpers for the Collision Risk Detection dashboard.

Integrates all six phases into one Streamlit interface:
- Phase 1: Blue/white/dark-blue theme and modular dashboard layout
- Phase 2: MP4/AVI upload and YOLOv8n + OpenCV detection
- Phase 3: ByteTrack tracking, IDs, position trails, and direction
- Phase 4: Distance, speed, path intersection, TTC, and risk score (0-100)
- Phase 5: Live visual/optional audio alerts and timestamped event log
- Phase 6: Final integration, bug fixes, and display performance optimization
"""

import html
import inspect
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import streamlit as st

from modules.alert_system import AlertManager, get_audio_html
from modules.detector import (
    DEFAULT_IMGSZ,
    PROCESS_HEIGHT,
    PROCESS_WIDTH,
    detect_frame,
    get_video_metadata,
    load_yolo_model,
    open_video_capture,
    resize_for_processing,
)
from modules.risk_analyzer import analyze_collision_risk, draw_risk_overlay, empty_risk_result
from modules.tracker import MovementTracker, reset_model_tracker

# Performance tuning constants
FRAME_SKIP = 2                # Process every 2nd video frame
UI_UPDATE_INTERVAL_S = 0.12   # Throttle non-critical dashboard widget updates


def _get_image_width_kwargs(st_image_fn=st.image) -> Dict[str, Any]:
    """Use width='stretch' when supported; fall back on older Streamlit releases."""
    params = inspect.signature(st_image_fn).parameters
    width_param = params.get("width")
    if width_param is not None and (
        "stretch" in str(width_param.annotation) or width_param.default == "content"
    ):
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {"use_column_width": True}


_IMAGE_WIDTH_KWARGS: Dict[str, Any] = _get_image_width_kwargs()

DEFAULT_DIRECTIONS: Dict[str, int] = {
    "Left": 0,
    "Right": 0,
    "Approaching": 0,
    "Moving Away": 0,
    "Stationary": 0,
}

DEFAULT_COUNTS: Dict[str, Any] = {
    "vehicles": 0,
    "pedestrians": 0,
    "cars": 0,
    "motorcycles": 0,
    "bicycles": 0,
    "unique_vehicles": 0,
    "unique_pedestrians": 0,
    "directions": DEFAULT_DIRECTIONS.copy(),
    "active_tracks": [],
}


def _empty_counts() -> Dict[str, Any]:
    """Return a fresh copy of zeroed detection/tracking counts."""
    counts = DEFAULT_COUNTS.copy()
    counts["directions"] = DEFAULT_DIRECTIONS.copy()
    counts["active_tracks"] = []
    return counts


def load_styles(css_path: Path) -> None:
    """Inject the custom blue, white, and dark-blue CSS theme."""
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading lightweight YOLOv8n model...")
def get_cached_model():
    """Load and cache the pretrained YOLOv8n detector across reruns."""
    return load_yolo_model()


def init_session_state() -> None:
    """Initialize Streamlit session state keys for the integrated dashboard."""
    defaults = {
        "is_processing": False,
        "video_path": None,
        "uploaded_file_key": None,
        "uploaded_file_name": None,
        "counts": _empty_counts(),
        "last_frame_rgb": None,
        "status_message": "",
        "frame_progress": (0, 0),
        "confidence": 0.35,
        "processing_mode": "Tracking (ByteTrack)",
        "tracker": MovementTracker(),
        "risk": empty_risk_result(),
        "alert_manager": AlertManager(),
        "audio_enabled": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _cleanup_temp_video(path: Optional[str]) -> None:
    """Safely remove a temporary video file if it exists."""
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def _prepare_display_rgb(frame_bgr, max_width: int = 960):
    """Resize oversized frames for smooth Streamlit playback and convert to RGB."""
    height, width = frame_bgr.shape[:2]
    if width > max_width:
        scale = max_width / float(width)
        display_bgr = cv2.resize(
            frame_bgr,
            (max_width, max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        display_bgr = frame_bgr
    return cv2.cvtColor(display_bgr, cv2.COLOR_BGR2RGB)


def _reset_processing_outputs(status_message: str = "") -> None:
    """Reset counts, frame preview, progress, tracker, risk, and alerts."""
    st.session_state["is_processing"] = False
    st.session_state["counts"] = _empty_counts()
    st.session_state["last_frame_rgb"] = None
    st.session_state["status_message"] = status_message
    st.session_state["frame_progress"] = (0, 0)
    st.session_state["tracker"].reset()
    st.session_state["risk"] = empty_risk_result()
    st.session_state["alert_manager"].reset()


def _sync_uploaded_video(uploaded_file) -> None:
    """Persist the uploaded video to a temporary file when a new file is selected."""
    if uploaded_file is None:
        if st.session_state["video_path"] is not None:
            _cleanup_temp_video(st.session_state["video_path"])
        st.session_state["video_path"] = None
        st.session_state["uploaded_file_key"] = None
        st.session_state["uploaded_file_name"] = None
        _reset_processing_outputs("")
        return

    file_key = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state["uploaded_file_key"] == file_key and st.session_state["video_path"]:
        return

    _cleanup_temp_video(st.session_state["video_path"])
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(uploaded_file.getbuffer())
        temp_path = tmp_file.name

    st.session_state["video_path"] = temp_path
    st.session_state["uploaded_file_key"] = file_key
    st.session_state["uploaded_file_name"] = uploaded_file.name
    _reset_processing_outputs("Video ready. Click Start Processing to begin.")


def render_sidebar() -> str:
    """Render the dark-blue navigation sidebar and return the selected page."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <p class="sidebar-brand-title">Collision Risk Monitor</p>
                <p class="sidebar-brand-sub">Pedestrian Safety Dashboard</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=[
                "Dashboard Overview",
                "Video Upload",
                "Risk Indicators",
                "Alerts",
                "About Project",
            ],
            index=0,
        )

        st.divider()
        mode = st.session_state.get("processing_mode", "Tracking (ByteTrack)")
        proc_state = "Processing Frames" if st.session_state.get("is_processing") else "Standby"
        risk = st.session_state.get("risk", empty_risk_result())
        alert_mgr: AlertManager = st.session_state.get("alert_manager")
        warn_count = alert_mgr.get_warning_count() if alert_mgr is not None else 0
        st.markdown(
            f"""
            <div class="sidebar-status-box">
                <strong>Build:</strong> Phase 6 (Final Prototype)<br>
                <strong>Active Mode:</strong> {html.escape(mode)}<br>
                <strong>System Status:</strong> {proc_state}<br>
                <strong>Risk Score:</strong> {risk.get('score', 0)}/100 ({risk.get('level', 'SAFE')})<br>
                <strong>Warnings Logged:</strong> {warn_count}
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected_page


def render_header() -> None:
    """Render the project title and description banner."""
    st.markdown(
        """
        <div class="hero-banner">
            <span class="hero-badge">Phase 6 &bull; Integrated Collision Safety Prototype</span>
            <h1 class="hero-title">AI-Based Predictive Collision Risk Detection and Pedestrian Safety System</h1>
            <p class="hero-desc">
                End-to-end prototype combining YOLOv8n + OpenCV detection, ByteTrack multi-object
                tracking, movement direction analysis, experimental collision risk scoring (0&ndash;100),
                and live visual/audio warning alerts with timestamped event history.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _risk_style_classes(level: str) -> tuple:
    """Map risk level label to CSS card class, value text class, and hex bar color."""
    if level == "HIGH RISK":
        return "metric-high", "high-text", "#DC2626"
    if level == "CAUTION":
        return "metric-caution", "caution-text", "#EAB308"
    return "metric-safe", "safe-text", "#16A34A"


def render_kpi_cards_html(counts: Dict[str, Any], risk: Optional[Dict[str, Any]] = None, is_live: bool = False) -> str:
    """Build HTML for the three KPI summary cards."""
    mode = st.session_state.get("processing_mode", "Tracking (ByteTrack)")
    is_tracking = mode == "Tracking (ByteTrack)"
    risk_data = risk if risk is not None else st.session_state.get("risk", empty_risk_result())
    risk_level = risk_data.get("level", "SAFE")
    risk_score = int(risk_data.get("score", 0))
    card_cls, text_cls, _ = _risk_style_classes(risk_level)

    if is_tracking:
        v_sub = f"Tracked IDs seen: {counts.get('unique_vehicles', 0)}"
        p_sub = f"Tracked IDs seen: {counts.get('unique_pedestrians', 0)}"
        r_sub = f"Experimental Risk Score: {risk_score}/100"
    else:
        sub_text = (
            "Live YOLO frame count"
            if is_live
            else (
                "Last detected frame"
                if st.session_state.get("last_frame_rgb") is not None
                else "Awaiting video detection"
            )
        )
        v_sub = sub_text
        p_sub = sub_text
        r_sub = "Enable Tracking mode for risk score"

    return (
        f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin-bottom:0.5rem;">'
        f'<div class="metric-card">'
        f'<div class="metric-label">Vehicle Count</div>'
        f'<div class="metric-value">{counts.get("vehicles", 0)}</div>'
        f'<div class="metric-sub">{v_sub}</div>'
        f'</div>'
        f'<div class="metric-card metric-dark">'
        f'<div class="metric-label">Pedestrian Count</div>'
        f'<div class="metric-value">{counts.get("pedestrians", 0)}</div>'
        f'<div class="metric-sub">{p_sub}</div>'
        f'</div>'
        f'<div class="metric-card {card_cls}">'
        f'<div class="metric-label">Current Risk Level</div>'
        f'<div class="metric-value {text_cls}">{risk_level}</div>'
        f'<div class="metric-sub">{r_sub}</div>'
        f'</div>'
        f'</div>'
    )


def render_kpi_metrics(placeholder=None) -> None:
    """Render vehicle count, pedestrian count, and live current risk level."""
    counts = st.session_state.get("counts", DEFAULT_COUNTS)
    risk = st.session_state.get("risk", empty_risk_result())
    is_live = bool(st.session_state.get("is_processing"))
    if placeholder is None:
        st.markdown('<div class="section-heading">System Summary</div>', unsafe_allow_html=True)
        st.markdown(render_kpi_cards_html(counts, risk=risk, is_live=is_live), unsafe_allow_html=True)
    else:
        placeholder.markdown(render_kpi_cards_html(counts, risk=risk, is_live=is_live), unsafe_allow_html=True)


def render_risk_strip_html(risk: Dict[str, Any]) -> str:
    """Build HTML telemetry strip displaying risk score bar and metrics."""
    score = int(risk.get("score", 0))
    level = risk.get("level", "SAFE")
    _, _, bar_color = _risk_style_classes(level)
    dist_val = f"{risk['min_distance_px']:.0f} px" if risk.get("min_distance_px") is not None else "—"
    ttc_val = f"{risk['min_ttc']:.2f} s" if risk.get("min_ttc") is not None else "—"
    spd_val = f"{risk.get('max_speed_px_s', 0.0):.0f} px/s"
    intersections = int(risk.get("path_intersections", 0))
    pairs = int(risk.get("pairs_evaluated", 0))

    return (
        f'<div class="risk-strip">'
        f'<div class="risk-strip-header">'
        f'<span>Experimental Collision Risk Score</span>'
        f'<span style="color:{bar_color};">{score}/100 &bull; {level}</span>'
        f'</div>'
        f'<div class="risk-bar-bg">'
        f'<div class="risk-bar-fill" style="width:{score}%;background:{bar_color};"></div>'
        f'</div>'
        f'<div class="risk-strip-stats">'
        f'<span>Closest Dist: <strong>{dist_val}</strong></span>'
        f'<span>Min TTC: <strong>{ttc_val}</strong></span>'
        f'<span>Max Speed: <strong>{spd_val}</strong></span>'
        f'<span>Path Intersections: <strong>{intersections}</strong> / {pairs} pairs</span>'
        f'</div>'
        f'</div>'
    )


def render_breakdown_html(counts: Dict[str, Any], show_directions: bool = False) -> str:
    """Build HTML legend chips for road-user counts and movement directions."""
    html_parts = [
        '<div class="detection-legend">',
        f'<span class="det-chip"><span class="det-swatch swatch-car"></span>Cars: {counts.get("cars", 0)}</span>',
        f'<span class="det-chip"><span class="det-swatch swatch-moto"></span>Motorcycles: {counts.get("motorcycles", 0)}</span>',
        f'<span class="det-chip"><span class="det-swatch swatch-bike"></span>Bicycles: {counts.get("bicycles", 0)}</span>',
        f'<span class="det-chip"><span class="det-swatch swatch-ped"></span>Pedestrians: {counts.get("pedestrians", 0)}</span>',
        '</div>',
    ]

    if show_directions:
        dirs = counts.get("directions", DEFAULT_DIRECTIONS)
        html_parts.extend(
            [
                '<div class="dir-legend">',
                f'<span class="dir-chip dir-chip-approach">&darr; Approaching: {dirs.get("Approaching", 0)}</span>',
                f'<span class="dir-chip dir-chip-away">&uarr; Moving Away: {dirs.get("Moving Away", 0)}</span>',
                f'<span class="dir-chip">&larr; Left: {dirs.get("Left", 0)}</span>',
                f'<span class="dir-chip">&rarr; Right: {dirs.get("Right", 0)}</span>',
                f'<span class="dir-chip">&bull; Stationary: {dirs.get("Stationary", 0)}</span>',
                '</div>',
            ]
        )

    return "".join(html_parts)


def _start_processing_callback() -> None:
    """Enable live detection/tracking/risk/alert pipeline when Start Processing is clicked."""
    if st.session_state.get("video_path") is not None:
        st.session_state["is_processing"] = True
        st.session_state["tracker"].reset()
        st.session_state["risk"] = empty_risk_result()
        st.session_state["alert_manager"].reset()
        mode = st.session_state.get("processing_mode", "Tracking (ByteTrack)")
        st.session_state["status_message"] = (
            "Running ByteTrack tracking, risk estimation & live alerts..."
            if mode == "Tracking (ByteTrack)"
            else "Running YOLO object detection..."
        )


def _stop_processing_callback() -> None:
    """Stop live processing when Stop is clicked."""
    st.session_state["is_processing"] = False
    st.session_state["status_message"] = "Processing stopped by user."


def render_video_upload(kpi_placeholder=None, risk_placeholder=None, alert_placeholder=None) -> None:
    """Render the MP4/AVI uploader, mode/Start/Stop controls, and live video view."""
    st.markdown(
        '<div class="section-heading">Road Video Detection &amp; Tracking</div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload a road video file (MP4 or AVI)",
        type=["mp4", "avi"],
        help="Supported formats: MP4 and AVI. Uses YOLOv8n + OpenCV + ByteTrack.",
    )
    _sync_uploaded_video(uploaded_file)

    video_path = st.session_state.get("video_path")

    # Mode selector + Confidence row
    opt_col1, opt_col2 = st.columns([1.2, 1])
    with opt_col1:
        prev_mode = st.session_state.get("processing_mode", "Tracking (ByteTrack)")
        mode = st.selectbox(
            "Processing Mode",
            options=["Tracking (ByteTrack)", "Detection Only"],
            index=0 if prev_mode == "Tracking (ByteTrack)" else 1,
            disabled=bool(st.session_state.get("is_processing", False)),
            help="Tracking runs detection, ByteTrack IDs, risk estimation, and alerts; Detection Only runs Phase 2 mode.",
        )
        if mode != prev_mode and not st.session_state.get("is_processing", False):
            st.session_state["processing_mode"] = mode
            _reset_processing_outputs(
                "Mode changed. Click Start Processing to run."
                if video_path is not None
                else ""
            )
            st.rerun()
        st.session_state["processing_mode"] = mode
    with opt_col2:
        confidence = st.slider(
            "Confidence",
            min_value=0.15,
            max_value=0.90,
            value=float(st.session_state.get("confidence", 0.35)),
            step=0.05,
        )
        st.session_state["confidence"] = confidence

    # Start / Stop controls (callbacks update state before buttons render)
    ctrl_col1, ctrl_col2 = st.columns(2)
    with ctrl_col1:
        st.button(
            "Start Processing",
            type="primary",
            use_container_width=True,
            disabled=(video_path is None) or bool(st.session_state.get("is_processing", False)),
            on_click=_start_processing_callback,
        )
    with ctrl_col2:
        st.button(
            "Stop",
            type="secondary",
            use_container_width=True,
            disabled=not bool(st.session_state.get("is_processing", False)),
            on_click=_stop_processing_callback,
        )

    audio_enabled = st.checkbox(
        "Enable Audio Warnings (CAUTION / HIGH RISK)",
        value=bool(st.session_state.get("audio_enabled", False)),
        help="Plays a short alert tone only when the risk level changes (with cooldown to prevent spam).",
    )
    st.session_state["audio_enabled"] = audio_enabled

    # Clear message when no video is uploaded
    if video_path is None:
        st.markdown(
            """
            <div class="upload-warning">
                <strong>No video uploaded.</strong> Please upload a road video in
                <strong>MP4</strong> or <strong>AVI</strong> format above to enable
                YOLO detection and ByteTrack movement tracking.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    safe_name = html.escape(st.session_state.get("uploaded_file_name") or "uploaded video")
    st.markdown(
        f"""
        <div class="upload-placeholder">
            <strong>Loaded video:</strong> {safe_name}
        </div>
        """,
        unsafe_allow_html=True,
    )

    is_tracking = mode == "Tracking (ByteTrack)"
    breakdown_placeholder = st.empty()
    risk_strip_placeholder = st.empty()
    audio_placeholder = st.empty()
    status_placeholder = st.empty()
    progress_placeholder = st.empty()
    frame_placeholder = st.empty()

    counts = st.session_state.get("counts", DEFAULT_COUNTS)
    risk = st.session_state.get("risk", empty_risk_result())
    breakdown_placeholder.markdown(
        render_breakdown_html(counts, show_directions=is_tracking),
        unsafe_allow_html=True,
    )
    if is_tracking:
        risk_strip_placeholder.markdown(render_risk_strip_html(risk), unsafe_allow_html=True)

    if st.session_state.get("status_message"):
        msg = st.session_state["status_message"]
        if msg.startswith("Processing complete"):
            status_placeholder.success(msg)
        elif msg.startswith("Error:"):
            status_placeholder.error(msg)
        else:
            status_placeholder.info(msg)

    if not st.session_state.get("is_processing", False):
        if st.session_state.get("last_frame_rgb") is not None:
            frame_placeholder.image(
                st.session_state["last_frame_rgb"],
                channels="RGB",
                caption="Last processed frame",
                **_IMAGE_WIDTH_KWARGS,
            )
            current_idx, total_idx = st.session_state.get("frame_progress", (0, 0))
            if total_idx > 0:
                progress_placeholder.progress(min(1.0, current_idx / total_idx))
        return

    # Run integrated frame-by-frame detection / tracking / risk / alert pipeline
    try:
        model = get_cached_model()
        cap = open_video_capture(video_path)
    except Exception as exc:
        st.session_state["is_processing"] = False
        status_placeholder.error(f"Could not start processing: {exc}")
        return

    tracker: MovementTracker = st.session_state["tracker"]
    alert_mgr: AlertManager = st.session_state["alert_manager"]
    if is_tracking:
        reset_model_tracker(model)
        tracker.reset()
        alert_mgr.reset()

    meta = get_video_metadata(cap)
    total_frames = int(meta["frame_count"])
    raw_fps = float(meta["fps"])
    effective_fps = max(1.0, raw_fps / float(FRAME_SKIP))
    raw_frame_idx = 0
    processed_idx = 0
    finished_naturally = False
    empty_video_error = False
    start_wall = time.perf_counter()

    # Cache last pushed HTML and timestamps to minimize Streamlit WebSocket traffic
    last_kpi_html = ""
    last_risk_html = ""
    last_alert_html = ""
    last_breakdown_html = ""
    last_strip_html = ""
    last_ui_push = 0.0
    last_progress_push = 0.0

    try:
        while st.session_state.get("is_processing", False):
            # Use cap.grab() on skipped frames to avoid unnecessary BGR decoding
            if raw_frame_idx > 0 and FRAME_SKIP > 1:
                eof_during_skip = False
                for _ in range(FRAME_SKIP - 1):
                    if not cap.grab():
                        eof_during_skip = True
                        break
                    raw_frame_idx += 1
                if eof_during_skip:
                    st.session_state["is_processing"] = False
                    if is_tracking:
                        last_risk = st.session_state.get("risk", empty_risk_result())
                        st.session_state["status_message"] = (
                            f"Processing complete ({processed_idx} frames analyzed, every {FRAME_SKIP}nd frame). "
                            f"Unique vehicles: {len(tracker.unique_vehicle_ids)} | "
                            f"Unique pedestrians: {len(tracker.unique_pedestrian_ids)} | "
                            f"Final risk: {last_risk['level']} ({last_risk['score']}/100)."
                        )
                    else:
                        st.session_state["status_message"] = (
                            f"Processing complete ({processed_idx} frames analyzed, every {FRAME_SKIP}nd frame)."
                        )
                    finished_naturally = True
                    break

            ret, frame_bgr = cap.read()
            if not ret:
                st.session_state["is_processing"] = False
                if processed_idx == 0:
                    st.session_state["status_message"] = (
                        "Error: Could not read any frames from the uploaded video file. "
                        "Please upload a valid MP4 or AVI video."
                    )
                    empty_video_error = True
                elif is_tracking:
                    last_risk = st.session_state.get("risk", empty_risk_result())
                    st.session_state["status_message"] = (
                        f"Processing complete ({processed_idx} frames analyzed, every {FRAME_SKIP}nd frame). "
                        f"Unique vehicles: {len(tracker.unique_vehicle_ids)} | "
                        f"Unique pedestrians: {len(tracker.unique_pedestrian_ids)} | "
                        f"Final risk: {last_risk['level']} ({last_risk['score']}/100)."
                    )
                else:
                    st.session_state["status_message"] = (
                        f"Processing complete ({processed_idx} frames analyzed, every {FRAME_SKIP}nd frame)."
                    )
                finished_naturally = True
                break

            raw_frame_idx += 1
            processed_idx += 1

            # Downscale to 640x360 once before inference, tracking, and display
            frame_resized = resize_for_processing(frame_bgr, PROCESS_WIDTH, PROCESS_HEIGHT)

            if is_tracking:
                annotated_bgr, counts = tracker.track_frame(
                    frame_resized,
                    model=model,
                    confidence=confidence,
                    imgsz=DEFAULT_IMGSZ,
                    copy_frame=False,
                )
                risk = analyze_collision_risk(
                    active_tracks=counts.get("active_tracks", []),
                    frame_width=PROCESS_WIDTH,
                    frame_height=PROCESS_HEIGHT,
                    fps=effective_fps,
                )
                annotated_bgr = draw_risk_overlay(annotated_bgr, risk)
                alert_state = alert_mgr.update(risk, audio_enabled=audio_enabled)
            else:
                annotated_bgr, det_counts = detect_frame(
                    frame_resized,
                    model=model,
                    confidence=confidence,
                    imgsz=DEFAULT_IMGSZ,
                    copy_frame=False,
                )
                counts = _empty_counts()
                counts.update(det_counts)
                risk = empty_risk_result()
                alert_state = alert_mgr.get_state()

            display_rgb = _prepare_display_rgb(annotated_bgr, max_width=PROCESS_WIDTH)

            st.session_state["counts"] = counts
            st.session_state["risk"] = risk
            st.session_state["last_frame_rgb"] = display_rgb
            st.session_state["frame_progress"] = (raw_frame_idx, total_frames)

            # Always push alerts immediately on transitions; throttle other HTML widgets
            now_wall = time.perf_counter()
            should_push_ui = (
                processed_idx == 1
                or alert_state.get("changed")
                or (now_wall - last_ui_push) >= UI_UPDATE_INTERVAL_S
            )

            if alert_placeholder is not None and (alert_state.get("changed") or processed_idx == 1):
                alert_html = render_alert_panel_html(alert_state)
                if alert_html != last_alert_html:
                    alert_placeholder.markdown(alert_html, unsafe_allow_html=True)
                    last_alert_html = alert_html

            if is_tracking and alert_state.get("play_audio"):
                audio_placeholder.markdown(
                    get_audio_html(alert_state["audio_level"], alert_state["audio_token"]),
                    unsafe_allow_html=True,
                )

            if should_push_ui:
                last_ui_push = now_wall
                if kpi_placeholder is not None:
                    kpi_html = render_kpi_cards_html(counts, risk=risk, is_live=True)
                    if kpi_html != last_kpi_html:
                        kpi_placeholder.markdown(kpi_html, unsafe_allow_html=True)
                        last_kpi_html = kpi_html

                if risk_placeholder is not None:
                    risk_html = render_risk_indicators_html(active_level=risk["level"])
                    if risk_html != last_risk_html:
                        risk_placeholder.markdown(risk_html, unsafe_allow_html=True)
                        last_risk_html = risk_html

                if alert_placeholder is not None:
                    alert_html = render_alert_panel_html(alert_state)
                    if alert_html != last_alert_html:
                        alert_placeholder.markdown(alert_html, unsafe_allow_html=True)
                        last_alert_html = alert_html

                breakdown_html = render_breakdown_html(counts, show_directions=is_tracking)
                if breakdown_html != last_breakdown_html:
                    breakdown_placeholder.markdown(breakdown_html, unsafe_allow_html=True)
                    last_breakdown_html = breakdown_html

                if is_tracking:
                    strip_html = render_risk_strip_html(risk)
                    if strip_html != last_strip_html:
                        risk_strip_placeholder.markdown(strip_html, unsafe_allow_html=True)
                        last_strip_html = strip_html

            elapsed = max(0.001, now_wall - start_wall)
            eff_fps = raw_frame_idx / elapsed
            frame_label = (
                f"Frame {raw_frame_idx}"
                + (f" / {total_frames}" if total_frames > 0 else "")
            )
            frame_placeholder.image(
                display_rgb,
                channels="RGB",
                caption=(
                    f"{frame_label} | {eff_fps:.1f} eff FPS | "
                    f"{PROCESS_WIDTH}x{PROCESS_HEIGHT} | imgsz={DEFAULT_IMGSZ} | 1/{FRAME_SKIP} frames"
                ),
                **_IMAGE_WIDTH_KWARGS,
            )
            if total_frames > 0 and (processed_idx == 1 or (now_wall - last_progress_push) >= 0.25):
                progress_placeholder.progress(min(1.0, raw_frame_idx / total_frames))
                last_progress_push = now_wall
    finally:
        cap.release()

    if empty_video_error:
        status_placeholder.error(st.session_state["status_message"])
    elif finished_naturally:
        st.rerun()


def render_risk_indicators_html(active_level: str = "SAFE") -> str:
    """Build HTML for the three risk indicator cards, highlighting the active one."""
    safe_cls = "risk-card risk-card-safe risk-card-active-safe" if active_level == "SAFE" else "risk-card risk-card-safe"
    caut_cls = "risk-card risk-card-caution risk-card-active-caution" if active_level == "CAUTION" else "risk-card risk-card-caution"
    high_cls = "risk-card risk-card-high risk-card-active-high" if active_level == "HIGH RISK" else "risk-card risk-card-high"

    safe_badge = '<span class="risk-active-badge">Active</span>' if active_level == "SAFE" else ""
    caut_badge = '<span class="risk-active-badge">Active</span>' if active_level == "CAUTION" else ""
    high_badge = '<span class="risk-active-badge">Active</span>' if active_level == "HIGH RISK" else ""

    return (
        '<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;">'
        f'<div class="{safe_cls}">'
        f'{safe_badge}'
        '<div class="risk-title risk-title-safe"><span class="risk-dot dot-safe"></span>SAFE</div>'
        '<p class="risk-desc">Score 0&ndash;34: Low proximity or diverging trajectories with no immediate intersection.</p>'
        '</div>'
        f'<div class="{caut_cls}">'
        f'{caut_badge}'
        '<div class="risk-title risk-title-caution"><span class="risk-dot dot-caution"></span>CAUTION</div>'
        '<p class="risk-desc">Score 35&ndash;64: Moderate proximity, closing speed, or potential path intersection.</p>'
        '</div>'
        f'<div class="{high_cls}">'
        f'{high_badge}'
        '<div class="risk-title risk-title-high"><span class="risk-dot dot-high"></span>HIGH RISK</div>'
        '<p class="risk-desc">Score 65&ndash;100: Close distance with low TTC or direct intersecting path.</p>'
        '</div>'
        '</div>'
    )


def render_risk_indicators(placeholder=None) -> None:
    """Render the three risk level indicators with live active highlight."""
    active_level = st.session_state.get("risk", empty_risk_result()).get("level", "SAFE")
    if placeholder is None:
        st.markdown('<div class="section-heading">Risk Level Indicators</div>', unsafe_allow_html=True)
        st.markdown(render_risk_indicators_html(active_level=active_level), unsafe_allow_html=True)
    else:
        placeholder.markdown(render_risk_indicators_html(active_level=active_level), unsafe_allow_html=True)


def render_alert_panel_html(alert_state: Dict[str, Any]) -> str:
    """Build HTML for the live warning banner and timestamped event log."""
    level = alert_state.get("level", "SAFE")
    score = int(alert_state.get("score", 0))
    message = html.escape(alert_state.get("message", "Normal movement."))
    events = alert_state.get("events", [])
    warning_count = int(alert_state.get("warning_count", 0))

    if level == "HIGH RISK":
        panel_cls, banner_cls, pill_cls, dot_cls = (
            "alert-panel alert-panel-high",
            "alert-banner alert-banner-high",
            "alert-pill alert-pill-high",
            "dot-high",
        )
    elif level == "CAUTION":
        panel_cls, banner_cls, pill_cls, dot_cls = (
            "alert-panel alert-panel-caution",
            "alert-banner alert-banner-caution",
            "alert-pill alert-pill-caution",
            "dot-caution",
        )
    else:
        panel_cls, banner_cls, pill_cls, dot_cls = (
            "alert-panel alert-panel-safe",
            "alert-banner alert-banner-safe",
            "alert-pill alert-pill-safe",
            "dot-safe",
        )

    pill_label = (
        f"{warning_count} Warning{'s' if warning_count != 1 else ''} Logged"
        if warning_count > 0
        else "0 Warnings Logged"
    )

    parts = [
        f'<div class="{panel_cls}">',
        '<div class="alert-header">',
        '<p class="alert-title">System Notifications</p>',
        f'<span class="{pill_cls}">{pill_label}</span>',
        '</div>',
        f'<div class="{banner_cls}">',
        f'<span><span class="risk-dot {dot_cls}"></span>{html.escape(level)}: {message}</span>',
        f'<span style="font-size:0.8rem;opacity:0.85;">{score}/100</span>',
        '</div>',
        '<div class="alert-log-title">Recent Warning Events</div>',
    ]

    if not events:
        parts.append(
            '<div class="alert-item">'
            '<strong>No risk transitions yet.</strong> Events are recorded automatically '
            'with timestamps whenever the risk level changes.'
            '</div>'
        )
    else:
        for evt in events:
            evt_level = evt.get("level", "SAFE")
            evt_cls = (
                "alert-event alert-event-high"
                if evt_level == "HIGH RISK"
                else ("alert-event alert-event-caution" if evt_level == "CAUTION" else "alert-event alert-event-safe")
            )
            parts.append(
                f'<div class="{evt_cls}">'
                f'<div class="alert-event-meta">'
                f'<strong>{html.escape(evt_level)} (Score {int(evt.get("score", 0))})</strong>'
                f'<span>{html.escape(evt.get("timestamp", ""))}</span>'
                f'</div>'
                f'{html.escape(evt.get("message", ""))}'
                f'</div>'
            )

    parts.append('</div>')
    return "".join(parts)


def render_alert_panel(placeholder=None) -> None:
    """Render the live alert notification panel and recent warning events."""
    alert_mgr: AlertManager = st.session_state["alert_manager"]
    alert_state = alert_mgr.get_state()
    if placeholder is None:
        st.markdown('<div class="section-heading">Alert Notification Panel</div>', unsafe_allow_html=True)
        st.markdown(render_alert_panel_html(alert_state), unsafe_allow_html=True)
    else:
        placeholder.markdown(render_alert_panel_html(alert_state), unsafe_allow_html=True)


def render_about_section() -> None:
    """Render project overview and complete 6-phase status summary."""
    st.markdown('<div class="section-heading">Project Overview</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="panel-card">
            <p class="panel-card-title">Complete Prototype (Phases 1&ndash;6)</p>
            <p class="panel-card-text">
                This application integrates all six development phases into a single lightweight
                Python + Streamlit prototype: dashboard design, MP4/AVI video upload with YOLOv8n
                and OpenCV detection, ByteTrack object tracking and movement direction analysis,
                pure-Python collision risk scoring (0&ndash;100) with TTC and path-intersection
                estimation, real-time visual and optional audio alerts with timestamped logging,
                and final integration with display performance optimization.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Phase Status</div>', unsafe_allow_html=True)
    phases = [
        ("Phase 1 — Dashboard & Project Structure", "Streamlit UI, blue/white/dark-blue theme, KPIs, risk indicators, and alert panel.", False, "Done"),
        ("Phase 2 — Video Input & YOLO Detection", "MP4/AVI upload, OpenCV processing, YOLOv8n detection, live counts, Start/Stop.", False, "Done"),
        ("Phase 3 — Object Tracking & Movement Analysis", "ByteTrack IDs, position history, motion trails, direction estimation, tracked counts.", False, "Done"),
        ("Phase 4 — Collision Risk Estimation", "Distance, speed, path intersection, TTC, experimental risk score (0–100).", False, "Done"),
        ("Phase 5 — Alert & Warning System", "Live SAFE/CAUTION/HIGH RISK alerts, optional audio with cooldown, timestamped log.", False, "Done"),
        ("Phase 6 — Integration, Polish & Testing", "Bug fixes, live HTML diffing, display resize optimization, end-to-end verification.", True, "Complete"),
    ]

    for title, desc, is_active, tag_label in phases:
        row_class = "phase-row phase-row-active" if is_active else "phase-row"
        tag_class = "phase-tag tag-active" if is_active else "phase-tag tag-planned"
        st.markdown(
            f"""
            <div class="{row_class}">
                <div>
                    <div class="phase-name">{title}</div>
                    <div class="phase-desc">{desc}</div>
                </div>
                <span class="{tag_class}">{tag_label}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_footer() -> None:
    """Render a minimal footer."""
    st.markdown(
        """
        <div class="app-footer">
            AI-Based Predictive Collision Risk Detection and Pedestrian Safety System &bull; Phase 6 Integrated Prototype
        </div>
        """,
        unsafe_allow_html=True,
    )
