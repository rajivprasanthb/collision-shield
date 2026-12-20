"""Main entry point for the integrated Streamlit dashboard.

AI-Based Predictive Collision Risk Detection and Pedestrian Safety System.
Phase 6: Complete integrated prototype uniting Phases 1-5.
"""

from pathlib import Path
import streamlit as st

from modules.ui_components import (
    init_session_state,
    load_styles,
    render_about_section,
    render_alert_panel,
    render_footer,
    render_header,
    render_kpi_metrics,
    render_risk_indicators,
    render_sidebar,
    render_video_upload,
)

BASE_DIR = Path(__file__).resolve().parent
CSS_PATH = BASE_DIR / "assets" / "styles.css"


def main() -> None:
    """Configure page layout and render the selected dashboard view."""
    st.set_page_config(
        page_title="Collision Risk Detection & Pedestrian Safety",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    load_styles(CSS_PATH)
    selected_page = render_sidebar()
    render_header()

    if selected_page == "Dashboard Overview":
        st.markdown('<div class="section-heading">System Summary</div>', unsafe_allow_html=True)
        kpi_placeholder = st.empty()
        render_kpi_metrics(placeholder=kpi_placeholder)
        st.markdown('<div class="section-heading">Risk Level Indicators</div>', unsafe_allow_html=True)
        risk_placeholder = st.empty()
        render_risk_indicators(placeholder=risk_placeholder)
        left_col, right_col = st.columns([1.25, 0.9])
        with right_col:
            st.markdown('<div class="section-heading">Alert Notification Panel</div>', unsafe_allow_html=True)
            alert_placeholder = st.empty()
            render_alert_panel(placeholder=alert_placeholder)
        with left_col:
            render_video_upload(
                kpi_placeholder=kpi_placeholder,
                risk_placeholder=risk_placeholder,
                alert_placeholder=alert_placeholder,
            )
    elif selected_page == "Video Upload":
        st.markdown('<div class="section-heading">System Summary</div>', unsafe_allow_html=True)
        kpi_placeholder = st.empty()
        render_kpi_metrics(placeholder=kpi_placeholder)
        st.markdown('<div class="section-heading">Alert Notification Panel</div>', unsafe_allow_html=True)
        alert_placeholder = st.empty()
        render_alert_panel(placeholder=alert_placeholder)
        render_video_upload(kpi_placeholder=kpi_placeholder, alert_placeholder=alert_placeholder)
    elif selected_page == "Risk Indicators":
        render_kpi_metrics()
        render_risk_indicators()
    elif selected_page == "Alerts":
        render_alert_panel()
    elif selected_page == "About Project":
        render_about_section()

    render_footer()


if __name__ == "__main__":
    main()
