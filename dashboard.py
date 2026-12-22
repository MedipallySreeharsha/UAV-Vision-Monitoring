
import os
import pandas as pd
import streamlit as st

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="UAV VISION | FUTURISTIC CONTROL CENTER",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# FILE CONFIGURATION
# =====================================================

SUMMARY_FILE = "results/counting_summary.csv"
EVENTS_FILE = "results/counting_events.csv"
TRACKING_FILE = "results/tracking_report_v2.csv"

VIDEOS = {
    "Detection Feed": "output/detected_video.mp4",
    "Tracking Feed": "output/tracked_video_v2.mp4",
    "Counting Feed": "output/uav_counting_video.mp4"
}

# =====================================================
# FUTURISTIC UI STYLING
# =====================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background:
        radial-gradient(circle at 50% 0%, #10253c 0%, #080e1b 55%);
    color: #e5f7ff;
}

/* Content area */
.block-container {
    max-width: 1550px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #080f1c;
    border-right: 1px solid #123b55;
}

section[data-testid="stSidebar"] * {
    color: #d9efff;
}

/* Main headings */
h1, h2, h3 {
    color: #e8faff !important;
    letter-spacing: 0.5px;
}

h1 {
    font-weight: 900 !important;
    text-shadow: 0 0 14px rgba(0, 220, 255, 0.25);
}

h2 {
    border-bottom: 1px solid #16465f;
    padding-bottom: 10px;
}

/* Metric panels */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #10283c, #0a1728);
    border: 1px solid #087d9d;
    border-radius: 13px;
    padding: 20px;
    box-shadow: 0 0 12px rgba(0, 210, 255, 0.09);
}

div[data-testid="stMetricLabel"] {
    color: #8bbbd0 !important;
    font-size: 12px;
    font-weight: 700;
}

div[data-testid="stMetricValue"] {
    color: #28e4ff !important;
    font-weight: 900;
}

/* Custom neon panels */
.neon-panel {
    background: linear-gradient(145deg, #10263b, #0b1728);
    border: 1px solid #087e9e;
    border-radius: 13px;
    padding: 20px;
    margin-bottom: 12px;
    box-shadow: 0 0 12px rgba(0, 210, 255, 0.07);
}

.neon-title {
    color: #28e4ff;
    font-size: 16px;
    font-weight: 800;
    margin-bottom: 12px;
}

.neon-text {
    color: #b8d5e7;
    font-size: 13px;
    line-height: 1.9;
}

/* Status indicators */
.online {
    color: #40f5ae;
    font-weight: 800;
}

.offline {
    color: #ffbd69;
    font-weight: 800;
}

/* Buttons */
.stButton button,
.stDownloadButton button {
    background: linear-gradient(90deg, #075c83, #087eaa);
    color: white;
    border: 1px solid #28dfff;
    border-radius: 8px;
    font-weight: 700;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: #0b9fc6;
    color: white;
    border: 1px solid #8cf4ff;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid #16465f;
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #16465f;
}

/* Sidebar radio */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 10px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# DATA LOADING
# =====================================================

@st.cache_data
def load_csv(path):
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


summary = load_csv(SUMMARY_FILE)
events = load_csv(EVENTS_FILE)
tracking = load_csv(TRACKING_FILE)


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def get_total(column):
    if summary.empty or column not in summary.columns:
        return 0

    values = pd.to_numeric(
        summary[column],
        errors="coerce"
    ).fillna(0)

    return int(values.sum())


def download_csv(data, filename, label):
    if not data.empty:
        st.download_button(
            label=label,
            data=data.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv"
        )


def panel(title, content):
    st.markdown(
        f"""
        <div class="neon-panel">
            <div class="neon-title">{title}</div>
            <div class="neon-text">{content}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# METRICS
# =====================================================

total_count = get_total("Total")
down_count = get_total("Top_To_Bottom")
up_count = get_total("Bottom_To_Top")

tracking_records = len(tracking)

unique_tracks = 0

if (
    not tracking.empty
    and {"Track_ID", "Object"}.issubset(tracking.columns)
):
    unique_tracks = tracking[
        ["Object", "Track_ID"]
    ].drop_duplicates().shape[0]


average_confidence = 0

if not tracking.empty and "Confidence" in tracking.columns:
    confidence = pd.to_numeric(
        tracking["Confidence"],
        errors="coerce"
    ).dropna()

    if not confidence.empty:
        average_confidence = confidence.mean()


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("# 🚁 UAV VISION")
    st.caption("FUTURISTIC DRONE CONTROL")

    st.divider()

    st.markdown("### CONTROL MODULES")

    page = st.radio(
        "Navigation",
        [
            "Mission Control",
            "AI Surveillance",
            "Object Intelligence",
            "Tracking Center",
            "System Architecture"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### TELEMETRY STATUS")

    st.markdown(
        '<p class="online">● OFFLINE ANALYSIS COMPLETE</p>',
        unsafe_allow_html=True
    )

    st.caption("AI Detection: YOLO11 Nano")
    st.caption("Tracking Engine: ByteTrack")
    st.caption("Vision Engine: OpenCV")
    st.caption("Analytics: Streamlit")

    st.divider()

    if st.button("↻ REFRESH DATA", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()

    st.caption("UAV VISION SYSTEM")
    st.caption("Prototype Version 1.0")


# =====================================================
# TOP HEADER
# =====================================================

st.markdown("# 🚁 UAV VISION")

st.markdown(
    """
    <div style="
        color:#28dfff;
        font-size:13px;
        font-weight:700;
        letter-spacing:2px;">
        INTELLIGENT AERIAL SURVEILLANCE & MONITORING
    </div>

    <div style="
        color:#8ba9c0;
        font-size:12px;
        margin-top:8px;">
        COMPUTER VISION | OBJECT TRACKING | MISSION ANALYTICS
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# PAGE 1 - MISSION CONTROL
# =====================================================

if page == "Mission Control":

    st.header("◈ Mission Control Center")
    st.caption("Central command interface for UAV vision analytics.")

    # MAIN TELEMETRY

    a, b, c, d = st.columns(4)

    a.metric("OBJECTS COUNTED", total_count)
    b.metric("DOWNWARD MOVEMENT", down_count)
    c.metric("UPWARD MOVEMENT", up_count)
    d.metric("TRACKING RECORDS", tracking_records)

    st.write("")

    # SECONDARY TELEMETRY

    a, b, c = st.columns(3)

    a.metric("UNIQUE CLASS-ID PAIRS", unique_tracks)
    b.metric("AVERAGE TRACK CONFIDENCE",
             f"{average_confidence:.3f}")
    c.metric("VIDEO RESOLUTION", "3840 × 2160")

    st.divider()

    # CHARTS

    left, right = st.columns(2)

    with left:

        st.markdown("### ◈ Movement Intelligence")

        direction_data = pd.DataFrame({
            "Events": [down_count, up_count]
        }, index=["Top to Bottom", "Bottom to Top"])

        st.bar_chart(
            direction_data,
            horizontal=True,
            color="#19dfff"
        )

    with right:

        st.markdown("### ◈ Object Classification")

        if not tracking.empty and "Object" in tracking.columns:

            class_data = (
                tracking["Object"]
                .value_counts()
                .rename_axis("Object")
                .to_frame("Records")
            )

            st.bar_chart(
                class_data,
                horizontal=True,
                color="#168de2"
            )

        else:
            st.info("Classification information unavailable.")

    st.divider()

    # SUMMARY

    st.markdown("### ◈ Mission Summary")

    if not summary.empty:
        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.warning("Counting summary not available.")

    # MISSION MODULES

    st.markdown("### ◈ Intelligence Modules")

    x, y, z = st.columns(3)

    with x:
        panel(
            "01 | AI DETECTION",
            "YOLO11 Nano<br>"
            "Overlapping tiled inference<br>"
            "Non-Maximum Suppression"
        )

    with y:
        panel(
            "02 | OBJECT TRACKING",
            "ByteTrack association<br>"
            "Persistent tracking IDs<br>"
            "Frame-wise object monitoring"
        )

    with z:
        panel(
            "03 | MISSION ANALYTICS",
            "Virtual counting line<br>"
            "Directional movement<br>"
            "CSV data reporting"
        )


# =====================================================
# PAGE 2 - AI SURVEILLANCE
# =====================================================

elif page == "AI Surveillance":

    st.header("◈ AI Surveillance Center")
    st.caption("Review processed aerial video monitoring feeds.")

    selected_feed = st.selectbox(
        "SELECT VIDEO CHANNEL",
        list(VIDEOS.keys())
    )

    video_path = VIDEOS[selected_feed]

    if os.path.exists(video_path):

        st.markdown(
            f"""
            <div class="neon-panel">
                <div class="neon-title">
                    ● FEED AVAILABLE | {selected_feed.upper()}
                </div>
                <div class="neon-text">
                    Processed aerial video monitoring output
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.video(video_path)

        st.caption(f"Video source: {video_path}")

    else:
        st.error(f"Video file not found: {video_path}")

    st.divider()

    st.markdown("### ◈ Available Surveillance Channels")

    for name, path in VIDEOS.items():

        if os.path.exists(path):
            st.success(f"{name} — Available")
        else:
            st.warning(f"{name} — Not available")


# =====================================================
# PAGE 3 - OBJECT INTELLIGENCE
# =====================================================

elif page == "Object Intelligence":

    st.header("◈ Object Intelligence Center")
    st.caption("Directional counting and object movement analysis.")

    a, b, c = st.columns(3)

    a.metric("TOTAL CROSSINGS", total_count)
    b.metric("TOP TO BOTTOM", down_count)
    c.metric("BOTTOM TO TOP", up_count)

    st.divider()

    if not events.empty:

        st.markdown("### ◈ Crossing Event Distribution")

        direction_counts = (
            events["Direction"]
            .value_counts()
            .rename_axis("Direction")
            .to_frame("Events")
        )

        st.bar_chart(
            direction_counts,
            horizontal=True,
            color="#19dfff"
        )

        st.markdown("### ◈ Individual Object Events")

        st.dataframe(
            events,
            use_container_width=True,
            hide_index=True
        )

        download_csv(
            events,
            "counting_events.csv",
            "↓ DOWNLOAD EVENT REPORT"
        )

    else:
        st.info("No crossing events found.")

    st.divider()

    st.markdown("### ◈ Object Summary")

    if not summary.empty:

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        download_csv(
            summary,
            "counting_summary.csv",
            "↓ DOWNLOAD SUMMARY REPORT"
        )


# =====================================================
# PAGE 4 - TRACKING CENTER
# =====================================================

elif page == "Tracking Center":

    st.header("◈ Object Tracking Center")
    st.caption("Tracking identities, confidence and object records.")

    a, b = st.columns(2)

    a.metric("TRACKING RECORDS", tracking_records)
    b.metric("UNIQUE CLASS-ID PAIRS", unique_tracks)

    st.divider()

    if not tracking.empty:

        if "Object" in tracking.columns:

            st.markdown("### ◈ Object Class Records")

            class_data = (
                tracking["Object"]
                .value_counts()
                .rename_axis("Object")
                .to_frame("Records")
            )

            st.bar_chart(
                class_data,
                horizontal=True,
                color="#168de2"
            )

        if "Confidence" in tracking.columns:

            st.markdown("### ◈ Confidence Distribution")

            confidence = pd.to_numeric(
                tracking["Confidence"],
                errors="coerce"
            ).dropna()

            if not confidence.empty:

                confidence_bins = pd.cut(
                    confidence,
                    bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
                    include_lowest=True
                )

                st.bar_chart(
                    confidence_bins.value_counts().sort_index()
                )

                st.metric(
                    "AVERAGE CONFIDENCE",
                    f"{confidence.mean():.3f}"
                )

        st.markdown("### ◈ Tracking Database")

        st.dataframe(
            tracking,
            use_container_width=True,
            hide_index=True
        )

        download_csv(
            tracking,
            "tracking_report_v2.csv",
            "↓ DOWNLOAD TRACKING REPORT"
        )

    else:
        st.warning("Tracking report not found.")


# =====================================================
# PAGE 5 - SYSTEM ARCHITECTURE
# =====================================================

elif page == "System Architecture":

    st.header("◈ UAV System Architecture")
    st.caption("Technical overview of the computer vision prototype.")

    technology = pd.DataFrame({
        "SYSTEM COMPONENT": [
            "Programming",
            "Object Detection",
            "Tracking Engine",
            "Computer Vision",
            "Data Processing",
            "Dashboard",
            "Reporting"
        ],
        "TECHNOLOGY": [
            "Python",
            "YOLO11 Nano",
            "ByteTrack",
            "OpenCV",
            "NumPy / Pandas",
            "Streamlit",
            "CSV"
        ]
    })

    st.dataframe(
        technology,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("### ◈ Input Video Specifications")

    a, b, c = st.columns(3)

    a.metric("RESOLUTION", "3840 × 2160")
    b.metric("FRAME RATE", "30 FPS")
    c.metric("TOTAL FRAMES", "300")

    st.divider()

    st.markdown("### ◈ Processing Pipeline")

    pipeline = [
        "01. Aerial Video Input",
        "02. Frame Preprocessing",
        "03. Tiled Object Detection",
        "04. Non-Maximum Suppression",
        "05. ByteTrack Object Tracking",
        "06. Virtual Line-Crossing Detection",
        "07. Directional Object Counting",
        "08. CSV Reports and Video Output"
    ]

    for item in pipeline:
        st.markdown(
            f"""
            <div class="neon-panel" style="padding:12px 18px;">
                <span style="color:#29dfff;font-weight:700;">
                    {item}
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.markdown("### ◈ Prototype Performance")

    st.warning(
        "This implementation uses offline video processing. "
        "The current tiled detection and tracking pipeline "
        "achieved approximately 0.29 FPS on the tested system. "
        "It is not yet a real-time drone deployment."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#63849d;
        font-size:12px;
        padding:15px;
        letter-spacing:1px;">
        UAV VISION | FUTURISTIC CONTROL CENTER<br><br>
        PYTHON • YOLO11 NANO • BYTETRACK • OPENCV • STREAMLIT<br><br>
        AERIAL INTELLIGENCE AND COMPUTER VISION PROTOTYPE
    </div>
    """,
    unsafe_allow_html=True
)
