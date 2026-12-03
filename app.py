
import streamlit as st
from html import escape

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="yolo object detector AI",
    page_icon="^",
    layout="wide",
    initial_sidebar_state="collapsed"
)

from modules.detector import load_model, get_devices
from modules.image_processor import image_detection_page
from modules.video_processor import video_detection_page
from modules.webcam_processor import webcam_detection_page
from modules.analytics import analytics_page


# ==========================================
# PROFESSIONAL UI STYLING
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F6F5;
    color: #17211D;
}

[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"] {
    display: none !important;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stDecoration"] {
    display: none;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3, h4 {
    color: #172D26;
    font-weight: 700;
    letter-spacing: -0.5px;
}

p {
    line-height: 1.6;
}

/* Application header */

.app-header {
    background: #172D26;
    border: 1px solid #10231C;
    border-radius: 14px;
    padding: 25px 30px;
    margin-bottom: 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 5px 15px rgba(23,45,38,0.12);
}

.brand-name {
    color: #FFFFFF;
    font-size: 29px;
    font-weight: 750;
    letter-spacing: -1px;
}

.brand-name span {
    color: #9DD3B6;
}

.brand-caption {
    color: #A7C4B5;
    font-size: 11px;
    letter-spacing: 2px;
    margin-top: 5px;
}

.system-status {
    color: #D1E7DA;
    background: #263D33;
    border: 1px solid #527565;
    padding: 9px 15px;
    border-radius: 8px;
    font-size: 12px;
}

/* Navigation */

[data-testid="stSegmentedControl"] {
    background: #172D26;
    border: 1px solid #10231C;
    border-radius: 12px;
    padding: 9px;
    margin-bottom: 15px;
}

[data-testid="stSegmentedControl"] [role="group"] {
    display: flex;
    width: 100%;
    gap: 8px;
}

[data-testid="stSegmentedControl"] button {
    flex: 1;
    background: #172D26 !important;
    color: #D1E7DA !important;
    border: 1px solid transparent !important;
    border-radius: 8px !important;
    min-height: 46px;
    font-weight: 600;
}

[data-testid="stSegmentedControl"] button:hover {
    background: #345649 !important;
    color: #FFFFFF !important;
}

[data-testid="stSegmentedControl"]
button[aria-pressed="true"] {
    background: #426C59 !important;
    color: #FFFFFF !important;
    border: 1px solid #709681 !important;
}

/* Page heading */

.page-heading {
    padding: 20px 0;
    margin-bottom: 20px;
    border-bottom: 2px solid #34483D;
}

.breadcrumb {
    font-size: 11px;
    color: #68756F;
    letter-spacing: 1.5px;
    font-weight: 650;
    text-transform: uppercase;
}

.page-title {
    font-size: 32px;
    font-weight: 750;
    color: #172D26;
    margin-top: 8px;
    letter-spacing: -1px;
}

.page-description {
    color: #68756F;
    font-size: 14px;
    margin-top: 6px;
}

/* Information cards */

.info-card {
    background: #FFFFFF;
    border: 1px solid #52635A;
    border-top: 5px solid var(--accent);
    border-radius: 12px;
    padding: 20px;
    min-height: 130px;
    margin-bottom: 12px;
    box-shadow: 0 4px 10px rgba(23,45,38,0.06);
    transition: transform 0.2s ease;
}

.info-card:hover {
    transform: translateY(-2px);
}

.info-label {
    color: #52635A;
    font-size: 12px;
    font-weight: 650;
}

.info-value {
    color: #172D26;
    font-size: 26px;
    font-weight: 750;
    margin-top: 12px;
    letter-spacing: -0.6px;
}

.info-subtitle {
    color: #68756F;
    font-size: 11px;
    margin-top: 7px;
}

/* Settings panel */

[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #34483D;
    border-radius: 12px;
    overflow: hidden;
}

[data-testid="stExpander"] summary {
    background: #263D33 !important;
    color: #FFFFFF !important;
    padding: 15px 20px;
}

[data-testid="stExpander"] summary p {
    color: #FFFFFF !important;
    font-weight: 600;
}

[data-testid="stExpander"] summary svg {
    color: #FFFFFF !important;
}

/* Inputs */

[data-testid="stWidgetLabel"] p {
    color: #263D33;
    font-size: 13px;
    font-weight: 600;
}

[data-baseweb="select"] > div {
    background: #FFFFFF;
    border: 1px solid #87988E;
    border-radius: 8px;
}

/* Content containers */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border-color: #52635A !important;
    border-radius: 12px !important;
}

/* Upload area */

[data-testid="stFileUploaderDropzone"] {
    background: #F0F4F1;
    border: 2px dashed #52635A;
    border-radius: 12px;
    padding: 30px;
}

[data-testid="stFileUploaderDropzone"]:hover {
    background: #E8F1EC;
    border-color: #183D32;
}

/* Buttons */

.stButton > button,
.stDownloadButton > button {
    min-height: 44px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 650;
}

.stButton > button[kind="primary"] {
    background: #183D32 !important;
    color: #FFFFFF !important;
    border: 1px solid #10231C !important;
}

.stButton > button[kind="primary"]:hover {
    background: #345649 !important;
}

.stButton > button[kind="secondary"] {
    background: #FFFFFF;
    border: 1px solid #52635A;
    color: #263D33;
}

.stDownloadButton > button {
    background: #263D33 !important;
    color: #FFFFFF !important;
    border: 1px solid #183D32 !important;
}

/* Metrics */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #52635A;
    border-left: 5px solid #244C3B;
    border-radius: 10px;
    padding: 20px;
}

[data-testid="stMetricValue"] {
    color: #183D32;
    font-weight: 750;
}

/* Images and videos */

[data-testid="stImage"] img {
    border: 1px solid #52635A;
    border-radius: 10px;
}

[data-testid="stVideo"] video {
    border: 1px solid #52635A;
    border-radius: 10px;
}

/* Charts and tables */

[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #52635A;
    border-radius: 12px;
    padding: 8px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #52635A;
    border-radius: 10px;
    overflow: hidden;
}

/* Footer */

.app-footer {
    background: #172D26;
    border: 1px solid #10231C;
    border-radius: 12px;
    padding: 20px 25px;
    margin-top: 30px;
    color: #A7C4B5;
    font-size: 12px;
    display: flex;
    justify-content: space-between;
    gap: 15px;
}

@media (max-width: 768px) {

    .app-header {
        padding: 16px;
    }

    .brand-name {
        font-size: 22px;
    }

    .page-title {
        font-size: 26px;
    }

    .info-value {
        font-size: 21px;
    }

    .app-footer {
        flex-direction: column;
    }
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state["history"] = []


# ==========================================
# APPLICATION HEADER
# ==========================================

st.markdown("""
<div class="app-header">
<div>
<div class="brand-name">VisionTrack <span>AI</span></div>
<div class="brand-caption">COMPUTER VISION PLATFORM</div>
</div>
<div class="system-status">● Workspace Active</div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# HORIZONTAL NAVIGATION
# ==========================================

pages = [
    "Images",
    "Videos",
    "Live Camera",
    "Analytics"
]

if hasattr(st, "segmented_control"):

    page = st.segmented_control(
        "Navigation",
        options=pages,
        default="Images",
        selection_mode="single",
        label_visibility="collapsed",
        key="main_navigation"
    )

else:

    page = st.radio(
        "Navigation",
        pages,
        horizontal=True,
        label_visibility="collapsed"
    )

if page is None:
    page = "Images"


# ==========================================
# PAGE HEADINGS
# ==========================================

PAGE_INFO = {
    "Images": (
        "Image Detection",
        "Identify and analyze objects in uploaded images."
    ),
    "Videos": (
        "Video Intelligence",
        "Detect objects across individual video frames."
    ),
    "Live Camera": (
        "Live Camera Detection",
        "Real-time object detection using your webcam."
    ),
    "Analytics": (
        "Detection Analytics",
        "Explore detection statistics and model performance."
    )
}

title, description = PAGE_INFO[page]

st.markdown(
    f"""
<div class="page-heading">
<div class="breadcrumb">Workspace / {escape(page)}</div>
<div class="page-title">{escape(title)}</div>
<div class="page-description">{escape(description)}</div>
</div>
""",
    unsafe_allow_html=True
)


# ==========================================
# DEFAULT DETECTION SETTINGS
# ==========================================

PRESETS = {
    "Images": {
        "model": "yolov8m.pt",
        "confidence": 0.25,
        "iou": 0.50,
        "size": 960
    },
    "Videos": {
        "model": "yolov8s.pt",
        "confidence": 0.35,
        "iou": 0.50,
        "size": 640
    },
    "Live Camera": {
        "model": "yolov8n.pt",
        "confidence": 0.40,
        "iou": 0.45,
        "size": 480
    }
}


# ==========================================
# INFORMATION CARD
# ==========================================

def info_card(label, value, subtitle, accent):

    st.markdown(
        f"""
<div class="info-card" style="--accent:{accent};">
<div class="info-label">{escape(str(label))}</div>
<div class="info-value">{escape(str(value))}</div>
<div class="info-subtitle">{escape(str(subtitle))}</div>
</div>
""",
        unsafe_allow_html=True
    )


# ==========================================
# DETECTION CONFIGURATION
# ==========================================

def detection_configuration(mode):

    defaults = PRESETS[mode]

    prefix = mode.lower().replace(" ", "_")

    models = [
        "yolov8n.pt",
        "yolov8s.pt",
        "yolov8m.pt"
    ]

    resolutions = [
        320,
        480,
        640,
        960,
        1280,
        1536
    ]

    strategy = "Standard"
    augment = False
    use_sahi = False
    slice_size = 640
    overlap = 0.25

    with st.expander(
        "Detection Settings",
        expanded=False
    ):

        st.markdown("#### Model Configuration")

        a, b, c = st.columns(3)

        with a:

            model_name = st.selectbox(
                "Detection Model",
                models,
                index=models.index(defaults["model"]),
                key=f"{prefix}_model"
            )

        with b:

            confidence = st.slider(
                "Confidence Threshold",
                min_value=0.10,
                max_value=0.95,
                value=defaults["confidence"],
                step=0.05,
                key=f"{prefix}_confidence"
            )

        with c:

            iou = st.slider(
                "IoU Threshold",
                min_value=0.10,
                max_value=0.90,
                value=defaults["iou"],
                step=0.05,
                key=f"{prefix}_iou"
            )

        d, e = st.columns(2)

        with d:

            image_size = st.selectbox(
                "Inference Resolution",
                resolutions,
                index=resolutions.index(defaults["size"]),
                key=f"{prefix}_size"
            )

        with e:

            device = st.selectbox(
                "Processing Device",
                get_devices(),
                key=f"{prefix}_device"
            )

        # Image-specific detection options

        if mode == "Images":

            st.divider()

            st.markdown("#### Detection Strategy")

            strategy = st.selectbox(
                "Inference Method",
                [
                    "Standard",
                    "Enhanced (TTA)",
                    "Small Objects (SAHI)"
                ],
                index=1,
                key="image_strategy"
            )

            augment = strategy == "Enhanced (TTA)"

            use_sahi = strategy == "Small Objects (SAHI)"

            if use_sahi:

                x, y = st.columns(2)

                with x:

                    slice_size = st.selectbox(
                        "Slice Size",
                        [320, 480, 640, 960],
                        index=2
                    )

                with y:

                    overlap = st.slider(
                        "Slice Overlap",
                        0.10,
                        0.50,
                        0.25,
                        0.05
                    )

                st.caption(
                    "Recommended for small and distant objects."
                )

        # Load detection model

        try:

            model, lock = load_model(model_name)

        except Exception as error:

            st.error(f"Model loading failed: {error}")

            st.exception(error)

            st.stop()

        # Object filtering

        st.divider()

        selected_classes = st.multiselect(
            "Object Class Filter",
            options=list(model.names.values()),
            placeholder="All supported object categories",
            key=f"{prefix}_classes"
        )

        class_ids = [
            class_id
            for class_id, name in model.names.items()
            if name in selected_classes
        ] if selected_classes else None

        st.success(
            f"Model ready | Device: {device.upper()}"
        )

    settings = {
        "confidence": confidence,
        "iou": iou,
        "image_size": image_size,
        "device": device,
        "classes": class_ids,
        "augment": augment,
        "use_sahi": use_sahi,
        "model_name": model_name,
        "slice_size": slice_size,
        "overlap": overlap
    }

    return model, lock, settings, strategy


# ==========================================
# CONFIGURATION CARDS
# ==========================================

def render_cards(settings, strategy):

    a, b, c, d = st.columns(4)

    strategy_labels = {
        "Standard": "Standard",
        "Enhanced (TTA)": "Enhanced",
        "Small Objects (SAHI)": "Sliced"
    }

    with a:

        info_card(
            "Detection Model",
            settings["model_name"].replace(".pt", "").upper(),
            "Pretrained YOLOv8",
            "#244C3B"
        )

    with b:

        info_card(
            "Confidence",
            f"{settings['confidence'] * 100:.0f}%",
            "Minimum detection score",
            "#584477"
        )

    with c:

        info_card(
            "Resolution",
            f"{settings['image_size']} px",
            "Inference input size",
            "#8A632C"
        )

    with d:

        info_card(
            "Inference Mode",
            strategy_labels.get(strategy, strategy),
            f"{settings['device'].upper()} processing",
            "#374151"
        )


# ==========================================
# APPLICATION PAGES
# ==========================================

try:

    if page == "Analytics":

        analytics_page()

    else:

        model, lock, settings, strategy = (
            detection_configuration(page)
        )

        render_cards(settings, strategy)

        with st.container(border=True):

            if page == "Images":

                image_detection_page(
                    model,
                    lock,
                    settings
                )

            elif page == "Videos":

                video_detection_page(
                    model,
                    lock,
                    settings
                )

            elif page == "Live Camera":

                webcam_detection_page(
                    model,
                    lock,
                    settings
                )

except Exception as error:

    st.error("An application error occurred.")

    st.exception(error)


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="app-footer">
<div><strong>VisionTrack AI</strong> | Computer Vision Platform</div>
<div>YOLOv8 · SAHI · OpenCV · Streamlit</div>
</div>
""", unsafe_allow_html=True)
