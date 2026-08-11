"""
AgriGuard AI — Streamlit application entry point.
Real-time crop disease detection + weather-aware agronomic advisory.
"""

from __future__ import annotations

from datetime import datetime

import streamlit as st
from PIL import Image

import config
from advisory import generate_advisory
from database import get_recent_scans, init_db, save_scan
from disease_detection import compute_health_score, detect_disease
from weather import WeatherAPIError, get_weather_for_location

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{config.APP_NAME} — Crop Health Dashboard",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — modern green agriculture theme
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 45%, #43a047 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(27, 94, 32, 0.25);
    }
    .main-header h1 { margin: 0; font-size: 2rem; font-weight: 700; color: white !important; }
    .main-header p  { margin: 0.4rem 0 0; opacity: 0.92; font-size: 1.05rem; }

    .metric-card {
        background: #ffffff;
        border: 1px solid #e8f5e9;
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.04);
        height: 100%;
    }
    .metric-card .label { font-size: 0.78rem; color: #558b2f; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; }
    .metric-card .value { font-size: 1.65rem; font-weight: 700; color: #1b5e20; margin-top: 0.25rem; }
    .metric-card .sub   { font-size: 0.85rem; color: #666; margin-top: 0.15rem; }

    .score-ring {
        text-align: center;
        padding: 1.5rem;
        border-radius: 16px;
        background: linear-gradient(180deg, #f1f8e9 0%, #ffffff 100%);
        border: 2px solid #c5e1a5;
    }
    .score-number { font-size: 3.2rem; font-weight: 800; line-height: 1; }
    .score-label  { font-size: 1rem; color: #33691e; font-weight: 600; margin-top: 0.5rem; }

    .section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #1b5e20;
        border-left: 4px solid #66bb6a;
        padding-left: 0.75rem;
        margin: 1.25rem 0 0.75rem;
    }

    .warning-box {
        background: #fff3e0;
        border-left: 4px solid #ef6c00;
        padding: 0.85rem 1rem;
        border-radius: 0 10px 10px 0;
        margin: 0.5rem 0;
        font-size: 0.92rem;
    }
    .success-box {
        background: #e8f5e9;
        border-left: 4px solid #2e7d32;
        padding: 0.85rem 1rem;
        border-radius: 0 10px 10px 0;
        margin: 0.5rem 0;
    }
    .danger-box {
        background: #ffebee;
        border-left: 4px solid #c62828;
        padding: 0.85rem 1rem;
        border-radius: 0 10px 10px 0;
        margin: 0.5rem 0;
    }

    .weather-icon { font-size: 2rem; }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f9fbe7 0%, #f1f8e9 100%);
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #2e7d32, #43a047) !important;
        border: none !important;
        font-weight: 600 !important;
        border-radius: 10px !important;
        padding: 0.6rem 1.5rem !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #1b5e20, #2e7d32) !important;
    }

    @media (max-width: 768px) {
        .main-header h1 { font-size: 1.5rem; }
        .score-number { font-size: 2.4rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _score_color(score: float) -> str:
    if score >= 75:
        return "#2e7d32"
    if score >= 50:
        return "#f9a825"
    if score >= 30:
        return "#ef6c00"
    return "#c62828"


def _risk_badge(level: str) -> str:
    colors = {"low": "#2e7d32", "moderate": "#ef6c00", "high": "#c62828"}
    color = colors.get(level, "#666")
    return f'<span style="background:{color};color:white;padding:3px 10px;border-radius:20px;font-size:0.8rem;font-weight:600;">{level.upper()}</span>'


def render_header():
    st.markdown(
        f"""
        <div class="main-header">
            <h1>🌾 {config.APP_NAME}</h1>
            <p>{config.APP_TAGLINE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> dict:
    st.sidebar.markdown("### ⚙️ Settings")

    demo_mode = st.sidebar.toggle(
        "Demo Mode",
        value=config.DEMO_MODE,
        help="Use sample weather data and mock disease detection — no API key needed.",
    )

    language_label = st.sidebar.selectbox(
        "Advisory Language",
        options=list(config.LANGUAGES.keys()),
        index=0,
    )
    language = config.LANGUAGES[language_label]

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📍 About")
    st.sidebar.info(
        f"**{config.APP_NAME}** v{config.APP_VERSION}\n\n"
        "Upload a crop leaf photo, select your crop and location, "
        "and get AI-powered disease diagnosis with weather-aware treatment guidance.\n\n"
        "Built for hackathon demo — replace mock detector with trained model for production."
    )

    api_status = "🟢 Connected" if config.WEATHER_API_KEY else "🟡 No API Key (use Demo Mode)"
    st.sidebar.markdown(f"**Weather API:** {api_status}")

    return {"demo_mode": demo_mode, "language": language}


def render_input_form() -> dict | None:
    st.markdown('<div class="section-title">📋 Field Analysis Input</div>', unsafe_allow_html=True)

    col_img, col_form = st.columns([1, 1.2])

    with col_img:
        uploaded = st.file_uploader(
            "Upload crop leaf photo",
            type=["jpg", "jpeg", "png", "webp"],
            help="Take a clear close-up photo of affected leaves in daylight.",
        )
        image = None
        if uploaded:
            image = Image.open(uploaded)
            st.image(image, caption="Uploaded leaf sample", use_container_width=True)
        else:
            st.markdown(
                """
                <div style="border:2px dashed #a5d6a7;border-radius:12px;padding:3rem 1rem;
                text-align:center;color:#558b2f;background:#f9fbe7;">
                📷 Drag & drop or click to upload<br>
                <small>JPG, PNG, WEBP supported</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_form:
        crop_type = st.selectbox("Crop Type", options=config.CROP_TYPES, index=0)

        location_mode = st.radio(
            "Location Input",
            ["Select State (India)", "City / Place Name", "Coordinates (lat, lon)"],
            horizontal=True,
        )

        location = ""
        lat, lon = None, None

        if location_mode == "Select State (India)":
            state = st.selectbox("State", options=config.INDIAN_STATES, index=1)
            if state != "Other / Custom":
                lat, lon = config.DEMO_LOCATIONS.get(state, (17.3850, 78.4867))
                location = state
            else:
                location = st.text_input("Enter city or place name", value="Hyderabad, IN")
        elif location_mode == "City / Place Name":
            location = st.text_input(
                "City or place name",
                value="Hyderabad, IN",
                placeholder="e.g. Vijayawada, IN",
            )
        else:
            coord_str = st.text_input(
                "Coordinates",
                value="17.3850, 78.4867",
                placeholder="latitude, longitude",
            )
            location = coord_str

        analyze = st.button("🔍 Analyze Crop Health", type="primary", use_container_width=True)

    if analyze:
        if image is None:
            st.error("Please upload a crop leaf photo before analyzing.")
            return None
        if not location.strip():
            st.error("Please enter a location.")
            return None
        return {
            "image": image,
            "crop_type": crop_type,
            "location": location.strip(),
            "lat": lat,
            "lon": lon,
        }
    return None


def render_weather_cards(weather):
    st.markdown('<div class="section-title">🌤️ Weather & Field Conditions</div>', unsafe_allow_html=True)

    if weather.is_demo:
        st.markdown(
            '<div class="warning-box">⚠️ <b>Demo Weather Data</b> — Enable live weather by setting OPENWEATHER_API_KEY in .env and turning off Demo Mode.</div>',
            unsafe_allow_html=True,
        )

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        (c1, "Temperature", f"{weather.temperature_c:.1f}°C", f"Feels like {weather.feels_like_c:.1f}°C"),
        (c2, "Humidity", f"{weather.humidity_pct:.0f}%", weather.description),
        (c3, "Wind", f"{weather.wind_speed_ms:.1f} m/s", f"Clouds {weather.cloudiness_pct:.0f}%"),
        (c4, "Rain (1h)", f"{weather.rain_1h_mm:.1f} mm", _risk_badge(weather.risk_level)),
    ]
    for col, label, value, sub in metrics:
        with col:
            sub_html = sub if "<span" in sub else f'<span class="sub">{sub}</span>'
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="label">{label}</div>
                    <div class="value">{value}</div>
                    {sub_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(f"📍 {weather.location_name} ({weather.latitude:.4f}, {weather.longitude:.4f})")

    if weather.forecast:
        st.markdown("**3-Day Outlook**")
        fc_cols = st.columns(len(weather.forecast))
        for col, day in zip(fc_cols, weather.forecast):
            with col:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="label">{day.get('day', '')}</div>
                        <div class="value">{day.get('temp_min', '–')}–{day.get('temp_max', '–')}°C</div>
                        <div class="sub">{day.get('description', '').title()}</div>
                        <div class="sub">Rain: {day.get('rain_mm', 0):.1f} mm</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_disease_card(detection):
    st.markdown('<div class="section-title">🔬 Disease Diagnosis</div>', unsafe_allow_html=True)

    status_class = "success-box" if detection.is_healthy else "danger-box"
    status_icon = "✅" if detection.is_healthy else "🦠"
    status_text = "Healthy Crop" if detection.is_healthy else f"Possible: {detection.disease}"

    st.markdown(
        f'<div class="{status_class}">{status_icon} <b>{status_text}</b> — Confidence: {detection.confidence:.0%}</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown(f"**Symptoms:** {detection.symptoms}")
        st.markdown(f"**Severity Level:** {detection.severity}/5")
        st.markdown(f"**Image Quality:** {detection.image_quality.title()}")
        st.markdown(f"**Detector:** `{detection.detector_mode}`")
        if detection.notes:
            st.caption(detection.notes)

    with c2:
        st.markdown("**Top Predictions**")
        for disease, conf in detection.all_predictions:
            st.progress(min(conf, 1.0), text=f"{disease}: {conf:.0%}")


def render_health_score(score: float, label: str):
    color = _score_color(score)
    st.markdown(
        f"""
        <div class="score-ring">
            <div class="score-number" style="color:{color}">{score:.0f}</div>
            <div class="score-label">{label}</div>
            <div style="color:#666;font-size:0.85rem;margin-top:0.3rem;">Crop Health / Risk Score (0–100)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_advisory(advisory):
    st.markdown('<div class="section-title">📋 Actionable Advisory</div>', unsafe_allow_html=True)

    for warning in advisory.warnings:
        st.markdown(f'<div class="warning-box">⚠️ {warning}</div>', unsafe_allow_html=True)

    st.markdown(f"**What's wrong:** {advisory.whats_wrong}")

    col_score, col_actions = st.columns([1, 2])

    with col_score:
        render_health_score(advisory.health_score, advisory.health_label)
        st.markdown(
            f"**Confidence:** {advisory.confidence:.0%} ({advisory.confidence_label})  \n"
            f"**Weather Risk:** {_risk_badge(advisory.weather_risk_level)}",
            unsafe_allow_html=True,
        )

    with col_actions:
        st.markdown("**Immediate Actions**")
        for action in advisory.immediate_actions:
            st.markdown(f"- {action}")

        st.markdown("**Treatment Guidance**")
        for item in advisory.treatment:
            st.markdown(f"- {item}")

    st.markdown("**⏰ Best / Safest Time to Act**")
    st.info(advisory.best_time_to_act)

    col_avoid, col_weather = st.columns(2)
    with col_avoid:
        st.markdown("**🚫 What NOT to Do**")
        for item in advisory.avoid:
            st.markdown(f"- {item}")

    with col_weather:
        st.markdown("**🌦️ Weather Risks**")
        for risk in advisory.weather_risks:
            st.markdown(f"- {risk}")


def render_history():
    st.markdown('<div class="section-title">📜 Recent Scan History</div>', unsafe_allow_html=True)
    scans = get_recent_scans(limit=8)
    if not scans:
        st.caption("No scans yet. Run your first analysis above.")
        return

    for scan in scans:
        demo_tag = " 🧪" if scan.get("demo_mode") else ""
        ts = scan.get("created_at", "")[:19].replace("T", " ")
        st.markdown(
            f"**#{scan['id']}** · {ts}{demo_tag} · **{scan['crop_type']}** · "
            f"{scan['location']} · {scan['disease_name']} ({scan['confidence']:.0%}) · "
            f"Score: {scan['health_score']:.0f}/100"
        )


def run_analysis(inputs: dict, settings: dict):
    with st.spinner("Analyzing crop image and fetching weather data..."):
        try:
            weather = get_weather_for_location(
                inputs["location"],
                lat=inputs.get("lat"),
                lon=inputs.get("lon"),
                location_name=inputs["location"],
                force_demo=settings["demo_mode"],
            )
        except WeatherAPIError as exc:
            st.error(f"Weather error: {exc}")
            if not settings["demo_mode"]:
                st.info("Tip: Enable **Demo Mode** in the sidebar to run without an API key.")
            return

        detection = detect_disease(
            inputs["image"],
            inputs["crop_type"],
            force_mock=settings["demo_mode"],
        )

        health_score = compute_health_score(detection, weather.risk_level)
        advisory = generate_advisory(
            detection,
            weather,
            inputs["crop_type"],
            health_score,
            language=settings["language"],
        )

        # Persist
        try:
            save_scan(
                crop_type=inputs["crop_type"],
                location=weather.location_name,
                latitude=weather.latitude,
                longitude=weather.longitude,
                disease_name=detection.disease,
                confidence=detection.confidence,
                health_score=health_score,
                weather_summary=weather.description,
                advisory={
                    "whats_wrong": advisory.whats_wrong,
                    "immediate_actions": advisory.immediate_actions,
                    "treatment": advisory.treatment,
                    "avoid": advisory.avoid,
                    "best_time_to_act": advisory.best_time_to_act,
                    "summary": advisory.summary,
                },
                language=settings["language"],
                demo_mode=settings["demo_mode"] or weather.is_demo,
            )
        except Exception as exc:
            st.warning(f"Could not save to history: {exc}")

        st.markdown("---")
        st.success(f"Analysis complete — {datetime.now().strftime('%H:%M:%S')}")

        render_weather_cards(weather)
        render_disease_card(detection)
        render_advisory(advisory)


def main():
    init_db()
    render_header()
    settings = render_sidebar()
    inputs = render_input_form()

    if inputs:
        run_analysis(inputs, settings)

    st.markdown("---")
    render_history()


if __name__ == "__main__":
    main()
