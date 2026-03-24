"""
╔══════════════════════════════════════════════════════════════════════╗
║   Sambhajinagar Road Safety AI — CSMC Government Portal             ║
║   Full-stack Streamlit app: Login · Dashboard · Detection · Nav     ║
║                                                                      ║
║   Install:  pip install streamlit ultralytics opencv-python          ║
║             pillow folium ultralyticsplus                            ║
║   Run:      streamlit run app.py                                     ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import cv2
import numpy as np
import folium
import time
import random
import datetime
import streamlit.components.v1 as components

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be the very first Streamlit call)
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sambhajinagar Road Safety AI | CSMC",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────
# SESSION STATE INITIALISATION
# ─────────────────────────────────────────────────────────────
_defaults = {
    "logged_in": False,
    "user_email": "",
    "detections": [],           # list of detection-result dicts
    "alert_acknowledged": False,
    "selected_route": "Naregaon Road",
}
for _k, _v in _defaults.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────
DEMO_EMAIL    = "admin@smc.in"
DEMO_PASSWORD = "safety2026"
GOOGLE_EMAIL  = "user@smc.gov.in"
CITY_LAT      = 19.8762
CITY_LON      = 75.3433
EMBLEM_URL    = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/0/0b/"
    "Maharashtra_State_Emblem.svg/1280px-Maharashtra_State_Emblem.svg.png"
)

# Route definitions: polyline + pre-loaded hazard markers
ROUTES = {
    "Naregaon Road": {
        "coords": [
            (19.880, 75.310), (19.878, 75.323), (19.876, 75.336),
            (19.874, 75.348), (19.872, 75.360),
        ],
        "potholes": [
            {"lat": 19.877, "lon": 75.328, "severity": "High",
             "desc": "Large pothole near Naregaon T-Junction"},
            {"lat": 19.873, "lon": 75.355, "severity": "Medium",
             "desc": "Multiple potholes near Naregaon Bus Stop"},
        ],
        "dogs": [
            {"lat": 19.875, "lon": 75.340, "desc": "Stray dog pack spotted near market"},
        ],
    },
    "Ahilyanagar Highway": {
        "coords": [
            (19.895, 75.295), (19.890, 75.315), (19.885, 75.335),
            (19.880, 75.355), (19.875, 75.375),
        ],
        "potholes": [
            {"lat": 19.887, "lon": 75.320, "severity": "Critical",
             "desc": "Deep pothole causing accidents — NH bypass"},
            {"lat": 19.878, "lon": 75.365, "severity": "Low",
             "desc": "Minor crack near highway exit ramp"},
        ],
        "dogs": [],
    },
    "Bajipura Ward": {
        "coords": [
            (19.862, 75.330), (19.864, 75.340), (19.866, 75.350),
            (19.868, 75.358), (19.870, 75.368),
        ],
        "potholes": [
            {"lat": 19.865, "lon": 75.345, "severity": "Medium",
             "desc": "Pothole near Bajipura Market entrance"},
        ],
        "dogs": [
            {"lat": 19.863, "lon": 75.335, "desc": "Stray dog near school zone"},
            {"lat": 19.869, "lon": 75.362, "desc": "Dog pack spotted on residential lane"},
        ],
    },
    "Custom Location": {"coords": [], "potholes": [], "dogs": []},
}

SEVERITY_COLOR = {
    "Critical": "#C62828",
    "High":     "#E53935",
    "Medium":   "#FB8C00",
    "Low":      "#43A047",
}

# Pre-loaded mock dashboard detections
MOCK_DETECTIONS = [
    {"time": "08:14 AM", "type": "🐕 Stray Dog",  "location": "Naregaon Road",
     "confidence": "94%", "status": "Alerted"},
    {"time": "08:31 AM", "type": "🕳️ Pothole",    "location": "Bajipura Ward",
     "confidence": "97%", "status": "PWD Notified"},
    {"time": "09:02 AM", "type": "🕳️ Pothole",    "location": "Ahilyanagar Highway",
     "confidence": "99%", "status": "Repair Scheduled"},
    {"time": "09:45 AM", "type": "🐕 Stray Dog",  "location": "Cidco Colony Road",
     "confidence": "88%", "status": "Animal Control Dispatched"},
    {"time": "10:17 AM", "type": "🕳️ Pothole",    "location": "Garkheda Road",
     "confidence": "95%", "status": "Under Review"},
]

# ─────────────────────────────────────────────────────────────
# GLOBAL CSS  —  minimalist government / Grok-inspired look
# ─────────────────────────────────────────────────────────────
GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700&display=swap');

/* Reset */
*, *::before, *::after { box-sizing: border-box; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #F7F9FC !important;
    font-family: 'DM Sans', system-ui, -apple-system, sans-serif !important;
    color: #0D1B2A;
}
[data-testid="stSidebar"]     { display: none !important; }
header[data-testid="stHeader"]{ display: none !important; }
.block-container { padding: 0 !important; max-width: 100% !important; }
[data-testid="stDecoration"]  { display: none !important; }

/* ── Top nav ──────────────────────────────── */
.csmc-nav {
    position: sticky; top: 0; z-index: 999;
    background: #003087;
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 2rem; height: 60px;
    box-shadow: 0 2px 14px rgba(0,48,135,.4);
}
.csmc-nav-brand { display: flex; align-items: center; gap: 12px; }
.csmc-nav-brand img { height: 36px; }
.csmc-nav-title { font-size: 1rem; font-weight: 600; color: #fff; line-height: 1.25; }
.csmc-nav-title small { font-size: .72rem; font-weight: 400; opacity: .7; display: block; }
.csmc-nav-right { display: flex; align-items: center; gap: 12px; }
.csmc-avatar {
    width: 34px; height: 34px; border-radius: 50%;
    background: #00C853; color: #003087;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: .88rem;
}
.csmc-user { color: #B3C8FF; font-size: .78rem; }

/* ── Login ────────────────────────────────── */
.login-bg {
    min-height: 100vh;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    background: linear-gradient(145deg, #001A5E 0%, #003087 55%, #004AAD 100%);
    padding: 2rem 1rem;
}
.login-card {
    background: #fff; border-radius: 20px;
    padding: 2.6rem 2.8rem; width: 100%; max-width: 500px;
    box-shadow: 0 28px 72px rgba(0,0,0,.38);
    animation: fadeUp .5s cubic-bezier(.22,1,.36,1) both;
}
.login-emblem { text-align: center; margin-bottom: 1rem; }
.login-emblem img { height: 68px; }
.login-corp {
    text-align: center; font-size: .8rem; font-weight: 700;
    letter-spacing: .8px; text-transform: uppercase;
    color: #003087; margin-bottom: .2rem;
}
.login-title { text-align: center; }
.login-title h1 { font-size: 1.65rem; font-weight: 700; color: #0D1B2A; margin: 0; }
.login-title p  { color: #64748B; font-size: .88rem; margin: .25rem 0 0; }
hr.divider { border: none; border-top: 1px solid #E2E8F0; margin: 1.3rem 0; }

/* ── Content wrapper ──────────────────────── */
.page-body { padding: 1.6rem 2.2rem; }

/* ── Stat cards ───────────────────────────── */
.stat-card {
    background: #fff; border-radius: 14px;
    padding: 1.2rem 1.4rem;
    box-shadow: 0 2px 12px rgba(0,48,135,.07);
    border: 1px solid #E8EEF7;
    transition: transform .2s, box-shadow .2s;
}
.stat-card:hover { transform: translateY(-3px); box-shadow: 0 8px 22px rgba(0,48,135,.13); }
.stat-val { font-size: 2.1rem; font-weight: 700; }
.stat-lbl { font-size: .8rem; color: #64748B; font-weight: 500; margin-top: .1rem; }

/* ── Section heading ──────────────────────── */
.sec-head {
    font-size: 1.15rem; font-weight: 700; color: #003087;
    margin: 1.5rem 0 .9rem;
    display: flex; align-items: center; gap: 8px;
}
.sec-head::after {
    content: ''; flex: 1; height: 2px;
    background: linear-gradient(90deg, #003087 0%, transparent 100%);
    border-radius: 2px;
}

/* ── Alert banners ────────────────────────── */
.alert-red {
    background: #FFF1F1; border: 2px solid #E53935;
    border-radius: 12px; padding: 1rem 1.4rem; color: #B71C1C; font-weight: 600;
    animation: pulse 1.8s ease-in-out infinite;
}
.alert-green {
    background: #F0FFF4; border: 2px solid #00C853;
    border-radius: 12px; padding: 1rem 1.4rem; color: #1B5E20; font-weight: 600;
}
.alert-orange {
    background: #FFF8E1; border: 2px solid #FB8C00;
    border-radius: 12px; padding: 1rem 1.4rem; color: #E65100; font-weight: 600;
}

/* ── Data table ───────────────────────────── */
.det-table { width: 100%; border-collapse: collapse; font-size: .87rem; }
.det-table th {
    background: #003087; color: #fff;
    padding: .65rem 1rem; text-align: left; font-weight: 600;
}
.det-table th:first-child { border-radius: 8px 0 0 0; }
.det-table th:last-child  { border-radius: 0 8px 0 0; }
.det-table td { padding: .6rem 1rem; border-bottom: 1px solid #E8EEF7; }
.det-table tr:last-child td { border-bottom: none; }
.det-table tr:hover td { background: #F0F4FF; }

/* ── Badges ───────────────────────────────── */
.badge {
    display: inline-block; padding: .18rem .65rem;
    border-radius: 20px; font-size: .74rem; font-weight: 600;
}
.b-dog  { background: #E8F5E9; color: #1B5E20; }
.b-hole { background: #FFEBEE; color: #B71C1C; }
.b-ok   { background: #E3F2FD; color: #0D47A1; }

/* ── Buttons ──────────────────────────────── */
div[data-testid="stButton"] button {
    border-radius: 9px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important; font-size: .88rem !important;
    transition: all .18s !important;
}
div[data-testid="stButton"] button:hover {
    filter: brightness(1.07) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px rgba(0,48,135,.22) !important;
}

/* ── Tabs ─────────────────────────────────── */
[data-testid="stTabs"] [role="tablist"] {
    gap: 2px; border-bottom: 2px solid #E2E8F0;
    padding: 0 2.2rem; background: #fff;
    box-shadow: 0 1px 6px rgba(0,48,135,.05);
}
[data-testid="stTabs"] [role="tab"] {
    font-weight: 600 !important; color: #64748B !important;
    padding: .82rem 1.2rem !important;
    border-bottom: 3px solid transparent !important;
    transition: all .18s !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #003087 !important;
    border-bottom: 3px solid #003087 !important;
    background: transparent !important;
}

/* ── Mini bar chart ───────────────────────── */
.mini-bar-wrap { background: #F8F9FB; border-radius: 10px; padding: 1rem; }
.mini-bar-lbl  { font-size: .77rem; color: #64748B; margin-bottom: .3rem; }
.mini-bar-bg   { background: #E2E8F0; border-radius: 4px; height: 8px; margin-bottom: .7rem; }
.mini-bar      { height: 8px; border-radius: 4px; }

/* ── Footer ───────────────────────────────── */
.csmc-footer {
    text-align: center; padding: 1.4rem;
    color: #94A3B8; font-size: .77rem;
    border-top: 1px solid #E2E8F0; margin-top: 2rem;
}

/* ── Animations ───────────────────────────── */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(24px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes pulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(229,57,53,.28); }
    50%       { box-shadow: 0 0 0 8px rgba(229,57,53,0); }
}
</style>
"""

# ─────────────────────────────────────────────────────────────
# SMALL HELPERS
# ─────────────────────────────────────────────────────────────

def now_str() -> str:
    return datetime.datetime.now().strftime("%d %b %Y, %I:%M %p")

def initials(email: str) -> str:
    return email[0].upper() if email else "U"

def record_detection(det_type: str, location: str, conf: float):
    """Push a detection result into session state."""
    st.session_state.detections.append({
        "time":       datetime.datetime.now().strftime("%I:%M %p"),
        "type":       "🐕 Stray Dog" if det_type == "dog" else "🕳️ Pothole",
        "location":   location,
        "confidence": f"{conf:.0f}%",
        "status":     "⚡ Just Detected",
    })

# ─────────────────────────────────────────────────────────────
# MODEL LOADING  (cached so they load only once)
# ─────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_dog_model():
    try:
        from ultralytics import YOLO as UltraYOLO
        return UltraYOLO("yolov8n.pt"), None
    except Exception as exc:
        return None, str(exc)


@st.cache_resource(show_spinner=False)
def load_pothole_model():
    try:
        from ultralyticsplus import YOLO as PlusYOLO
        m = PlusYOLO("keremberke/yolov8m-pothole-detection")
        m.overrides["conf"]          = 0.35
        m.overrides["iou"]           = 0.45
        m.overrides["agnostic_nms"]  = True
        m.overrides["max_det"]       = 20
        return m, None
    except Exception as exc:
        return None, str(exc)

# ─────────────────────────────────────────────────────────────
# VIDEO PROCESSING  (real YOLO inference on every 5th frame)
# ─────────────────────────────────────────────────────────────

def _draw_boxes(frame, boxes, label: str, bgr):
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, 2)
        tag = f"{label} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, .55, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 8, y1), bgr, -1)
        cv2.putText(frame, tag, (x1 + 4, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
    return frame


def process_video(video_bytes: bytes, dog_model, pothole_model,
                  prog_bar, status_txt, img_slot, location: str):
    """Run detection on every 5th frame of an uploaded video."""
    tmp = "/tmp/_csmc_video.mp4"
    with open(tmp, "wb") as f:
        f.write(video_bytes)

    cap   = cv2.VideoCapture(tmp)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fi = dog_n = pot_n = 0
    last_rgb = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        fi += 1
        if fi % 5 != 0:
            continue

        # Dog inference
        if dog_model:
            res = dog_model.predict(frame, device="cpu", verbose=False, classes=[16])
            if res[0].boxes and len(res[0].boxes):
                frame = _draw_boxes(frame, res[0].boxes, "Dog", (0, 200, 50))
                dog_n += len(res[0].boxes)
                record_detection("dog", location, float(res[0].boxes[0].conf[0]) * 100)

        # Pothole inference
        if pothole_model:
            res = pothole_model.predict(frame, device="cpu", verbose=False)
            if res[0].boxes and len(res[0].boxes):
                frame = _draw_boxes(frame, res[0].boxes, "Pothole", (30, 50, 210))
                pot_n += len(res[0].boxes)
                record_detection("pothole", location, float(res[0].boxes[0].conf[0]) * 100)

        last_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        prog_bar.progress(min(int(fi / total * 100), 100))
        status_txt.markdown(
            f"<small>Frame **{fi}/{total}** · 🐕 {dog_n} · 🕳️ {pot_n}</small>",
            unsafe_allow_html=True,
        )
        img_slot.image(last_rgb, use_container_width=True, caption=f"Frame {fi}")

    cap.release()
    return dog_n, pot_n, last_rgb

# ─────────────────────────────────────────────────────────────
# DEMO FRAME GENERATOR  (no real video needed)
# ─────────────────────────────────────────────────────────────

def make_demo_frame(label: str, color_rgb, fi: int) -> np.ndarray:
    """Synthesise an annotated frame for demo mode — no uploads required."""
    img = np.ones((480, 640, 3), dtype=np.uint8) * 240
    # Fake road
    cv2.rectangle(img, (0, 260), (640, 480), (120, 120, 120), -1)
    cv2.rectangle(img, (290, 260), (350, 480), (255, 255, 255), 2)  # road markings
    # Detection box
    ox = (fi * 7) % 40
    x1, y1, x2, y2 = 150 + ox, 150, 430 + ox, 340
    bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
    cv2.rectangle(img, (x1, y1), (x2, y2), bgr, 3)
    tag = f"{label}  {85 + (fi * 3) % 13}%"
    cv2.putText(img, tag, (x1 + 6, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, .7, bgr, 2)
    # Overlay text
    cv2.putText(img, f"CSMC AI System — Frame {fi}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, .6, (40, 40, 40), 2)
    return img

# ─────────────────────────────────────────────────────────────
# FOLIUM MAP BUILDERS
# ─────────────────────────────────────────────────────────────

def dashboard_map_html(session_dets: list) -> str:
    m = folium.Map(location=[CITY_LAT, CITY_LON], zoom_start=13,
                   tiles="CartoDB positron")

    # Static hazards from all routes
    for rname, rdata in ROUTES.items():
        if rname == "Custom Location":
            continue
        for ph in rdata["potholes"]:
            folium.CircleMarker(
                [ph["lat"], ph["lon"]], radius=10,
                color="#E53935", fill=True, fill_color="#E53935", fill_opacity=.75,
                popup=folium.Popup(
                    f"<b>🕳️ Pothole</b><br>{ph['desc']}<br>"
                    f"<span style='color:{SEVERITY_COLOR.get(ph['severity'],'#333')}'>"
                    f"Severity: {ph['severity']}</span>", max_width=220),
                tooltip=f"Pothole — {ph['severity']}",
            ).add_to(m)
        for d in rdata["dogs"]:
            folium.Marker(
                [d["lat"], d["lon"]],
                icon=folium.Icon(color="green", icon="paw", prefix="fa"),
                popup=folium.Popup(f"<b>🐕 Stray Dog</b><br>{d['desc']}", max_width=200),
                tooltip="Stray Dog Alert",
            ).add_to(m)

    # Live session detections (random scatter around city)
    for det in session_dets:
        lat = CITY_LAT + random.uniform(-0.025, 0.025)
        lon = CITY_LON + random.uniform(-0.025, 0.025)
        if "Dog" in det["type"]:
            folium.Marker([lat, lon],
                icon=folium.Icon(color="green", icon="paw", prefix="fa"),
                tooltip=f"{det['type']} · {det['time']}").add_to(m)
        else:
            folium.CircleMarker([lat, lon], radius=9, color="#E53935",
                fill=True, fill_color="#E53935", fill_opacity=.85,
                tooltip=f"{det['type']} · {det['time']}").add_to(m)

    folium.Marker([CITY_LAT, CITY_LON],
        icon=folium.Icon(color="blue", icon="building", prefix="fa"),
        popup="CSMC Headquarters").add_to(m)

    return m._repr_html_()


def route_map_html(route_name: str) -> str:
    rdata  = ROUTES.get(route_name, ROUTES["Naregaon Road"])
    coords = rdata["coords"] if rdata["coords"] else [(CITY_LAT, CITY_LON)]
    centre = coords[len(coords) // 2]

    m = folium.Map(location=list(centre), zoom_start=14, tiles="CartoDB positron")

    if len(coords) > 1:
        folium.PolyLine(coords, weight=6, color="#1565C0", opacity=.88,
                        tooltip=f"Route: {route_name}").add_to(m)
        folium.Marker(coords[0],
            icon=folium.Icon(color="green", icon="play", prefix="fa"),
            popup="Start").add_to(m)
        folium.Marker(coords[-1],
            icon=folium.Icon(color="red", icon="flag", prefix="fa"),
            popup="Destination").add_to(m)

    for ph in rdata["potholes"]:
        clr = SEVERITY_COLOR.get(ph["severity"], "#E53935")
        folium.CircleMarker(
            [ph["lat"], ph["lon"]], radius=12,
            color=clr, fill=True, fill_color=clr, fill_opacity=.85,
            popup=folium.Popup(
                f"<b>🕳️ Pothole</b><br>{ph['desc']}<br><b>Severity:</b> {ph['severity']}",
                max_width=230),
            tooltip=f"⚠️ Pothole ({ph['severity']})",
        ).add_to(m)

    for d in rdata["dogs"]:
        folium.Marker(
            [d["lat"], d["lon"]],
            icon=folium.Icon(color="orange", icon="paw", prefix="fa"),
            popup=folium.Popup(f"<b>🐕 Stray Dog</b><br>{d['desc']}", max_width=200),
            tooltip="🐕 Stray Dog Alert",
        ).add_to(m)

    return m._repr_html_()

# ─────────────────────────────────────────────────────────────
# LOGIN PAGE
# ─────────────────────────────────────────────────────────────

def render_login():
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

    # Decorative full-screen banner
    st.markdown(f"""
    <div class="login-bg">
      <div class="login-card">
        <div class="login-emblem">
          <img src="{EMBLEM_URL}" alt="Maharashtra Emblem" />
        </div>
        <div class="login-corp">Chhatrapati Sambhajinagar Municipal Corporation</div>
        <div class="login-title">
          <h1>Sambhajinagar Road Safety AI</h1>
          <p>AI-Powered Hazard Detection + Live Navigation Alerts</p>
        </div>
        <hr class="divider" />
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Actual form widgets (cannot be inside raw HTML)
    _, mid, _ = st.columns([1, 1.5, 1])
    with mid:
        email_tab, google_tab = st.tabs(["📧 Login with Email", "🔵 Sign in with Google"])

        # ── Email login
        with email_tab:
            st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
            email    = st.text_input("Email Address", placeholder="admin@smc.in",
                                     key="li_email")
            password = st.text_input("Password", type="password",
                                     placeholder="••••••••", key="li_pass")
            st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)

            if st.button("🔐 Login to Portal", use_container_width=True, type="primary"):
                if email == DEMO_EMAIL and password == DEMO_PASSWORD:
                    st.session_state.logged_in  = True
                    st.session_state.user_email = email
                    st.toast("✅ Login Successful! Welcome to the CSMC Portal.", icon="🛡️")
                    time.sleep(0.4)
                    st.rerun()
                else:
                    st.error("❌ Invalid credentials.  Use:  admin@smc.in / safety2026")

            st.markdown(
                "<p style='text-align:center;color:#94A3B8;font-size:.76rem;margin-top:.5rem'>"
                "Demo credentials: admin@smc.in · safety2026</p>",
                unsafe_allow_html=True,
            )

        # ── Google SSO (mock)
        with google_tab:
            st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
            st.markdown(
                "<p style='text-align:center;color:#64748B;font-size:.88rem;"
                "margin-bottom:1rem'>Sign in with your CSMC Google workspace account</p>",
                unsafe_allow_html=True,
            )
            if st.button("🔵  Sign in with Google (CSMC SSO)",
                         use_container_width=True, key="g_btn"):
                st.session_state.logged_in  = True
                st.session_state.user_email = GOOGLE_EMAIL
                st.toast("✅ Google Sign-In Successful!", icon="🔵")
                time.sleep(0.4)
                st.rerun()
            st.markdown(
                "<p style='text-align:center;color:#94A3B8;font-size:.76rem;margin-top:.5rem'>"
                "Mock SSO — logs in instantly as user@smc.gov.in</p>",
                unsafe_allow_html=True,
            )

    st.markdown(
        "<div class='csmc-footer'>"
        "© 2025 Chhatrapati Sambhajinagar Municipal Corporation · "
        "Road Safety AI Division"
        "</div>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────
# TOP NAV BAR  (shown after login)
# ─────────────────────────────────────────────────────────────

def render_nav():
    av = initials(st.session_state.user_email)
    st.markdown(f"""
    <div class="csmc-nav">
      <div class="csmc-nav-brand">
        <img src="{EMBLEM_URL}" alt="Logo" />
        <div class="csmc-nav-title">
          CSMC Road Safety AI
          <small>Chhatrapati Sambhajinagar Municipal Corporation</small>
        </div>
      </div>
      <div class="csmc-nav-right">
        <span class="csmc-user">{st.session_state.user_email}</span>
        <div class="csmc-avatar">{av}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Logout button aligned to the right
    _, logout_col = st.columns([14, 1])
    with logout_col:
        if st.button("Logout", key="logout_btn"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

# ─────────────────────────────────────────────────────────────
# TAB 1 — DASHBOARD
# ─────────────────────────────────────────────────────────────

def render_dashboard():
    st.markdown("<div class='page-body'>", unsafe_allow_html=True)

    # ── Page header
    h1, h2 = st.columns([3, 1])
    with h1:
        st.markdown(f"""
        <div>
          <div style='font-size:.78rem;color:#64748B;font-weight:500'>
            📍 Live in Chhatrapati Sambhajinagar · {now_str()}
          </div>
          <h2 style='margin:.15rem 0 0;font-size:1.55rem;font-weight:700;color:#003087'>
            Road Safety Dashboard
          </h2>
        </div>
        """, unsafe_allow_html=True)
    with h2:
        st.markdown(
            "<div style='padding-top:1rem'>"
            "<span class='badge b-ok' style='font-size:.8rem;padding:.3rem .8rem'>"
            "🟢 System Operational</span></div>",
            unsafe_allow_html=True,
        )

    # ── KPI cards
    all_dets = MOCK_DETECTIONS + st.session_state.detections
    n_dogs  = sum(1 for d in all_dets if "Dog"     in d["type"])
    n_holes = sum(1 for d in all_dets if "Pothole" in d["type"])

    c1, c2, c3, c4 = st.columns(4)
    for col, (icon, val, lbl, clr) in zip(
        [c1, c2, c3, c4],
        [
            ("🛡️", str(len(all_dets)), "Total Hazards Today",  "#003087"),
            ("🕳️", str(n_holes),       "Potholes Detected",    "#E53935"),
            ("🐕", str(n_dogs),        "Stray Dogs Flagged",   "#00C853"),
            ("⚡",  "3",               "Authorities Notified", "#FB8C00"),
        ],
    ):
        with col:
            st.markdown(f"""
            <div class='stat-card'>
              <div style='font-size:1.9rem'>{icon}</div>
              <div class='stat-val' style='color:{clr}'>{val}</div>
              <div class='stat-lbl'>{lbl}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)

    # ── Map + sidebar
    mc, sc = st.columns([2.2, 1])
    with mc:
        st.markdown("<div class='sec-head'>🗺️ Live Hazard Map</div>",
                    unsafe_allow_html=True)
        components.html(dashboard_map_html(st.session_state.detections),
                        height=420, scrolling=False)

    with sc:
        st.markdown("<div class='sec-head'>🚨 Quick Actions</div>",
                    unsafe_allow_html=True)
        st.markdown("""
        <div class='alert-orange' style='margin-bottom:.6rem'>
          ⚠️ <b>3 Potholes</b> on Naregaon Road require urgent repair.
        </div>""", unsafe_allow_html=True)
        st.markdown("""
        <div class='alert-green' style='margin-bottom:.9rem'>
          ✅ PWD team dispatched to Ahilyanagar Highway.
        </div>""", unsafe_allow_html=True)

        if st.button("📡 Send Alert to CSMC", use_container_width=True, type="primary"):
            st.toast(
                "✅ Alert sent to Chhatrapati Sambhajinagar Municipal Corporation "
                "– Authorities notified instantly.",
                icon="📡",
            )
        st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)
        if st.button("📄 Export Report", use_container_width=True):
            st.toast(f"📄 Report queued — will be emailed to {st.session_state.user_email}", icon="📄")

        # Mini detection-rate bar chart (pure CSS)
        st.markdown(f"""
        <div class='mini-bar-wrap' style='margin-top:1rem'>
          <div style='font-weight:600;font-size:.83rem;color:#003087;margin-bottom:.8rem'>
            Today's Detection Rate
          </div>
          <div class='mini-bar-lbl'>Potholes ({n_holes})</div>
          <div class='mini-bar-bg'>
            <div class='mini-bar' style='background:#E53935;width:{min(n_holes*14,100)}%'></div>
          </div>
          <div class='mini-bar-lbl'>Stray Dogs ({n_dogs})</div>
          <div class='mini-bar-bg'>
            <div class='mini-bar' style='background:#00C853;width:{min(n_dogs*18,100)}%'></div>
          </div>
          <div class='mini-bar-lbl'>Alerts Sent</div>
          <div class='mini-bar-bg'>
            <div class='mini-bar' style='background:#003087;width:55%'></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Recent detections table
    st.markdown("<div class='sec-head'>📋 Recent Detections</div>",
                unsafe_allow_html=True)

    rows = ""
    for d in reversed((MOCK_DETECTIONS + st.session_state.detections)[:20]):
        bc = "b-dog" if "Dog" in d["type"] else "b-hole"
        rows += f"""<tr>
          <td>{d['time']}</td>
          <td><span class='badge {bc}'>{d['type']}</span></td>
          <td>{d['location']}</td>
          <td><b>{d['confidence']}</b></td>
          <td><span class='badge b-ok'>{d['status']}</span></td>
        </tr>"""

    st.markdown(f"""
    <div style='overflow:auto;border-radius:10px;border:1px solid #E2E8F0'>
      <table class='det-table'>
        <thead><tr>
          <th>Time</th><th>Type</th><th>Location</th>
          <th>Confidence</th><th>Status</th>
        </tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# TAB 2 — HAZARD DETECTION
# ─────────────────────────────────────────────────────────────

def render_detection():
    st.markdown("<div class='page-body'>", unsafe_allow_html=True)

    st.markdown("""
    <h2 style='font-size:1.5rem;font-weight:700;color:#003087;margin:0 0 .25rem'>
      🔍 AI Hazard Detection
    </h2>
    <p style='color:#64748B;margin:0 0 1.1rem;font-size:.9rem'>
      Upload a road surveillance video or click <b>Load Sample Demo</b> to see
      potholes &amp; stray dogs detected in real-time with bounding boxes.
    </p>
    """, unsafe_allow_html=True)

    # ── Model status expander
    with st.expander("⚙️ AI Model Status", expanded=False):
        mc1, mc2 = st.columns(2)
        with mc1:
            st.markdown("**🐕 Dog Detection**")
            st.code("ultralytics YOLOv8n · COCO class 16 (dog) · CPU")
        with mc2:
            st.markdown("**🕳️ Pothole Detection**")
            st.code("keremberke/yolov8m-pothole-detection (HuggingFace) · CPU")

    # ── Upload + Demo buttons
    uc, dc = st.columns([3, 1])
    with uc:
        uploaded = st.file_uploader(
            "📁 Upload road video (MP4 / AVI / MOV)",
            type=["mp4", "avi", "mov"], key="vid_upload",
        )
    with dc:
        st.markdown("<div style='height:1.85rem'></div>", unsafe_allow_html=True)
        run_demo = st.button("▶️ Load Sample Demo", use_container_width=True)

    det_location = st.selectbox(
        "📍 Tag Detection Location",
        ["Naregaon Road", "Ahilyanagar Highway", "Bajipura Ward",
         "Cidco Colony", "Garkheda Road"],
        key="det_loc",
    )

    # ── Real video processing
    if uploaded:
        st.markdown("<div class='sec-head'>🎥 Processing Video</div>",
                    unsafe_allow_html=True)
        with st.spinner("Loading AI models — first run may take ~30 s …"):
            dog_model, dog_err = load_dog_model()
            pot_model, pot_err = load_pothole_model()

        if dog_err:
            st.warning(f"Dog model unavailable: {dog_err}")
        if pot_err:
            st.warning(f"Pothole model unavailable: {pot_err}")

        prog   = st.progress(0)
        status = st.empty()
        fdsp   = st.empty()

        with st.spinner("Analysing …"):
            dogs, holes, last_frame = process_video(
                uploaded.read(), dog_model, pot_model,
                prog, status, fdsp, det_location,
            )

        prog.progress(100)
        status.success(f"✅ Analysis complete — {dogs} dog(s) · {holes} pothole(s) detected")

        if dogs:
            st.markdown(f"""
            <div class='alert-green'>
              🐕 <b>Stray Dog Alert!</b> {dogs} dog(s) detected at
              <b>{det_location}</b>. Animal Control alerted!
            </div>""", unsafe_allow_html=True)
            st.toast(f"🐕 {dogs} Stray Dog(s) at {det_location} — Animal Control notified!", icon="🐕")

        if holes:
            st.markdown(f"""
            <div class='alert-red'>
              🕳️ <b>Pothole Hazard!</b> {holes} pothole(s) detected at
              <b>{det_location}</b>. PWD alerted immediately!
            </div>""", unsafe_allow_html=True)
            st.toast(f"🕳️ {holes} Pothole(s) at {det_location} — PWD dispatched!", icon="🚨")

        if last_frame is not None:
            st.image(last_frame, caption="Last Annotated Frame", use_container_width=True)

    # ── Demo mode
    if run_demo:
        st.markdown("<div class='sec-head'>🎬 Demo Detection Simulation</div>",
                    unsafe_allow_html=True)
        prog   = st.progress(0)
        status = st.empty()
        fdsp   = st.empty()

        sequence = [
            ("Pothole", (210, 50, 50)),
            ("Pothole", (210, 50, 50)),
            ("Dog",     (50, 200, 60)),
            ("Pothole", (210, 50, 50)),
            ("Dog",     (50, 200, 60)),
        ]
        dogs = holes = 0

        for i, (label, color) in enumerate(sequence):
            frame     = make_demo_frame(label, color, i + 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame.shape[2] == 3 else frame
            fdsp.image(frame_rgb, caption=f"Demo Frame {i+1} — {label} detected",
                       use_container_width=True)
            pct = int((i + 1) / len(sequence) * 100)
            prog.progress(pct)
            conf = 85 + random.randint(0, 12)
            if label == "Dog":
                dogs  += 1
                record_detection("dog", det_location, conf)
            else:
                holes += 1
                record_detection("pothole", det_location, conf)
            status.markdown(
                f"<small>Frame **{i+1}/{len(sequence)}** · 🐕 {dogs} · 🕳️ {holes}</small>",
                unsafe_allow_html=True,
            )
            time.sleep(0.55)

        prog.progress(100)
        status.success("✅ Demo complete!")
        st.markdown(f"""
        <div class='alert-red' style='margin-top:.7rem'>
          🚨 <b>Hazards Detected!</b> {holes} Pothole(s) &amp; {dogs} Dog(s) at
          <b>{det_location}</b> — PWD and Animal Control notified!
        </div>""", unsafe_allow_html=True)
        st.toast(
            f"🚨 {holes} Potholes + {dogs} Dogs at {det_location} — authorities alerted!",
            icon="🚨",
        )

    st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# TAB 3 — NAVIGATION ALERTS
# ─────────────────────────────────────────────────────────────

def render_navigation():
    st.markdown("<div class='page-body'>", unsafe_allow_html=True)

    st.markdown("""
    <h2 style='font-size:1.5rem;font-weight:700;color:#003087;margin:0 0 .25rem'>
      🗺️ Navigation Safety Alerts
    </h2>
    <p style='color:#64748B;margin:0 0 1rem;font-size:.9rem'>
      Select a route to see live hazard overlays and receive Google Maps-style voice alerts.
    </p>
    """, unsafe_allow_html=True)

    # ── Route selector
    nc1, nc2 = st.columns([2, 2])
    with nc1:
        route = st.selectbox("🛣️ Select Route", list(ROUTES.keys()), key="nav_route",
                             index=list(ROUTES.keys()).index(
                                 st.session_state.selected_route))
        st.session_state.selected_route = route
    with nc2:
        if route == "Custom Location":
            st.text_input("📍 Enter custom location / area",
                          placeholder="e.g. Padampura Road", key="custom_loc")

    rdata       = ROUTES.get(route, {})
    n_ph        = len(rdata.get("potholes", []))
    n_dogs      = len(rdata.get("dogs",     []))
    has_hazards = n_ph > 0 or n_dogs > 0

    # ── Hazard summary pills
    st.markdown(f"""
    <div style='display:flex;gap:.65rem;flex-wrap:wrap;margin:.5rem 0 1rem'>
      <div style='background:#FFEBEE;color:#B71C1C;
                  padding:.32rem .85rem;border-radius:20px;font-size:.8rem;font-weight:600'>
        🕳️ {n_ph} Pothole(s) on Route
      </div>
      <div style='background:#E8F5E9;color:#1B5E20;
                  padding:.32rem .85rem;border-radius:20px;font-size:.8rem;font-weight:600'>
        🐕 {n_dogs} Dog Zone(s)
      </div>
      <div style='background:#E3F2FD;color:#0D47A1;
                  padding:.32rem .85rem;border-radius:20px;font-size:.8rem;font-weight:600'>
        {'⚠️ Caution Advised' if has_hazards else '✅ Route Clear'}
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Big red alert + voice
    if has_hazards and not st.session_state.alert_acknowledged:
        sev  = rdata["potholes"][0]["severity"] if n_ph else "Medium"
        dist = random.choice(["150 m", "200 m", "250 m", "300 m"])

        # Browser Speech Synthesis
        voice_text = (
            f"Caution. {n_ph} pothole{'s' if n_ph != 1 else ''} detected "
            f"{dist} ahead on {route}. Please slow down and proceed carefully."
        )
        components.html(f"""
        <script>
          if ('speechSynthesis' in window) {{
            var u = new SpeechSynthesisUtterance("{voice_text}");
            u.lang  = 'en-IN';
            u.rate  = 0.88;
            u.pitch = 0.95;
            window.speechSynthesis.cancel();
            setTimeout(() => window.speechSynthesis.speak(u), 900);
          }}
        </script>""", height=0)

        st.markdown(f"""
        <div class='alert-red'>
          <div style='font-size:1.1rem;margin-bottom:.35rem'>
            🚨 SLOW DOWN — {n_ph} Pothole(s) detected <b>{dist} ahead</b>
            on <b>{route}</b>!
          </div>
          <div style='font-size:.86rem;font-weight:400'>
            Severity: <b>{sev}</b> · {rdata['potholes'][0]['desc']}
            &nbsp;·&nbsp; 🔊 Voice alert playing
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
        ack_c, _ = st.columns([1, 3])
        with ack_c:
            if st.button("✅ Acknowledge & Continue Navigation",
                         use_container_width=True, type="primary"):
                st.session_state.alert_acknowledged = True
                st.toast("Navigation resumed — drive safely! 🚗", icon="✅")
                st.rerun()

    elif has_hazards and st.session_state.alert_acknowledged:
        st.markdown("""
        <div class='alert-green'>
          ✅ Alert acknowledged. Proceed with caution.
        </div>""", unsafe_allow_html=True)
        if st.button("🔄 Reset Alerts", key="reset_alert"):
            st.session_state.alert_acknowledged = False
            st.rerun()
    else:
        st.markdown("""
        <div class='alert-green'>
          ✅ No hazards on this route — safe to proceed!
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)

    # ── Route map
    st.markdown("<div class='sec-head'>🗺️ Live Route Map</div>",
                unsafe_allow_html=True)
    if route == "Custom Location":
        st.info("ℹ️ Map centred on Sambhajinagar city. Enter a location above for custom routing.")
    components.html(route_map_html(route), height=480, scrolling=False)

    # ── Pothole detail cards
    if n_ph:
        st.markdown("<div class='sec-head'>📍 Pothole Details</div>",
                    unsafe_allow_html=True)
        cols = st.columns(min(n_ph, 3))
        for i, ph in enumerate(rdata["potholes"]):
            clr = SEVERITY_COLOR.get(ph["severity"], "#E53935")
            with cols[i % 3]:
                st.markdown(f"""
                <div class='stat-card' style='border-left:4px solid {clr}'>
                  <div style='font-weight:700;color:{clr};margin-bottom:.3rem'>
                    {ph['severity']} Severity
                  </div>
                  <div style='font-size:.86rem;color:#0D1B2A;margin-bottom:.3rem'>
                    {ph['desc']}
                  </div>
                  <div style='font-size:.76rem;color:#64748B'>
                    📍 {ph['lat']:.4f}, {ph['lon']:.4f}
                  </div>
                </div>
                """, unsafe_allow_html=True)

    # ── Dog alert zones
    if n_dogs:
        st.markdown("<div class='sec-head'>🐕 Stray Dog Alert Zones</div>",
                    unsafe_allow_html=True)
        for d in rdata["dogs"]:
            st.markdown(f"""
            <div class='alert-orange' style='margin-bottom:.5rem'>
              🐕 {d['desc']} &nbsp;·&nbsp; 📍 {d['lat']:.4f}, {d['lon']:.4f}
            </div>""", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────

def main():
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

    if not st.session_state.logged_in:
        render_login()
        return

    render_nav()

    tab1, tab2, tab3 = st.tabs([
        "🏠 Dashboard",
        "📹 Hazard Detection",
        "🗺️ Navigation Alerts",
    ])
    with tab1:
        render_dashboard()
    with tab2:
        render_detection()
    with tab3:
        render_navigation()

    st.markdown(
        "<div class='csmc-footer'>"
        "© 2025 Chhatrapati Sambhajinagar Municipal Corporation · "
        "AI Road Safety Division · All rights reserved"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
