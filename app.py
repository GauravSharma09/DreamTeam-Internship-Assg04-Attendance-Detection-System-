import streamlit as st
import cv2
import face_recognition
import pickle
import pandas as pd
import numpy as np
import os
import threading
from datetime import datetime
from dotenv import load_dotenv
from utils.anti_spoof import AntiSpoof
from utils.email_alert import send_attendance_email

load_dotenv()

st.set_page_config(page_title="Smart Attendance", page_icon="🎓", layout="wide")

st.markdown("""
<style>
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: #0f0f0f !important;
    color: #e0e0e0 !important;
}
[data-testid="stSidebar"] {
    background-color: #141414 !important;
    border-right: 1px solid #2a2a2a !important;
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="metric-container"] {
    background: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-radius: 10px;
    padding: 16px 20px;
}
[data-testid="stMetricLabel"] { color: #888 !important; font-size: 12px !important; }
[data-testid="stMetricValue"] { color: #ffffff !important; font-size: 28px !important; }
.stButton > button {
    background-color: #1e1e1e !important;
    color: #e0e0e0 !important;
    border: 1px solid #333 !important;
    border-radius: 8px !important;
    padding: 8px 16px !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background-color: #2a2a2a !important;
    border-color: #555 !important;
}
.stButton > button[kind="primary"] {
    background-color: #4f46e5 !important;
    border-color: #4f46e5 !important;
    color: #fff !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #4338ca !important;
}
[data-testid="stSlider"] > div > div { background: #2a2a2a !important; }
[data-testid="stSlider"] label { color: #888 !important; font-size: 12px !important; }
[data-testid="stDataFrame"] {
    background: #1a1a1a !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 10px !important;
}
hr { border-color: #2a2a2a !important; }
[data-testid="stToggle"] label { color: #888 !important; }
[data-testid="stAlert"] {
    background: #1a1a1a !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 8px !important;
    color: #e0e0e0 !important;
}
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #0f0f0f; }
::-webkit-scrollbar-thumb { background: #2a2a2a; border-radius: 4px; }
[data-testid="stImage"] { border-radius: 10px; overflow: hidden; }
.section-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1.5px;
    color: #555;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.log-entry {
    background: #1a2a1a;
    border-left: 3px solid #22c55e;
    border-radius: 0 8px 8px 0;
    padding: 8px 14px;
    margin: 4px 0;
    font-size: 13px;
    color: #86efac;
}
.cam-placeholder {
    background: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-radius: 10px;
    height: 340px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #333;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
ATTENDANCE_DIR = os.path.join(BASE_DIR, "attendance")
ENCODINGS_FILE = os.path.join(BASE_DIR, "encodings.pkl")
os.makedirs(ATTENDANCE_DIR, exist_ok=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
def get_csv_path():
    return os.path.join(ATTENDANCE_DIR, f"{datetime.now().strftime('%Y-%m-%d')}.csv")

def load_today_attendance():
    path = get_csv_path()
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame(columns=["Name", "Time", "Date", "Status"])

def save_attendance(name, time_str, date_str):
    path    = get_csv_path()
    new_row = pd.DataFrame([{
        "Name": name, "Time": time_str,
        "Date": date_str, "Status": "Present"
    }])
    if os.path.exists(path):
        df = pd.read_csv(path)
        df = pd.concat([df, new_row], ignore_index=True)
    else:
        df = new_row
    df.to_csv(path, index=False)

def already_marked(name):
    return name in load_today_attendance()["Name"].values

def load_encodings():
    if not os.path.exists(ENCODINGS_FILE):
        return None, None
    with open(ENCODINGS_FILE, "rb") as f:
        data = pickle.load(f)
    return data["encodings"], data["names"]

# ── Session state ─────────────────────────────────────────────────────────────
if "running"         not in st.session_state: st.session_state.running         = False
if "log"             not in st.session_state: st.session_state.log             = []
if "anti_spoof"      not in st.session_state: st.session_state.anti_spoof      = AntiSpoof()
if "face_locations"  not in st.session_state: st.session_state.face_locations  = []
if "face_names"      not in st.session_state: st.session_state.face_names      = []
if "face_colors"     not in st.session_state: st.session_state.face_colors     = []
if "spoof_msgs"      not in st.session_state: st.session_state.spoof_msgs      = []
if "processing"      not in st.session_state: st.session_state.processing      = False

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 8px 0 24px 0;">
    <div style="font-size:22px; font-weight:600; color:#fff;">Smart Attendance</div>
    <div style="font-size:13px; color:#555; margin-top:2px;">
        Batch E2 (TFS) &nbsp;·&nbsp; AI/ML Internship &nbsp;·&nbsp; Assignment 4
    </div>
</div>
""", unsafe_allow_html=True)

# ── Metrics ───────────────────────────────────────────────────────────────────
today_df               = load_today_attendance()
known_enc, known_names = load_encodings()
total_registered       = len(set(known_names)) if known_names else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Present today",       len(today_df))
c2.metric("Registered students", total_registered)
c3.metric("First arrival",       today_df["Time"].min() if not today_df.empty else "—")
c4.metric("Date",                datetime.now().strftime("%d %b %Y"))

st.divider()

# ── Controls ──────────────────────────────────────────────────────────────────
ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([2, 2, 2, 3, 2])

with ctrl1:
    start = st.button("▶  Start Camera", use_container_width=True, type="primary")
with ctrl2:
    stop  = st.button("■  Stop Camera",  use_container_width=True)
with ctrl3:
    email_on = st.toggle("Email alerts", value=True)
with ctrl4:
    tolerance = st.slider("Match tolerance", 0.3, 0.8, 0.70, 0.05,
                           label_visibility="collapsed")
    st.caption(f"Match tolerance: {tolerance}")
with ctrl5:
    if st.button("🗑  Clear today", use_container_width=True):
        path = get_csv_path()
        if os.path.exists(path):
            os.remove(path)
        st.session_state.log = []
        st.rerun()

st.divider()

if start: st.session_state.running = True
if stop:  st.session_state.running = False

# ── Layout ────────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([3, 2])

with col_left:
    st.markdown('<div class="section-label">Live Feed</div>', unsafe_allow_html=True)
    frame_placeholder = st.empty()
    texture_thresh    = st.slider("Texture threshold", 10, 200, 30,
                                   label_visibility="collapsed")
    st.markdown("""
    <div style="display:flex; gap:16px; margin-top:10px;">
        <div style="display:flex; align-items:center; gap:6px;">
            <div style="width:12px;height:12px;border-radius:3px;background:#505050;"></div>
            <span style="font-size:12px;color:#555;">Unknown</span>
        </div>
        <div style="display:flex; align-items:center; gap:6px;">
            <div style="width:12px;height:12px;border-radius:3px;background:#ffc800;"></div>
            <span style="font-size:12px;color:#555;">Recognized — blink</span>
        </div>
        <div style="display:flex; align-items:center; gap:6px;">
            <div style="width:12px;height:12px;border-radius:3px;background:#4f46e5;"></div>
            <span style="font-size:12px;color:#555;">Marked present</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_right:
    st.markdown('<div class="section-label">Attendance Log</div>', unsafe_allow_html=True)
    log_box   = st.empty()
    table_box = st.empty()

    all_csvs = sorted(
        [f for f in os.listdir(ATTENDANCE_DIR) if f.endswith(".csv")],
        reverse=True
    )
    if all_csvs:
        st.divider()
        st.markdown('<div class="section-label">Download CSV</div>', unsafe_allow_html=True)
        for csv_file in all_csvs[:3]:
            with open(os.path.join(ATTENDANCE_DIR, csv_file), "rb") as f:
                st.download_button(csv_file, data=f, file_name=csv_file,
                                   mime="text/csv", use_container_width=True)

# ── Idle state ────────────────────────────────────────────────────────────────
if not st.session_state.running:
    frame_placeholder.markdown(
        '<div class="cam-placeholder">Camera is off — press Start Camera</div>',
        unsafe_allow_html=True
    )
    if today_df.empty:
        log_box.markdown(
            '<div style="color:#444;font-size:13px;padding:12px 0;">No attendance marked yet.</div>',
            unsafe_allow_html=True
        )
    else:
        table_box.dataframe(today_df, use_container_width=True, hide_index=True)

# ── Background face recognition thread ───────────────────────────────────────
def recognize_faces(small_rgb, known_enc, known_names,
                    face_locations_small, tolerance):
    """Runs in background thread — does heavy face recognition."""
    face_encodings = face_recognition.face_encodings(small_rgb, face_locations_small)
    results        = []

    for enc, loc in zip(face_encodings, face_locations_small):
        name = "Unknown"
        if known_enc:
            matches   = face_recognition.compare_faces(known_enc, enc, tolerance=tolerance)
            distances = face_recognition.face_distance(known_enc, enc)
            if True in matches:
                best_idx = np.argmin(distances)
                if matches[best_idx]:
                    name = known_names[best_idx]
        results.append((loc, name))

    return results

# ── Camera loop ───────────────────────────────────────────────────────────────
if st.session_state.running:
    known_enc, known_names = load_encodings()

    if known_enc is None:
        st.error("encodings.pkl not found — run encode_faces.py first.")
        st.stop()

    anti_spoof  = st.session_state.anti_spoof
    anti_spoof.reset()

    cap = cv2.VideoCapture(0)

    # ── Speed settings ────────────────────────────────────────────────────
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)   # lower resolution
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        st.error("Could not open webcam.")
        st.stop()

    frame_count        = 0
    PROCESS_EVERY_N    = 3          # only process every 3rd frame
    scale              = 0.25       # resize to 25% for detection

    # Persistent results between frames
    last_results       = []         # [(location, name), ...]
    recognition_thread = None
    thread_result      = []

    try:
        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            rgb_frame    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # ── Only detect faces every Nth frame ────────────────────────
            if frame_count % PROCESS_EVERY_N == 0:
                small_rgb = cv2.resize(rgb_frame, (0, 0), fx=scale, fy=scale)

                # ── Thread: run recognition in background ─────────────────
                if recognition_thread is None or not recognition_thread.is_alive():
                    face_locations_small = face_recognition.face_locations(
                        small_rgb, model="hog")

                    def run_recognition():
                        thread_result.clear()
                        res = recognize_faces(
                            small_rgb, known_enc, known_names,
                            face_locations_small, tolerance
                        )
                        thread_result.extend(res)

                    thread_result        = []
                    recognition_thread   = threading.Thread(
                        target=run_recognition, daemon=True)
                    recognition_thread.start()

            # ── Use latest results from thread ────────────────────────────
            if thread_result:
                last_results = thread_result.copy()

            # ── Draw boxes using last known results ───────────────────────
            inv_scale = int(1 / scale)

            for (loc, name) in last_results:
                top    = loc[0] * inv_scale
                right  = loc[1] * inv_scale
                bottom = loc[2] * inv_scale
                left   = loc[3] * inv_scale
                location_full = (top, right, bottom, left)

                color     = (80, 80, 80)        # grey = unknown
                spoof_msg = ""

                if name != "Unknown":
                    color = (255, 200, 0)       # yellow = recognized

                    anti_spoof.TEXTURE_THRESHOLD = texture_thresh
                    is_live, spoof_msg = anti_spoof.check(
                        frame, location_full, rgb_frame)

                    if is_live:
                        color = (79, 70, 229)   # purple = live

                        if not already_marked(name):
                            now      = datetime.now()
                            time_str = now.strftime("%H:%M:%S")
                            date_str = now.strftime("%Y-%m-%d")
                            save_attendance(name, time_str, date_str)
                            st.session_state.log.insert(0, f"{name}  ·  {time_str}")
                            if email_on:
                                send_attendance_email(name, time_str)
                            anti_spoof.reset()
                else:
                    spoof_msg = ""

                # Draw
                cv2.rectangle(frame,
                              (left, top), (right, bottom), color, 2)
                label = f"{name}" + (f"  |  {spoof_msg}" if spoof_msg else "")
                cv2.rectangle(frame,
                              (left, bottom - 26), (right, bottom),
                              color, cv2.FILLED)
                cv2.putText(frame, label,
                            (left + 6, bottom - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                            (255, 255, 255), 1)

            # ── Display frame ─────────────────────────────────────────────
            frame_placeholder.image(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True
            )

            # ── Update log ────────────────────────────────────────────────
            if st.session_state.log:
                log_html = "".join(
                    f'<div class="log-entry">{e}</div>'
                    for e in st.session_state.log[:6]
                )
                log_box.markdown(log_html, unsafe_allow_html=True)
            else:
                log_box.markdown(
                    '<div style="color:#444;font-size:13px;padding:12px 0;">'
                    'No attendance marked yet.</div>',
                    unsafe_allow_html=True
                )

            # ── Update table every 10 frames only ─────────────────────────
            if frame_count % 10 == 0:
                today_df = load_today_attendance()
                if not today_df.empty:
                    table_box.dataframe(
                        today_df, use_container_width=True, hide_index=True)

    finally:
        cap.release()