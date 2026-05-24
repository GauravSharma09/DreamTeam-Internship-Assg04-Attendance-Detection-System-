import streamlit as st
import cv2
import os
import pickle
import face_recognition
from datetime import datetime

DATASET_DIR    = "dataset"
ENCODINGS_FILE = "encodings.pkl"
os.makedirs(DATASET_DIR, exist_ok=True)

st.set_page_config(page_title="Register Student", page_icon="👤", layout="wide")

st.markdown("""
<style>
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: #0f0f0f !important; color: #e0e0e0 !important;
}
[data-testid="stSidebar"] {
    background-color: #141414 !important;
    border-right: 1px solid #2a2a2a !important;
}
[data-testid="stHeader"] { background: transparent !important; }
.stButton > button {
    background-color: #1e1e1e !important; color: #e0e0e0 !important;
    border: 1px solid #333 !important; border-radius: 8px !important;
}
.stButton > button[kind="primary"] {
    background-color: #4f46e5 !important;
    border-color: #4f46e5 !important; color: #fff !important;
}
.stTextInput > div > input {
    background: #1a1a1a !important; color: #e0e0e0 !important;
    border: 1px solid #2a2a2a !important; border-radius: 8px !important;
}
[data-testid="stMetricContainer"] {
    background: #1a1a1a; border: 1px solid #2a2a2a;
    border-radius: 10px; padding: 16px;
}
hr { border-color: #2a2a2a !important; }
.section-label {
    font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
    color: #555; text-transform: uppercase; margin-bottom: 8px;
}
.student-card {
    background: #1a1a1a; border: 1px solid #2a2a2a;
    border-radius: 10px; padding: 14px 18px;
    display: flex; justify-content: space-between;
    align-items: center; margin-bottom: 8px;
}
.cam-placeholder {
    background: #1a1a1a; border: 1px solid #2a2a2a;
    border-radius: 10px; height: 300px;
    display: flex; align-items: center;
    justify-content: center; color: #333; font-size: 14px;
}
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-thumb { background: #2a2a2a; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 8px 0 24px 0;">
    <div style="font-size:22px; font-weight:600; color:#fff;">Register Student</div>
    <div style="font-size:13px; color:#555; margin-top:2px;">
        Capture photos from webcam to register a new student
    </div>
</div>
""", unsafe_allow_html=True)

if "captured_frames" not in st.session_state:
    st.session_state.captured_frames = []

# ── Layout ────────────────────────────────────────────────────────────────────
col_form, col_cam = st.columns([1, 2])

with col_form:
    st.markdown('<div class="section-label">Student Info</div>', unsafe_allow_html=True)
    student_name  = st.text_input("", placeholder="Enter student name",
                                   label_visibility="collapsed")
    photos_needed = st.slider("Photos to capture", 3, 10, 5)

    st.markdown("<br>", unsafe_allow_html=True)
    start_btn = st.button("▶  Start Capture", type="primary",
                           disabled=not student_name.strip(),
                           use_container_width=True)
    clear_btn = st.button("✕  Clear", use_container_width=True)

    if clear_btn:
        st.session_state.captured_frames = []
        st.rerun()

    captured = len(st.session_state.captured_frames)
    if captured > 0:
        st.markdown("<br>", unsafe_allow_html=True)
        st.progress(min(captured / photos_needed, 1.0))
        st.markdown(
            f'<div style="font-size:13px; color:#22c55e; margin-top:6px;">'
            f'{captured} / {photos_needed} photos captured</div>',
            unsafe_allow_html=True
        )

with col_cam:
    st.markdown('<div class="section-label">Camera Preview</div>', unsafe_allow_html=True)
    frame_box  = st.empty()
    status_box = st.empty()
    frame_box.markdown(
        '<div class="cam-placeholder">Camera will appear here</div>',
        unsafe_allow_html=True
    )

# ── Capture loop ──────────────────────────────────────────────────────────────
if start_btn and student_name.strip():
    st.session_state.captured_frames = []
    name_clean = student_name.strip()
    save_dir   = os.path.join(DATASET_DIR, name_clean)
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Could not open webcam.")
        st.stop()

    captured_count  = 0
    last_saved_time = 0
    status_box.markdown(
        '<div style="color:#888; font-size:13px;">Look at the camera and move slightly between shots...</div>',
        unsafe_allow_html=True
    )

    while captured_count < photos_needed:
        ret, frame = cap.read()
        if not ret:
            break

        rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb, model="hog")
        display   = frame.copy()
        now       = datetime.now().timestamp()

        for (top, right, bottom, left) in locations:
            cv2.rectangle(display, (left, top), (right, bottom), (79, 70, 229), 2)

        cv2.putText(display, f"{captured_count}/{photos_needed}",
                    (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        frame_box.image(cv2.cvtColor(display, cv2.COLOR_BGR2RGB),
                        channels="RGB", use_container_width=True)

        if locations and (now - last_saved_time) > 1.2:
            filename = os.path.join(save_dir, f"{captured_count + 1}.jpg")
            cv2.imwrite(filename, frame)
            st.session_state.captured_frames.append(filename)
            captured_count  += 1
            last_saved_time  = now

    cap.release()

    if captured_count == photos_needed:
        status_box.markdown(
            f'<div style="color:#22c55e; font-size:13px;">✓ {photos_needed} photos saved for {name_clean}</div>',
            unsafe_allow_html=True
        )

        with st.spinner("Updating face encodings..."):
            known_encodings = []
            known_names     = []
            for person in os.listdir(DATASET_DIR):
                person_dir = os.path.join(DATASET_DIR, person)
                if not os.path.isdir(person_dir):
                    continue
                for img_file in os.listdir(person_dir):
                    if not img_file.lower().endswith((".jpg", ".jpeg", ".png")):
                        continue
                    try:
                        image = face_recognition.load_image_file(
                            os.path.join(person_dir, img_file))
                        encs = face_recognition.face_encodings(image)
                        if encs:
                            known_encodings.append(encs[0])
                            known_names.append(person)
                    except Exception:
                        pass

            with open(ENCODINGS_FILE, "wb") as f:
                pickle.dump({"encodings": known_encodings, "names": known_names}, f)

        st.markdown(
            f'<div style="color:#22c55e; font-size:14px; margin-top:12px;">'
            f'✓ Encodings updated — {len(set(known_names))} students registered</div>',
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Captured Photos</div>', unsafe_allow_html=True)
        cols = st.columns(5)
        for i, path in enumerate(st.session_state.captured_frames):
            with cols[i % 5]:
                st.image(path, use_container_width=True)

# ── Registered students ───────────────────────────────────────────────────────
st.divider()
st.markdown('<div class="section-label">Registered Students</div>', unsafe_allow_html=True)

if os.path.exists(DATASET_DIR):
    students = [d for d in os.listdir(DATASET_DIR)
                if os.path.isdir(os.path.join(DATASET_DIR, d))]
    if students:
        cols = st.columns(4)
        for i, name in enumerate(sorted(students)):
            folder   = os.path.join(DATASET_DIR, name)
            n_photos = len([f for f in os.listdir(folder)
                            if f.lower().endswith((".jpg",".jpeg",".png"))])
            with cols[i % 4]:
                st.markdown(
                    f'<div class="student-card">'
                    f'<span style="color:#e0e0e0; font-size:14px;">{name}</span>'
                    f'<span style="color:#555; font-size:12px;">{n_photos} photos</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )
    else:
        st.markdown('<div style="color:#444; font-size:14px;">No students registered yet.</div>',
                    unsafe_allow_html=True)