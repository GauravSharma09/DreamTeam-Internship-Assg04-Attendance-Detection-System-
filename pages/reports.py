import streamlit as st
import pandas as pd
import plotly.express as px
import os

ATTENDANCE_DIR = "attendance"
os.makedirs(ATTENDANCE_DIR, exist_ok=True)

st.set_page_config(page_title="Reports", page_icon="📊", layout="wide")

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
[data-testid="metric-container"] {
    background: #1a1a1a; border: 1px solid #2a2a2a;
    border-radius: 10px; padding: 16px 20px;
}
[data-testid="stMetricLabel"] { color: #888 !important; font-size: 12px !important; }
[data-testid="stMetricValue"] { color: #fff !important; font-size: 28px !important; }
.stButton > button {
    background-color: #1e1e1e !important; color: #e0e0e0 !important;
    border: 1px solid #333 !important; border-radius: 8px !important;
}
[data-testid="stSelectbox"] > div {
    background: #1a1a1a !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 8px !important;
}
hr { border-color: #2a2a2a !important; }
.section-label {
    font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
    color: #555; text-transform: uppercase; margin-bottom: 8px;
}
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-thumb { background: #2a2a2a; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 8px 0 24px 0;">
    <div style="font-size:22px; font-weight:600; color:#fff;">Attendance Reports</div>
    <div style="font-size:13px; color:#555; margin-top:2px;">
        View and download daily attendance records
    </div>
</div>
""", unsafe_allow_html=True)

# ── Load files ────────────────────────────────────────────────────────────────
all_files = sorted(
    [f for f in os.listdir(ATTENDANCE_DIR) if f.endswith(".csv")],
    reverse=True
)

if not all_files:
    st.markdown(
        '<div style="color:#444; font-size:14px; margin-top:40px; text-align:center;">'
        'No attendance records found yet.</div>',
        unsafe_allow_html=True
    )
    st.stop()

# ── Date selector ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Select Date</div>', unsafe_allow_html=True)
selected = st.selectbox("", all_files,
                         format_func=lambda f: f.replace(".csv", ""),
                         label_visibility="collapsed")
df = pd.read_csv(os.path.join(ATTENDANCE_DIR, selected))

st.divider()

# ── Metrics ───────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("Present",       len(df))
c2.metric("Date",          selected.replace(".csv",""))
c3.metric("First arrival", df["Time"].min() if not df.empty else "—")
c4.metric("Last arrival",  df["Time"].max() if not df.empty else "—")

st.divider()

# ── Table + Chart ─────────────────────────────────────────────────────────────
col_t, col_c = st.columns([1, 1])

PLOTLY_LAYOUT = dict(
    plot_bgcolor="#1a1a1a",
    paper_bgcolor="#1a1a1a",
    font_color="#888",
    margin=dict(l=16, r=16, t=16, b=36),
    xaxis=dict(gridcolor="#2a2a2a", zerolinecolor="#2a2a2a"),
    yaxis=dict(gridcolor="#2a2a2a", zerolinecolor="#2a2a2a"),
)

with col_t:
    st.markdown('<div class="section-label">Attendance List</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇  Download CSV",
        data=df.to_csv(index=False).encode(),
        file_name=selected,
        mime="text/csv",
        use_container_width=True
    )

with col_c:
    st.markdown('<div class="section-label">Arrival Timeline</div>', unsafe_allow_html=True)
    if not df.empty:
        df_s      = df.sort_values("Time").copy()
        df_s["#"] = range(1, len(df_s) + 1)
        fig = px.scatter(df_s, x="Time", y="#", text="Name",
                          color_discrete_sequence=["#4f46e5"], height=280)
        fig.update_traces(textposition="top center", marker_size=9,
                          textfont=dict(color="#888", size=11))
        fig.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

# ── Trend chart ───────────────────────────────────────────────────────────────
st.divider()
st.markdown('<div class="section-label">Daily Trend</div>', unsafe_allow_html=True)

rows = []
for f in all_files:
    try:
        d = pd.read_csv(os.path.join(ATTENDANCE_DIR, f))
        rows.append({"Date": f.replace(".csv",""), "Present": len(d)})
    except Exception:
        pass

if rows:
    trend = pd.DataFrame(rows).sort_values("Date")
    fig2  = px.bar(trend, x="Date", y="Present",
                    color_discrete_sequence=["#4f46e5"], height=240)
    fig2.update_layout(**PLOTLY_LAYOUT)
    st.plotly_chart(fig2, use_container_width=True)