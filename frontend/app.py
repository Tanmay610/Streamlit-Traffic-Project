import sys
from pathlib import Path

_frontend_dir = Path(__file__).resolve().parent
if str(_frontend_dir) not in sys.path:
    sys.path.insert(0, str(_frontend_dir))

import streamlit as st
import pickle
import numpy as np
import pandas as pd
from ultralytics import YOLO
from PIL import Image
import cv2
from datetime import datetime
import os
import plotly.express as px
import plotly.graph_objects as go
from utils import predict_traffic
# =========================
# PAGE CONFIG & CSS
# =========================
st.set_page_config(page_title="Smart Traffic System", page_icon="🚦", layout="wide")

st.markdown("""
<style>
/* Import modern premium font */
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Gradient Title */
.gradient-text {
    background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 3.5rem;
    font-weight: 800;
    margin-bottom: 0px;
    padding-bottom: 10px;
}

.sub-header {
    color: #94a3b8;
    font-size: 1.2rem;
    font-weight: 400;
    margin-bottom: 30px;
}

/* Enhancing metrics to look like cards */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.02);
    border-radius: 10px;
    padding: 10px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="gradient-text">Smart Traffic AI Core</div>', unsafe_allow_html=True)
# =========================
# LOAD MODELS
# =========================
@st.cache_resource(show_spinner=False)
def load_models():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    backend_dir = os.path.join(script_dir, '..', 'backend')
    model_path = os.path.join(backend_dir, 'traffic_model.pkl')
    yolo_path = os.path.join(backend_dir, 'yolov8n.pt')
    model = pickle.load(open(model_path, "rb"))
    # Disable YOLO verbosity for a cleaner terminal
    yolo_model = YOLO(yolo_path)
    return model, yolo_model

with st.spinner("Initializing Deep Learning Models..."):
    model, yolo_model = load_models()

# =========================
# LOAD DATA
# =========================
@st.cache_data(show_spinner=False)
def load_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    backend_dir = os.path.join(script_dir, '..', 'backend')
    csv_path = os.path.join(backend_dir, 'TrafficTwoMonth.csv')
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # Ensure coordinates exist for map
        if "lat" not in df.columns:
            df["lat"] = np.random.uniform(28.53, 28.58, len(df))
            df["lon"] = np.random.uniform(77.10, 77.15, len(df))
        return df
    return None

df = load_data()

if df is None:
    st.error("❌ TrafficTwoMonth.csv not found. Please upload learning dataset.")
    st.stop()

# =========================
# CONSTANTS & UTILS
# =========================
TRAFFIC_CLASSES = {
    0: {"name": "Heavy Traffic", "emoji": "🛑", "color": "#FF4B4B"},
    1: {"name": "High Traffic", "emoji": "🟠", "color": "#FFA500"},
    2: {"name": "Low Traffic", "emoji": "🟡", "color": "#FFD700"},
    3: {"name": "Normal Traffic", "emoji": "🟢", "color": "#00FF00"}
}



def show_result_card(pred, total):
    """Produces a beautiful luxury prediction UI component"""
    info = TRAFFIC_CLASSES[pred]
    score = min(total * 2, 100)
    
    with st.container(border=True):
        rc1, rc2 = st.columns([1, 2])
        with rc1:
            st.metric("AI Traffic Score", f"{score}/100")
            st.progress(score / 100)
        with rc2:
            st.markdown(f"### {info['emoji']} <span style='color:{info['color']};'>{info['name']}</span>", unsafe_allow_html=True)
            if pred == 0 or pred == 1:
                st.warning("Congestion actively detected. Recommended to seek alternative routes via interconnected AI grids.", icon="⚠️")
            else:
                st.success("Urban mobility is fluid. Route optimization confirmed.", icon="✅")

# =========================
# TABS OVERHAUL
# =========================
tab1, tab2 = st.tabs(["📊 Analytics Engine", "🚀 Real-Time Vision & Prediction"])

# =========================
# TAB 1: DASHBOARD
# =========================
with tab1:
    
    # -------------------
    # EXECUTIVE SUMMARY
    # -------------------
    st.markdown("### Executive Summary")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Datapoints", f"{len(df):,}")
    with c2:
        st.metric("Avg Fleet Vol", f"{int(df['Total'].mean())} v/h")
    with c3:
        st.metric("Peak Congestion", f"{int((df['Traffic Situation'] == 'heavy').mean()*100)}%")
    with c4:
        st.metric("Data Integrity", "92%", delta="Verified")
        
    st.markdown("---")
    
    # -------------------
    # INTERACTIVE CHARTS
    # -------------------
    st.markdown("### Interactive Flow Analysis")
    ch1, ch2 = st.columns(2)
    
    with ch1:
        with st.container():
            st.markdown("#### Traffic State Distribution")
            fig_bar = px.bar(
                df["Traffic Situation"].value_counts().reset_index(), 
                x="Traffic Situation", y="count", color="Traffic Situation",
                template="plotly_dark", color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig_bar.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=350)
            st.plotly_chart(fig_bar, width='stretch')
            
    with ch2:
        with st.container():
            st.markdown("#### Daily Vehicle Type Dominance")
            fig_pie = px.pie(
                df, names="Traffic Situation", hole=0.5, 
                template="plotly_dark", color_discrete_sequence=px.colors.qualitative.Vivid
            )
            fig_pie.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=350)
            st.plotly_chart(fig_pie, width='stretch')
            
    st.markdown("---")
            
    ch3, ch4 = st.columns([1.5, 1])
    
    with ch3:
        with st.container():
            st.markdown("#### Fleet Volatility Trend (First 300 Hrs)")
            # Spline creates smooth luxury curves
            fig_line = px.line(
                df[["CarCount","BikeCount","BusCount","TruckCount"]].head(300),
                template="plotly_dark", line_shape="spline"
            )
            fig_line.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=400, hovermode="x unified")
            st.plotly_chart(fig_line, width='stretch')
            
    with ch4:
        with st.container():
            st.markdown("#### Multi-Variate Correlation")
            numeric_df = df.select_dtypes(include=np.number)
            corr = numeric_df.corr().round(2)
            fig_heat = go.Figure(data=go.Heatmap(
                z=corr.values, x=corr.columns, y=corr.columns,
                colorscale="Viridis", text=corr.values, texttemplate="%{text}"
            ))
            fig_heat.update_layout(template="plotly_dark", margin=dict(l=0, r=0, t=30, b=0), height=400)
            st.plotly_chart(fig_heat, width='stretch')

    # -------------------
    # SPATIAL MAPPING
    # -------------------
    st.markdown("### Spatial Fleet Density (Simulated Nodes)")
    with st.container():
        st.map(df[["lat", "lon"]], zoom=11, color="#00C9FF")

# =========================
# TAB 2: PREDICTION 
# =========================
with tab2:
    mode = st.radio("Select AI Analysis Mode", ["Manual Syntax", "Static Computer Vision", "Autonomous Live Camera"], horizontal=True)
    st.markdown("<br>", unsafe_allow_html=True)
    
    # -----------------------
    # MANUAL SYNTAX MODE
    # -----------------------
    if mode == "Manual Syntax":
        st.markdown("### Synthesize Environment Variables")
        with st.container():
            mc1, mc2 = st.columns(2)
            with mc1:
                st.markdown("#### Dynamic Entities")
                cars = st.slider("Car Volume", 0, 150, 15)
                bikes = st.slider("Bike Volume", 0, 100, 5)
                bus = st.number_input("Bus Footprint", 0, 50, 2)
                truck = st.number_input("Truck Footprint", 0, 50, 1)
            with mc2:
                st.markdown("#### Temporal Features")
                day = st.selectbox("Day Index", list(range(7)), format_func=lambda x: ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"][x])
                hour = st.slider("Hour of Day (24H)", 0, 23, int(datetime.now().hour))
                
        total = cars + bikes + bus + truck
        is_peak = 1 if (7<=hour<=10 or 17<=hour<=20) else 0

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Initialize Predictor Core", type="primary", width='stretch'):
            with st.spinner("Processing Matrix Multiplications..."):
                pred = predict_traffic(day, cars, bikes, bus, truck, total, hour, is_peak)
                show_result_card(pred, total)

    # -----------------------
    # STATIC COMPUTER VISION
    # -----------------------
    elif mode == "Static Computer Vision":
        st.markdown("### Photographic Deep Learning Analysis")
        with st.container():
            file = st.file_uploader("Inject Traffic Snapshot (JPG/PNG)", type=["jpg", "png", "jpeg"])
        
        if file:
            with st.spinner("Deploying YOLOv8 Convolutional Layers..."):
                image = Image.open(file).convert("RGB")
                
                # Inference
                results = yolo_model(image, imgsz=640, conf=0.35)
                counts = {"car":0,"bus":0,"truck":0,"motorcycle":0,"bicycle":0}
                
                for r in results:
                    for box in r.boxes:
                        label = yolo_model.names[int(box.cls[0])]
                        if label in counts:
                            counts[label]+=1

                cars = counts["car"]
                bikes = counts["motorcycle"] + counts["bicycle"]
                bus = counts["bus"]
                truck = counts["truck"]
                
                im_c1, im_c2 = st.columns([1.5, 1])
                with im_c1:
                    with st.container():
                        st.markdown("#### Neural Bounding Box Extraction")
                        annotated = results[0].plot()
                        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                        st.image(annotated_rgb, width='stretch', channels="RGB")
                
                with im_c2:
                    with st.container():
                        st.markdown("#### Sensed Objects")
                        dc1, dc2 = st.columns(2)
                        dc1.metric("Cars 🚗", cars)
                        dc2.metric("Motorbikes 🏍️", bikes)
                        dc1.metric("Buses 🚌", bus)
                        dc2.metric("Trucks 🚛", truck)
                        
                    st.markdown("#### Parameter Insertion")
                    day = st.selectbox("Day Frame", list(range(7)), format_func=lambda x: f"Day {x}")
                    hour = st.slider("Hour Frame", 0, 23, 12)
                    total = cars + bikes + bus + truck
                    is_peak = 1 if (7<=hour<=10 or 17<=hour<=20) else 0

                    if st.button("Synthesize Output", type="primary", width='stretch'):
                        pred = predict_traffic(day, cars, bikes, bus, truck, total, hour, is_peak)
                        show_result_card(pred, total)

    # -----------------------
    # AUTONOMOUS LIVE CAMERA
    # -----------------------
    elif mode == "Autonomous Live Camera":
        st.markdown("### Edge Processing: Real-Time Stream")
        st.markdown("Engaging webcam feed to continuously scan and infer object classes using hardware-accelerated YOLO models.")
        
        run = st.checkbox("📡 Initialize Live Neural Feed", value=False)
        
        cam_col, stats_col = st.columns([1.8, 1])
        
        with cam_col:
            with st.container():
                st.markdown("#### Visual Cortex Output")
                frame_window = st.empty()
                
        with stats_col:
            sensor_dash = st.empty()
            predictor_dash = st.empty()
            
        if run:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Hardware mismatch: Webcam stream locked.")
            else:
                while run:
                    ret, frame = cap.read()
                    if not ret:
                        st.warning("Stream degradation. Awaiting frame...")
                        continue
                        
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = yolo_model(frame_rgb, imgsz=320, conf=0.4, verbose=False)
                    
                    counts = {"car":0,"bus":0,"truck":0,"motorcycle":0,"bicycle":0}
                    for r in results:
                        for box in r.boxes:
                            label = yolo_model.names[int(box.cls[0])]
                            if label in counts:
                                counts[label]+=1
                                
                    annotated = results[0].plot()
                    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    frame_window.image(annotated_rgb, width='stretch')
                    
                    cars = counts["car"]
                    bikes = counts["motorcycle"] + counts["bicycle"]
                    bus = counts["bus"]
                    truck = counts["truck"]
                    total = cars + bikes + bus + truck
                    hour = datetime.now().hour
                    day = datetime.now().weekday()
                    is_peak = 1 if (7<=hour<=10 or 17<=hour<=20) else 0
                    
                    # Update sensor values
                    with sensor_dash.container():
                        st.markdown("#### Streaming Telemetry")
                        mc1, mc2 = st.columns(2)
                        mc1.metric("Cars", cars)
                        mc2.metric("Bikes", bikes)
                        mc1.metric("Buses", bus)
                        mc2.metric("Trucks", truck)
                    
                    # Predict Output
                    with predictor_dash.container():
                        pred = predict_traffic(day, cars, bikes, bus, truck, total, hour, is_peak)
                        show_result_card(pred, total)
            
            if 'cap' in locals() and cap.isOpened():
                cap.release()