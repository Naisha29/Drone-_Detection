import streamlit as st
import cv2
import tempfile
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from mpl_toolkits.mplot3d import Axes3D

# ---------------------- LOAD MODEL ---------------------- #
MODEL_PATH = "/Users/naishachawla/Downloads/Drone_Detection/runs/detect/train/weights/best.pt"
model = YOLO(MODEL_PATH)

st.title("Drone Detection System")
tab_upload, tab_live = st.tabs(["📂 Upload Image/Video", "📷 Live Camera"])

# ---------------------- PROCESS FRAME ---------------------- #
def process_frame(frame, frame_count, start_time,
                  detection_frames, detection_times, detection_confidences,
                  bbox_areas, frame_numbers, x_centers, y_centers):
    results = model.predict(source=frame, conf=0.1, save=False, show=False)
    boxes = results[0].boxes
    annotated_frame = results[0].plot()

    if boxes is not None and len(boxes) > 0:
        current_time = time.time() - start_time
        detection_frames.append(frame_count)
        detection_times.append(current_time)
        detection_confidences.extend(boxes.conf.tolist())

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x_center = (x1 + x2) / 2
            y_center = (y1 + y2) / 2
            x_centers.append(x_center.item())
            y_centers.append(y_center.item())
            area = (x2 - x1) * (y2 - y1)
            bbox_areas.append(area.item())
            frame_numbers.append(frame_count)
    else:
        bbox_areas.append(0)
        frame_numbers.append(frame_count)

    return annotated_frame

# ---------------------- GRAPHS ---------------------- #
def plot_upload_graphs(confidences, x_centers, y_centers, frame_numbers):
    st.subheader("📊 Uploaded File Detection Graphs")

    # 1. Boxplot
    fig1, ax1 = plt.subplots()
    ax1.boxplot(confidences)
    ax1.set_title("Distribution of Drone Detection Confidences")
    ax1.set_ylabel("Confidence")
    ax1.grid(True)
    st.pyplot(fig1)
    st.markdown("---")

    # 2. 3D scatter
    fig2 = plt.figure()
    ax2 = fig2.add_subplot(111, projection='3d')
    ax2.scatter(x_centers, y_centers, confidences, c=confidences, cmap='viridis')
    ax2.set_xlabel('X Position')
    ax2.set_ylabel('Y Position')
    ax2.set_zlabel('Confidence')
    ax2.set_title("3D Plot of Drone Detections")
    st.pyplot(fig2)
    st.markdown("---")

    # 3. Trajectory
    fig3, ax3 = plt.subplots(figsize=(6, 6))
    if len(x_centers) > 1:
        ax3.quiver(x_centers[:-1], y_centers[:-1],
                   np.diff(x_centers), np.diff(y_centers),
                   scale_units='xy', angles='xy', scale=1,
                   color='blue', alpha=0.6)
    sc = ax3.scatter(x_centers, y_centers, c=frame_numbers, cmap='plasma', s=20)
    ax3.invert_yaxis()
    ax3.set_title("Drone Movement Path (Trajectory)")
    ax3.set_xlabel("X Center")
    ax3.set_ylabel("Y Center")
    plt.colorbar(sc, label='Frame')
    ax3.grid(True)
    st.pyplot(fig3)
    st.markdown("---")

def plot_live_graphs(detection_frames, frame_count):
    st.subheader("📊 Live Detection Graphs")

    # Occurrences
    fig1, ax1 = plt.subplots()
    ax1.plot(detection_frames, [1]*len(detection_frames), 'ro', label="Detections")
    ax1.set_title("Drone Detection Occurrences")
    ax1.set_xlabel("Frame Number")
    ax1.set_ylabel("Detection (1 = Detected)")
    ax1.legend()
    ax1.grid(True)
    st.pyplot(fig1)
    st.markdown("---")

    # Gap between detections
    if len(detection_frames) > 1:
        gaps = np.diff(detection_frames)
        fig2, ax2 = plt.subplots()
        ax2.plot(gaps, marker='o', linestyle='--')
        ax2.set_title("Gap Between Consecutive Detections")
        ax2.set_xlabel("Detection Event Index")
        ax2.set_ylabel("Frames Between Detections")
        ax2.axhline(np.mean(gaps), color='r', linestyle='dashed', label='Average Gap')
        ax2.legend()
        ax2.grid(True)
        st.pyplot(fig2)
        st.markdown("---")

    # Pie chart
    detected = len(detection_frames)
    undetected = frame_count - detected
    fig3, ax3 = plt.subplots()
    ax3.pie([detected, undetected], labels=["Detected", "No Detection"],
            autopct='%1.1f%%', colors=['orange', 'gray'])
    ax3.set_title("Detection Coverage")
    st.pyplot(fig3)
    st.markdown("---")

# ---------------------- TAB 1: UPLOAD IMAGE/VIDEO ---------------------- #
with tab_upload:
    st.subheader("Upload Image or Video")
    uploaded_file = st.file_uploader("Choose an image or video file",
                                     type=["jpg", "jpeg", "png", "mp4", "avi", "mov"])

    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())

        detection_confidences = []
        x_centers, y_centers, frame_numbers = [], [], []
        detection_frames, detection_times, bbox_areas = [], [], []
        frame_count = 0
        start_time = time.time()

        if uploaded_file.type.startswith("video"):
            cap = cv2.VideoCapture(tfile.name)
            stframe = st.empty()
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                annotated_frame = process_frame(frame, frame_count, start_time,
                                                detection_frames, detection_times, detection_confidences,
                                                bbox_areas, frame_numbers, x_centers, y_centers)

                stframe.image(annotated_frame, channels="BGR")
                frame_count += 1
            cap.release()
        else:
            img = cv2.imread(tfile.name)
            annotated_frame = process_frame(img, frame_count, start_time,
                                            detection_frames, detection_times, detection_confidences,
                                            bbox_areas, frame_numbers, x_centers, y_centers)
            st.image(annotated_frame, channels="BGR")

        if len(detection_confidences) > 0:
            plot_upload_graphs(detection_confidences, x_centers, y_centers, frame_numbers)

# ---------------------- TAB 2: LIVE CAMERA ---------------------- #
# ---------------------- TAB 2: LIVE CAMERA ---------------------- #
with tab_live:
    if "live_running" not in st.session_state:
        st.session_state.live_running = False

    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶️ Start Live Detection"):
            st.session_state.live_running = True
    with col2:
        if st.button("⏹️ Stop Live Detection"):
            st.session_state.live_running = False

    if st.session_state.live_running:
        cap = cv2.VideoCapture(0)

        detection_frames, detection_times, detection_confidences = [], [], []
        bbox_areas, frame_numbers, x_centers, y_centers = [], [], [], []
        frame_count = 0
        start_time = time.time()

        stframe = st.empty()

        while st.session_state.live_running:
            ret, frame = cap.read()
            if not ret:
                break

            annotated_frame = process_frame(frame, frame_count, start_time,
                                            detection_frames, detection_times, detection_confidences,
                                            bbox_areas, frame_numbers, x_centers, y_centers)

            stframe.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
            frame_count += 1

            # Small delay to reduce CPU load
            time.sleep(0.03)

        cap.release()
        plot_live_graphs(detection_frames, frame_count)


        