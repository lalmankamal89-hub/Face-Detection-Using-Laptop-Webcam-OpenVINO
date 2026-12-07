import os
import urllib.request
import cv2
import numpy as np
import openvino as ov
import streamlit as st

# Page configuration
st.set_page_config(page_title="OpenVINO Face Detection", layout="centered")
st.title("OpenVINO Live Face Detection")

# 1. Download and cache the OpenVINO model
@st.cache_resource
def load_openvino_model():
    os.makedirs("models", exist_ok=True)
    base_url = (
        "https://storage.openvinotoolkit.org/repositories/"
        "open_model_zoo/2023.0/models_bin/1/"
        "face-detection-retail-0004/FP32/"
    )
    files = ["face-detection-retail-0004.xml", "face-detection-retail-0004.bin"]
    
    for file in files:
        file_path = os.path.join("models", file)
        if not os.path.exists(file_path):
            urllib.request.urlretrieve(base_url + file, file_path)

    core = ov.Core()
    model = core.read_model("models/face-detection-retail-0004.xml")
    compiled_model = core.compile_model(model, "CPU")
    return compiled_model

with st.spinner("Loading OpenVINO model..."):
    compiled_model = load_openvino_model()

input_layer = compiled_model.input(0)
output_layer = compiled_model.output(0)
_, _, model_h, model_w = input_layer.shape

# 2. Face detection inference function
def detect_faces(frame, conf_threshold=0.5):
    h, w, _ = frame.shape
    
    # Preprocess image to match model input (1, 3, 300, 300)
    resized_frame = cv2.resize(frame, (model_w, model_h))
    input_data = np.expand_dims(resized_frame.transpose(2, 0, 1), axis=0)

    # Run inference
    results = compiled_model([input_data])[output_layer]
    
    # Output shape is [1, 1, N, 7] -> [image_id, label, conf, x_min, y_min, x_max, y_max]
    detections = results[0][0]
    face_count = 0

    for detection in detections:
        confidence = float(detection[2])
        if confidence > conf_threshold:
            face_count += 1
            xmin = int(detection[3] * w)
            ymin = int(detection[4] * h)
            xmax = int(detection[5] * w)
            ymax = int(detection[6] * h)

            # Draw bounding box and confidence score
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            label = f"{confidence * 100:.1f}%"
            cv2.putText(
                frame, label, (xmin, max(ymin - 10, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
            )

    return frame, face_count

# 3. UI Controls
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.05)
run_camera = st.checkbox("Start Camera", value=False)

frame_placeholder = st.empty()
count_placeholder = st.empty()
status_placeholder = st.empty()

# 4. Webcam Loop
if run_camera:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        status_placeholder.error("Could not access the webcam. Check camera permissions.")
    else:
        status_placeholder.success("Camera connected! Detecting faces...")
        while run_camera:
            ret, frame = cap.read()
            if not ret:
                status_placeholder.warning("Failed to grab frame from webcam.")
                break

            # Mirror frame for natural webcam feel
            frame = cv2.flip(frame, 1)

            # Detect faces
            processed_frame, count = detect_faces(frame, confidence_threshold)

            # Convert BGR (OpenCV) to RGB (Streamlit)
            rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)

            # Update Streamlit UI
            frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)
            count_placeholder.subheader(f"Total Faces: {count}")

        cap.release()
else:
    status_placeholder.info("Camera stopped. Check 'Start Camera' above to begin.")
