# OpenVINO Live Face Detection (Streamlit App)

A real-time webcam face detection web application built with **Streamlit**, **OpenCV**, and **Intel® OpenVINO™** using the pre-trained `face-detection-retail-0004` model.

## Features
- **Real-Time Inference:** Fast CPU inference powered by OpenVINO Runtime.
- **Automatic Model Setup:** Automatically downloads and caches the OpenVINO IR model (`.xml` and `.bin`) on first launch.
- **Interactive Controls:** Adjust the detection confidence threshold in real time via the sidebar.
- **Live Face Counter:** Displays bounding boxes, confidence percentages, and total detected faces per frame.

## Project Structure
```text
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
└── models/             # Auto-created directory storing OpenVINO model files