# EmotionGraph

Real-time **multi-camera & external-camera** face recognition, mask-aware periocular identification, side-profile detection, 7-emotion AI analytics, and lecture engagement tracking running locally in the browser with Node.js persistence.

## Features

- **50–100+ Crowd & Large-Group Recognition**: Multi-scale crowd tile scanning, small-face crop sharpening, and optimal **Hungarian (Kuhn-Munkres)** 1-to-1 person assignment.
- **Side-Profile & Multi-Angle Detection**: Combines MediaPipe `FaceLandmarker` (478 3D landmarks + 52 ARKit blendshapes), `BlazeFace`, and `@vladmandic/face-api` (`ssdMobilenetv1` + `faceLandmark68Net` + `faceRecognitionNet` 128-D ResNet-34 + `faceExpressionNet`).
- **Mask-Aware Identification & Emotion**: YCbCr + RGB mask detection switches recognition weights toward periocular signed-HOG and upper-face appearance and falls back to eye/brow FACS rules when masked.
- **Multi-Camera & External Camera Support (up to 4 simultaneous feeds)**:
  - **External USB / UVC / HDMI-Capture / Virtual Cameras** (Logitech, Elgato, OBS, DroidCam, Iriun, Camo, etc.) via device selector & plug-and-play `devicechange` detection.
  - **External IP / Network Cameras** (Android IP Webcam, ESP32-CAM, LAN MJPEG/JPEG snapshot/HTTP video streams, including Basic Auth) via a CORS-free local proxy at `/api/cam-proxy`.
- **Lecture Emotion Analytics**: Timed group emotion sampling across all active cameras (deduplicated by recognized identity), Good / Neutral / Bad KPI breakdown, live Chart.js timeline & doughnut charts, and CSV/JSON export.

## Quick Start

1. Make sure [Node.js](https://nodejs.org/) is installed.
2. Start the server:
   - Double-click `start-web.bat` on Windows, **or**
   - Run:
     ```bash
     node server.js
     ```
3. Open `http://localhost:3000` in Chrome or Edge.
4. Click **カメラ起動** / **+ カメラ追加** for local/USB cameras, or click **🌐 外部IPカメラ** to connect an IP/MJPEG/JPEG camera URL.

## Project Structure

- `server.js` — Local HTTP server, `/api/samples` & `/api/lectures` JSON persistence, and `/api/cam-proxy` external camera proxy.
- `index.html` / `style.css` — Multi-camera studio UI and Lecture Analytics dashboard.
- `app.js` — Browser AI pipeline (MediaPipe + Face-API ResNet-34 / SSD / EmotionCNN, Hungarian matching, track smoothing, and Chart.js reporting).
- `face_input.py` — Optional standalone OpenCV + MediaPipe Python capture script.
