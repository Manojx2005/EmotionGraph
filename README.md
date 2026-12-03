<div align="center">

# EmotionGraph

**Local-first, multi-camera AI face recognition, mask-aware tracking, and real-time lecture emotion analytics for classrooms and large groups (50–100+ people).**

![Runtime](https://img.shields.io/badge/Runtime-Node.js%20(Zero%20Dependencies)-339933?style=for-the-badge&logo=node.js&logoColor=white)
![Frontend](https://img.shields.io/badge/Frontend-Vanilla%20JS%20%2B%20HTML%2FCSS-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)
![AI](https://img.shields.io/badge/AI-MediaPipe%20%2B%20face--api.js-009688?style=for-the-badge)
![Charts](https://img.shields.io/badge/Charts-Chart.js%204-FF6384?style=for-the-badge&logo=chartdotjs&logoColor=white)
![Python](https://img.shields.io/badge/Python-Optional%20OpenCV%20CLI-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Privacy](https://img.shields.io/badge/Privacy-100%25%20Local--First-6366F1?style=for-the-badge)

[Intent](#project-intent--goals) · [Capabilities](#key-capabilities) · [Architecture](#system-architecture) · [AI Pipeline](#ai-processing-pipeline) · [Lecture Scoring](#lecture-engagement-scoring) · [Quick Start](#quick-start) · [Usage Guide](#how-to-use-step-by-step) · [Codebase Map](#codebase-map) · [API](#local-server-api)

</div>

---

## Project Intent & Goals

**EmotionGraph** is built to measure student and audience engagement during live lectures and large classes without relying on post-class surveys or sending classroom video to third-party cloud APIs.

### Why we built it
- **Objective classroom feedback in real time:** Instructors can see whether a lecture is engaging, calm/attentive, or losing the room while the session is still happening—and review time-stamped trends afterward.
- **Built for real lecture-hall constraints:** Handles wide-angle rooms with 50–100+ small/distant faces, students wearing surgical masks, side-profile seating angles, and multi-camera coverage (up to 4 simultaneous feeds).
- **Zero-friction setup for the team:** The web studio has **no build step and no `npm install`**—just start the built-in Node.js server (`node server.js`) and open Chrome or Edge.

> [!IMPORTANT]
> **Local-First Privacy Model:** All video decoding, face detection, identity matching, and 7-emotion inference run **100% locally in your browser**. Face enrollments (`face_data.json`) and lecture reports (`lecture_sessions.json`) are persisted only on your local disk. Internet access is only needed on initial page load to fetch MediaPipe WASM/models (`@mediapipe/tasks-vision@0.10.14`), `@vladmandic/face-api@1.7.12` weights, and `Chart.js 4.4.3` from CDN.

---

## Key Capabilities

| Capability | Technical Approach | Classroom Benefit |
| :--- | :--- | :--- |
| **50–100+ Crowd Detection** | Multi-scale crowd tile scanning (`crowd-tile-mode`), small-face crop sharpening, NMS, and temporal tracking (selector: `10`–`200` faces, default `50`) | Detects distant students seated in the back rows of large classrooms |
| **Multi-Angle & Side-Profile Recognition** | Fuses MediaPipe `FaceLandmarker` (478 3D landmarks + 52 ARKit blendshapes), `BlazeFace`, and `@vladmandic/face-api` (`ssdMobilenetv1`, `faceLandmark68Net`, 128-D ResNet-34 `faceRecognitionNet`) | Recognizes faces turned sideways or partially angled away from the camera |
| **Mask-Aware Identification & Emotion** | YCbCr + RGB aligned-pixel mask classifier shifts recognition weight to periocular signed-HOG & upper-face descriptors, and falls back to eye/brow FACS rules | Keeps tracking identity and sentiment accurately even when students wear masks |
| **1-to-1 Identity Lock** | Optimal Hungarian (Kuhn-Munkres) assignment (`solveHungarianMax`) | Prevents the same registered student name from being assigned to two faces in one frame |
| **Multi-Camera & External IP Feeds (up to 4)** | Local/USB/UVC/HDMI & virtual cameras (OBS, DroidCam, Iriun, Camo) with plug-and-play `devicechange` rescanning + IP/MJPEG/JPEG/HTTP streams via `/api/cam-proxy` (Basic Auth supported) | Covers wide lecture halls from multiple angles (front, side, rear, smartphone IP cams) |
| **Lecture Emotion Analytics** | Timed group sampling (`1s` / `2s` / `5s` / `10s`) across all active cameras with cross-camera identity deduplication, KPI cards, Chart.js timeline & doughnut charts, and CSV/JSON export | Produces shareable engagement timelines and post-lecture reports without double-counting |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Inputs["Camera & Media Inputs"]
        USB["Local / USB / Virtual Cameras (getUserMedia)"]
        IP["External IP / MJPEG / JPEG Cameras (LAN / Phone)"]
        IMG["Still Image Upload (Group Photos)"]
    end

    subgraph Server["Local Node.js Backend (server.js :3000)"]
        STATIC["Static File Server (index.html, app.js, style.css)"]
        PROXY["CORS-Free Stream Proxy (/api/cam-proxy)"]
        API["JSON Persistence API (/api/samples, /api/lectures)"]
    end

    subgraph Browser["Browser AI Studio (index.html + app.js)"]
        SCHED["Multi-Camera Round-Robin Scheduler (Max 4 Feeds)"]
        ENGINE["3-Engine AI Pipeline (MediaPipe + ResNet-34 + EmotionCNN)"]
        STAGE["Live Canvas Overlay & Click-to-Inspect"]
        ANALYTICS["Lecture Analytics & Chart.js Dashboard"]
    end

    subgraph Storage["Local Disk Storage & Exports"]
        FDATA["face_data.json (Enrolled Identities)"]
        LDATA["lecture_sessions.json (Saved Reports, gitignored)"]
        EXPORT["Downloadable CSV / JSON Reports"]
    end

    USB --> SCHED
    IMG --> ENGINE
    IP --> PROXY --> SCHED
    STATIC --> Browser
    SCHED --> ENGINE
    ENGINE --> STAGE
    ENGINE --> ANALYTICS
    ENGINE <-->|Save & Load Samples| API
    ANALYTICS <-->|Save & Load Sessions| API
    API <--> FDATA
    API <--> LDATA
    ANALYTICS --> EXPORT
```

---

## AI Processing Pipeline

Every video frame or uploaded photo passes through the multi-stage pipeline inside `app.js`:

```mermaid
flowchart TD
    FRAME["Video Frame or Uploaded Image"] --> TILES["Multi-Scale Crowd Tile Scanner (crowd-tile-mode)"]
    TILES --> FUSE["3-Engine Detection Fusion (FaceLandmarker + BlazeFace + SSD MobileNetV1)"]
    FUSE --> NMS["NMS Deduplication & Temporal Track Smoothing"]

    NMS --> ALIGN["Aligned 96x96 Crop + YCbCr / RGB Mask Classifier"]
    ALIGN -->|"Unmasked"| FULL["ResNet-34 128-D + Full-Face Appearance"]
    ALIGN -->|"Masked"| PERI["Periocular Signed-HOG + Upper-Face Descriptors"]
    FULL --> HUNG["Hungarian 1-to-1 Identity Matching (solveHungarianMax)"]
    PERI --> HUNG

    NMS --> EMO["Hybrid 7-Emotion Engine (52 ARKit FACS + Deep Expression CNN + Eye/Brow Fallback)"]

    HUNG --> MERGE["Per-Face Track State (ID, Mask Status, 7 Emotions)"]
    EMO --> MERGE
    MERGE --> RENDER["Canvas Overlay (Bounding Boxes, 478-pt Mesh, Click-to-Inspect)"]
    MERGE --> DEDUP["Cross-Camera Identity Deduplication"]
    DEDUP --> SNAP["Lecture Timeline Snapshot & Live KPI Charts"]
```

---

## Lecture Engagement Scoring

During a lecture session, EmotionGraph samples all detected faces across active cameras (deduplicating recognized people so someone visible on two cameras is only counted once per tick) and classifies the 7 detected emotions into three classroom sentiment buckets:

| Sentiment Bucket | Included Emotions | Score Weight | Classroom Interpretation |
| :--- | :--- | :---: | :--- |
| **Good / Positive (良い)** | `happy`, `surprised` | `1.0` | Smiles, interest, active positive reaction |
| **Neutral / Attentive (平常)** | `neutral` | `0.6` | Calm, focused listening |
| **Bad / Negative (悪い)** | `sad`, `angry`, `fearful`, `disgusted` | `0.0` | Signs of boredom, confusion, fatigue, or dissatisfaction |

### Score Formula

Computed in `summarizeLectureTimeline()` (`app.js`), weighted by detected face count per snapshot:

```text
Lecture Score = clamp(round(goodPct * 1.0 + neutralPct * 0.6), 0, 100)
```

### Verdict Tiers

| Score Range | UI Verdict Badge | Meaning |
| :---: | :--- | :--- |
| `75% – 100%` | **素晴らしい講義** | High positive engagement and strong classroom energy |
| `60% – 74%` | **良好な講義** | Healthy mix of positive reactions and attentive listening |
| `45% – 59%` | **普通・標準的** | Mostly neutral/passive room; moderate engagement |
| `0% – 44%` | **改善の余地あり** | Elevated negative/fatigue signals; consider a break or interaction |

---

## Quick Start

### Prerequisites
- **[Node.js](https://nodejs.org/)** (any modern LTS release — zero npm packages required)
- **Google Chrome** or **Microsoft Edge** (recommended for WebGL/WASM acceleration)
- **Internet connection on first page load** (to load MediaPipe, `face-api.js`, and Chart.js from CDN)

### Launch the Web Studio

**Option A — Windows One-Click**
Double-click [`start-web.bat`](start-web.bat) to start `node server.js` and automatically open `http://localhost:3000`.

**Option B — Command Line (Windows / macOS / Linux)**
```bash
node server.js
```
Then open **`http://localhost:3000`** in Chrome or Edge.

> [!TIP]
> - Use the **`日本語` / `EN`** toggle in the top-right header anytime to switch the entire studio UI, live overlays, and charts between Japanese and English (saved in `localStorage`).
> - Grant camera permission when prompted at `http://localhost:3000`. If you plug in a new USB/HDMI camera while the page is open, click the **↻** refresh button next to the camera selector (or rely on automatic `devicechange` detection).

---

## How to Use (Step-by-Step)

### 1. Connect Cameras or Upload a Group Photo
- **Local / USB / Virtual Camera:** Select a device from **カメラ**, then click **カメラ起動**. Click **+ カメラ追加** to monitor up to **4 simultaneous feeds** in a grid.
- **External IP / Phone Camera:** Click **外部IPカメラ**, enter the stream URL, optional display name, and stream type (`自動判別` / `MJPEGストリーム` / `JPEGスナップショット` / `HTTP動画`), then click **接続して追加**:
  - Android IP Webcam: `http://192.168.1.100:8080/video` (or `.../shot.jpg`)
  - DroidCam: `http://192.168.1.100:4747/video`
  - Auth-protected LAN/ESP32-CAM: `http://user:pass@192.168.1.100/...`
- **Still Image Analysis:** Click **画像アップロード** to analyze a classroom or group photo.

### 2. Tune Detection & Recognition Controls (Optional)
- **最大検出人数:** Choose `10`, `25`, `50` (default), `75`, `100`, `150`, or `200`.
- **1対1 人物ロック:** Enforces unique identity assignment per frame via Hungarian matching.
- **マスク対応モード:** Prioritizes upper-face / periocular recognition and eye/brow emotion cues.
- **広角・大人数タイル検出:** Splits wide scenes into overlapping tiles to catch small/distant faces (turn off only if you want maximum FPS on close-up single-person feeds).
- **Sliders:** Adjust **検出感度** (default `0.25`) and **一致判定の厳しさ** (default `55%`).

### 3. Enroll Faces for Identity Tracking (Optional)
1. Enter **名前 / ID** (e.g. `山田 太郎 / Manoj`).
2. Choose **フレーム内の対象の顔** (`顔 #1` or `検出された全員`) and **顔の向き・マスク状態** (`neutral`, `masked_front`, `smile`, `left_turn`, `right_turn`, `left_profile`, `right_profile`).
3. Click **5連写登録（推奨）** (captures 5 samples over ~2 seconds for higher accuracy) or **1枚キャプチャ (Space)**.
4. Click any face bounding box on the live canvas to inspect that person's live emotion breakdown and ARKit blendshapes.

### 4. Record & Export a Lecture Analytics Session
1. Scroll to **4. 講義評価・感情アナリティクス**, enter a **講義タイトル**, and pick a **記録間隔** (`1秒`, `2秒`, `5秒`, or `10秒`).
2. Click **講義記録を開始** (or **今すぐ1点記録** to capture a single snapshot from a live feed or uploaded photo).
3. Monitor the live **総合講義評価スコア**, **良い / 平常 / 悪い %** KPI cards, timeline chart, and 3-class or 7-emotion doughnut chart.
4. Click stop to auto-save the session to `lecture_sessions.json` (listed under **保存済み講義レポート**), and export anytime via **CSV保存** or **JSON保存**.

---

## Codebase Map

| File | Role |
| :--- | :--- |
| [`server.js`](server.js) | Zero-dependency Node.js HTTP server (`:3000`), static file host, CORS-free external IP camera proxy (`/api/cam-proxy`), and JSON persistence (`/api/samples`, `/api/lectures`). |
| [`index.html`](index.html) | Multi-camera studio layout, sensitivity controls, enrollment sidebar, and Lecture Emotion Analytics dashboard. |
| [`style.css`](style.css) | Dark-mode responsive UI styling, multi-camera grid, KPI cards, and chart containers. |
| [`i18n.js`](i18n.js) | Japanese / English (`日本語` / `EN`) translation dictionaries, `localStorage` persistence, and domain label formatters. |
| [`app.js`](app.js) | Core browser AI engine: MediaPipe + `face-api.js` loading, crowd tile scanner, mask classifier, Hungarian matcher, 7-emotion engine, multi-camera scheduler, canvas renderer, and Chart.js reporting. |
| [`start-web.bat`](start-web.bat) | Windows launcher that opens `http://localhost:3000` and runs `node server.js`. |
| [`face_input.py`](face_input.py) | Optional standalone Python (OpenCV + MediaPipe) capture tool sharing `face_data.json`. |
| [`face_data.json`](face_data.json) | Local storage for enrolled face descriptors and sample metadata. |
| `lecture_sessions.json` | Auto-created local storage for saved lecture analytics sessions (gitignored). |

<details>
<summary><strong>Inside app.js — 10 Modular Sections (Click to expand for contributors)</strong></summary>

| Section | Responsibility |
| :--- | :--- |
| **1. Model Initialization** | Loads MediaPipe `FaceLandmarker` + `FaceDetector` (BlazeFace) and `@vladmandic/face-api` (`ssdMobilenetv1`, `faceLandmark68Net`, `faceRecognitionNet`, `faceExpressionNet`). |
| **2. Server Persistence Helpers** | Syncs enrolled samples and lecture sessions with `/api/samples` and `/api/lectures` (with `localStorage` fallback). |
| **3. Face Alignment, Mask Classifier & Descriptors** | Performs 96x96 eye-aligned crops, YCbCr + RGB mask detection, periocular signed-HOG, and upper-face geometric descriptors. |
| **4. Multi-Person Identity Matching** | Builds prototype galleries and runs `solveHungarianMax()` for 1-to-1 identity assignment with mask-aware weighting. |
| **5. Hybrid Emotion Recognition Engine** | Blends 52 ARKit blendshapes (FACS), deep expression CNN predictions, and geometric eye/brow rules when masked. |
| **6. Crowd Tile Scanner, NMS & Tracking** | Multi-scale overlapping tile detection, small-face sharpening, cross-engine fusion, NMS, and temporal track smoothing. |
| **7. Multi-Camera Manager & Scheduler** | Manages up to 4 local/USB/external IP camera slots, round-robin inference scheduling, and still image uploads. |
| **8. Canvas Rendering & Click-to-Inspect** | Draws bounding boxes, crowd-scaled badges, 478-point face meshes, and handles click-to-inspect telemetry. |
| **9. Face Sample Enrollment** | Single-shot (`Space`), 5-shot burst capture, sample management, and JSON export. |
| **10. Lecture Emotion Analytics** | Timed multi-camera deduplicated sampling, `summarizeLectureTimeline()` scoring, Chart.js timeline/doughnut updates, history list, and CSV/JSON export. |

</details>

---

## Local Server API

`server.js` exposes 5 lightweight HTTP endpoints on `http://localhost:3000`:

| Method | Endpoint | Purpose |
| :---: | :--- | :--- |
| `GET` | `/api/samples` | Load saved face enrollment dataset from `face_data.json`. |
| `POST` | `/api/samples` | Persist enrolled face dataset to `face_data.json`. |
| `GET` | `/api/lectures` | Load saved lecture analytics sessions from `lecture_sessions.json`. |
| `POST` | `/api/lectures` | Persist lecture analytics sessions to `lecture_sessions.json`. |
| `GET` | `/api/cam-proxy?url=<encoded_url>` | CORS-free HTTP/HTTPS stream proxy for external IP/MJPEG/JPEG cameras (supports redirects and Basic Auth). |

---

## Optional: Standalone Python Capture (`face_input.py`)

<details>
<summary><strong>Use the OpenCV + MediaPipe desktop script to capture samples directly into face_data.json</strong></summary>

1. Install Python dependencies:
   ```bash
   pip install mediapipe opencv-python
   ```
2. Run the script (automatically downloads `face_landmarker.task` on first run):
   ```bash
   python face_input.py
   ```
3. Enter a Person Name / ID in the terminal, then use keyboard controls in the OpenCV window:
   - `T` — Toggle crowd tiling (`ON` by default, up to 100 faces)
   - `Space` or `S` — Capture upper-face descriptor & emotion sample into `face_data.json`
   - `Q` or `Esc` — Quit

</details>
