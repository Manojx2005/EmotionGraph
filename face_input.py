"""
MediaPipe Face Landmarker — Multi-Person & Mask-Aware Python Script
Reference: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/python

Requirements:
    pip install mediapipe opencv-python
"""

import json
import math
import os
import time
import urllib.request
from datetime import datetime

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")
OUTPUT_JSON = os.path.join(os.path.dirname(__file__), "face_data.json")

# Upper-face (Periocular) landmark indices visible above a face mask
UPPER_FACE_INDICES = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    468, 469, 470, 471, 472,
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
    473, 474, 475, 476, 477,
    46, 53, 52, 65, 55, 70, 63, 105, 66, 107,
    276, 283, 282, 295, 285, 300, 293, 334, 296, 336,
    168, 6, 197, 195, 5, 8, 9, 151, 10,
    109, 67, 103, 54, 21, 162, 127, 234, 338, 297, 332, 284, 251, 389, 356, 454,
]


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading {MODEL_PATH} from Google MediaPipe storage...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")


def compute_upper_face_descriptor(landmarks):
    if len(landmarks) < 468:
        return None
    l_eye = landmarks[33]
    r_eye = landmarks[263]
    cx = (l_eye.x + r_eye.x) / 2.0
    cy = (l_eye.y + r_eye.y) / 2.0
    cz = (l_eye.z + r_eye.z) / 2.0
    dx = r_eye.x - l_eye.x
    dy = r_eye.y - l_eye.y
    dz = r_eye.z - l_eye.z
    scale = math.sqrt(dx * dx + dy * dy + dz * dz) or 1e-5
    angle = -math.atan2(dy, dx)
    cos_a, sin_a = math.cos(angle), math.sin(angle)

    desc = []
    for idx in UPPER_FACE_INDICES:
        if idx >= len(landmarks):
            continue
        pt = landmarks[idx]
        rx = (pt.x - cx) / scale
        ry = (pt.y - cy) / scale
        rz = (pt.z - cz) / scale
        ax = rx * cos_a - ry * sin_a
        ay = rx * sin_a + ry * cos_a
        desc.extend([round(ax, 5), round(ay, 5), round(rz, 5)])
    return desc


def recognize_upper_face(desc, samples):
    if not desc or not samples:
        return "Unregistered", 0
    best_name = "Unknown"
    best_dist = float("inf")
    for s in samples:
        s_desc = s.get("upperFaceDescriptor")
        if not s_desc or len(s_desc) != len(desc):
            continue
        sum_sq = sum((a - b) ** 2 for a, b in zip(desc, s_desc))
        dist = math.sqrt(sum_sq / (len(desc) / 3.0))
        if dist < best_dist:
            best_dist = dist
            best_name = s.get("person", "Unknown")
    similarity = max(0, min(100, round((1.0 - best_dist / 0.35) * 100)))
    return (best_name if similarity >= 52 else "Unknown"), similarity


def _ramp(val, floor, span):
    return max(0.0, min(1.0, (val - floor) / span))


def classify_emotion_from_blendshapes(blendshapes):
    """Classify 7 universal emotions from MediaPipe ARKit blendshapes using FACS rules."""
    if not blendshapes:
        return "Neutral", 0, (225, 213, 203)

    bs_map = {cat.category_name: cat.score for cat in blendshapes}
    bs = lambda name: bs_map.get(name, 0.0)

    smile = (bs("mouthSmileLeft") + bs("mouthSmileRight")) / 2.0
    cheek_squint = (bs("cheekSquintLeft") + bs("cheekSquintRight")) / 2.0
    eye_squint = (bs("eyeSquintLeft") + bs("eyeSquintRight")) / 2.0
    eye_blink = (bs("eyeBlinkLeft") + bs("eyeBlinkRight")) / 2.0
    eff_squint = eye_squint * max(0.0, 1.0 - eye_blink * 0.85)
    eye_wide = (bs("eyeWideLeft") + bs("eyeWideRight")) / 2.0
    brow_down = (bs("browDownLeft") + bs("browDownRight")) / 2.0
    brow_inner_up = bs("browInnerUp")
    brow_outer_up = (bs("browOuterUpLeft") + bs("browOuterUpRight")) / 2.0
    jaw_open = bs("jawOpen")
    mouth_funnel = bs("mouthFunnel")
    frown = (bs("mouthFrownLeft") + bs("mouthFrownRight")) / 2.0
    mouth_press = (bs("mouthPressLeft") + bs("mouthPressRight")) / 2.0
    mouth_stretch = (bs("mouthStretchLeft") + bs("mouthStretchRight")) / 2.0
    mouth_upper_up = (bs("mouthUpperUpLeft") + bs("mouthUpperUpRight")) / 2.0
    mouth_shrug_lower = bs("mouthShrugLower")
    mouth_shrug_upper = bs("mouthShrugUpper")
    nose_sneer = (bs("noseSneerLeft") + bs("noseSneerRight")) / 2.0
    dimple = (bs("mouthDimpleLeft") + bs("mouthDimpleRight")) / 2.0

    raw = {
        "Happy": (
            _ramp(smile, 0.14, 0.46) * 0.78
            + _ramp(cheek_squint, 0.12, 0.45) * 0.22
            + _ramp(dimple, 0.15, 0.45) * 0.08
        )
        * (1.0 - _ramp(frown, 0.20, 0.25) * 0.60),
        "Surprised": (
            _ramp(brow_inner_up * 0.5 + brow_outer_up * 0.5, 0.16, 0.44) * 0.45
            + _ramp(eye_wide, 0.08, 0.34) * 0.30
            + _ramp(max(jaw_open, mouth_funnel * 0.85), 0.15, 0.42) * 0.40
        )
        * (1.0 - _ramp(smile, 0.35, 0.35) * 0.65)
        * (1.0 - _ramp(brow_down, 0.22, 0.30) * 0.75),
        "Angry": (
            _ramp(brow_down, 0.15, 0.40) * 0.62
            + _ramp(eff_squint, 0.28, 0.40) * 0.18
            + _ramp(
                max(mouth_press, mouth_shrug_lower * 0.7, nose_sneer * 1.4),
                0.12,
                0.36,
            )
            * 0.28
        )
        * (1.0 - _ramp(smile, 0.18, 0.28) * 0.85)
        * (1.0 - _ramp(brow_inner_up, 0.24, 0.32) * 0.65),
        "Sad": (
            _ramp(frown, 0.07, 0.26) * 0.48
            + _ramp(brow_inner_up, 0.15, 0.42) * 0.34
            + _ramp(mouth_shrug_lower, 0.20, 0.40) * 0.26
        )
        * (1.0 - _ramp(smile, 0.15, 0.25) * 0.90)
        * (1.0 - _ramp(jaw_open, 0.18, 0.25) * 0.80)
        * (1.0 - _ramp(eye_wide, 0.12, 0.24) * 0.70),
        "Disgusted": (
            _ramp(nose_sneer, 0.04, 0.20) * 0.42
            + _ramp(mouth_upper_up, 0.09, 0.30) * 0.38
            + _ramp(mouth_shrug_upper, 0.13, 0.34) * 0.22
            + _ramp(brow_down, 0.15, 0.38) * 0.15
        )
        * (1.0 - _ramp(smile, 0.18, 0.28) * 0.85)
        * (1.0 - _ramp(jaw_open, 0.35, 0.30) * 0.50),
        "Fearful": (
            _ramp(eye_wide, 0.08, 0.30) * 0.36
            + _ramp(brow_inner_up, 0.18, 0.40) * 0.32
            + _ramp(mouth_stretch, 0.09, 0.30) * 0.36
            + _ramp(jaw_open, 0.10, 0.34) * 0.16
        )
        * (1.0 - _ramp(smile, 0.20, 0.25) * 0.85)
        * (1.0 - _ramp(brow_outer_up, 0.35, 0.35) * 0.35),
    }

    max_expr = max(raw.values())
    raw["Neutral"] = (
        0.85 - max_expr * 1.5
        if max_expr < 0.18
        else max(0.02, 0.45 * (1.0 - (max_expr - 0.18) / 0.35))
    )

    shaped = {k: (max(0.0, v) ** 1.5) + 1e-4 for k, v in raw.items()}
    total = sum(shaped.values()) or 1.0
    probs = {k: v / total for k, v in shaped.items()}

    top_label = max(probs, key=probs.get)
    confidence = round(probs[top_label] * 100)
    bgr_colors = {
        "Happy": (153, 211, 52),
        "Surprised": (248, 189, 56),
        "Angry": (113, 113, 248),
        "Sad": (250, 165, 96),
        "Fearful": (252, 132, 192),
        "Disgusted": (53, 230, 163),
        "Neutral": (225, 213, 203),
    }
    return top_label, confidence, bgr_colors[top_label]


def load_existing_samples():
    if os.path.exists(OUTPUT_JSON):
        try:
            with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_sample(person_name, result, samples):
    if not result.face_landmarks:
        print("No face detected to save.")
        return samples

    for idx, face_lms in enumerate(result.face_landmarks):
        label = person_name if len(result.face_landmarks) == 1 else f"{person_name}_{idx+1}"
        face_bs = (
            result.face_blendshapes[idx]
            if result.face_blendshapes and idx < len(result.face_blendshapes)
            else []
        )
        emo_label, emo_conf, _ = classify_emotion_from_blendshapes(face_bs)
        samples.insert(
            0,
            {
                "person": label,
                "pose": "python_capture",
                "emotion": {"label": emo_label, "confidence": emo_conf},
                "timestamp": datetime.now().isoformat(),
                "landmarkCount": len(face_lms),
                "upperFaceDescriptor": compute_upper_face_descriptor(face_lms),
                "landmarks": [],
            },
        )

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)

    print(f"Saved {len(result.face_landmarks)} face(s) -> {OUTPUT_JSON}")
    return samples


def main():
    ensure_model()
    person_name = input("Enter Person Name / ID (default: User): ").strip() or "User"

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=60,
        min_face_detection_confidence=0.15,
        min_face_presence_confidence=0.15,
        min_tracking_confidence=0.15,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (camera index 0).")

    samples = load_existing_samples()
    print("\nWebcam started (Max 60 Faces, Emotion & Mask-Aware Mode). Press [SPACE/S] to capture, [Q] to quit.")

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int(time.time() * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            h, w, _ = frame.shape
            if result.face_landmarks:
                is_crowd = len(result.face_landmarks) >= 15
                font_scale = 0.42 if is_crowd else 0.58
                thickness = 1 if is_crowd else 2

                for idx, face_landmarks in enumerate(result.face_landmarks):
                    xs = [lm.x * w for lm in face_landmarks]
                    ys = [lm.y * h for lm in face_landmarks]
                    x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))

                    # Highlight Upper-Face (Mask-Invariant) landmarks in cyan
                    for u_idx in UPPER_FACE_INDICES:
                        if u_idx < len(face_landmarks):
                            lm = face_landmarks[u_idx]
                            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 2, (255, 220, 0), -1)

                    desc = compute_upper_face_descriptor(face_landmarks)
                    name, sim = recognize_upper_face(desc, samples)

                    face_bs = (
                        result.face_blendshapes[idx]
                        if result.face_blendshapes and idx < len(result.face_blendshapes)
                        else []
                    )
                    emo_label, emo_conf, emo_color = classify_emotion_from_blendshapes(face_bs)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 128), 2)
                    cv2.putText(
                        frame,
                        f"#{idx+1} {name} ({sim}%)",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale,
                        (0, 255, 128),
                        thickness,
                    )
                    cv2.putText(
                        frame,
                        f"{emo_label} {emo_conf}%",
                        (x1, min(h - 8, y2 + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale,
                        emo_color,
                        thickness,
                    )

            cv2.imshow("MediaPipe Face Landmarker - Multi-Person & Mask-Aware", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (ord(" "), ord("s")):
                samples = save_sample(person_name, result, samples)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
