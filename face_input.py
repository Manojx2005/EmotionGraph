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


def extract_geometric_action_units(landmarks, img_w=1, img_h=1):
    """Extract roll-invariant 3D geometric Action Units from 478 MediaPipe landmarks."""
    if not landmarks or len(landmarks) < 468:
        return None
    w = float(img_w or 1)
    h = float(img_h or 1)

    def dist(i, j):
        a, b = landmarks[i], landmarks[j]
        return math.sqrt(
            ((a.x - b.x) * w) ** 2
            + ((a.y - b.y) * h) ** 2
            + ((getattr(a, "z", 0.0) - getattr(b, "z", 0.0)) * w * 0.5) ** 2
        )

    iod = dist(33, 263)
    if iod < 1e-4:
        return None

    ax, ay = landmarks[33].x * w, landmarks[33].y * h
    bx, by = landmarks[263].x * w, landmarks[263].y * h
    if ax > bx:
        ax, bx = bx, ax
        ay, by = by, ay
    eye_len = math.hypot(bx - ax, by - ay) or 1.0
    down_x = -(by - ay) / eye_len
    down_y = (bx - ax) / eye_len

    def signed_down(x1, y1, x2, y2):
        return ((x1 - x2) * w * down_x + (y1 - y2) * h * down_y) / iod

    ear = 0.5 * (
        dist(159, 145) / max(1e-4, dist(33, 133))
        + dist(386, 374) / max(1e-4, dist(263, 362))
    )
    mar = dist(13, 14) / max(1e-4, dist(61, 291))
    mwr = dist(61, 291) / iod

    mc_x = (landmarks[13].x + landmarks[14].x) * 0.5
    mc_y = (landmarks[13].y + landmarks[14].y) * 0.5
    ca_x = (landmarks[61].x + landmarks[291].x) * 0.5
    ca_y = (landmarks[61].y + landmarks[291].y) * 0.5
    mcc = signed_down(mc_x, mc_y, ca_x, ca_y)

    re_x = (landmarks[159].x + landmarks[145].x) * 0.5
    re_y = (landmarks[159].y + landmarks[145].y) * 0.5
    le_x = (landmarks[386].x + landmarks[374].x) * 0.5
    le_y = (landmarks[386].y + landmarks[374].y) * 0.5
    em_x = (re_x + le_x) * 0.5
    em_y = (re_y + le_y) * 0.5

    brow_inner_h = 0.5 * (
        signed_down(re_x, re_y, landmarks[107].x, landmarks[107].y)
        + signed_down(le_x, le_y, landmarks[336].x, landmarks[336].y)
    )
    brow_outer_h = 0.5 * (
        signed_down(re_x, re_y, landmarks[70].x, landmarks[70].y)
        + signed_down(le_x, le_y, landmarks[300].x, landmarks[300].y)
    )
    brow_gap = dist(107, 336) / iod
    brow_oblique = brow_inner_h - brow_outer_h
    nose_lip_gap = signed_down(landmarks[0].x, landmarks[0].y, em_x, em_y)
    upper_lip_lift = signed_down(landmarks[0].x, landmarks[0].y, landmarks[1].x, landmarks[1].y)

    return {
        "ear": ear,
        "mar": mar,
        "mwr": mwr,
        "mcc": mcc,
        "brow_inner_h": brow_inner_h,
        "brow_outer_h": brow_outer_h,
        "brow_gap": brow_gap,
        "brow_oblique": brow_oblique,
        "nose_lip_gap": nose_lip_gap,
        "upper_lip_lift": upper_lip_lift,
    }


def compute_geometric_emotion_scores(geom_au):
    """Compute 7 universal emotion probabilities from 3D geometric Action Units."""
    if not geom_au:
        return None
    d_ear = geom_au["ear"] - 0.27
    d_mar = geom_au["mar"] - 0.06
    d_mwr = geom_au["mwr"] - 0.52
    d_mcc = geom_au["mcc"] - 0.0
    d_bi = geom_au["brow_inner_h"] - 0.25
    d_bo = geom_au["brow_outer_h"] - 0.24
    d_bg = geom_au["brow_gap"] - 0.27
    d_obl = geom_au["brow_oblique"] - 0.01
    d_nlg = geom_au["nose_lip_gap"] - 0.54
    d_ull = geom_au["upper_lip_lift"] - 0.16

    raw = {
        "Happy": (
            _ramp(d_mcc, 0.018, 0.075) * 0.62
            + _ramp(d_mwr, 0.025, 0.085) * 0.28
            + _ramp(-d_ear, 0.012, 0.06) * 0.14
        )
        * (1.0 - _ramp(-d_mcc, 0.015, 0.04) * 0.70),
        "Surprised": (
            _ramp(0.5 * (d_bi + d_bo), 0.02, 0.075) * 0.38
            + _ramp(d_ear, 0.02, 0.075) * 0.34
            + _ramp(d_mar, 0.08, 0.28) * 0.34
        )
        * (1.0 - _ramp(-d_bi, 0.02, 0.05) * 0.80)
        * (1.0 - _ramp(max(0.0, d_mwr - d_mar * 0.35), 0.045, 0.07) * 0.55),
        "Angry": (
            _ramp(-d_bi, 0.015, 0.06) * 0.44
            + _ramp(-d_bg, 0.01, 0.045) * 0.32
            + _ramp(-d_ear, 0.015, 0.07) * 0.24
        )
        * (1.0 - _ramp(d_mcc, 0.03, 0.05) * 0.80)
        * (1.0 - _ramp(-d_nlg, 0.035, 0.05) * 0.55)
        * (1.0 - _ramp(d_mar, 0.25, 0.25) * 0.50),
        "Sad": (
            _ramp(-d_mcc, 0.014, 0.055) * 0.50
            + _ramp(d_obl, 0.012, 0.05) * 0.30
            + _ramp(d_bi, 0.015, 0.06) * 0.25
        )
        * (1.0 - _ramp(d_mcc, 0.02, 0.04) * 0.85)
        * (1.0 - _ramp(d_ear, 0.03, 0.06) * 0.65)
        * (1.0 - _ramp(d_mar, 0.16, 0.18) * 0.70),
        "Disgusted": (
            _ramp(-d_nlg, 0.015, 0.06) * 0.44
            + _ramp(-d_ull, 0.01, 0.045) * 0.36
            + _ramp(-d_bg, 0.01, 0.045) * 0.15
            + _ramp(-d_bi, 0.015, 0.06) * 0.15
        )
        * (1.0 - _ramp(d_mcc, 0.04, 0.06) * 0.70),
        "Fearful": (
            _ramp(d_ear, 0.02, 0.075) * 0.34
            + _ramp(d_mwr, 0.03, 0.085) * 0.38
            + _ramp(d_bi, 0.015, 0.06) * 0.24
            + _ramp(d_mar, 0.05, 0.22) * 0.12
        )
        * (1.0 - _ramp(d_mcc, 0.035, 0.05) * 0.80)
        * (1.0 - _ramp(max(0.0, d_bo - d_mwr * 0.6), 0.03, 0.06) * 0.60),
    }

    max_expr = max(raw.values())
    raw["Neutral"] = (
        0.72 - max_expr * 2.2
        if max_expr < 0.12
        else max(0.02, 0.42 * math.exp(-(max_expr - 0.12) * 7.5))
    )
    shaped = {k: (max(0.0, v) ** 1.3) + 1e-4 for k, v in raw.items()}
    total = sum(shaped.values()) or 1.0
    return {k: v / total for k, v in shaped.items()}


def classify_emotion_from_blendshapes(blendshapes, landmarks=None, img_w=1, img_h=1):
    """Classify 7 universal emotions from MediaPipe ARKit blendshapes + 3D geometric AUs."""
    geom_probs = compute_geometric_emotion_scores(
        extract_geometric_action_units(landmarks, img_w, img_h)
    )
    if not blendshapes and not geom_probs:
        return "Neutral", 0, (225, 213, 203)
    if not blendshapes:
        top_label = max(geom_probs, key=geom_probs.get)
        confidence = round(geom_probs[top_label] * 100)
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

    brow_up_avg = (brow_inner_up + brow_outer_up) * 0.5
    oblique_brow = max(0.0, brow_inner_up - brow_outer_up * 0.45)

    raw = {
        "Happy": (
            _ramp(smile, 0.14, 0.42) * 0.72
            + _ramp(cheek_squint, 0.12, 0.42) * 0.20
            + _ramp(dimple, 0.12, 0.40) * 0.08
        )
        * (1.0 - _ramp(frown, 0.15, 0.22) * 0.65)
        * (1.0 - _ramp(brow_down, 0.22, 0.28) * 0.35),
        "Surprised": (
            _ramp(brow_up_avg, 0.10, 0.34) * 0.38
            + _ramp(eye_wide, 0.06, 0.26) * 0.32
            + _ramp(max(jaw_open, mouth_funnel * 0.9), 0.10, 0.34) * 0.35
        )
        * (1.0 - _ramp(smile, 0.35, 0.35) * 0.60)
        * (1.0 - _ramp(brow_down, 0.18, 0.26) * 0.80)
        * (1.0 - _ramp(mouth_stretch, 0.14, 0.22) * 0.55),
        "Angry": (
            _ramp(brow_down, 0.14, 0.38) * 0.60
            + _ramp(eff_squint, 0.22, 0.38) * 0.18
            + _ramp(max(mouth_press, mouth_shrug_lower * 0.75), 0.10, 0.32) * 0.26
        )
        * (1.0 - _ramp(smile, 0.18, 0.26) * 0.85)
        * (1.0 - _ramp(brow_inner_up, 0.22, 0.28) * 0.65)
        * (1.0 - _ramp(nose_sneer, 0.10, 0.18) * 0.70),
        "Sad": (
            _ramp(frown, 0.03, 0.16) * 0.48
            + _ramp(max(brow_inner_up, oblique_brow * 1.15), 0.08, 0.28) * 0.36
            + _ramp(mouth_shrug_lower, 0.08, 0.26) * 0.26
        )
        * (1.0 - _ramp(smile, 0.18, 0.25) * 0.85)
        * (1.0 - _ramp(jaw_open, 0.20, 0.25) * 0.75)
        * (1.0 - _ramp(eye_wide, 0.12, 0.22) * 0.75)
        * (1.0 - _ramp(nose_sneer, 0.10, 0.18) * 0.55),
        "Disgusted": (
            _ramp(nose_sneer, 0.025, 0.13) * 0.46
            + _ramp(mouth_upper_up, 0.05, 0.22) * 0.34
            + _ramp(mouth_shrug_upper, 0.07, 0.24) * 0.24
            + _ramp(brow_down, 0.14, 0.35) * 0.12
        )
        * (1.0 - _ramp(smile, 0.32, 0.28) * 0.75)
        * (1.0 - _ramp(jaw_open, 0.38, 0.30) * 0.45),
        "Fearful": (
            _ramp(eye_wide, 0.05, 0.24) * 0.34
            + _ramp(brow_inner_up, 0.10, 0.30) * 0.26
            + _ramp(mouth_stretch, 0.05, 0.20) * 0.44
            + _ramp(jaw_open, 0.08, 0.28) * 0.08
        )
        * (1.0 - _ramp(smile, 0.30, 0.26) * 0.80)
        * (1.0 - _ramp(max(0.0, brow_outer_up - mouth_stretch * 1.2), 0.18, 0.24) * 0.58),
    }

    max_expr = max(raw.values())
    raw["Neutral"] = (
        0.72 - max_expr * 2.2
        if max_expr < 0.12
        else max(0.02, 0.42 * math.exp(-(max_expr - 0.12) * 7.5))
    )

    shaped = {k: (max(0.0, v) ** 1.35) + 1e-4 for k, v in raw.items()}
    total = sum(shaped.values()) or 1.0
    facs_probs = {k: v / total for k, v in shaped.items()}

    if geom_probs:
        probs = {
            k: 0.60 * facs_probs[k] + 0.40 * geom_probs.get(k, 0.0)
            for k in facs_probs
        }
    else:
        probs = facs_probs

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


def _landmark_bbox(face_lms):
    xs = [lm.x for lm in face_lms]
    ys = [lm.y for lm in face_lms]
    return min(xs), min(ys), max(xs), max(ys)


def _is_duplicate_bbox(box_a, box_b):
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    area_a = max(1e-8, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1e-8, (bx1 - bx0) * (by1 - by0))
    area_ratio = max(area_a, area_b) / min(area_a, area_b)

    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    if ix1 > ix0 and iy1 > iy0:
        inter = (ix1 - ix0) * (iy1 - iy0)
        iou = inter / max(1e-8, area_a + area_b - inter)
        io_min = inter / min(area_a, area_b)
        if iou > 0.35 or (io_min > 0.62 and area_ratio < 3.5):
            return True

    cx_a, cy_a = (ax0 + ax1) * 0.5, (ay0 + ay1) * 0.5
    cx_b, cy_b = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
    min_side = min(min(ax1 - ax0, ay1 - ay0), min(bx1 - bx0, by1 - by0))
    return area_ratio < 3.5 and math.hypot(cx_a - cx_b, cy_a - cy_b) < min_side * 0.42


def _make_landmark_proxy(x, y, z):
    class _Lm:
        __slots__ = ("x", "y", "z")

        def __init__(self, px, py, pz):
            self.x = px
            self.y = py
            self.z = pz

    return _Lm(x, y, z)


def detect_crowd_tiled(image_landmarker, rgb_frame, overlap=0.25, max_faces=100):
    """Run full-frame + 2x2 overlapping tile face detection with IoU deduplication."""
    h, w, _ = rgb_frame.shape
    candidates = []

    def add_result(res, tile_meta=None):
        if not res or not res.face_landmarks:
            return
        for idx, face_lms in enumerate(res.face_landmarks):
            if len(candidates) >= max_faces:
                break
            if not face_lms or len(face_lms) < 387:
                continue
            bx0, by0, bx1, by1 = _landmark_bbox(face_lms)
            if tile_meta is not None:
                c, r, cols, rows, sx, sy, sw, sh = tile_meta
                if (
                    (c > 0 and bx0 < 0.008)
                    or (c < cols - 1 and bx1 > 0.992)
                    or (r > 0 and by0 < 0.008)
                    or (r < rows - 1 and by1 > 0.992)
                ):
                    continue
                tx, ty, tw, th = sx / w, sy / h, sw / w, sh / h
                mapped_lms = [
                    _make_landmark_proxy(
                        max(0.0, min(1.0, tx + pt.x * tw)),
                        max(0.0, min(1.0, ty + pt.y * th)),
                        getattr(pt, "z", 0.0) * tw,
                    )
                    for pt in face_lms
                ]
                bbox = _landmark_bbox(mapped_lms)
            else:
                mapped_lms = face_lms
                bbox = (bx0, by0, bx1, by1)

            if any(_is_duplicate_bbox(c_item["bbox"], bbox) for c_item in candidates):
                continue

            face_bs = (
                res.face_blendshapes[idx]
                if res.face_blendshapes and idx < len(res.face_blendshapes)
                else []
            )
            candidates.append(
                {"landmarks": mapped_lms, "blendshapes": face_bs, "bbox": bbox}
            )

    mp_full = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    add_result(image_landmarker.detect(mp_full))

    cols, rows = 2, 2
    tw_norm = 1.0 / (cols - (cols - 1) * overlap)
    th_norm = 1.0 / (rows - (rows - 1) * overlap)
    step_x = (1.0 - tw_norm) / (cols - 1)
    step_y = (1.0 - th_norm) / (rows - 1)

    for r in range(rows):
        for c in range(cols):
            if len(candidates) >= max_faces:
                break
            sx = max(0, int(min(1.0 - tw_norm, c * step_x) * w))
            sy = max(0, int(min(1.0 - th_norm, r * step_y) * h))
            sw = max(1, min(w - sx, int(tw_norm * w)))
            sh = max(1, min(h - sy, int(th_norm * h)))
            tile_rgb = rgb_frame[sy : sy + sh, sx : sx + sw].copy()
            mp_tile = mp.Image(image_format=mp.ImageFormat.SRGB, data=tile_rgb)
            add_result(
                image_landmarker.detect(mp_tile),
                (c, r, cols, rows, sx, sy, sw, sh),
            )

    return [(c["landmarks"], c["blendshapes"]) for c in candidates]


def save_sample(person_name, faces, samples, img_w=1, img_h=1):
    if not faces:
        print("No face detected to save.")
        return samples

    for idx, (face_lms, face_bs) in enumerate(faces):
        label = person_name if len(faces) == 1 else f"{person_name}_{idx+1}"
        emo_label, emo_conf, _ = classify_emotion_from_blendshapes(
            face_bs, face_lms, img_w, img_h
        )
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

    print(f"Saved {len(faces)} face(s) -> {OUTPUT_JSON}")
    return samples


def main():
    ensure_model()
    person_name = input("Enter Person Name / ID (default: User): ").strip() or "User"

    video_options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=100,
        min_face_detection_confidence=0.25,
        min_face_presence_confidence=0.35,
        min_tracking_confidence=0.25,
    )
    image_options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        output_face_blendshapes=True,
        num_faces=100,
        min_face_detection_confidence=0.25,
        min_face_presence_confidence=0.35,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (camera index 0).")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    samples = load_existing_samples()
    crowd_tile_enabled = True
    last_ts_ms = 0
    print(
        "\nWebcam started (Max 100 Faces, Crowd Tiling ON). "
        "Press [T] to toggle crowd tiling, [SPACE/S] to capture, [Q] to quit."
    )

    with (
        vision.FaceLandmarker.create_from_options(video_options) as video_landmarker,
        vision.FaceLandmarker.create_from_options(image_options) as image_landmarker,
    ):
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if crowd_tile_enabled:
                faces = detect_crowd_tiled(image_landmarker, rgb_frame, overlap=0.25, max_faces=100)
            else:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                last_ts_ms = max(last_ts_ms + 1, int(time.time() * 1000))
                result = video_landmarker.detect_for_video(mp_image, last_ts_ms)
                faces = [
                    (
                        lms,
                        result.face_blendshapes[i]
                        if result.face_blendshapes and i < len(result.face_blendshapes)
                        else [],
                    )
                    for i, lms in enumerate(result.face_landmarks or [])
                ]

            h, w, _ = frame.shape
            if faces:
                is_crowd = len(faces) >= 15
                font_scale = 0.42 if is_crowd else 0.58
                thickness = 1 if is_crowd else 2

                for idx, (face_landmarks, face_bs) in enumerate(faces):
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

                    emo_label, emo_conf, emo_color = classify_emotion_from_blendshapes(
                        face_bs, face_landmarks, w, h
                    )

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
            elif key == ord("t"):
                crowd_tile_enabled = not crowd_tile_enabled
                print(f"Crowd tiling: {'ON' if crowd_tile_enabled else 'OFF'}")
            elif key in (ord(" "), ord("s")):
                samples = save_sample(person_name, faces, samples, w, h)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
