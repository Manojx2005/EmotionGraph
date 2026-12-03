import {
  FaceLandmarker,
  FaceDetector,
  FilesetResolver,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import {
  getLang,
  setLang,
  t,
  applyStaticTranslations,
  getLocale,
  getEmotionLabel,
  getEmotionDisplayPair,
  getEmotionModeLabel,
  getPoseLabel,
  getVerdictLabel,
  getBlendshapeLabel,
} from "./i18n.js";

// DOM Elements
const langToggle = document.getElementById("lang-toggle");
const statusBadge = document.getElementById("status-badge");
const webcamBtn = document.getElementById("webcam-btn");
const cameraSelect = document.getElementById("camera-select");
const refreshCamerasBtn = document.getElementById("refresh-cameras-btn");
const addCameraBtn = document.getElementById("add-camera-btn");
const externalCamToggleBtn = document.getElementById("external-cam-toggle-btn");
const externalCamPanel = document.getElementById("external-cam-panel");
const externalCamUrlInput = document.getElementById("external-cam-url");
const externalCamNameInput = document.getElementById("external-cam-name");
const externalCamTypeSelect = document.getElementById("external-cam-type");
const externalCamConnectBtn = document.getElementById("external-cam-connect-btn");
const imageUpload = document.getElementById("image-upload");
const maxFacesSelect = document.getElementById("max-faces-select");
const uniqueMatchCheckbox = document.getElementById("unique-match-mode");
const maskModeCheckbox = document.getElementById("mask-mode");
const toggleMesh = document.getElementById("toggle-mesh");
const toggleEmotion = document.getElementById("toggle-emotion");
const crowdTileCheckbox = document.getElementById("crowd-tile-mode");
const confidenceSlider = document.getElementById("confidence-slider");
const confidenceVal = document.getElementById("confidence-val");
const thresholdSlider = document.getElementById("threshold-slider");
const thresholdVal = document.getElementById("threshold-val");

const cameraGrid = document.getElementById("camera-grid");
const uploadedImage = document.getElementById("uploaded-image");
const canvasElement = document.getElementById("output-canvas");
const canvasCtx = canvasElement.getContext("2d");
const placeholder = document.getElementById("placeholder");

const activeCamerasCountEl = document.getElementById("active-cameras-count");
const faceCountEl = document.getElementById("face-count");
const detectorSourceEl = document.getElementById("detector-source");
const registeredPeopleCountEl = document.getElementById("registered-people-count");
const fpsCounterEl = document.getElementById("fps-counter");

const personNameInput = document.getElementById("person-name");
const targetFaceSelect = document.getElementById("target-face-select");
const sampleNoteSelect = document.getElementById("sample-note");
const captureBtn = document.getElementById("capture-btn");
const burstBtn = document.getElementById("burst-btn");
const telemetrySummary = document.getElementById("telemetry-summary");
const emotionPanel = document.getElementById("emotion-panel");
const blendshapesList = document.getElementById("blendshapes-list");
const datasetList = document.getElementById("dataset-list");
const sampleCountEl = document.getElementById("sample-count");
const exportBtn = document.getElementById("export-btn");
const clearBtn = document.getElementById("clear-btn");

let faceLandmarker = null;
let faceDetector = null;
let faceApi = null;
let deepNetReady = false;
let expressionNetReady = false;
let ssdNetReady = false;
let landmark68NetReady = false;
let deepNetLoadPromise = null;

let runningMode = "IMAGE";
let lastTelemetryUpdateMs = 0;

// Multi-camera & image state
const activeCameras = []; // Array of CameraSlot objects
let activeCameraId = null;
let nextCameraSlotSeq = 1;
let schedulerRunning = false;
let schedulerCamCursor = 0;
let availableVideoDevices = [];

let imageDetections = [];
let currentDetections = []; // Active view detections (active camera or uploaded image)
const capturedSamples = [];
let cachedPrototypes = null; // Invalidated whenever capturedSamples mutates
const drawingUtils = new DrawingUtils(canvasCtx);

const MAX_CAMERAS = 4;
const MAX_NEURAL_PER_VIDEO_FRAME = 2;
const MAX_EXPR_PER_VIDEO_FRAME = 10;

let currentStatusState = {
  key: "statusLoading",
  className: "badge loading",
  params: {},
};
let initErrorDetail = null;

function setStatusBadge(key, className = null, params = {}) {
  currentStatusState = {
    key,
    className: className || currentStatusState.className,
    params,
  };
  if (statusBadge) {
    statusBadge.textContent = t(key, params);
    if (className) statusBadge.className = className;
  }
}

function getCurrentReadyStatusKey() {
  if (deepNetReady && expressionNetReady && ssdNetReady) return "statusAllModelsReady";
  if (deepNetReady && expressionNetReady) return "statusAllModelsReadyNoSsd";
  if (deepNetReady) return ssdNetReady ? "statusResNetSsdReady" : "statusResNetFacsReady";
  if (expressionNetReady || ssdNetReady) return "statusHybridFallback";
  if (faceLandmarker) return "statusHogFacsFallback";
  return "statusLoading";
}

function refreshDetectorSourceText() {
  if (!detectorSourceEl) return;
  if (deepNetReady && expressionNetReady && ssdNetReady) {
    detectorSourceEl.textContent = t("detectorAll");
  } else if (deepNetReady && expressionNetReady) {
    detectorSourceEl.textContent = t("detectorResNetCnn");
  } else if (deepNetReady) {
    detectorSourceEl.textContent = ssdNetReady ? t("detectorResNetSsdFacs") : t("detectorResNetFacs");
  } else if (expressionNetReady || ssdNetReady) {
    detectorSourceEl.textContent =
      `${t("detectorHogPrefix")}${ssdNetReady ? t("detectorSsdPart") : ""}` +
      `${t("detectorHogPart")}${expressionNetReady ? t("detectorCnnPart") : t("detectorFacsPart")}`;
  } else if (faceLandmarker) {
    detectorSourceEl.textContent = t("detectorHogFacs");
  } else {
    detectorSourceEl.textContent = t("detectorBase");
  }
}

function formatRecognitionName(rec) {
  if (!rec) return t("recUnknown");
  if (rec.matched) return rec.name;
  return rec.unregistered ? t("recUnregistered") : t("recUnknown");
}

function invalidatePrototypeCache() {
  cachedPrototypes = null;
}

// Offscreen canvases for aligned appearance extraction, mask pixel analysis, tiling & thumbnails
const alignedCanvas = document.createElement("canvas");
alignedCanvas.width = 96;
alignedCanvas.height = 96;
const alignedCtx = alignedCanvas.getContext("2d", { willReadFrequently: true });
alignedCtx.imageSmoothingEnabled = true;
alignedCtx.imageSmoothingQuality = "high";

const deepCropCanvas = document.createElement("canvas");
deepCropCanvas.width = 150;
deepCropCanvas.height = 150;
const deepCropCtx = deepCropCanvas.getContext("2d", { willReadFrequently: true });
deepCropCtx.imageSmoothingEnabled = true;
deepCropCtx.imageSmoothingQuality = "high";

const flipDeepCanvas = document.createElement("canvas");
flipDeepCanvas.width = 150;
flipDeepCanvas.height = 150;
const flipDeepCtx = flipDeepCanvas.getContext("2d");

const ssdCanvas = document.createElement("canvas");
const ssdCtx = ssdCanvas.getContext("2d");

const profileCropCanvas = document.createElement("canvas");
const profileCropCtx = profileCropCanvas.getContext("2d");
profileCropCtx.imageSmoothingEnabled = true;
profileCropCtx.imageSmoothingQuality = "high";

const exprCropCanvas = document.createElement("canvas");
exprCropCanvas.width = 128;
exprCropCanvas.height = 128;
const exprCropCtx = exprCropCanvas.getContext("2d", { willReadFrequently: true });
exprCropCtx.imageSmoothingEnabled = true;
exprCropCtx.imageSmoothingQuality = "high";

const flipExprCanvas = document.createElement("canvas");
flipExprCanvas.width = 128;
flipExprCanvas.height = 128;
const flipExprCtx = flipExprCanvas.getContext("2d");

const tileCanvas = document.createElement("canvas");
const tileCtx = tileCanvas.getContext("2d");

const LANDMARKER_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const DETECTOR_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";
const WASM_ROOT_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";

// Upper-face (Periocular) landmark indices visible above a face mask
const UPPER_FACE_INDICES = [
  33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
  468, 469, 470, 471, 472,
  263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
  473, 474, 475, 476, 477,
  46, 53, 52, 65, 55, 70, 63, 105, 66, 107,
  276, 283, 282, 295, 285, 300, 293, 334, 296, 336,
  168, 6, 197, 195, 5, 8, 9, 151, 10,
  109, 67, 103, 54, 21, 162, 127, 234, 338, 297, 332, 284, 251, 389, 356, 454,
];

const PERSON_COLORS = [
  "#10b981",
  "#3b82f6",
  "#f59e0b",
  "#ec4899",
  "#8b5cf6",
  "#06b6d4",
  "#84cc16",
  "#f97316",
  "#14b8a6",
  "#6366f1",
  "#eab308",
  "#f43f5e",
  "#a855f7",
  "#0ea5e9",
  "#22c55e",
  "#fb923c",
];

function getEngineConfidenceThresholds(sliderVal) {
  const base = Math.max(0.05, Math.min(0.7, Number(sliderVal) || 0.25));
  return {
    landmarkerDet: Math.max(0.18, Math.min(0.75, base)),
    landmarkerPresence: Math.max(0.32, Math.min(0.8, base + 0.15)),
    landmarkerTrack: Math.max(0.25, Math.min(0.8, base + 0.05)),
    blazeDet: Math.max(0.48, Math.min(0.85, base + 0.25)),
    ssdImageProposal: Math.max(0.28, Math.min(0.68, base + 0.1)),
    ssdUnverifiedKeep: Math.max(0.48, Math.min(0.78, base + 0.25)),
    ssdVideo: Math.max(0.45, Math.min(0.75, base + 0.22)),
    blazeUnverifiedKeep: Math.max(0.62, Math.min(0.88, base + 0.38)),
  };
}

// 1. Initialize MediaPipe FaceLandmarker + FaceDetector + Deep ResNet-34 + ExpressionNet
async function initModels() {
  try {
    const filesetResolver = await FilesetResolver.forVisionTasks(WASM_ROOT_URL);
    const th = getEngineConfidenceThresholds(confidenceSlider.value);
    const maxFaces = parseInt(maxFacesSelect.value, 10) || 50;

    async function createWithDelegate(delegate) {
      const landmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath: LANDMARKER_MODEL_URL,
          delegate,
        },
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
        runningMode: runningMode,
        numFaces: Math.min(maxFaces, 60),
        minFaceDetectionConfidence: th.landmarkerDet,
        minFacePresenceConfidence: th.landmarkerPresence,
        minTrackingConfidence: th.landmarkerTrack,
      });

      const detector = await FaceDetector.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath: DETECTOR_MODEL_URL,
          delegate,
        },
        runningMode: runningMode,
        minDetectionConfidence: th.blazeDet,
      });

      return { landmarker, detector };
    }

    try {
      const models = await createWithDelegate("GPU");
      faceLandmarker = models.landmarker;
      faceDetector = models.detector;
    } catch (gpuError) {
      console.warn("GPU delegate unavailable, falling back to CPU:", gpuError);
      const models = await createWithDelegate("CPU");
      faceLandmarker = models.landmarker;
      faceDetector = models.detector;
    }

    setStatusBadge("statusMediaPipeReady", "badge ready");
    webcamBtn.disabled = false;
    if (addCameraBtn) addCameraBtn.disabled = false;
    if (externalCamToggleBtn) externalCamToggleBtn.disabled = false;
    imageUpload.disabled = false;

    if (externalCamUrlInput) {
      try {
        const lastExtUrl = localStorage.getItem("emotiongraph_last_ext_cam_url");
        if (lastExtUrl) externalCamUrlInput.value = lastExtUrl;
      } catch {
        // Ignore storage access errors
      }
    }

    await loadSamplesFromServer();
    if (typeof refreshCameraDevices === "function") {
      refreshCameraDevices();
    }

    // Load 128-D ResNet-34 FaceRecognitionNet asynchronously for deep neural identity matching
    deepNetLoadPromise = loadDeepRecognitionNet();
  } catch (err) {
    console.error("Failed to initialize MediaPipe models:", err);
    initErrorDetail = err.message || String(err);
    setStatusBadge("statusModelError", "badge error");
    telemetrySummary.textContent = t("initError", { error: initErrorDetail });
  }
}

async function loadDeepRecognitionNet() {
  try {
    const mod = await import(
      "https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.12/dist/face-api.esm.js"
    );
    faceApi = mod;
    const MODEL_URI = "https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.12/model";
    const [recRes, exprRes, ssdRes, lm68Res] = await Promise.allSettled([
      faceApi.nets.faceRecognitionNet.loadFromUri(MODEL_URI),
      faceApi.nets.faceExpressionNet.loadFromUri(MODEL_URI),
      faceApi.nets.ssdMobilenetv1.loadFromUri(MODEL_URI),
      faceApi.nets.faceLandmark68Net.loadFromUri(MODEL_URI),
    ]);
    deepNetReady = recRes.status === "fulfilled";
    expressionNetReady = exprRes.status === "fulfilled";
    ssdNetReady = ssdRes.status === "fulfilled";
    landmark68NetReady = lm68Res.status === "fulfilled";

    if (deepNetReady || expressionNetReady || ssdNetReady) {
      setStatusBadge(getCurrentReadyStatusKey(), "badge ready");
      refreshDetectorSourceText();
    } else {
      throw new Error("Neural weights unavailable");
    }

    if (ssdNetReady) {
      await rescanUploadedImageIfVisible();
    }
  } catch (err) {
    console.warn("Deep neural nets fallback to Aligned HOG + FACS Emotion:", err);
    setStatusBadge("statusHogFacsFallback", "badge ready");
    refreshDetectorSourceText();
  }
}

initModels();

async function rescanUploadedImageIfVisible() {
  if (activeCameras.length === 0 && !uploadedImage.hidden && uploadedImage.naturalWidth > 0) {
    imageDetections = await runHybridDetection(
      uploadedImage,
      false,
      performance.now(),
      null
    );
    currentDetections = imageDetections;
    renderDetections(currentDetections, false);
  }
}

// Sliders & Controls
confidenceSlider.addEventListener("input", async () => {
  const minConf = parseFloat(confidenceSlider.value);
  confidenceVal.textContent = minConf.toFixed(2);
  const th = getEngineConfidenceThresholds(minConf);
  if (faceLandmarker) {
    await faceLandmarker.setOptions({
      minFaceDetectionConfidence: th.landmarkerDet,
      minFacePresenceConfidence: th.landmarkerPresence,
      minTrackingConfidence: th.landmarkerTrack,
    });
  }
  if (faceDetector) {
    await faceDetector.setOptions({
      minDetectionConfidence: th.blazeDet,
    });
  }
});

confidenceSlider.addEventListener("change", () => {
  rescanUploadedImageIfVisible();
});

thresholdSlider.addEventListener("input", () => {
  thresholdVal.textContent = `${thresholdSlider.value}%`;
});

maxFacesSelect.addEventListener("change", async () => {
  const maxFaces = parseInt(maxFacesSelect.value, 10) || 50;
  if (faceLandmarker) {
    await faceLandmarker.setOptions({ numFaces: Math.min(maxFaces, 60) });
  }
  await rescanUploadedImageIfVisible();
});

// 2. Server Persistence Helpers
async function loadSamplesFromServer() {
  try {
    const res = await fetch("/api/samples");
    if (res.ok) {
      const data = await res.json();
      if (Array.isArray(data)) {
        // Keep only samples that have appearance features (v2+) so old geometry-only samples don't misidentify people
        const validSamples = data.filter((s) => s.version >= 2 && s.upperAppearance);
        capturedSamples.splice(0, capturedSamples.length, ...validSamples);
        invalidatePrototypeCache();
        if (validSamples.length !== data.length) {
          syncSamplesToServer();
        }
        renderDatasetList();
      }
    }
  } catch {
    // Ignore
  }
}

async function syncSamplesToServer() {
  try {
    await fetch("/api/samples", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(capturedSamples, null, 2),
    });
  } catch {
    // Ignore
  }
}

// ============================================================================
// 3. FACE ALIGNMENT, MASK vs NO-MASK CLASSIFIER & APPEARANCE DESCRIPTORS
// ============================================================================

/**
 * Computes unified eye-center coordinates from MediaPipe 478 landmarks
 * so mesh-478, SSD-68, and BlazeFace share identical crop framing.
 */
function getMeshEyeCenters(lm) {
  if (!lm || lm.length < 387) return null;
  const rEye = {
    x: (lm[33].x + lm[133].x) / 2,
    y: (lm[159].y + lm[145].y) / 2,
    z: ((lm[33].z || 0) + (lm[133].z || 0)) / 2,
  };
  const lEye = {
    x: (lm[263].x + lm[362].x) / 2,
    y: (lm[386].y + lm[374].y) / 2,
    z: ((lm[263].z || 0) + (lm[362].z || 0)) / 2,
  };
  return { rEye, lEye };
}

/**
 * Computes normalized [0..1] eye-center coordinates from face-api 68 landmarks.
 */
function getLandmarks68EyeCenters(positions, normW, normH) {
  if (!positions || positions.length < 48 || !normW || !normH) return null;
  let rx = 0, ry = 0, lx = 0, ly = 0;
  for (let i = 36; i <= 41; i++) {
    rx += positions[i].x;
    ry += positions[i].y;
  }
  for (let i = 42; i <= 47; i++) {
    lx += positions[i].x;
    ly += positions[i].y;
  }
  return {
    rEye: { x: rx / 6 / normW, y: ry / 6 / normH, z: 0 },
    lEye: { x: lx / 6 / normW, y: ly / 6 / normH, z: 0 },
  };
}

/**
 * Estimates horizontal yaw angle (degrees, -88..+88) and profile flags
 * across MediaPipe 478-mesh, SSD-68 landmarks, and BlazeFace keypoints.
 */
function estimateFacePose(source, landmarks478, landmarks68, keypoints, bbox, srcW, srcH) {
  let yawDeg = 0;
  const bw = Math.max(1e-4, (bbox?.xMax ?? 1) - (bbox?.xMin ?? 0));
  const bh = Math.max(1e-4, (bbox?.yMax ?? 1) - (bbox?.yMin ?? 0));
  const aspect = srcW && srcH ? srcW / srcH : 1;

  if (source === "mesh-478" && landmarks478 && landmarks478.length >= 455) {
    const nose = landmarks478[1];
    const rCheek = landmarks478[234];
    const lCheek = landmarks478[454];
    const cheekSpan = Math.max(1e-4, Math.abs(lCheek.x - rCheek.x));
    const cheekMidX = (rCheek.x + lCheek.x) / 2;
    const ratioYaw = ((nose.x - cheekMidX) / (cheekSpan * 0.5)) * 78;

    const eyeDx = Math.max(1e-4, Math.abs(landmarks478[263].x - landmarks478[33].x));
    const eyeDz = (landmarks478[263].z || 0) - (landmarks478[33].z || 0);
    const zYaw = (Math.atan2(eyeDz, eyeDx) * 180) / Math.PI;
    yawDeg = ratioYaw * 0.65 + zYaw * 0.35;
  } else if (landmarks68 && landmarks68.length >= 31) {
    const jawL = landmarks68[0];
    const jawR = landmarks68[16];
    const nose = landmarks68[30];
    const jawSpan = Math.max(1e-4, Math.abs(jawR.x - jawL.x));
    const jawMid = (jawL.x + jawR.x) / 2;
    yawDeg = ((nose.x - jawMid) / (jawSpan * 0.5)) * 82;

    // Also check foreshortened 2D eye span relative to box height
    let rx = 0, lx = 0;
    for (let i = 36; i <= 41; i++) rx += landmarks68[i].x;
    for (let i = 42; i <= 47; i++) lx += landmarks68[i].x;
    const eyeSpanNorm = Math.abs(lx / 6 - rx / 6) * aspect;
    if (eyeSpanNorm < bh * 0.25 && Math.abs(yawDeg) < 48) {
      yawDeg = (yawDeg >= 0 ? 1 : -1) * 48;
    }
  } else if (keypoints && keypoints.length >= 3) {
    const rEye = keypoints[0];
    const lEye = keypoints[1];
    const nose = keypoints[2];
    const earR = keypoints[4];
    const earL = keypoints[5];
    if (earR && earL && Math.abs(earL.x - earR.x) > 1e-4) {
      const midX = (earR.x + earL.x) / 2;
      const span = Math.abs(earL.x - earR.x);
      yawDeg = ((nose.x - midX) / (span * 0.5)) * 78;
    } else {
      const eyeMidX = (rEye.x + lEye.x) / 2;
      yawDeg = ((nose.x - eyeMidX) / Math.max(1e-4, bw * 0.45)) * 68;
    }
  } else if (source === "ssd-profile") {
    const pixelAspect = (bw * (srcW || 1)) / Math.max(1e-4, bh * (srcH || 1));
    yawDeg = pixelAspect < 0.64 ? 48 : 0;
  }

  yawDeg = Math.max(-88, Math.min(88, yawDeg));
  const absYaw = Math.abs(yawDeg);
  const isProfile = absYaw >= 36;
  const isExtremeProfile = absYaw >= 54;
  const poseLabel = getPoseLabel({ yawDeg });

  return { yawDeg, isProfile, isExtremeProfile, poseLabel };
}

/**
 * Warps/aligns a detected face onto the 96x96 `alignedCanvas` and 150x150 `deepCropCanvas`.
 * Uses unified eye centers with yaw-robust bounding-box scale clamping and profile anchor blending
 * so side profiles (45°-88°) do not over-zoom or spin.
 */
function alignFaceToCanvas(sourceElement, rEyeNorm, lEyeNorm, srcW, srcH, bbox = null, yawDeg = 0) {
  let rEyeX = rEyeNorm.x * srcW;
  let rEyeY = rEyeNorm.y * srcH;
  let lEyeX = lEyeNorm.x * srcW;
  let lEyeY = lEyeNorm.y * srcH;

  if (rEyeX > lEyeX && Math.abs(lEyeY - rEyeY) < Math.abs(lEyeX - rEyeX) * 2) {
    [rEyeX, lEyeX] = [lEyeX, rEyeX];
    [rEyeY, lEyeY] = [lEyeY, rEyeY];
  }

  const eyeMidX = (rEyeX + lEyeX) / 2;
  const eyeMidY = (rEyeY + lEyeY) / 2;
  const dx = lEyeX - rEyeX;
  const dy = lEyeY - rEyeY;
  const eyeDist2D = Math.hypot(dx, dy) || 1;

  const bboxW = bbox ? Math.max(1, (bbox.xMax - bbox.xMin) * srcW) : eyeDist2D * 2.2;
  const bboxH = bbox ? Math.max(1, (bbox.yMax - bbox.yMin) * srcH) : eyeDist2D * 2.6;
  const bboxCx = bbox ? ((bbox.xMin + bbox.xMax) * 0.5) * srcW : eyeMidX;
  const bboxUpperY = bbox ? (bbox.yMin * srcH + bboxH * 0.38) : eyeMidY;

  // Yaw-robust scale: prevents 4x-10x zoom blow-up when 2D eyeDist shrinks on side profiles
  const effectiveEyeSpan = Math.max(eyeDist2D, bboxH * 0.36, bboxW * 0.32, 8);

  // Clamp and damp roll rotation on side profiles where eyes overlap horizontally
  const absYaw = Math.abs(yawDeg || 0);
  let angle = Math.max(-0.65, Math.min(0.65, Math.atan2(dy, Math.max(1, dx))));
  if (absYaw > 42) {
    angle *= Math.max(0, 1 - (absYaw - 42) / 30);
  }

  // Blend crop anchor from eye midpoint toward face box center for profiles
  const profileBlendX = absYaw > 25 ? Math.min(0.85, (absYaw - 25) / 40) : 0;
  const profileBlendY = absYaw > 25 ? Math.min(0.65, (absYaw - 25) / 45) : 0;
  const anchorX = eyeMidX * (1 - profileBlendX) + bboxCx * profileBlendX;
  const anchorY = eyeMidY * (1 - profileBlendY) + bboxUpperY * profileBlendY;

  const scale = 27 / effectiveEyeSpan;

  alignedCtx.save();
  alignedCtx.clearRect(0, 0, 96, 96);
  alignedCtx.translate(48, 34);
  alignedCtx.rotate(-angle);
  alignedCtx.scale(scale, scale);
  alignedCtx.drawImage(sourceElement, -anchorX, -anchorY);
  alignedCtx.restore();

  // Also prepare 150x150 crop for Deep ResNet-34 when needed (native ~52px eye span framing)
  const deepScale = 52 / effectiveEyeSpan;
  deepCropCtx.save();
  deepCropCtx.clearRect(0, 0, 150, 150);
  deepCropCtx.translate(75, 58);
  deepCropCtx.rotate(-angle);
  deepCropCtx.scale(deepScale, deepScale);
  deepCropCtx.drawImage(sourceElement, -anchorX, -anchorY);
  deepCropCtx.restore();
}

function getFlippedDeepCropCanvas() {
  flipDeepCtx.save();
  flipDeepCtx.clearRect(0, 0, 150, 150);
  flipDeepCtx.translate(150, 0);
  flipDeepCtx.scale(-1, 1);
  flipDeepCtx.drawImage(deepCropCanvas, 0, 0);
  flipDeepCtx.restore();
  return flipDeepCanvas;
}

/**
 * Extracts a 128x128 full-face crop with ~14% margin on all sides so raised eyebrows,
 * forehead, and dropped/laughing jaws are never clipped for ExpressionCNN.
 */
function extractExpressionCrop(
  sourceElement,
  bbox,
  rEyeNorm,
  lEyeNorm,
  srcW,
  srcH,
  yawDeg = 0
) {
  const bw = Math.max(4, ((bbox?.xMax ?? 1) - (bbox?.xMin ?? 0)) * srcW);
  const bh = Math.max(4, ((bbox?.yMax ?? 1) - (bbox?.yMin ?? 0)) * srcH);
  const cx = (((bbox?.xMin ?? 0) + (bbox?.xMax ?? 1)) * 0.5) * srcW;
  const cy = (((bbox?.yMin ?? 0) + (bbox?.yMax ?? 1)) * 0.5) * srcH;
  const side = Math.max(8, Math.max(bw, bh) * 1.28);

  let angle = 0;
  if (rEyeNorm && lEyeNorm) {
    let rx = rEyeNorm.x * srcW;
    let ry = rEyeNorm.y * srcH;
    let lx = lEyeNorm.x * srcW;
    let ly = lEyeNorm.y * srcH;
    if (rx > lx && Math.abs(ly - ry) < Math.abs(lx - rx) * 2) {
      [rx, lx] = [lx, rx];
      [ry, ly] = [ly, ry];
    }
    const dx = lx - rx;
    const dy = ly - ry;
    angle = Math.max(-0.48, Math.min(0.48, Math.atan2(dy, Math.max(1, dx))));
    if (Math.abs(yawDeg || 0) > 42) {
      angle = 0;
    }
  }

  const scale = 128 / side;
  exprCropCtx.save();
  exprCropCtx.fillStyle = "#808080";
  exprCropCtx.fillRect(0, 0, 128, 128);
  exprCropCtx.translate(64, 64);
  exprCropCtx.rotate(-angle);
  exprCropCtx.scale(scale, scale);
  exprCropCtx.drawImage(sourceElement, -cx, -cy);
  exprCropCtx.restore();
}

function getFlippedExprCropCanvas() {
  flipExprCtx.save();
  flipExprCtx.clearRect(0, 0, 128, 128);
  flipExprCtx.translate(128, 0);
  flipExprCtx.scale(-1, 1);
  flipExprCtx.drawImage(exprCropCanvas, 0, 0);
  flipExprCtx.restore();
  return flipExprCanvas;
}

/**
 * Assesses aligned face crop quality using 2D Laplacian variance (sharpness),
 * quantile contrast (p95 - p5), exposure clipping, and left-right illumination skew.
 */
function assessFaceCropQuality(imgData, poseInfo = null, facePx = 80) {
  const w = imgData.width || 96;
  const h = imgData.height || 96;
  const d = imgData.data;
  const x0 = Math.floor(w * 0.15);
  const x1 = Math.ceil(w * 0.85);
  const y0 = Math.floor(h * 0.15);
  const y1 = Math.ceil(h * 0.85);

  const lum = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    lum[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
  }

  const hist = new Uint32Array(256);
  let sumY = 0;
  let clipCount = 0;
  let leftSum = 0;
  let leftN = 0;
  let rightSum = 0;
  let rightN = 0;
  let roiCount = 0;
  let lapSum = 0;
  let lapSumSq = 0;
  let lapCount = 0;
  const halfW = w * 0.5;

  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const idx = y * w + x;
      const yVal = lum[idx];
      const bin = yVal < 0 ? 0 : yVal > 255 ? 255 : Math.round(yVal);
      hist[bin]++;
      sumY += yVal;
      roiCount++;
      if (yVal < 10 || yVal > 248) clipCount++;
      if (x < halfW) {
        leftSum += yVal;
        leftN++;
      } else {
        rightSum += yVal;
        rightN++;
      }
      if (x > x0 && x < x1 - 1 && y > y0 && y < y1 - 1) {
        const lap =
          4 * yVal - lum[idx - 1] - lum[idx + 1] - lum[idx - w] - lum[idx + w];
        lapSum += lap;
        lapSumSq += lap * lap;
        lapCount++;
      }
    }
  }

  const meanY = sumY / (roiCount || 1);
  const lapMean = lapSum / (lapCount || 1);
  const sharpness = Math.max(0, lapSumSq / (lapCount || 1) - lapMean * lapMean);
  const clipRatio = clipCount / (roiCount || 1);
  const lightingSkew = Math.abs(leftSum / (leftN || 1) - rightSum / (rightN || 1));

  const target5 = roiCount * 0.05;
  const target95 = roiCount * 0.95;
  let cum = 0;
  let p5 = 0;
  let p95 = 255;
  let foundP5 = false;
  for (let b = 0; b < 256; b++) {
    cum += hist[b];
    if (!foundP5 && cum >= target5) {
      p5 = b;
      foundP5 = true;
    }
    if (cum >= target95) {
      p95 = b;
      break;
    }
  }
  const contrast = Math.max(0, p95 - p5);

  const sharpnessNorm = Math.min(1, sharpness / 180);
  const exposureNorm =
    Math.max(0, 1 - Math.abs(meanY - 128) / 96) * Math.max(0, 1 - clipRatio * 2.5);
  const contrastNorm = Math.min(1, contrast / 120);
  const skewNorm = Math.max(0.25, 1 - lightingSkew / 75);
  const yawRad = (Math.abs(poseInfo?.yawDeg || 0) * Math.PI) / 180;
  const poseNorm = Math.max(0.3, Math.cos(yawRad));
  const sizeNorm = Math.max(0.25, Math.min(1, (facePx || 80) / 85));

  const rawQuality =
    (0.32 * sharpnessNorm +
      0.22 * exposureNorm +
      0.18 * contrastNorm +
      0.14 * poseNorm +
      0.14 * sizeNorm) *
    (0.75 + 0.25 * skewNorm);

  const quality = Math.max(0.15, Math.min(1, rawQuality));
  const isBlurry = sharpness < 42;
  const isPoorLighting =
    meanY < 72 || meanY > 205 || contrast < 45 || lightingSkew > 26;
  const isBacklit = meanY < 78 || (clipRatio > 0.15 && contrast < 65);

  return {
    quality,
    sharpness: Math.round(sharpness),
    meanY: Math.round(meanY),
    contrast: Math.round(contrast),
    lightingSkew: Math.round(lightingSkew),
    isBlurry,
    isPoorLighting,
    isBacklit,
  };
}

/**
 * Custom photometric normalizer: Clamped Gray-World white balance +
 * 4x4 bilinear-interpolated CLAHE on Y luminance + adaptive unsharp mask.
 */
function normalizeFacePhotometry(ctx, w = 150, h = 150, qualityInfo = null) {
  const img = ctx.getImageData(0, 0, w, h);
  const d = img.data;
  const n = w * h;

  const x0 = Math.floor(w * 0.15);
  const x1 = Math.ceil(w * 0.85);
  const y0 = Math.floor(h * 0.15);
  const y1 = Math.ceil(h * 0.85);
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let roiN = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const idx = (y * w + x) * 4;
      sumR += d[idx];
      sumG += d[idx + 1];
      sumB += d[idx + 2];
      roiN++;
    }
  }
  const avgR = sumR / (roiN || 1);
  const avgG = sumG / (roiN || 1);
  const avgB = sumB / (roiN || 1);
  const avgGray = (avgR + avgG + avgB) / 3;
  const clampGain = (g) => Math.max(0.82, Math.min(1.22, g));
  const gainR = clampGain(avgGray / Math.max(8, avgR));
  const gainG = clampGain(avgGray / Math.max(8, avgG));
  const gainB = clampGain(avgGray / Math.max(8, avgB));

  const yBuf = new Float32Array(n);
  const cbBuf = new Float32Array(n);
  const crBuf = new Float32Array(n);

  let roiYSum = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const idx = y * w + x;
      const r = Math.min(255, d[idx * 4] * gainR);
      const g = Math.min(255, d[idx * 4 + 1] * gainG);
      const b = Math.min(255, d[idx * 4 + 2] * gainB);
      roiYSum += 0.299 * r + 0.587 * g + 0.114 * b;
    }
  }
  const roiMeanY = Math.max(12, Math.min(242, roiYSum / (roiN || 1)));
  // Adaptive luminance gamma correction for under/over-exposed crops before CLAHE
  const gamma =
    roiMeanY < 105 || roiMeanY > 170
      ? Math.max(0.45, Math.min(1.45, Math.log(124 / 255) / Math.log(roiMeanY / 255)))
      : 1.0;
  const gammaLut = new Float32Array(256);
  for (let b = 0; b < 256; b++) {
    gammaLut[b] = gamma === 1.0 ? b : 255 * Math.pow(b / 255, gamma);
  }

  for (let i = 0; i < n; i++) {
    const r = Math.min(255, d[i * 4] * gainR);
    const g = Math.min(255, d[i * 4 + 1] * gainG);
    const b = Math.min(255, d[i * 4 + 2] * gainB);
    const yRaw = 0.299 * r + 0.587 * g + 0.114 * b;
    const yBin = yRaw < 0 ? 0 : yRaw > 255 ? 255 : (yRaw + 0.5) | 0;
    yBuf[i] = gammaLut[yBin];
    cbBuf[i] = -0.168736 * r - 0.331264 * g + 0.5 * b;
    crBuf[i] = 0.5 * r - 0.418688 * g - 0.081312 * b;
  }

  // 4x4 Bilinear-Interpolated CLAHE on luminance Y (flat typed-array LUTs)
  const gridX = 4;
  const gridY = 4;
  const tileW = w / gridX;
  const tileH = h / gridY;
  const luts = new Uint8Array(gridY * gridX * 256);
  const hist = new Uint32Array(256);

  for (let ty = 0; ty < gridY; ty++) {
    const tyStart = Math.floor(ty * tileH);
    const tyEnd = Math.min(h, Math.ceil((ty + 1) * tileH));
    for (let tx = 0; tx < gridX; tx++) {
      const txStart = Math.floor(tx * tileW);
      const txEnd = Math.min(w, Math.ceil((tx + 1) * tileW));
      hist.fill(0);
      let tilePixels = 0;
      for (let y = tyStart; y < tyEnd; y++) {
        const rowOff = y * w;
        for (let x = txStart; x < txEnd; x++) {
          const yv = yBuf[rowOff + x];
          const bin = yv < 0 ? 0 : yv > 255 ? 255 : (yv + 0.5) | 0;
          hist[bin]++;
          tilePixels++;
        }
      }

      const clipLimit = Math.max(2, ((tilePixels * 2.4) / 256 + 0.5) | 0);
      let excess = 0;
      for (let b = 0; b < 256; b++) {
        if (hist[b] > clipLimit) {
          excess += hist[b] - clipLimit;
          hist[b] = clipLimit;
        }
      }
      const redist = (excess / 256) | 0;
      const rem = excess - redist * 256;
      for (let b = 0; b < 256; b++) {
        hist[b] += redist + (b < rem ? 1 : 0);
      }

      const lutBase = (ty * gridX + tx) * 256;
      let cdf = 0;
      let cdfMin = 0;
      let foundMin = false;
      for (let b = 0; b < 256; b++) {
        cdf += hist[b];
        if (!foundMin && cdf > 0) {
          cdfMin = cdf;
          foundMin = true;
        }
        const denom = tilePixels - cdfMin || 1;
        const mapped = (((cdf - cdfMin) * 255) / denom + 0.5) | 0;
        luts[lutBase + b] = mapped > 255 ? 255 : mapped < 0 ? 0 : mapped;
      }
    }
  }

  const rgbBuf = new Float32Array(n * 3);
  for (let y = 0; y < h; y++) {
    const gy = (y + 0.5) / tileH - 0.5;
    let ty0 = gy | 0;
    if (gy < 0) ty0 = 0;
    if (ty0 >= gridY) ty0 = gridY - 1;
    const ty1 = ty0 + 1 < gridY ? ty0 + 1 : ty0;
    const fy = gy < 0 ? 0 : gy > gridY - 1 ? 0 : gy - ty0;
    const fy0 = 1 - fy;
    const rowTile0 = ty0 * gridX;
    const rowTile1 = ty1 * gridX;

    for (let x = 0; x < w; x++) {
      const gx = (x + 0.5) / tileW - 0.5;
      let tx0 = gx | 0;
      if (gx < 0) tx0 = 0;
      if (tx0 >= gridX) tx0 = gridX - 1;
      const tx1 = tx0 + 1 < gridX ? tx0 + 1 : tx0;
      const fx = gx < 0 ? 0 : gx > gridX - 1 ? 0 : gx - tx0;
      const fx0 = 1 - fx;

      const idx = y * w + x;
      const yOrig = yBuf[idx];
      const bin = yOrig < 0 ? 0 : yOrig > 255 ? 255 : (yOrig + 0.5) | 0;
      const yClahe =
        luts[(rowTile0 + tx0) * 256 + bin] * fy0 * fx0 +
        luts[(rowTile0 + tx1) * 256 + bin] * fy0 * fx +
        luts[(rowTile1 + tx0) * 256 + bin] * fy * fx0 +
        luts[(rowTile1 + tx1) * 256 + bin] * fy * fx;
      const yOut = yClahe * 0.78 + yOrig * 0.22;

      const cb = cbBuf[idx];
      const cr = crBuf[idx];
      const o = idx * 3;
      rgbBuf[o] = yOut + 1.402 * cr;
      rgbBuf[o + 1] = yOut - 0.344136 * cb - 0.714136 * cr;
      rgbBuf[o + 2] = yOut + 1.772 * cb;
    }
  }

  // Adaptive unsharp mask (skip if already crisp to prevent ringing)
  const sharpenAmt =
    qualityInfo && qualityInfo.sharpness > 260
      ? 0
      : qualityInfo?.isBlurry
        ? 0.55
        : 0.3;
  const stride = w * 3;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const pIdx = (y * w + x) * 4;
      const rIdx = (y * w + x) * 3;
      const isInterior = x > 0 && x < w - 1 && y > 0 && y < h - 1 && sharpenAmt > 0;
      for (let c = 0; c < 3; c++) {
        let val = rgbBuf[rIdx + c];
        if (isInterior) {
          const avgNb =
            (rgbBuf[rIdx - 3 + c] +
              rgbBuf[rIdx + 3 + c] +
              rgbBuf[rIdx - stride + c] +
              rgbBuf[rIdx + stride + c]) *
            0.25;
          val = val + (val - avgNb) * sharpenAmt;
        }
        d[pIdx + c] = val < 0 ? 0 : val > 255 ? 255 : val;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
}

/**
 * Compatibility wrapper for small/poor-lighting face crop enhancement.
 */
function enhanceSmallFaceCrop(ctx, w = 150, h = 150, qualityInfo = null) {
  normalizeFacePhotometry(ctx, w, h, qualityInfo);
}

/**
 * Pixel + Chromaticity + Lip-Contrast Mask Detector
 * Accurately determines whether a person is wearing a mask (MASK ON vs NO MASK)
 * by comparing their own upper-face skin (forehead & periorbital skin) against
 * their lower face (nose tip, mouth/lips, cheeks, chin) in YCbCr + RGB space.
 * Dampens false positives on side profiles and dark textured beards/shadows.
 */
function detectMaskFromAlignedPixels(imgData, poseInfo = null, facePx = 80) {
  const absYaw = Math.abs(poseInfo?.yawDeg || 0);
  const isSmallFace = facePx > 0 && facePx < 55;
  const data = imgData.data;
  const w = 96;

  function sampleRegionStats(x0, y0, x1, y1) {
    let sumR = 0,
      sumG = 0,
      sumB = 0;
    let sumY = 0,
      sumCb = 0,
      sumCr = 0;
    let sumLumSq = 0;
    let skinPixels = 0;
    let count = 0;

    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const idx = (y * w + x) * 4;
        const r = data[idx];
        const g = data[idx + 1];
        const b = data[idx + 2];

        const Y = 0.299 * r + 0.587 * g + 0.114 * b;
        const Cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        const Cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;

        sumR += r;
        sumG += g;
        sumB += b;
        sumY += Y;
        sumCb += Cb;
        sumCr += Cr;
        sumLumSq += Y * Y;
        count++;

        // Human skin chromaticity locus across diverse skin tones
        const isSkinColor =
          Cr >= 133 &&
          Cr <= 182 &&
          Cb >= 75 &&
          Cb <= 130 &&
          r > g * 0.95 &&
          r > b * 1.05 &&
          r - b >= 10;
        if (isSkinColor) skinPixels++;
      }
    }

    const n = count || 1;
    const meanY = sumY / n;
    const stdY = Math.sqrt(Math.max(0, sumLumSq / n - meanY * meanY));
    return {
      r: sumR / n,
      g: sumG / n,
      b: sumB / n,
      Y: meanY,
      Cb: sumCb / n,
      Cr: sumCr / n,
      stdY,
      skinRatio: skinPixels / n,
    };
  }

  // 1) Upper Skin Reference: Forehead center (x: 30..66, y: 8..22) + Upper Cheeks under eyes (y: 40..47)
  const forehead = sampleRegionStats(30, 8, 66, 22);
  const upperCheekL = sampleRegionStats(18, 40, 38, 48);
  const upperCheekR = sampleRegionStats(58, 40, 78, 48);

  const refCr = (forehead.Cr + upperCheekL.Cr + upperCheekR.Cr) / 3;
  const refCb = (forehead.Cb + upperCheekL.Cb + upperCheekR.Cb) / 3;
  const refY = (forehead.Y + upperCheekL.Y + upperCheekR.Y) / 3;

  // 2) Lower Face Mask Zone: Nose bridge/tip + Mouth + Lower Cheeks + Chin (x: 24..72, y: 54..88)
  const lowerFace = sampleRegionStats(24, 54, 72, 88);
  const noseTipZone = sampleRegionStats(38, 49, 58, 63);
  const mouthZone = sampleRegionStats(34, 65, 62, 79);
  const chinZone = sampleRegionStats(34, 80, 62, 92);

  // Cue A: Chromaticity shift between person's own upper skin and lower face
  const chromaDistLower = Math.hypot(lowerFace.Cr - refCr, lowerFace.Cb - refCb);
  const chromaDistMouth = Math.hypot(mouthZone.Cr - refCr, mouthZone.Cb - refCb);
  const lumDiffLower = Math.abs(lowerFace.Y - refY);

  // Cue B: Non-skin ratio in lower face
  const nonSkinLower = 1 - lowerFace.skinRatio;

  // Cue C: Lip vs Chin redness & oral shadow contrast
  const mouthToChinColorDiff = Math.hypot(
    mouthZone.Cr - chinZone.Cr,
    mouthZone.Cb - chinZone.Cb
  );
  const mouthToNoseColorDiff = Math.hypot(
    mouthZone.Cr - noseTipZone.Cr,
    mouthZone.Cb - noseTipZone.Cb
  );
  const lowerUniformity =
    mouthToChinColorDiff < 3.2 &&
    mouthToNoseColorDiff < 3.2 &&
    mouthZone.stdY < 18;

  // Combine cues into a calibrated Mask Score (0..100)
  let maskScore = 0;

  if (chromaDistLower > 8.5) maskScore += Math.min(55, (chromaDistLower - 6) * 4.2);
  if (chromaDistMouth > 9.5) maskScore += Math.min(25, (chromaDistMouth - 7) * 3.0);

  // Textured dark beard/shadow guard vs flat mask fabric
  const isTexturedBeardOrShadow =
    lowerFace.Y < 55 &&
    lowerFace.Cr >= 126 &&
    lowerFace.Cr <= 145 &&
    mouthZone.stdY > 16;

  if (lumDiffLower > 32) {
    const lumContrib = Math.min(35, (lumDiffLower - 25) * 1.1);
    maskScore += isTexturedBeardOrShadow ? lumContrib * 0.45 : lumContrib;
  }

  if (upperCheekL.skinRatio > 0.35 || forehead.skinRatio > 0.35) {
    if (nonSkinLower > 0.55) {
      const nonSkinContrib = nonSkinLower * 42;
      maskScore += isTexturedBeardOrShadow ? nonSkinContrib * 0.55 : nonSkinContrib;
    }
  } else if (lowerFace.Cr < 131 || lowerFace.Cb > 130) {
    maskScore += 40;
  }

  if (!isSmallFace && lowerUniformity && lumDiffLower > 14) {
    maskScore += 28;
  }

  // Cue D: Horizontal mask-border ridge across upper nose/cheek (x: 24..72, y: 40..58)
  const getYAt = (x, y) => {
    const idx = (y * w + x) * 4;
    return 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
  };
  let maxHorizStrength = 0;
  let maxHorizRatio = 0;
  for (let y = 41; y <= 57; y++) {
    let sumGy = 0;
    let sumGx = 0;
    let cnt = 0;
    for (let x = 24; x < 72; x++) {
      sumGy += Math.abs(getYAt(x, y + 1) - getYAt(x, y - 1));
      sumGx += Math.abs(getYAt(x + 1, y) - getYAt(x - 1, y));
      cnt++;
    }
    const meanGy = sumGy / (cnt || 1);
    const meanGx = sumGx / (cnt || 1);
    const ratio = meanGy / (meanGx + 1);
    if (meanGy > maxHorizStrength) {
      maxHorizStrength = meanGy;
      maxHorizRatio = ratio;
    }
  }

  // Cue E: Lip vermilion & vertical oral aperture contrast (philtrum vs mouth vs chin)
  const philtrumBand = sampleRegionStats(34, 57, 62, 64);
  const mouthBand = sampleRegionStats(34, 66, 62, 76);
  const chinBand = sampleRegionStats(34, 78, 62, 86);
  const lipRednessPeak = mouthBand.Cr - (philtrumBand.Cr + chinBand.Cr) * 0.5;

  let lipGradSum = 0;
  let lipGradCount = 0;
  for (let y = 66; y < 76; y++) {
    for (let x = 34; x < 62; x++) {
      lipGradSum += Math.abs(getYAt(x, y + 1) - getYAt(x, y - 1));
      lipGradCount++;
    }
  }
  const lipLineGradY = lipGradSum / (lipGradCount || 1);

  if (
    !isSmallFace &&
    lipRednessPeak < 1.8 &&
    lipLineGradY < 6.5 &&
    maxHorizRatio > 1.35 &&
    maxHorizStrength > 10.5
  ) {
    maskScore += Math.min(30, 18 + (maxHorizStrength - 10.5) * 1.2);
  } else if (lipRednessPeak > 4.2 && lipLineGradY > 9.5) {
    maskScore -= 12;
  }

  // On distant crowd faces (<45px), upscaling blurs mouth/lip texture: dampen false positives
  if (facePx > 0 && facePx < 45) {
    maskScore *= 0.72;
  }

  // On side profiles (>=48°), background/ear/hair sit in the lower-face box: dampen & require stronger evidence
  if (absYaw >= 48) {
    maskScore *= 0.68;
  }

  maskScore = Math.max(0, Math.min(100, Math.round(maskScore)));
  const maskThreshold = absYaw >= 48 ? 64 : 46;
  const isMasked = maskScore >= maskThreshold;

  return {
    isMasked,
    maskScore,
    confidence: isMasked ? Math.max(60, maskScore) : Math.max(60, 100 - maskScore),
    statusText: isMasked ? t("masked") : t("unmasked"),
  };
}

/**
 * Extracts a discriminative Multi-Scale Appearance Descriptor from the aligned 96x96 canvas:
 * 1. `upperAppearance`: 8x4 spatial grid of 4-orientation HOG + normalized chromaticity + local contrast
 *    from ONLY the upper half of the face (y = 4..48: forehead, eyebrows, eyes, irises, nose bridge).
 *    100% immune to masks!
 * 2. `fullAppearance`: 8x8 spatial grid over the entire aligned face (y = 4..92) for unmasked accuracy.
 */
function extractAlignedAppearanceFeatures(imgData) {
  const data = imgData.data;
  const w = 96;
  const h = 96;

  // Convert to grayscale + normalized rg chromaticity
  const gray = new Float32Array(w * h);
  const normR = new Float32Array(w * h);
  const normB = new Float32Array(w * h);

  for (let i = 0; i < w * h; i++) {
    const r = data[i * 4];
    const g = data[i * 4 + 1];
    const b = data[i * 4 + 2];
    const sum = r + g + b + 1;
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    normR[i] = r / sum;
    normB[i] = b / sum;
  }

  function computeZoneDescriptor(yStart, yEnd, cellsX, cellsY) {
    const cellW = Math.floor(80 / cellsX); // x from 8 to 88
    const cellH = Math.floor((yEnd - yStart) / cellsY);
    const features = [];

    // Compute cell luminance means first for lighting-invariant z-score normalization
    const cellLums = [];
    for (let cy = 0; cy < cellsY; cy++) {
      for (let cx = 0; cx < cellsX; cx++) {
        const x0 = 8 + cx * cellW;
        const y0 = yStart + cy * cellH;
        let sumY = 0;
        let sumR = 0;
        let sumB = 0;
        let bins = [0, 0, 0, 0]; // 4 gradient orientations: H, V, Diag1, Diag2
        let count = 0;

        for (let y = y0; y < y0 + cellH; y++) {
          for (let x = x0; x < x0 + cellW; x++) {
            const idx = y * w + x;
            sumY += gray[idx];
            sumR += normR[idx];
            sumB += normB[idx];
            count++;

            if (x > 1 && x < w - 2 && y > 1 && y < h - 2) {
              const gx = gray[idx + 1] - gray[idx - 1];
              const gy = gray[idx + w] - gray[idx - w];
              const gDiag1 = gray[idx + w + 1] - gray[idx - w - 1];
              const gDiag2 = gray[idx + w - 1] - gray[idx - w + 1];
              bins[0] += Math.abs(gx);
              bins[1] += Math.abs(gy);
              bins[2] += Math.abs(gDiag1);
              bins[3] += Math.abs(gDiag2);
            }
          }
        }

        const n = count || 1;
        const gNorm = Math.hypot(bins[0], bins[1], bins[2], bins[3]) + 1e-4;
        cellLums.push({
          meanY: sumY / n,
          meanR: sumR / n,
          meanB: sumB / n,
          hog: bins.map((b) => b / gNorm),
        });
      }
    }

    // Z-score normalize luminance across the zone so lighting brightness/shadows cancel out
    const avgLum =
      cellLums.reduce((acc, c) => acc + c.meanY, 0) / (cellLums.length || 1);
    const stdLum =
      Math.sqrt(
        cellLums.reduce((acc, c) => acc + (c.meanY - avgLum) ** 2, 0) /
          (cellLums.length || 1)
      ) + 1e-4;

    for (const c of cellLums) {
      const normLum = ((c.meanY - avgLum) / stdLum) * 0.35;
      features.push(
        Number(normLum.toFixed(4)),
        Number((c.meanR * 2.2).toFixed(4)),
        Number((c.meanB * 2.2).toFixed(4)),
        Number((c.hog[0] * 0.55).toFixed(4)),
        Number((c.hog[1] * 0.55).toFixed(4)),
        Number((c.hog[2] * 0.55).toFixed(4)),
        Number((c.hog[3] * 0.55).toFixed(4))
      );
    }

    // L2-normalize the entire descriptor vector for cosine similarity matching
    return l2Normalize(features);
  }

  // Upper-Face Only: y = 6..48 (Forehead, Eyebrows, Eyes, Irises, Upper Nose Bridge — strictly above any mask!)
  const upperAppearance = computeZoneDescriptor(6, 48, 8, 5);
  // Full-Face: y = 6..90
  const fullAppearance = computeZoneDescriptor(6, 90, 8, 8);

  return { upperAppearance, fullAppearance };
}

/**
 * Centers each channel across all spatial cells of an appearance descriptor and L2-normalizes,
 * eliminating the ~0.90 positive-offset bias between unrelated faces.
 */
function centerAppearanceChannels(vec, stride = 7) {
  if (!vec || vec.length < stride) return vec;
  const cells = Math.floor(vec.length / stride);
  const means = new Array(stride).fill(0);
  for (let c = 0; c < cells; c++) {
    const base = c * stride;
    for (let k = 0; k < stride; k++) {
      means[k] += vec[base + k];
    }
  }
  for (let k = 0; k < stride; k++) {
    means[k] /= cells || 1;
  }
  const out = new Array(vec.length);
  for (let c = 0; c < cells; c++) {
    const base = c * stride;
    for (let k = 0; k < stride; k++) {
      out[base + k] = vec[base + k] - means[k];
    }
  }
  return l2Normalize(out);
}

/**
 * Extracts a 162-D signed-orientation HOG + local contrast descriptor strictly from
 * the periocular eye+brow band (x = 12..84, y = 14..46) on the aligned 96x96 canvas.
 */
function extractPeriocularDescriptor(imgData) {
  const data = imgData.data;
  const w = 96;
  const h = 96;
  const gray = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    gray[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
  }

  const cellsX = 6;
  const cellsY = 3;
  const cellW = 12; // x: 12..84
  const cellH = 10; // y: 14..44
  const cellStats = [];

  for (let cy = 0; cy < cellsY; cy++) {
    for (let cx = 0; cx < cellsX; cx++) {
      const x0 = 12 + cx * cellW;
      const y0 = 14 + cy * cellH;
      const bins = [0, 0, 0, 0, 0, 0, 0, 0];
      let sumY = 0;
      let count = 0;

      for (let y = y0; y < y0 + cellH; y++) {
        for (let x = x0; x < x0 + cellW; x++) {
          const idx = y * w + x;
          sumY += gray[idx];
          count++;
          if (x > 1 && x < w - 2 && y > 1 && y < h - 2) {
            const gx = gray[idx + 1] - gray[idx - 1];
            const gy = gray[idx + w] - gray[idx - w];
            const mag = Math.hypot(gx, gy);
            if (mag > 1) {
              const ang = Math.atan2(gy, gx) + Math.PI; // [0, 2π]
              const bin = Math.min(7, Math.floor((ang / (Math.PI * 2)) * 8));
              bins[bin] += mag;
            }
          }
        }
      }

      const bNorm = Math.hypot(...bins) + 1e-4;
      cellStats.push({
        meanY: sumY / (count || 1),
        bins: bins.map((b) => b / bNorm),
      });
    }
  }

  const avgLum = cellStats.reduce((a, c) => a + c.meanY, 0) / (cellStats.length || 1);
  const stdLum =
    Math.sqrt(
      cellStats.reduce((a, c) => a + (c.meanY - avgLum) ** 2, 0) / (cellStats.length || 1)
    ) + 1e-4;

  const raw = [];
  for (const c of cellStats) {
    raw.push(((c.meanY - avgLum) / stdLum) * 0.45);
    for (let b = 0; b < 8; b++) {
      raw.push(c.bins[b]);
    }
  }
  return centerAppearanceChannels(raw, 9);
}

/**
 * Precomputed 256 -> 59 bin lookup table for rotation-compact Uniform Circular LBP
 * (<= 2 circular bit transitions -> bins 0..57, non-uniform -> bin 58).
 */
const UNIFORM_LBP_LUT = (() => {
  const lut = new Uint8Array(256);
  let nextBin = 0;
  for (let code = 0; code < 256; code++) {
    let transitions = 0;
    for (let b = 0; b < 8; b++) {
      const bitA = (code >> b) & 1;
      const bitB = (code >> ((b + 1) & 7)) & 1;
      if (bitA !== bitB) transitions++;
    }
    lut[code] = transitions <= 2 ? nextBin++ : 58;
  }
  return lut;
})();

/**
 * Extracts a 354-D Hellinger-transformed Uniform Circular LBP micro-texture descriptor
 * from the mask-immune upper face (x: 12..84, y: 12..48, 3x2 grid of 24x18px cells).
 */
function extractUniformLbpDescriptor(imgData) {
  const data = imgData.data;
  const w = imgData.width || 96;
  const h = imgData.height || 96;
  const gray = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    gray[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
  }

  const cellsX = 3;
  const cellsY = 2;
  const cellW = 24;
  const cellH = 18;
  const nOff = [
    -w - 1,
    -w,
    -w + 1,
    1,
    w + 1,
    w,
    w - 1,
    -1,
  ];
  const raw = [];
  const hist = new Float32Array(59);

  for (let cy = 0; cy < cellsY; cy++) {
    for (let cx = 0; cx < cellsX; cx++) {
      const x0 = 12 + cx * cellW;
      const y0 = 12 + cy * cellH;
      hist.fill(0);
      let count = 0;

      for (let y = y0; y < y0 + cellH; y++) {
        if (y <= 0 || y >= h - 1) continue;
        for (let x = x0; x < x0 + cellW; x++) {
          if (x <= 0 || x >= w - 1) continue;
          const idx = y * w + x;
          const center = gray[idx];
          let code = 0;
          for (let b = 0; b < 8; b++) {
            if (gray[idx + nOff[b]] > center + 0.5) code |= 1 << b;
          }
          hist[UNIFORM_LBP_LUT[code]]++;
          count++;
        }
      }

      const denom = count || 1;
      for (let k = 0; k < 59; k++) {
        raw.push(Math.sqrt(hist[k] / denom));
      }
    }
  }

  return centerAppearanceChannels(raw, 59);
}

/**
 * Extracts 3D Craniofacial Bone Proportions from MediaPipe 478 landmarks (above-mask invariant ratios).
 * Multiplies normalized coordinates by srcW/srcH so proportions stay identical across 16:9, 4:3, and portrait images.
 */
function extractBoneProportions(landmarks, srcW = 1, srcH = 1) {
  if (!landmarks || landmarks.length < 468) return null;
  const w = srcW || 1;
  const h = srcH || 1;

  const dist = (i, j) =>
    Math.hypot(
      (landmarks[i].x - landmarks[j].x) * w,
      (landmarks[i].y - landmarks[j].y) * h,
      (landmarks[i].z - landmarks[j].z) * w * 0.5
    );

  // Reference scale: outer eye corner distance (#33 to #263)
  const outerEyeSpan = dist(33, 263) || 1e-4;

  const ratios = [
    dist(133, 362) / outerEyeSpan, // Inner eye (intercanthal) ratio
    dist(33, 133) / outerEyeSpan, // Right eye fissure width
    dist(263, 362) / outerEyeSpan, // Left eye fissure width
    dist(159, 145) / outerEyeSpan, // Right eye vertical opening
    dist(386, 374) / outerEyeSpan, // Left eye vertical opening
    dist(70, 300) / outerEyeSpan, // Outer eyebrow span
    dist(107, 336) / outerEyeSpan, // Inner eyebrow spacing (glabella)
    dist(105, 159) / outerEyeSpan, // Right brow-to-eye height
    dist(334, 386) / outerEyeSpan, // Left brow-to-eye height
    dist(127, 356) / outerEyeSpan, // Upper temple / cranial width
    dist(234, 454) / outerEyeSpan, // Cheekbone (zygomatic) width
    dist(10, 168) / outerEyeSpan, // Forehead top to nasion height
    dist(168, 6) / outerEyeSpan, // Upper nose bridge segment
    dist(193, 417) / outerEyeSpan, // Nasal root width
  ];

  return l2Normalize(ratios);
}

function l2Normalize(arr) {
  let sumSq = 0;
  for (let i = 0; i < arr.length; i++) sumSq += arr[i] * arr[i];
  const norm = Math.sqrt(sumSq) || 1;
  const out = new Array(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = arr[i] / norm;
  return out;
}

function cosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length) return null;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

function euclideanDistance(a, b) {
  if (!a || !b || a.length !== b.length) return null;
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

// ============================================================================
// 4. MULTI-PERSON IDENTITY MATCHING (WITH 1-TO-1 LOCK & MASK AWARENESS)
// ============================================================================

function computeDeepEffectiveDist(descA, descB) {
  const rawDist = euclideanDistance(descA, descB);
  if (rawDist === null) return null;
  const unitDist = euclideanDistance(l2Normalize(descA), l2Normalize(descB));
  return rawDist * 0.55 + unitDist * 1.35 * 0.45;
}

/**
 * Computes similarity (0..100%) between a live detected `faceObj` and a single enrolled `sample`.
 * Automatically adapts weights for masked faces and side-profile views, uses channel-centered
 * appearance descriptors, signed-HOG periocular features, and a soft deep-ResNet veto.
 */
function computePairSimilarity(faceObj, sample) {
  const eitherMasked =
    maskModeCheckbox.checked && (faceObj.maskInfo?.isMasked || sample.isMasked);
  const eitherProfile = Boolean(faceObj.pose?.isProfile || sample.isProfile);
  const extremeProfile = Boolean(
    faceObj.pose?.isExtremeProfile || Math.abs(sample.yawDeg || 0) >= 54
  );
  const isSmallFace = Boolean(faceObj.facePx && faceObj.facePx < 50);

  let weightedScore = 0;
  let totalWeight = 0;
  let deepSimVal = null;

  // 1) Deep 128-D ResNet-34 Face Recognition Embedding (raw + L2-unit blended, plus mirrored check)
  if (faceObj.deepDescriptor && sample.deepDescriptor) {
    let bestDist = computeDeepEffectiveDist(faceObj.deepDescriptor, sample.deepDescriptor);
    if (bestDist !== null && sample.flippedDeepDescriptor) {
      const flipDist = computeDeepEffectiveDist(
        faceObj.deepDescriptor,
        sample.flippedDeepDescriptor
      );
      if (flipDist !== null) {
        bestDist = Math.min(bestDist, flipDist + 0.015);
      }
    }
    if (bestDist !== null) {
      const baseD0 = eitherProfile ? 0.63 : eitherMasked ? 0.60 : 0.575;
      const d0 = isSmallFace ? baseD0 + 0.025 : baseD0;
      const k = eitherProfile ? 10.0 : eitherMasked ? 10.5 : 12.5;
      deepSimVal = 100 / (1 + Math.exp(k * (bestDist - d0)));
      const w = eitherProfile
        ? extremeProfile
          ? 0.96
          : 0.95
        : isSmallFace && !eitherMasked
          ? 0.92
          : eitherMasked
            ? 0.60
            : 0.88;
      weightedScore += deepSimVal * w;
      totalWeight += w;
    }
  }

  // 2) Signed-HOG Periocular Descriptor (v3+, strictly eye + brow region)
  if (!eitherProfile && faceObj.periocularDescriptor && sample.periocularDescriptor) {
    const cos = cosineSimilarity(faceObj.periocularDescriptor, sample.periocularDescriptor);
    if (cos !== null) {
      const periSim = Math.max(0, Math.min(100, ((cos - 0.15) / 0.75) * 100));
      const w = eitherMasked ? 0.18 : 0.04;
      weightedScore += periSim * w;
      totalWeight += w;
    }
  }

  // 2b) Uniform Circular RootLBP Micro-Texture (mask-immune eye+brow+bridge texture)
  if (!eitherProfile && faceObj.lbpDescriptor && sample.lbpDescriptor) {
    const cos = cosineSimilarity(faceObj.lbpDescriptor, sample.lbpDescriptor);
    if (cos !== null) {
      const lbpSim = Math.max(0, Math.min(100, ((cos - 0.12) / 0.72) * 100));
      const w = eitherMasked ? 0.14 : 0.05;
      weightedScore += lbpSim * w;
      totalWeight += w;
    }
  }

  // 3) Channel-Centered Upper-Face Aligned HOG + Chromaticity
  if (faceObj.upperAppearance && sample.upperAppearance) {
    const faceUpper =
      faceObj._upperCentered ||
      (faceObj._upperCentered = centerAppearanceChannels(faceObj.upperAppearance, 7));
    const sampleUpper =
      sample._upperCentered ||
      (sample._upperCentered = centerAppearanceChannels(sample.upperAppearance, 7));
    const cos = cosineSimilarity(faceUpper, sampleUpper);
    if (cos !== null) {
      const upperSim = Math.max(0, Math.min(100, ((cos - 0.15) / 0.75) * 100));
      const w = eitherProfile ? 0.05 : eitherMasked ? 0.16 : 0.03;
      weightedScore += upperSim * w;
      totalWeight += w;
    }
  }

  // 4) Channel-Centered Full-Face Aligned HOG + Chromaticity (frontal unmasked only)
  if (!eitherMasked && !eitherProfile && faceObj.fullAppearance && sample.fullAppearance) {
    const faceFull =
      faceObj._fullCentered ||
      (faceObj._fullCentered = centerAppearanceChannels(faceObj.fullAppearance, 7));
    const sampleFull =
      sample._fullCentered ||
      (sample._fullCentered = centerAppearanceChannels(sample.fullAppearance, 7));
    const cos = cosineSimilarity(faceFull, sampleFull);
    if (cos !== null) {
      const fullSim = Math.max(0, Math.min(100, ((cos - 0.15) / 0.75) * 100));
      const w = 0.03;
      weightedScore += fullSim * w;
      totalWeight += w;
    }
  }

  // 5) Aspect-Ratio-Corrected 3D Craniofacial Bone Proportions (frontal/near-frontal only)
  if (!eitherProfile && faceObj.boneRatios && sample.boneRatios) {
    const dist = euclideanDistance(faceObj.boneRatios, sample.boneRatios);
    if (dist !== null) {
      const boneSim = Math.max(0, Math.min(100, (1 - (dist - 0.008) / 0.06) * 100));
      const aspectMismatch = Boolean(faceObj.aspectFixed) !== Boolean(sample.aspectFixed);
      const baseW = eitherMasked ? 0.06 : 0.02;
      const w = aspectMismatch ? baseW * 0.45 : baseW;
      weightedScore += boneSim * w;
      totalWeight += w;
    }
  }

  if (totalWeight === 0) return 0;
  let score = weightedScore / totalWeight;

  // Soft Deep ResNet Veto: prevent HOG/bone from overriding a clear ResNet rejection
  if (deepSimVal !== null && deepSimVal < 32) {
    score = Math.min(score, deepSimVal + 12);
  }

  return score;
}

function averageFeatureVectors(vectors, preserveNorm = false, weights = null) {
  if (!vectors.length) return null;
  const len = vectors[0].length;
  const sum = new Array(len).fill(0);
  let normSum = 0;
  let weightSum = 0;
  for (let idx = 0; idx < vectors.length; idx++) {
    const v = vectors[idx];
    const w = weights && weights[idx] !== undefined ? weights[idx] : 1;
    let sq = 0;
    for (let i = 0; i < len; i++) {
      sum[i] += v[i] * w;
      sq += v[i] * v[i];
    }
    normSum += Math.sqrt(sq) * w;
    weightSum += w;
  }
  const denom = weightSum || 1;
  const avg = sum.map((x) => x / denom);
  if (!preserveNorm) {
    return l2Normalize(avg);
  }
  const avgMag = normSum / denom;
  let curSq = 0;
  for (let i = 0; i < len; i++) curSq += avg[i] * avg[i];
  const curNorm = Math.sqrt(curSq) || 1;
  const scale = avgMag / curNorm;
  for (let i = 0; i < len; i++) avg[i] *= scale;
  return avg;
}

function buildPrototypeFromSubset(subset) {
  if (!subset || subset.length === 0) return null;
  const deepVecs = subset.map((s) => s.deepDescriptor).filter(Boolean);
  const flipVecs = subset.map((s) => s.flippedDeepDescriptor).filter(Boolean);
  const periVecs = subset.map((s) => s.periocularDescriptor).filter(Boolean);
  const lbpVecs = subset.map((s) => s.lbpDescriptor).filter(Boolean);
  const upperVecs = subset
    .map((s) => s._upperCentered || (s.upperAppearance ? centerAppearanceChannels(s.upperAppearance, 7) : null))
    .filter(Boolean);
  const fullVecs = subset
    .map((s) => s._fullCentered || (s.fullAppearance ? centerAppearanceChannels(s.fullAppearance, 7) : null))
    .filter(Boolean);
  const fixedBones = subset.filter((s) => s.aspectFixed && s.boneRatios).map((s) => s.boneRatios);
  const anyBones = fixedBones.length ? fixedBones : subset.map((s) => s.boneRatios).filter(Boolean);

  return {
    isMasked: subset.every((s) => s.isMasked),
    isProfile: subset.every((s) => s.isProfile),
    aspectFixed: fixedBones.length > 0,
    deepDescriptor: deepVecs.length ? averageFeatureVectors(deepVecs, true) : null,
    flippedDeepDescriptor: flipVecs.length ? averageFeatureVectors(flipVecs, true) : null,
    periocularDescriptor: periVecs.length ? averageFeatureVectors(periVecs, false) : null,
    lbpDescriptor: lbpVecs.length ? averageFeatureVectors(lbpVecs, false) : null,
    upperAppearance: upperVecs.length ? averageFeatureVectors(upperVecs, false) : null,
    _upperCentered: upperVecs.length ? averageFeatureVectors(upperVecs, false) : null,
    fullAppearance: fullVecs.length ? averageFeatureVectors(fullVecs, false) : null,
    _fullCentered: fullVecs.length ? averageFeatureVectors(fullVecs, false) : null,
    boneRatios: anyBones.length ? averageFeatureVectors(anyBones, false) : null,
  };
}

function buildPersonPrototype(samples) {
  const masked = samples.filter((s) => s.isMasked);
  const unmasked = samples.filter((s) => !s.isMasked);
  return {
    all: buildPrototypeFromSubset(samples),
    masked: masked.length ? buildPrototypeFromSubset(masked) : null,
    unmasked: unmasked.length ? buildPrototypeFromSubset(unmasked) : null,
  };
}

/**
 * Optimal 1-to-1 Hungarian (Kuhn-Munkres) maximum-weight assignment for rectangular M x N matrices.
 * Returns an array `assignedColForRow` of length M where each entry is column index or -1.
 */
function solveHungarianMax(matrix) {
  const rows = matrix.length;
  const cols = rows > 0 ? matrix[0].length : 0;
  if (rows === 0 || cols === 0) return new Array(rows).fill(-1);

  const k = Math.max(rows, cols);
  let maxVal = 0;
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      if (matrix[i][j] > maxVal) maxVal = matrix[i][j];
    }
  }

  const u = new Float64Array(k + 1);
  const v = new Float64Array(k + 1);
  const p = new Int32Array(k + 1);
  const way = new Int32Array(k + 1);

  for (let i = 1; i <= k; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(k + 1);
    minv.fill(Infinity);
    const used = new Uint8Array(k + 1);

    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity;
      let j1 = 0;
      for (let j = 1; j <= k; j++) {
        if (!used[j]) {
          const val = i0 <= rows && j <= cols ? maxVal - matrix[i0 - 1][j - 1] : maxVal;
          const cur = val - u[i0] - v[j];
          if (cur < minv[j]) {
            minv[j] = cur;
            way[j] = j0;
          }
          if (minv[j] < delta) {
            delta = minv[j];
            j1 = j;
          }
        }
      }
      for (let j = 0; j <= k; j++) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] !== 0);

    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 !== 0);
  }

  const result = new Array(rows).fill(-1);
  for (let j = 1; j <= cols; j++) {
    if (p[j] >= 1 && p[j] <= rows) {
      result[p[j] - 1] = j - 1;
    }
  }
  return result;
}

function getCachedPeopleAndPrototypes() {
  if (cachedPrototypes) return cachedPrototypes;
  const peopleMap = new Map();
  for (const s of capturedSamples) {
    if (!peopleMap.has(s.person)) {
      peopleMap.set(s.person, []);
    }
    peopleMap.get(s.person).push(s);
  }
  const personNames = Array.from(peopleMap.keys());
  const prototypes = new Map();
  for (const pName of personNames) {
    prototypes.set(pName, buildPersonPrototype(peopleMap.get(pName)));
  }
  cachedPrototypes = { peopleMap, personNames, prototypes };
  return cachedPrototypes;
}

/**
 * Matches ALL faces in the current frame against all enrolled people.
 * - Uses cached per-person prototypes + best-sample fusion.
 * - Uses optimal Hungarian assignment when 1-to-1 person lock is enabled.
 * - Applies ambiguity-margin guard, video temporal score EMA & hysteresis.
 */
function assignIdentitiesToAllFaces(faces, isVideo = false) {
  const minThreshold = parseInt(thresholdSlider.value, 10) || 55;
  const { peopleMap, personNames, prototypes } = getCachedPeopleAndPrototypes();
  registeredPeopleCountEl.textContent = personNames.length;

  if (personNames.length === 0) {
    for (const f of faces) {
      f.recognition = {
        name: t("recUnregistered"),
        unregistered: true,
        similarity: 0,
        matched: false,
        allScores: [],
      };
    }
    return;
  }

  // Build score matrix: faces[i] vs personNames[j]
  const scoreMatrix = faces.map((face) => {
    const isFaceMasked = Boolean(face.maskInfo?.isMasked);
    return personNames.map((pName) => {
      const samples = peopleMap.get(pName);
      const scores = samples
        .map((s) => computePairSimilarity(face, s))
        .sort((a, b) => b - a);
      const bestMatch =
        scores.length >= 2
          ? Math.max(scores[0] * 0.82 + scores[1] * 0.18, scores[0] - 3)
          : scores[0] || 0;

      const protoGroup = prototypes.get(pName);
      const proto =
        (isFaceMasked ? protoGroup?.masked : protoGroup?.unmasked) || protoGroup?.all;
      const centroidScore = proto ? computePairSimilarity(face, proto) : null;

      let combined =
        centroidScore !== null
          ? Math.max(bestMatch, centroidScore * 0.92 + bestMatch * 0.08)
          : bestMatch;

      // Video temporal EMA smoothing per (track, person)
      if (isVideo && face.track) {
        if (!face.track.personScoreEma) {
          face.track.personScoreEma = Object.create(null);
        }
        const prev = face.track.personScoreEma[pName];
        combined = prev !== undefined ? prev * 0.55 + combined * 0.45 : combined;
        face.track.personScoreEma[pName] = combined;
      }

      return { person: pName, score: Math.round(combined) };
    });
  });

  // Save sorted breakdown per face & apply ambiguity-margin guard against close ties
  faces.forEach((f, i) => {
    const sorted = [...scoreMatrix[i]].sort((a, b) => b.score - a.score);
    if (sorted.length >= 2) {
      const gap = sorted[0].score - sorted[1].score;
      if (gap < 5 && sorted[0].score < minThreshold + 8) {
        const penalized = Math.max(0, Math.round(sorted[0].score - (5 - gap) * 0.9));
        sorted[0] = { ...sorted[0], score: penalized };
        const entry = scoreMatrix[i].find((e) => e.person === sorted[0].person);
        if (entry) entry.score = penalized;
      }
    }
    f.allScores = sorted;
  });

  if (uniqueMatchCheckbox.checked && faces.length > 1) {
    // Optimal 1-to-1 Hungarian Assignment (threshold-gated so sub-threshold pairs never steal)
    const weightMatrix = faces.map((face, i) =>
      scoreMatrix[i].map((entry) => {
        const isLocked = isVideo && face.track?.lockedPerson === entry.person;
        const effectiveThreshold = isLocked ? Math.max(40, minThreshold - 5) : minThreshold;
        if (entry.score < effectiveThreshold) return 0;
        return isLocked ? entry.score + 3 : entry.score;
      })
    );

    const assignedCols = solveHungarianMax(weightMatrix);
    for (let i = 0; i < faces.length; i++) {
      const col = assignedCols[i];
      if (col >= 0 && weightMatrix[i][col] > 0) {
        const entry = scoreMatrix[i][col];
        faces[i].recognition = {
          name: entry.person,
          similarity: entry.score,
          matched: true,
          allScores: faces[i].allScores,
        };
        if (isVideo && faces[i].track) {
          faces[i].track.lockedPerson = entry.person;
          faces[i].track.lockedScore = entry.score;
        }
      } else {
        const best = faces[i].allScores[0] || { person: t("recUnknown"), score: 0 };
        faces[i].recognition = {
          name: t("recUnknown"),
          similarity: best.score,
          matched: false,
          allScores: faces[i].allScores,
        };
        if (isVideo && faces[i].track) {
          faces[i].track.lockedPerson = null;
          faces[i].track.lockedScore = 0;
        }
      }
    }
  } else {
    // Independent assignment with temporal hysteresis on video
    for (let i = 0; i < faces.length; i++) {
      const sorted = faces[i].allScores;
      let chosen = sorted[0] || { person: t("recUnknown"), score: 0 };
      const locked = isVideo ? faces[i].track?.lockedPerson : null;

      if (locked) {
        const lockedEntry = sorted.find((e) => e.person === locked);
        if (
          lockedEntry &&
          lockedEntry.score >= Math.max(40, minThreshold - 5) &&
          chosen.person !== locked &&
          chosen.score < lockedEntry.score + 5
        ) {
          chosen = lockedEntry;
        }
      }

      const effThreshold =
        locked && chosen.person === locked ? Math.max(40, minThreshold - 5) : minThreshold;
      const matched = chosen.score >= effThreshold;
      faces[i].recognition = {
        name: matched ? chosen.person : t("recUnknown"),
        similarity: chosen.score,
        matched,
        allScores: sorted,
      };
      if (isVideo && faces[i].track) {
        faces[i].track.lockedPerson = matched ? chosen.person : null;
        faces[i].track.lockedScore = matched ? chosen.score : 0;
      }
    }
  }
}

// ============================================================================
// 5. HYBRID EMOTION RECOGNITION ENGINE (52-FACS BLENDSHAPES + DEEP CNN)
// ============================================================================

const EMOTION_KEYS = [
  "happy",
  "surprised",
  "angry",
  "sad",
  "fearful",
  "disgusted",
  "neutral",
];

const EMOTION_DEFS = {
  happy: { key: "happy", labelJa: "喜び", labelEn: "Happy", color: "#34d399" },
  surprised: { key: "surprised", labelJa: "驚き", labelEn: "Surprised", color: "#38bdf8" },
  angry: { key: "angry", labelJa: "怒り", labelEn: "Angry", color: "#f87171" },
  sad: { key: "sad", labelJa: "悲しみ", labelEn: "Sad", color: "#60a5fa" },
  fearful: { key: "fearful", labelJa: "恐れ", labelEn: "Fearful", color: "#c084fc" },
  disgusted: { key: "disgusted", labelJa: "嫌悪", labelEn: "Disgusted", color: "#a3e635" },
  neutral: { key: "neutral", labelJa: "平常", labelEn: "Neutral", color: "#cbd5e1" },
};

const CNN_CALIBRATION_WEIGHTS = {
  happy: 0.95,
  surprised: 1.15,
  angry: 1.0,
  sad: 1.2,
  fearful: 1.25,
  disgusted: 1.35,
  neutral: 0.78,
};

function rampScore(val, floor, span) {
  return Math.max(0, Math.min(1, (val - floor) / span));
}

function normalizeEmotionMap(rawScores, sharpenPower = 1.0) {
  const out = {};
  let sum = 0;
  for (const k of EMOTION_KEYS) {
    const val = Math.max(0, rawScores[k] || 0);
    const shaped = sharpenPower === 1.0 ? val : Math.pow(val, sharpenPower) + 1e-4;
    out[k] = shaped;
    sum += shaped;
  }
  const denom = sum || 1;
  for (const k of EMOTION_KEYS) {
    out[k] /= denom;
  }
  return out;
}

/**
 * Classifies 7 universal facial emotions from MediaPipe's 52 ARKit Blendshapes (FACS).
 * When `isMasked` is true, relies solely on periocular upper-face cues (brows, cheeks, eyes).
 */
function computeFacsEmotionScores(blendshapes, isMasked, facePx = 100) {
  if (!blendshapes || blendshapes.length === 0) return null;

  const floorScale = facePx > 0 && facePx < 65 ? Math.max(0.72, facePx / 65) : 1.0;
  const r = (val, floor, span) => rampScore(val, floor * floorScale, span);

  const bsMap = Object.create(null);
  for (let i = 0; i < blendshapes.length; i++) {
    bsMap[blendshapes[i].categoryName] = blendshapes[i].score;
  }
  const bs = (name) => bsMap[name] || 0;

  const smile = (bs("mouthSmileLeft") + bs("mouthSmileRight")) / 2;
  const cheekSquint = (bs("cheekSquintLeft") + bs("cheekSquintRight")) / 2;
  const eyeSquint = (bs("eyeSquintLeft") + bs("eyeSquintRight")) / 2;
  const eyeBlink = (bs("eyeBlinkLeft") + bs("eyeBlinkRight")) / 2;
  const effectiveSquint = eyeSquint * Math.max(0, 1 - eyeBlink * 0.85);
  const eyeWide = (bs("eyeWideLeft") + bs("eyeWideRight")) / 2;
  const browDown = (bs("browDownLeft") + bs("browDownRight")) / 2;
  const browInnerUp = bs("browInnerUp");
  const browOuterUp = (bs("browOuterUpLeft") + bs("browOuterUpRight")) / 2;
  const jawOpen = bs("jawOpen");
  const mouthFunnel = bs("mouthFunnel");
  const frown = (bs("mouthFrownLeft") + bs("mouthFrownRight")) / 2;
  const mouthPress = (bs("mouthPressLeft") + bs("mouthPressRight")) / 2;
  const mouthStretch = (bs("mouthStretchLeft") + bs("mouthStretchRight")) / 2;
  const mouthUpperUp = (bs("mouthUpperUpLeft") + bs("mouthUpperUpRight")) / 2;
  const mouthShrugLower = bs("mouthShrugLower");
  const mouthShrugUpper = bs("mouthShrugUpper");
  const noseSneer = (bs("noseSneerLeft") + bs("noseSneerRight")) / 2;
  const dimple = (bs("mouthDimpleLeft") + bs("mouthDimpleRight")) / 2;

  const raw = {};

  if (!isMasked) {
    raw.happy =
      (r(smile, 0.14, 0.42) * 0.72 +
        r(cheekSquint, 0.12, 0.42) * 0.2 +
        r(dimple, 0.12, 0.4) * 0.08) *
      (1 - r(frown, 0.15, 0.22) * 0.65) *
      (1 - r(browDown, 0.22, 0.28) * 0.35);

    const browUpAvg = (browInnerUp + browOuterUp) * 0.5;
    raw.surprised =
      (r(browUpAvg, 0.1, 0.34) * 0.38 +
        r(eyeWide, 0.06, 0.26) * 0.32 +
        r(Math.max(jawOpen, mouthFunnel * 0.9), 0.1, 0.34) * 0.35) *
      (1 - r(smile, 0.35, 0.35) * 0.6) *
      (1 - r(browDown, 0.18, 0.26) * 0.8) *
      (1 - r(mouthStretch, 0.14, 0.22) * 0.55);

    raw.angry =
      (r(browDown, 0.14, 0.38) * 0.6 +
        r(effectiveSquint, 0.22, 0.38) * 0.18 +
        r(Math.max(mouthPress, mouthShrugLower * 0.75), 0.1, 0.32) * 0.26) *
      (1 - r(smile, 0.18, 0.26) * 0.85) *
      (1 - r(browInnerUp, 0.22, 0.28) * 0.65) *
      (1 - r(noseSneer, 0.1, 0.18) * 0.7);

    const obliqueBrow = Math.max(0, browInnerUp - browOuterUp * 0.45);
    raw.sad =
      (r(frown, 0.03, 0.16) * 0.48 +
        r(Math.max(browInnerUp, obliqueBrow * 1.15), 0.08, 0.28) * 0.36 +
        r(mouthShrugLower, 0.08, 0.26) * 0.26) *
      (1 - r(smile, 0.18, 0.25) * 0.85) *
      (1 - r(jawOpen, 0.2, 0.25) * 0.75) *
      (1 - r(eyeWide, 0.12, 0.22) * 0.75) *
      (1 - r(noseSneer, 0.1, 0.18) * 0.55);

    raw.disgusted =
      (r(noseSneer, 0.025, 0.13) * 0.46 +
        r(mouthUpperUp, 0.05, 0.22) * 0.34 +
        r(mouthShrugUpper, 0.07, 0.24) * 0.24 +
        r(browDown, 0.14, 0.35) * 0.12) *
      (1 - r(smile, 0.32, 0.28) * 0.75) *
      (1 - r(jawOpen, 0.38, 0.3) * 0.45);

    raw.fearful =
      (r(eyeWide, 0.05, 0.24) * 0.34 +
        r(browInnerUp, 0.1, 0.3) * 0.26 +
        r(mouthStretch, 0.05, 0.2) * 0.44 +
        r(jawOpen, 0.08, 0.28) * 0.08) *
      (1 - r(smile, 0.3, 0.26) * 0.8) *
      (1 - r(Math.max(0, browOuterUp - mouthStretch * 1.2), 0.18, 0.24) * 0.58);
  } else {
    raw.happy =
      (r(cheekSquint, 0.12, 0.32) * 0.66 +
        r(effectiveSquint, 0.24, 0.34) * 0.34) *
      (1 - r(browDown, 0.18, 0.26) * 0.85) *
      (1 - r(noseSneer, 0.06, 0.14) * 0.6);

    raw.surprised =
      (r(browOuterUp, 0.12, 0.34) * 0.46 +
        r(eyeWide, 0.06, 0.26) * 0.36 +
        r(browInnerUp, 0.12, 0.34) * 0.24) *
      (1 - r(browDown, 0.18, 0.26) * 0.8);

    raw.angry =
      (r(browDown, 0.14, 0.34) * 0.78 +
        r(effectiveSquint, 0.24, 0.36) * 0.22) *
      (1 - r(browInnerUp, 0.18, 0.26) * 0.75) *
      (1 - r(noseSneer, 0.08, 0.16) * 0.75);

    const maskedOblique = Math.max(0, browInnerUp - browOuterUp * 0.5);
    raw.sad =
      (r(maskedOblique, 0.08, 0.26) * 0.68 +
        r(browInnerUp, 0.12, 0.32) * 0.28) *
      (1 - r(eyeWide, 0.12, 0.22) * 0.8) *
      (1 - r(browDown, 0.22, 0.28) * 0.55);

    raw.fearful =
      (r(eyeWide, 0.06, 0.24) * 0.56 +
        r(browInnerUp, 0.12, 0.3) * 0.44) *
      (1 - r(browOuterUp, 0.15, 0.22) * 0.65) *
      (1 - r(browDown, 0.24, 0.28) * 0.55);

    raw.disgusted =
      (r(noseSneer, 0.025, 0.13) * 0.74 +
        (noseSneer > 0.03 ? r(browDown, 0.1, 0.28) * 0.26 : 0)) *
      (1 - r(eyeWide, 0.18, 0.24) * 0.5);
  }

  const maxExpr = Math.max(
    raw.happy,
    raw.surprised,
    raw.angry,
    raw.sad,
    raw.disgusted,
    raw.fearful
  );
  raw.neutral =
    maxExpr < 0.12
      ? 0.72 - maxExpr * 2.2
      : Math.max(0.02, 0.42 * Math.exp(-(maxExpr - 0.12) * 7.5));

  return normalizeEmotionMap(raw, 1.35);
}

/** Calibrate raw CNN scores to counteract FER2013 bias toward neutral/happy/angry. */
function calibrateCnnEmotionScores(cnnScores) {
  if (!cnnScores) return null;
  const calibrated = {};
  for (const k of EMOTION_KEYS) {
    calibrated[k] = (cnnScores[k] || 0) * (CNN_CALIBRATION_WEIGHTS[k] || 1.0);
  }
  return normalizeEmotionMap(calibrated, 1.0);
}

const DEFAULT_GEOM_BASELINE = {
  ear: 0.27,
  mar: 0.06,
  mwr: 0.52,
  mcc: 0.0,
  browInnerH: 0.25,
  browOuterH: 0.24,
  browGap: 0.27,
  browOblique: 0.01,
  noseLipGap: 0.54,
  upperLipLift: 0.16,
};

/**
 * Extracts roll-invariant, aspect-ratio-corrected 3D geometric Action Units from 478 landmarks.
 */
function extractGeometricActionUnits(landmarks, srcW = 1, srcH = 1) {
  if (!landmarks || landmarks.length < 468) return null;
  const w = srcW || 1;
  const h = srcH || 1;

  const dist = (i, j) =>
    Math.hypot(
      (landmarks[i].x - landmarks[j].x) * w,
      (landmarks[i].y - landmarks[j].y) * h,
      ((landmarks[i].z || 0) - (landmarks[j].z || 0)) * w * 0.5
    );

  const iod = dist(33, 263);
  if (iod < 1e-4) return null;

  // Compute eye-line downward unit vector in pixel space for roll-invariant signed offsets
  let ax = landmarks[33].x * w;
  let ay = landmarks[33].y * h;
  let bx = landmarks[263].x * w;
  let by = landmarks[263].y * h;
  if (ax > bx) {
    [ax, bx] = [bx, ax];
    [ay, by] = [by, ay];
  }
  const eyeLen = Math.hypot(bx - ax, by - ay) || 1;
  const downX = -(by - ay) / eyeLen;
  const downY = (bx - ax) / eyeLen;
  const signedDown = (px1, py1, px2, py2) =>
    ((px1 - px2) * w * downX + (py1 - py2) * h * downY) / iod;

  const ear =
    (dist(159, 145) / Math.max(1e-4, dist(33, 133)) +
      dist(386, 374) / Math.max(1e-4, dist(263, 362))) *
    0.5;
  const mar = dist(13, 14) / Math.max(1e-4, dist(61, 291));
  const mwr = dist(61, 291) / iod;

  const mouthCenterX = (landmarks[13].x + landmarks[14].x) * 0.5;
  const mouthCenterY = (landmarks[13].y + landmarks[14].y) * 0.5;
  const cornerAvgX = (landmarks[61].x + landmarks[291].x) * 0.5;
  const cornerAvgY = (landmarks[61].y + landmarks[291].y) * 0.5;
  // Positive = corners pulled upward (AU12 smile), Negative = corners drooped downward (AU15 frown)
  const mcc = signedDown(mouthCenterX, mouthCenterY, cornerAvgX, cornerAvgY);

  const rEyeMidX = (landmarks[159].x + landmarks[145].x) * 0.5;
  const rEyeMidY = (landmarks[159].y + landmarks[145].y) * 0.5;
  const lEyeMidX = (landmarks[386].x + landmarks[374].x) * 0.5;
  const lEyeMidY = (landmarks[386].y + landmarks[374].y) * 0.5;
  const eyeMidX = (rEyeMidX + lEyeMidX) * 0.5;
  const eyeMidY = (rEyeMidY + lEyeMidY) * 0.5;

  const browInnerH =
    (signedDown(rEyeMidX, rEyeMidY, landmarks[107].x, landmarks[107].y) +
      signedDown(lEyeMidX, lEyeMidY, landmarks[336].x, landmarks[336].y)) *
    0.5;
  const browOuterH =
    (signedDown(rEyeMidX, rEyeMidY, landmarks[70].x, landmarks[70].y) +
      signedDown(lEyeMidX, lEyeMidY, landmarks[300].x, landmarks[300].y)) *
    0.5;
  const browGap = dist(107, 336) / iod;
  const browOblique = browInnerH - browOuterH;

  const noseLipGap = signedDown(landmarks[0].x, landmarks[0].y, eyeMidX, eyeMidY);
  const upperLipLift = signedDown(landmarks[0].x, landmarks[0].y, landmarks[1].x, landmarks[1].y);

  return {
    ear,
    mar,
    mwr,
    mcc,
    browInnerH,
    browOuterH,
    browGap,
    browOblique,
    noseLipGap,
    upperLipLift,
  };
}

/**
 * Online neutral-frame geometric baseline calibration per video track.
 * Cancels individual resting anatomy (hooded eyes, downturned resting mouth, brow height).
 */
function updateTrackGeometricBaseline(track, geomAU, facsScores) {
  if (!track || !geomAU) return;
  const neutralScore = facsScores?.neutral ?? 0.5;
  const notBlinking = geomAU.ear > 0.17;
  track.geomSeenCount = (track.geomSeenCount || 0) + 1;

  if (!track.baselineGeom) {
    if ((neutralScore >= 0.45 && notBlinking) || track.geomSeenCount >= 3) {
      track.baselineGeom = { ...geomAU };
      track.baselineCount = 1;
    }
    return;
  }

  if (neutralScore >= 0.55 && notBlinking) {
    const alpha = 0.04;
    for (const key of Object.keys(geomAU)) {
      track.baselineGeom[key] =
        track.baselineGeom[key] * (1 - alpha) + geomAU[key] * alpha;
    }
    track.baselineCount = (track.baselineCount || 1) + 1;
  }
}

/**
 * Classifies 7 universal emotions purely from baseline-relative 3D geometric Action Units.
 */
function computeGeometricEmotionScores(geomAU, baselineGeom, isMasked) {
  if (!geomAU) return null;
  const b = baselineGeom || DEFAULT_GEOM_BASELINE;

  const dEar = geomAU.ear - b.ear;
  const dMar = geomAU.mar - b.mar;
  const dMwr = geomAU.mwr - b.mwr;
  const dMcc = geomAU.mcc - b.mcc;
  const dBrowInner = geomAU.browInnerH - b.browInnerH;
  const dBrowOuter = geomAU.browOuterH - b.browOuterH;
  const dBrowGap = geomAU.browGap - b.browGap;
  const dBrowOblique = geomAU.browOblique - b.browOblique;
  const dNoseLipGap = geomAU.noseLipGap - b.noseLipGap;
  const dUpperLipLift = geomAU.upperLipLift - b.upperLipLift;

  const raw = {};
  if (!isMasked) {
    raw.happy =
      (rampScore(dMcc, 0.018, 0.075) * 0.62 +
        rampScore(dMwr, 0.025, 0.085) * 0.28 +
        rampScore(-dEar, 0.012, 0.06) * 0.14) *
      (1 - rampScore(-dMcc, 0.015, 0.04) * 0.7);

    raw.surprised =
      (rampScore((dBrowInner + dBrowOuter) * 0.5, 0.02, 0.075) * 0.38 +
        rampScore(dEar, 0.02, 0.075) * 0.34 +
        rampScore(dMar, 0.08, 0.28) * 0.34) *
      (1 - rampScore(-dBrowInner, 0.02, 0.05) * 0.8) *
      (1 - rampScore(Math.max(0, dMwr - dMar * 0.35), 0.045, 0.07) * 0.55);

    raw.angry =
      (rampScore(-dBrowInner, 0.015, 0.06) * 0.44 +
        rampScore(-dBrowGap, 0.01, 0.045) * 0.32 +
        rampScore(-dEar, 0.015, 0.07) * 0.24) *
      (1 - rampScore(dMcc, 0.03, 0.05) * 0.8) *
      (1 - rampScore(-dNoseLipGap, 0.035, 0.05) * 0.55) *
      (1 - rampScore(dMar, 0.25, 0.25) * 0.5);

    raw.sad =
      (rampScore(-dMcc, 0.014, 0.055) * 0.5 +
        rampScore(dBrowOblique, 0.012, 0.05) * 0.3 +
        rampScore(dBrowInner, 0.015, 0.06) * 0.25) *
      (1 - rampScore(dMcc, 0.02, 0.04) * 0.85) *
      (1 - rampScore(dEar, 0.03, 0.06) * 0.65) *
      (1 - rampScore(dMar, 0.16, 0.18) * 0.7);

    raw.disgusted =
      (rampScore(-dNoseLipGap, 0.015, 0.06) * 0.44 +
        rampScore(-dUpperLipLift, 0.01, 0.045) * 0.36 +
        rampScore(-dBrowGap, 0.01, 0.045) * 0.15 +
        rampScore(-dBrowInner, 0.015, 0.06) * 0.15) *
      (1 - rampScore(dMcc, 0.04, 0.06) * 0.7);

    raw.fearful =
      (rampScore(dEar, 0.02, 0.075) * 0.34 +
        rampScore(dMwr, 0.03, 0.085) * 0.38 +
        rampScore(dBrowInner, 0.015, 0.06) * 0.24 +
        rampScore(dMar, 0.05, 0.22) * 0.12) *
      (1 - rampScore(dMcc, 0.035, 0.05) * 0.8) *
      (1 - rampScore(Math.max(0, dBrowOuter - dMwr * 0.6), 0.03, 0.06) * 0.6);
  } else {
    const openEyeSquint = geomAU.ear > 0.13 ? rampScore(-dEar, 0.015, 0.065) : 0;
    raw.happy =
      openEyeSquint *
      (1 - rampScore(-dBrowInner, 0.02, 0.05) * 0.85) *
      (1 - rampScore(-dBrowGap, 0.015, 0.04) * 0.7);

    raw.surprised =
      (rampScore(dBrowOuter, 0.02, 0.075) * 0.46 +
        rampScore(dEar, 0.02, 0.075) * 0.36 +
        rampScore(dBrowInner, 0.02, 0.075) * 0.24) *
      (1 - rampScore(-dBrowInner, 0.02, 0.05) * 0.8);

    raw.angry =
      (rampScore(-dBrowInner, 0.015, 0.06) * 0.56 +
        rampScore(-dBrowGap, 0.01, 0.045) * 0.34 +
        rampScore(-dEar, 0.015, 0.07) * 0.18) *
      (1 - rampScore(dBrowInner, 0.02, 0.05) * 0.8);

    raw.sad =
      (rampScore(dBrowOblique, 0.015, 0.055) * 0.68 +
        rampScore(dBrowInner, 0.02, 0.06) * 0.32) *
      (1 - rampScore(dEar, 0.03, 0.06) * 0.75) *
      (1 - rampScore(-dBrowInner, 0.02, 0.05) * 0.6);

    raw.fearful =
      (rampScore(dEar, 0.02, 0.075) * 0.55 +
        rampScore(dBrowInner, 0.018, 0.06) * 0.45) *
      (1 - rampScore(dBrowOuter, 0.035, 0.06) * 0.65) *
      (1 - rampScore(-dBrowInner, 0.02, 0.05) * 0.6);

    raw.disgusted =
      rampScore(-dBrowGap, 0.015, 0.045) * rampScore(-dEar, 0.015, 0.06) * 0.65;
  }

  const maxExpr = Math.max(
    raw.happy,
    raw.surprised,
    raw.angry,
    raw.sad,
    raw.disgusted,
    raw.fearful
  );
  raw.neutral =
    maxExpr < 0.12
      ? 0.72 - maxExpr * 2.2
      : Math.max(0.02, 0.42 * Math.exp(-(maxExpr - 0.12) * 7.5));

  return normalizeEmotionMap(raw, 1.3);
}

/**
 * Fuses FACS Blendshapes + 3D Geometric Action Units + Calibrated Deep CNN scores and applies EMA.
 */
function fuseAndBuildEmotion(
  facsScores,
  cnnScores,
  prevSmoothed,
  isMasked,
  isVideo,
  geomScores = null,
  facePx = 100
) {
  if (!facsScores && !geomScores && !cnnScores) {
    const modeKey = isMasked ? "maskedOccluded" : "analyzingWait";
    return {
      key: "unknown",
      labelJa: isMasked ? "マスク遮蔽" : "解析中...",
      labelEn: isMasked ? "Masked" : "Analyzing...",
      color: "#94a3b8",
      confidence: 0,
      modeKey,
      modeLabel: getEmotionModeLabel(modeKey),
      breakdown: [],
      smoothedRaw: null,
    };
  }

  const calibratedCnn = calibrateCnnEmotionScores(cnnScores);
  const sizeTrust = facePx > 0 ? Math.max(0, Math.min(1, (facePx - 32) / 78)) : 0.7;
  const combined = {};
  let modeKey = "facs52";

  if (!isMasked && facsScores && geomScores && calibratedCnn) {
    modeKey = "facs52GeomCnn";
    const wFacs = 0.22 + 0.26 * sizeTrust;
    const wGeom = 0.1 + 0.14 * sizeTrust;
    const wCnn = 0.68 - 0.4 * sizeTrust;
    for (const k of EMOTION_KEYS) {
      combined[k] =
        wFacs * facsScores[k] +
        wGeom * (geomScores[k] || 0) +
        wCnn * (calibratedCnn[k] || 0);
    }
  } else if (!isMasked && facsScores && geomScores) {
    modeKey = "facs52Geom";
    for (const k of EMOTION_KEYS) {
      combined[k] = 0.62 * facsScores[k] + 0.38 * (geomScores[k] || 0);
    }
  } else if (!isMasked && facsScores && calibratedCnn) {
    modeKey = "facs52Cnn";
    const wFacs = 0.3 + 0.42 * sizeTrust;
    const wCnn = 1 - wFacs;
    for (const k of EMOTION_KEYS) {
      combined[k] = wFacs * facsScores[k] + wCnn * (calibratedCnn[k] || 0);
    }
  } else if (!facsScores && !geomScores && calibratedCnn) {
    modeKey = isMasked ? "cnnMasked" : "cnn";
    for (const k of EMOTION_KEYS) {
      combined[k] = calibratedCnn[k] || 0;
    }
  } else if (isMasked && facsScores && geomScores) {
    modeKey = "eyeFacsGeomMasked";
    for (const k of EMOTION_KEYS) {
      combined[k] = 0.6 * facsScores[k] + 0.4 * (geomScores[k] || 0);
    }
  } else if (isMasked) {
    modeKey = "eyeFacsMasked";
    for (const k of EMOTION_KEYS) {
      combined[k] = (facsScores ? facsScores[k] : geomScores?.[k]) || 0;
    }
  } else {
    for (const k of EMOTION_KEYS) {
      combined[k] = (facsScores ? facsScores[k] : geomScores?.[k]) || 0;
    }
  }
  const modeLabel = getEmotionModeLabel(modeKey);

  // Small-face non-neutral consensus guard: prevent damped neutral landmarks from drowning out clear back-row expressions
  if (
    !isMasked &&
    calibratedCnn &&
    facePx > 0 &&
    facePx < 70 &&
    facsScores &&
    facsScores.neutral >= 0.75
  ) {
    const topCnnNonNeutral = Math.max(
      calibratedCnn.happy || 0,
      calibratedCnn.surprised || 0,
      calibratedCnn.angry || 0,
      calibratedCnn.sad || 0,
      calibratedCnn.fearful || 0,
      calibratedCnn.disgusted || 0
    );
    if (topCnnNonNeutral >= 0.72) {
      for (const k of EMOTION_KEYS) {
        combined[k] = 0.78 * (calibratedCnn[k] || 0) + 0.22 * (combined[k] || 0);
      }
    }
  }

  const alpha = isVideo && prevSmoothed ? 0.45 : 1.0;
  const ema = {};
  for (const k of EMOTION_KEYS) {
    ema[k] = prevSmoothed
      ? prevSmoothed[k] * (1 - alpha) + combined[k] * alpha
      : combined[k];
  }
  const smoothed = normalizeEmotionMap(ema, 1.0);

  const breakdown = EMOTION_KEYS.map((k) => ({
    ...EMOTION_DEFS[k],
    score: smoothed[k],
    pct: Math.round(smoothed[k] * 100),
  })).sort((a, b) => b.score - a.score);

  const top = breakdown[0];
  return {
    ...EMOTION_DEFS[top.key],
    confidence: top.pct,
    modeKey,
    modeLabel,
    breakdown,
    smoothedRaw: smoothed,
  };
}

// ============================================================================
// 6. MULTI-SCALE CROWD TILE SCANNER, NMS & TEMPORAL TRACKING PIPELINE (50–100+)
// ============================================================================

async function ensureRunningMode(targetMode) {
  if (runningMode === targetMode) return;
  runningMode = targetMode;
  await faceLandmarker.setOptions({ runningMode: targetMode });
  if (faceDetector) {
    await faceDetector.setOptions({ runningMode: targetMode });
  }
}

function generateTileSpecs(cols, rows, overlap = 0.25) {
  const tw = cols <= 1 ? 1 : 1 / (cols - (cols - 1) * overlap);
  const th = rows <= 1 ? 1 : 1 / (rows - (rows - 1) * overlap);
  const stepX = cols <= 1 ? 0 : (1 - tw) / (cols - 1);
  const stepY = rows <= 1 ? 0 : (1 - th) / (rows - 1);
  const specs = [];

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      specs.push({
        c,
        r,
        cols,
        rows,
        x: Math.min(1 - tw, c * stepX),
        y: Math.min(1 - th, r * stepY),
        w: tw,
        h: th,
      });
    }
  }
  return specs;
}

function computeLandmarkBbox(lm) {
  let minX = 1,
    minY = 1,
    maxX = 0,
    maxY = 0;
  for (let i = 0; i < lm.length; i++) {
    const pt = lm[i];
    if (pt.x < minX) minX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y > maxY) maxY = pt.y;
  }
  return { xMin: minX, yMin: minY, xMax: maxX, yMax: maxY };
}

function isDuplicateFace(bboxA, rEyeA, lEyeA, bboxB, rEyeB, lEyeB) {
  const wA = Math.max(1e-5, bboxA.xMax - bboxA.xMin);
  const hA = Math.max(1e-5, bboxA.yMax - bboxA.yMin);
  const wB = Math.max(1e-5, bboxB.xMax - bboxB.xMin);
  const hB = Math.max(1e-5, bboxB.yMax - bboxB.yMin);

  const areaA = wA * hA;
  const areaB = wB * hB;
  const areaRatio = Math.max(areaA, areaB) / Math.max(1e-8, Math.min(areaA, areaB));

  const ix0 = Math.max(bboxA.xMin, bboxB.xMin);
  const iy0 = Math.max(bboxA.yMin, bboxB.yMin);
  const ix1 = Math.min(bboxA.xMax, bboxB.xMax);
  const iy1 = Math.min(bboxA.yMax, bboxB.yMax);

  if (ix1 > ix0 && iy1 > iy0) {
    const interArea = (ix1 - ix0) * (iy1 - iy0);
    const union = areaA + areaB - interArea;
    const iou = union > 0 ? interArea / union : 0;
    const ioMin = interArea / Math.min(areaA, areaB);
    if (iou > 0.35 || ioMin > 0.82 || (ioMin > 0.62 && areaRatio < 3.5)) return true;
  }

  const cxA = (bboxA.xMin + bboxA.xMax) / 2;
  const cyA = (bboxA.yMin + bboxA.yMax) / 2;
  const cxB = (bboxB.xMin + bboxB.xMax) / 2;
  const cyB = (bboxB.yMin + bboxB.yMax) / 2;
  const minSide = Math.min(Math.min(wA, hA), Math.min(wB, hB));
  if (areaRatio < 3.5 && Math.hypot(cxA - cxB, cyA - cyB) < minSide * 0.42) {
    return true;
  }

  if (rEyeA && lEyeA && rEyeB && lEyeB) {
    const eyeMidAx = (rEyeA.x + lEyeA.x) / 2;
    const eyeMidAy = (rEyeA.y + lEyeA.y) / 2;
    const eyeMidBx = (rEyeB.x + lEyeB.x) / 2;
    const eyeMidBy = (rEyeB.y + lEyeB.y) / 2;
    const eyeDistA = Math.hypot(lEyeA.x - rEyeA.x, lEyeA.y - rEyeA.y);
    const eyeDistB = Math.hypot(lEyeB.x - rEyeB.x, lEyeB.y - rEyeB.y);
    const minEyeDist = Math.min(eyeDistA, eyeDistB);
    if (minEyeDist > 0 && Math.hypot(eyeMidAx - eyeMidBx, eyeMidAy - eyeMidBy) < minEyeDist * 0.55) {
      return true;
    }
  }

  return false;
}

function mergeMeshCandidates(candidates, incomingList, maxFaces) {
  for (const cand of incomingList) {
    if (candidates.length >= maxFaces) break;
    const dup = candidates.some((existing) =>
      isDuplicateFace(
        existing.bbox,
        existing.rEye,
        existing.lEye,
        cand.bbox,
        cand.rEye,
        cand.lEye
      )
    );
    if (!dup) {
      candidates.push(cand);
    }
  }
}

function isValidFaceGeometry(bbox, rEye, lEye, srcW = 0, srcH = 0, source = "mesh-478") {
  const bw = (bbox?.xMax ?? 0) - (bbox?.xMin ?? 0);
  const bh = (bbox?.yMax ?? 0) - (bbox?.yMin ?? 0);
  if (bw <= 0 || bh <= 0) return false;

  const w = srcW || 0;
  const h = srcH || 0;
  if (w > 1 && h > 1) {
    const bwPx = bw * w;
    const bhPx = bh * h;
    if (bwPx < 12 || bhPx < 12) return false;
    if (bwPx > w * 0.96 && bhPx > h * 0.96) return false;
    const pxAspect = bwPx / Math.max(1e-4, bhPx);
    if (pxAspect < 0.45 || pxAspect > 1.65) return false;
  } else if (bw > 0.96 && bh > 0.96) {
    return false;
  }

  if (rEye && lEye) {
    const minX = bbox.xMin - 0.05 * bw;
    const maxX = bbox.xMax + 0.05 * bw;
    const minY = bbox.yMin + 0.04 * bh;
    const maxY = bbox.yMin + 0.72 * bh;
    if (rEye.x < minX || rEye.x > maxX || lEye.x < minX || lEye.x > maxX) return false;
    if (rEye.y < minY || rEye.y > maxY || lEye.y < minY || lEye.y > maxY) return false;
    if (source === "blazeface") {
      if (Math.abs(lEye.x - rEye.x) < 0.14 * bw) return false;
      if (Math.abs(lEye.y - rEye.y) > 0.45 * bh) return false;
    }
  }

  return true;
}

function collectMeshCandidatesFromResult(lmResults, srcW = 0, srcH = 0) {
  const meshFaces = lmResults?.faceLandmarks || [];
  const out = [];
  for (let i = 0; i < meshFaces.length; i++) {
    const lm = meshFaces[i];
    if (!lm || lm.length < 387) continue;
    const eyes = getMeshEyeCenters(lm);
    if (!eyes) continue;
    const bbox = computeLandmarkBbox(lm);
    if (!isValidFaceGeometry(bbox, eyes.rEye, eyes.lEye, srcW, srcH, "mesh-478")) continue;
    out.push({
      landmarks: lm,
      blendshapes: lmResults.faceBlendshapes?.[i]?.categories || [],
      bbox,
      rEye: eyes.rEye,
      lEye: eyes.lEye,
    });
  }
  return out;
}

function collectBlazeCandidatesFromResult(detRes, srcW, srcH, tile = null) {
  const detections = detRes?.detections || [];
  if (!detections.length || !srcW || !srcH) return [];

  const frameMap = tile
    ? {
        x: tile.sx / tile.fullW,
        y: tile.sy / tile.fullH,
        w: tile.sw / tile.fullW,
        h: tile.sh / tile.fullH,
      }
    : { x: 0, y: 0, w: 1, h: 1 };
  const fullW = tile ? tile.fullW : srcW;
  const fullH = tile ? tile.fullH : srcH;
  const checkSeam = Boolean(tile && (tile.cols > 1 || tile.rows > 1));

  const out = [];
  for (let i = 0; i < detections.length; i++) {
    const det = detections[i];
    const bb = det.boundingBox;
    const kps = det.keypoints;
    if (!bb || !kps || kps.length < 2) continue;

    const tBox = {
      xMin: bb.originX / srcW,
      yMin: bb.originY / srcH,
      xMax: (bb.originX + bb.width) / srcW,
      yMax: (bb.originY + bb.height) / srcH,
    };

    if (checkSeam) {
      const clippedAtInteriorSeam =
        (tile.c > 0 && tBox.xMin < 0.008) ||
        (tile.c < tile.cols - 1 && tBox.xMax > 0.992) ||
        (tile.r > 0 && tBox.yMin < 0.008) ||
        (tile.r < tile.rows - 1 && tBox.yMax > 0.992);
      if (clippedAtInteriorSeam) continue;
    }

    const bbox = {
      xMin: Math.max(0, Math.min(1, frameMap.x + tBox.xMin * frameMap.w)),
      yMin: Math.max(0, Math.min(1, frameMap.y + tBox.yMin * frameMap.h)),
      xMax: Math.max(0, Math.min(1, frameMap.x + tBox.xMax * frameMap.w)),
      yMax: Math.max(0, Math.min(1, frameMap.y + tBox.yMax * frameMap.h)),
    };

    const mappedKps = kps.map((kp) => ({
      x: Math.max(0, Math.min(1, frameMap.x + kp.x * frameMap.w)),
      y: Math.max(0, Math.min(1, frameMap.y + kp.y * frameMap.h)),
    }));

    if (
      !isValidFaceGeometry(
        bbox,
        mappedKps[0],
        mappedKps[1],
        fullW,
        fullH,
        "blazeface"
      )
    ) {
      continue;
    }

    const score = det.categories?.[0]?.score ?? 0;
    out.push({
      bbox,
      rEye: mappedKps[0],
      lEye: mappedKps[1],
      keypoints: mappedKps,
      score,
    });
  }
  return out;
}

function detectOnTile(sourceElement, width, height, tile, includeBlaze = true) {
  const sx = Math.max(0, Math.floor(tile.x * width));
  const sy = Math.max(0, Math.floor(tile.y * height));
  const sw = Math.max(1, Math.min(width - sx, Math.floor(tile.w * width)));
  const sh = Math.max(1, Math.min(height - sy, Math.floor(tile.h * height)));

  const maxSide = Math.max(sw, sh);
  const scale =
    maxSide > 960 ? 960 / maxSide : maxSide < 320 ? Math.min(2, 320 / maxSide) : 1;
  const dstW = Math.max(1, Math.round(sw * scale));
  const dstH = Math.max(1, Math.round(sh * scale));

  if (tileCanvas.width !== dstW) tileCanvas.width = dstW;
  if (tileCanvas.height !== dstH) tileCanvas.height = dstH;

  tileCtx.clearRect(0, 0, dstW, dstH);
  tileCtx.drawImage(sourceElement, sx, sy, sw, sh, 0, 0, dstW, dstH);

  const res = faceLandmarker.detect(tileCanvas);
  const meshFaces = res?.faceLandmarks || [];
  const tileX = sx / width;
  const tileY = sy / height;
  const tileW = sw / width;
  const tileH = sh / height;

  const remapped = [];
  for (let i = 0; i < meshFaces.length; i++) {
    const lm = meshFaces[i];
    if (!lm || lm.length < 387) continue;

    const tBox = computeLandmarkBbox(lm);
    const clippedAtInteriorSeam =
      (tile.c > 0 && tBox.xMin < 0.008) ||
      (tile.c < tile.cols - 1 && tBox.xMax > 0.992) ||
      (tile.r > 0 && tBox.yMin < 0.008) ||
      (tile.r < tile.rows - 1 && tBox.yMax > 0.992);
    if (clippedAtInteriorSeam) continue;

    const mappedLm = lm.map((pt) => ({
      x: Math.max(0, Math.min(1, tileX + pt.x * tileW)),
      y: Math.max(0, Math.min(1, tileY + pt.y * tileH)),
      z: pt.z * tileW,
    }));

    const eyes = getMeshEyeCenters(mappedLm);
    if (!eyes) continue;

    const mappedBox = computeLandmarkBbox(mappedLm);
    if (!isValidFaceGeometry(mappedBox, eyes.rEye, eyes.lEye, width, height, "mesh-478")) {
      continue;
    }

    remapped.push({
      landmarks: mappedLm,
      blendshapes: res.faceBlendshapes?.[i]?.categories || [],
      bbox: mappedBox,
      rEye: eyes.rEye,
      lEye: eyes.lEye,
    });
  }

  let remappedBlaze = [];
  if (faceDetector && includeBlaze) {
    const detRes = faceDetector.detect(tileCanvas);
    remappedBlaze = collectBlazeCandidatesFromResult(detRes, dstW, dstH, {
      ...tile,
      sx,
      sy,
      sw,
      sh,
      fullW: width,
      fullH: height,
    });
  }

  return { mesh: remapped, blaze: remappedBlaze };
}

/**
 * Runs WIDER-FACE-trained SSD MobileNet v1 (+ optional 68 landmarks) to detect
 * 45°–90° side-profile faces missed by MediaPipe's frontal-biased FaceLandmarker.
 * Supports optional `cropSpec` ({ x, y, w, h }) for high-res tiled crowd photo scans.
 */
async function detectSsdProfileFaces(
  sourceElement,
  width,
  height,
  isVideo,
  maxFaces,
  cropSpec = null,
  withLandmarks = false
) {
  if (!ssdNetReady || !faceApi || !width || !height) return [];

  const sx = cropSpec ? Math.max(0, Math.floor(cropSpec.x * width)) : 0;
  const sy = cropSpec ? Math.max(0, Math.floor(cropSpec.y * height)) : 0;
  const sw = cropSpec
    ? Math.max(1, Math.min(width - sx, Math.floor(cropSpec.w * width)))
    : width;
  const sh = cropSpec
    ? Math.max(1, Math.min(height - sy, Math.floor(cropSpec.h * height)))
    : height;

  const maxDim = isVideo ? (cropSpec ? 512 : 640) : (cropSpec ? 1024 : 1280);
  const maxSide = Math.max(sw, sh);
  const scale =
    maxSide > maxDim
      ? maxDim / maxSide
      : cropSpec && maxSide < 384
        ? Math.min(1.5, 384 / maxSide)
        : 1;
  const dstW = Math.max(1, Math.round(sw * scale));
  const dstH = Math.max(1, Math.round(sh * scale));

  if (ssdCanvas.width !== dstW) ssdCanvas.width = dstW;
  if (ssdCanvas.height !== dstH) ssdCanvas.height = dstH;
  ssdCtx.clearRect(0, 0, dstW, dstH);
  ssdCtx.drawImage(sourceElement, sx, sy, sw, sh, 0, 0, dstW, dstH);

  const th = getEngineConfidenceThresholds(confidenceSlider.value);
  const minConf = isVideo ? th.ssdVideo : th.ssdImageProposal;
  const options = new faceApi.SsdMobilenetv1Options({
    minConfidence: minConf,
    maxResults: Math.max(100, maxFaces),
  });

  let results;
  try {
    results =
      withLandmarks && landmark68NetReady
        ? await faceApi.detectAllFaces(ssdCanvas, options).withFaceLandmarks()
        : await faceApi.detectAllFaces(ssdCanvas, options);
  } catch (err) {
    console.warn("SSD profile detection error:", err);
    return [];
  }

  const cropX = sx / width;
  const cropY = sy / height;
  const cropW = sw / width;
  const cropH = sh / height;
  const minBoxPx = isVideo ? 16 : 12;
  const checkSeam = Boolean(cropSpec && (cropSpec.cols > 1 || cropSpec.rows > 1));

  const out = [];
  for (const item of results || []) {
    const det = item.detection || item;
    const box = det.box;
    if (!box || box.width < minBoxPx || box.height < minBoxPx) continue;
    const aspect = box.width / box.height;
    if (aspect > 1.65 || aspect < 0.45) continue;

    const tBox = {
      xMin: box.x / dstW,
      yMin: box.y / dstH,
      xMax: (box.x + box.width) / dstW,
      yMax: (box.y + box.height) / dstH,
    };

    if (checkSeam) {
      const clippedAtInteriorSeam =
        (cropSpec.c > 0 && tBox.xMin < 0.008) ||
        (cropSpec.c < cropSpec.cols - 1 && tBox.xMax > 0.992) ||
        (cropSpec.r > 0 && tBox.yMin < 0.008) ||
        (cropSpec.r < cropSpec.rows - 1 && tBox.yMax > 0.992);
      if (clippedAtInteriorSeam) continue;
    }

    const bbox = {
      xMin: Math.max(0, cropX + tBox.xMin * cropW),
      yMin: Math.max(0, cropY + tBox.yMin * cropH),
      xMax: Math.min(1, cropX + tBox.xMax * cropW),
      yMax: Math.min(1, cropY + tBox.yMax * cropH),
    };

    const positions = item.landmarks?.positions || null;
    let normLm68 = null;
    let rEye = null;
    let lEye = null;

    if (positions && positions.length >= 48) {
      normLm68 = positions.map((p) => ({
        x: Math.max(0, Math.min(1, cropX + (p.x / dstW) * cropW)),
        y: Math.max(0, Math.min(1, cropY + (p.y / dstH) * cropH)),
      }));
      const eyes = getLandmarks68EyeCenters(positions, dstW, dstH);
      if (eyes) {
        rEye = {
          x: Math.max(0, Math.min(1, cropX + eyes.rEye.x * cropW)),
          y: Math.max(0, Math.min(1, cropY + eyes.rEye.y * cropH)),
          z: 0,
        };
        lEye = {
          x: Math.max(0, Math.min(1, cropX + eyes.lEye.x * cropW)),
          y: Math.max(0, Math.min(1, cropY + eyes.lEye.y * cropH)),
          z: 0,
        };
      }
    }

    if (!rEye || !lEye) {
      const bw = bbox.xMax - bbox.xMin;
      const bh = bbox.yMax - bbox.yMin;
      rEye = { x: bbox.xMin + bw * 0.32, y: bbox.yMin + bh * 0.36, z: 0 };
      lEye = { x: bbox.xMin + bw * 0.68, y: bbox.yMin + bh * 0.36, z: 0 };
    }

    if (!isValidFaceGeometry(bbox, rEye, lEye, width, height, "ssd-profile")) {
      continue;
    }

    out.push({
      bbox,
      rEye,
      lEye,
      landmarks68: normLm68,
      score: typeof det.score === "number" ? det.score : 0,
    });
  }
  return out;
}

function tryUpgradeSsdProfileWithMesh(sourceElement, width, height, ssdCand) {
  if (!faceLandmarker) return null;
  const bw = (ssdCand.bbox.xMax - ssdCand.bbox.xMin) * width;
  const bh = (ssdCand.bbox.yMax - ssdCand.bbox.yMin) * height;
  const padX = bw * 0.3;
  const padY = bh * 0.3;
  const sx = Math.max(0, Math.floor(ssdCand.bbox.xMin * width - padX));
  const sy = Math.max(0, Math.floor(ssdCand.bbox.yMin * height - padY));
  const ex = Math.min(width, Math.ceil(ssdCand.bbox.xMax * width + padX));
  const ey = Math.min(height, Math.ceil(ssdCand.bbox.yMax * height + padY));
  const sw = Math.max(1, ex - sx);
  const sh = Math.max(1, ey - sy);

  const scale = Math.min(5, 320 / Math.max(sw, sh));
  const dstW = Math.max(32, Math.round(sw * scale));
  const dstH = Math.max(32, Math.round(sh * scale));
  if (profileCropCanvas.width !== dstW) profileCropCanvas.width = dstW;
  if (profileCropCanvas.height !== dstH) profileCropCanvas.height = dstH;

  profileCropCtx.clearRect(0, 0, dstW, dstH);
  profileCropCtx.drawImage(sourceElement, sx, sy, sw, sh, 0, 0, dstW, dstH);

  const res = faceLandmarker.detect(profileCropCanvas);
  const faceList = res?.faceLandmarks || [];
  if (!faceList.length) return null;

  const cropX = sx / width;
  const cropY = sy / height;
  const cropW = sw / width;
  const cropH = sh / height;
  const candCx = (ssdCand.bbox.xMin + ssdCand.bbox.xMax) * 0.5;
  const candCy = (ssdCand.bbox.yMin + ssdCand.bbox.yMax) * 0.5;
  const candW = ssdCand.bbox.xMax - ssdCand.bbox.xMin;
  const candH = ssdCand.bbox.yMax - ssdCand.bbox.yMin;
  const maxCenterDist = 0.55 * Math.max(candW, candH);

  let bestMatch = null;
  let bestDist = Infinity;

  for (let i = 0; i < faceList.length; i++) {
    const lm = faceList[i];
    if (!lm || lm.length < 387) continue;

    const mappedLm = lm.map((pt) => ({
      x: Math.max(0, Math.min(1, cropX + pt.x * cropW)),
      y: Math.max(0, Math.min(1, cropY + pt.y * cropH)),
      z: pt.z * cropW,
    }));
    const eyes = getMeshEyeCenters(mappedLm);
    if (!eyes) continue;

    const mappedBox = computeLandmarkBbox(mappedLm);
    const boxCx = (mappedBox.xMin + mappedBox.xMax) * 0.5;
    const boxCy = (mappedBox.yMin + mappedBox.yMax) * 0.5;
    const centerDist = Math.hypot(boxCx - candCx, boxCy - candCy);
    const overlaps =
      Math.min(mappedBox.xMax, ssdCand.bbox.xMax) >
        Math.max(mappedBox.xMin, ssdCand.bbox.xMin) &&
      Math.min(mappedBox.yMax, ssdCand.bbox.yMax) >
        Math.max(mappedBox.yMin, ssdCand.bbox.yMin);

    if ((overlaps || centerDist < maxCenterDist) && centerDist < bestDist) {
      bestDist = centerDist;
      bestMatch = {
        landmarks: mappedLm,
        blendshapes: res.faceBlendshapes?.[i]?.categories || [],
        bbox: mappedBox,
        rEye: eyes.rEye,
        lEye: eyes.lEye,
      };
    }
  }

  return bestMatch;
}

function createEmptyPipelineSlot() {
  return {
    tracks: [],
    cachedSsdFaces: [],
    cachedSsdTiles: [],
    cachedTileFaces: [],
    cachedBlazeDets: [],
    lastSsdMs: 0,
    lastBlazeMs: 0,
    lastTileMs: 0,
    tileCycleCursor: 0,
    ssdTileCursor: 0,
    upgradeCursor: 0,
    frameCounter: 0,
  };
}

async function runHybridDetection(sourceElement, isVideo, timestampMs, slot = null) {
  const state = slot || createEmptyPipelineSlot();
  const tracks = state.tracks;
  const now = performance.now();
  const width = sourceElement.videoWidth || sourceElement.naturalWidth || 0;
  const height = sourceElement.videoHeight || sourceElement.naturalHeight || 0;
  if (!width || !height) return [];

  const th = getEngineConfidenceThresholds(confidenceSlider.value);
  const maxFaces = parseInt(maxFacesSelect.value, 10) || 50;
  const useCrowdTiles = !isVideo
    ? Boolean(crowdTileCheckbox?.checked) || (maxFaces >= 15 && width >= 480)
    : Boolean(crowdTileCheckbox?.checked);
  const multiCamVideo = isVideo && activeCameras.length > 1;
  const forceImageMode =
    useCrowdTiles || multiCamVideo || Boolean(slot && slot.isImageStream);

  let meshCandidates = [];
  let blazeCandidates = [];

  if (forceImageMode) {
    await ensureRunningMode("IMAGE");

    const fullRes = faceLandmarker.detect(sourceElement);
    mergeMeshCandidates(
      meshCandidates,
      collectMeshCandidatesFromResult(fullRes, width, height),
      maxFaces
    );

    if (faceDetector) {
      if (!isVideo || now - state.lastBlazeMs >= 200) {
        const res = faceDetector.detect(sourceElement);
        state.cachedBlazeDets = collectBlazeCandidatesFromResult(res, width, height);
        state.lastBlazeMs = now;
      }
      mergeMeshCandidates(blazeCandidates, state.cachedBlazeDets, maxFaces);
    } else {
      state.cachedBlazeDets = [];
    }

    if (useCrowdTiles && !isVideo) {
      const scanTileGrid = async (cols, rows, overlap, yieldEvery = 0) => {
        const grid = generateTileSpecs(cols, rows, overlap);
        for (let t = 0; t < grid.length; t++) {
          if (meshCandidates.length >= maxFaces) break;
          const tileRes = detectOnTile(
            sourceElement,
            width,
            height,
            grid[t],
            Boolean(faceDetector)
          );
          mergeMeshCandidates(meshCandidates, tileRes.mesh, maxFaces);
          mergeMeshCandidates(blazeCandidates, tileRes.blaze, maxFaces);
          if (yieldEvery > 0 && t % yieldEvery === yieldEvery - 1) {
            await new Promise((r) => setTimeout(r, 0));
          }
        }
      };

      await scanTileGrid(3, 2, 0.28, 0);

      if (maxFaces >= 25 && width >= 640 && meshCandidates.length < maxFaces) {
        await scanTileGrid(4, 3, 0.28, 4);
      }

      if (maxFaces >= 60 && width >= 1200 && meshCandidates.length < maxFaces) {
        await scanTileGrid(5, 4, 0.28, 4);
      }
    } else if (useCrowdTiles && isVideo) {
      const grid3x2 = generateTileSpecs(3, 2, 0.28);
      const includeVideoTileBlaze = Boolean(faceDetector && maskModeCheckbox.checked);
      for (let step = 0; step < 2; step++) {
        const tileIdx = state.tileCycleCursor % grid3x2.length;
        const tileRes = detectOnTile(
          sourceElement,
          width,
          height,
          grid3x2[tileIdx],
          includeVideoTileBlaze
        );
        const existingIdx = state.cachedTileFaces.findIndex((e) => e.tileIdx === tileIdx);
        const tileSlot = {
          tileIdx,
          timestamp: now,
          mesh: tileRes.mesh,
          blaze: tileRes.blaze,
        };
        if (existingIdx >= 0) {
          state.cachedTileFaces[existingIdx] = tileSlot;
        } else {
          state.cachedTileFaces.push(tileSlot);
        }
        state.tileCycleCursor = (state.tileCycleCursor + 1) % grid3x2.length;
      }
      state.lastTileMs = now;

      for (let i = state.cachedTileFaces.length - 1; i >= 0; i--) {
        if (now - state.cachedTileFaces[i].timestamp > 2500) {
          state.cachedTileFaces.splice(i, 1);
        } else {
          mergeMeshCandidates(meshCandidates, state.cachedTileFaces[i].mesh, maxFaces);
          mergeMeshCandidates(blazeCandidates, state.cachedTileFaces[i].blaze, maxFaces);
        }
      }
    }
  } else {
    state.cachedTileFaces.length = 0;
    await ensureRunningMode(isVideo ? "VIDEO" : "IMAGE");

    const lmResults = isVideo
      ? faceLandmarker.detectForVideo(sourceElement, timestampMs)
      : faceLandmarker.detect(sourceElement);
    mergeMeshCandidates(
      meshCandidates,
      collectMeshCandidatesFromResult(lmResults, width, height),
      maxFaces
    );

    if (faceDetector) {
      if (!isVideo || now - state.lastBlazeMs >= 200) {
        const res = isVideo
          ? faceDetector.detectForVideo(sourceElement, timestampMs)
          : faceDetector.detect(sourceElement);
        state.cachedBlazeDets = collectBlazeCandidatesFromResult(res, width, height);
        state.lastBlazeMs = now;
      }
      mergeMeshCandidates(blazeCandidates, state.cachedBlazeDets, maxFaces);
    } else {
      state.cachedBlazeDets = [];
    }
  }

  // SSD MobileNet v1 side-profile & crowd detection (45°-90° yaw), multi-scale on images & round-robin on video
  let ssdCandidates = [];
  let ranSsdThisFrame = false;
  if (ssdNetReady) {
    if (!isVideo) {
      const ssdUniquePool = [];
      const addUniqueSsd = (list) => {
        for (const cand of list) {
          if (meshCandidates.length + ssdUniquePool.length >= maxFaces) break;
          const covered =
            meshCandidates.some((m) =>
              isDuplicateFace(m.bbox, m.rEye, m.lEye, cand.bbox, cand.rEye, cand.lEye)
            ) ||
            ssdUniquePool.some((s) =>
              isDuplicateFace(s.bbox, s.rEye, s.lEye, cand.bbox, cand.rEye, cand.lEye)
            );
          if (!covered) {
            ssdUniquePool.push(cand);
          }
        }
      };

      addUniqueSsd(
        await detectSsdProfileFaces(
          sourceElement,
          width,
          height,
          false,
          maxFaces,
          null,
          !useCrowdTiles
        )
      );

      if (useCrowdTiles) {
        const runSsdTileGrid = async (cols, rows) => {
          const grid = generateTileSpecs(cols, rows, 0.25);
          for (const tile of grid) {
            if (meshCandidates.length + ssdUniquePool.length >= maxFaces) break;
            const tileSsd = await detectSsdProfileFaces(
              sourceElement,
              width,
              height,
              false,
              maxFaces,
              tile,
              false
            );
            addUniqueSsd(tileSsd);
            await new Promise((r) => setTimeout(r, 0));
          }
        };

        if (width >= 500 && meshCandidates.length + ssdUniquePool.length < maxFaces) {
          await runSsdTileGrid(2, 2);
        }
        if (
          maxFaces >= 35 &&
          width >= 900 &&
          meshCandidates.length + ssdUniquePool.length < maxFaces
        ) {
          await runSsdTileGrid(3, 2);
        }
        if (
          maxFaces >= 75 &&
          width >= 1400 &&
          meshCandidates.length + ssdUniquePool.length < maxFaces
        ) {
          await runSsdTileGrid(4, 3);
        }
      }

      await ensureRunningMode("IMAGE");
      for (let i = 0; i < ssdUniquePool.length; i++) {
        if (meshCandidates.length + ssdCandidates.length >= maxFaces) break;
        const cand = ssdUniquePool[i];
        const covered =
          meshCandidates.some((m) =>
            isDuplicateFace(m.bbox, m.rEye, m.lEye, cand.bbox, cand.rEye, cand.lEye)
          ) ||
          ssdCandidates.some((s) =>
            isDuplicateFace(s.bbox, s.rEye, s.lEye, cand.bbox, cand.rEye, cand.lEye)
          );
        if (covered) continue;

        const upgraded = tryUpgradeSsdProfileWithMesh(sourceElement, width, height, cand);
        if (upgraded) {
          mergeMeshCandidates(meshCandidates, [upgraded], maxFaces);
        } else if ((cand.score || 0) >= th.ssdUnverifiedKeep) {
          ssdCandidates.push(cand);
        }
        if (i > 0 && i % 8 === 0) {
          await new Promise((r) => setTimeout(r, 0));
        }
      }
    } else if (useCrowdTiles) {
      const ssdSlots = [null, ...generateTileSpecs(2, 2, 0.25)];
      const ssdSlotIntervalMs = meshCandidates.length === 0 ? 220 : 280;
      if (now - state.lastSsdMs >= ssdSlotIntervalMs) {
        ranSsdThisFrame = true;
        state.lastSsdMs = now;
        const slotIdx = state.ssdTileCursor % ssdSlots.length;
        const fresh = await detectSsdProfileFaces(
          sourceElement,
          width,
          height,
          true,
          maxFaces,
          ssdSlots[slotIdx],
          false
        );
        const existingIdx = state.cachedSsdTiles.findIndex((e) => e.slotIdx === slotIdx);
        const entry = { slotIdx, timestamp: now, candidates: fresh };
        if (existingIdx >= 0) {
          state.cachedSsdTiles[existingIdx] = entry;
        } else {
          state.cachedSsdTiles.push(entry);
        }
        state.ssdTileCursor = (state.ssdTileCursor + 1) % ssdSlots.length;
      }

      for (let i = state.cachedSsdTiles.length - 1; i >= 0; i--) {
        if (now - state.cachedSsdTiles[i].timestamp > 3000) {
          state.cachedSsdTiles.splice(i, 1);
        } else {
          mergeMeshCandidates(ssdCandidates, state.cachedSsdTiles[i].candidates, maxFaces);
        }
      }
    } else {
      state.cachedSsdTiles.length = 0;
      const ssdIntervalMs = meshCandidates.length === 0 ? 380 : 900;
      const expireMs = ssdIntervalMs + 600;
      if (now - state.lastSsdMs >= ssdIntervalMs) {
        ranSsdThisFrame = true;
        state.lastSsdMs = now;
        const fresh = await detectSsdProfileFaces(
          sourceElement,
          width,
          height,
          true,
          maxFaces,
          null,
          maxFaces <= 10
        );
        if (fresh.length > 0) {
          state.cachedSsdFaces.length = 0;
          for (const c of fresh) {
            state.cachedSsdFaces.push({ ...c, timestamp: now });
          }
        } else {
          for (let i = state.cachedSsdFaces.length - 1; i >= 0; i--) {
            if (now - state.cachedSsdFaces[i].timestamp > expireMs) {
              state.cachedSsdFaces.splice(i, 1);
            }
          }
        }
      } else {
        for (let i = state.cachedSsdFaces.length - 1; i >= 0; i--) {
          if (now - state.cachedSsdFaces[i].timestamp > expireMs) {
            state.cachedSsdFaces.splice(i, 1);
          }
        }
      }
      ssdCandidates = state.cachedSsdFaces;
    }
  } else {
    state.cachedSsdFaces.length = 0;
    state.cachedSsdTiles.length = 0;
  }

  // Verify / upgrade uncovered BlazeFace proposals on images (even when SSD is unavailable)
  if (!isVideo && blazeCandidates.length > 0 && meshCandidates.length + ssdCandidates.length < maxFaces) {
    await ensureRunningMode("IMAGE");
    const keptBlaze = [];
    let upgradeChecks = 0;
    for (const cand of blazeCandidates) {
      if (meshCandidates.length + ssdCandidates.length + keptBlaze.length >= maxFaces) break;
      const covered =
        meshCandidates.some((m) =>
          isDuplicateFace(m.bbox, m.rEye, m.lEye, cand.bbox, cand.rEye, cand.lEye)
        ) ||
        ssdCandidates.some((s) =>
          isDuplicateFace(s.bbox, s.rEye, s.lEye, cand.bbox, cand.rEye, cand.lEye)
        );
      if (covered) continue;

      const upgraded = tryUpgradeSsdProfileWithMesh(sourceElement, width, height, cand);
      if (upgraded) {
        mergeMeshCandidates(meshCandidates, [upgraded], maxFaces);
      } else if ((cand.score || 0) >= th.blazeUnverifiedKeep) {
        keptBlaze.push(cand);
      }
      upgradeChecks++;
      if (upgradeChecks % 8 === 0) {
        await new Promise((r) => setTimeout(r, 0));
      }
    }
    blazeCandidates = keptBlaze;
  }

  // 1) Collect lightweight candidate stubs (NO per-frame getImageData or toDataURL yet)
  const rawFaces = [];

  for (let i = 0; i < meshCandidates.length; i++) {
    const cand = meshCandidates[i];
    const pose = estimateFacePose(
      "mesh-478",
      cand.landmarks,
      null,
      null,
      cand.bbox,
      width,
      height
    );
    const facePx = Math.round(
      Math.min(
        (cand.bbox.xMax - cand.bbox.xMin) * width,
        (cand.bbox.yMax - cand.bbox.yMin) * height
      )
    );
    rawFaces.push({
      source: "mesh-478",
      landmarks: cand.landmarks,
      landmarks68: null,
      blendshapes: cand.blendshapes,
      bbox: cand.bbox,
      rEye: cand.rEye,
      lEye: cand.lEye,
      pose,
      facePx,
      maskInfo: null,
      upperAppearance: null,
      fullAppearance: null,
      periocularDescriptor: null,
      boneRatios: null,
      aspectFixed: true,
      thumbDataUrl: null,
      deepDescriptor: null,
      emotion: null,
    });
  }

  for (const cand of ssdCandidates) {
    if (rawFaces.length >= maxFaces) break;
    const alreadyCovered = rawFaces.some((u) =>
      isDuplicateFace(u.bbox, u.rEye, u.lEye, cand.bbox, cand.rEye, cand.lEye)
    );
    if (alreadyCovered) continue;

    const pose = estimateFacePose(
      "ssd-profile",
      null,
      cand.landmarks68,
      null,
      cand.bbox,
      width,
      height
    );
    const facePx = Math.round(
      Math.min(
        (cand.bbox.xMax - cand.bbox.xMin) * width,
        (cand.bbox.yMax - cand.bbox.yMin) * height
      )
    );
    rawFaces.push({
      source: "ssd-profile",
      landmarks: null,
      landmarks68: cand.landmarks68,
      blendshapes: [],
      bbox: cand.bbox,
      rEye: cand.rEye,
      lEye: cand.lEye,
      pose,
      facePx,
      maskInfo: null,
      upperAppearance: null,
      fullAppearance: null,
      periocularDescriptor: null,
      boneRatios: null,
      aspectFixed: true,
      thumbDataUrl: null,
      deepDescriptor: null,
      emotion: null,
    });
  }

  for (const cand of blazeCandidates) {
    if (rawFaces.length >= maxFaces) break;
    if (isVideo && (cand.score || 0) < th.blazeUnverifiedKeep) continue;
    const { bbox, rEye, lEye, keypoints: kps } = cand;
    const alreadyCovered = rawFaces.some((u) =>
      isDuplicateFace(u.bbox, u.rEye, u.lEye, bbox, rEye, lEye)
    );
    if (alreadyCovered) continue;

    const pose = estimateFacePose("blazeface", null, null, kps, bbox, width, height);
    const facePx = Math.round(
      Math.min((bbox.xMax - bbox.xMin) * width, (bbox.yMax - bbox.yMin) * height)
    );
    rawFaces.push({
      source: "blazeface",
      landmarks: null,
      landmarks68: null,
      keypoints: kps,
      blendshapes: [],
      bbox,
      rEye,
      lEye,
      pose,
      facePx,
      maskInfo: null,
      upperAppearance: null,
      fullAppearance: null,
      periocularDescriptor: null,
      boneRatios: null,
      aspectFixed: true,
      thumbDataUrl: null,
      deepDescriptor: null,
      emotion: null,
    });
  }

  // Sort row-by-row top-to-bottom, visual left-to-right on screen
  const avgH =
    rawFaces.reduce((sum, f) => sum + (f.bbox.yMax - f.bbox.yMin), 0) /
    (rawFaces.length || 1);
  const rowBand = Math.max(0.04, avgH * 0.65);

  rawFaces.sort((a, b) => {
    const cyA = (a.bbox.yMin + a.bbox.yMax) / 2;
    const cyB = (b.bbox.yMin + b.bbox.yMax) / 2;
    const rowDiff = Math.round(cyA / rowBand) - Math.round(cyB / rowBand);
    if (rowDiff !== 0) return rowDiff;
    const cxA = (a.bbox.xMin + a.bbox.xMax) / 2;
    const cxB = (b.bbox.xMin + b.bbox.xMax) / 2;
    return isVideo ? cxB - cxA : cxA - cxB;
  });

  // 2) Predictive Multi-Cue Hungarian Tracking & Velocity-Adaptive Bbox Smoothing
  state.frameCounter++;
  const bboxIoU = (a, b) => {
    const ix0 = Math.max(a.xMin, b.xMin);
    const iy0 = Math.max(a.yMin, b.yMin);
    const ix1 = Math.min(a.xMax, b.xMax);
    const iy1 = Math.min(a.yMax, b.yMax);
    const iw = Math.max(0, ix1 - ix0);
    const ih = Math.max(0, iy1 - iy0);
    const inter = iw * ih;
    if (inter <= 0) return 0;
    const areaA = Math.max(1e-6, (a.xMax - a.xMin) * (a.yMax - a.yMin));
    const areaB = Math.max(1e-6, (b.xMax - b.xMin) * (b.yMax - b.yMin));
    return inter / (areaA + areaB - inter);
  };

  const usedTracks = new Set();
  const faceTracks = new Array(rawFaces.length);

  if (rawFaces.length > 0 && tracks.length > 0) {
    const affinityMatrix = rawFaces.map((face) => {
      const cx = (face.bbox.xMin + face.bbox.xMax) / 2;
      const cy = (face.bbox.yMin + face.bbox.yMax) / 2;
      const faceW = Math.max(1e-4, face.bbox.xMax - face.bbox.xMin);
      const faceH = Math.max(1e-4, face.bbox.yMax - face.bbox.yMin);
      const faceScale = Math.max(faceW, faceH);
      const faceArea = faceW * faceH;
      const maxRadius = Math.min(0.14, faceScale * 1.35);

      return tracks.map((tr) => {
        const dt = Math.min(0.35, Math.max(0, (now - tr.lastSeen) / 1000));
        const dxPred = (tr.vx || 0) * dt;
        const dyPred = (tr.vy || 0) * dt;
        const predCx = tr.cx + dxPred;
        const predCy = tr.cy + dyPred;
        const baseBox = tr.smoothBbox || {
          xMin: tr.cx - faceW * 0.5,
          yMin: tr.cy - faceH * 0.5,
          xMax: tr.cx + faceW * 0.5,
          yMax: tr.cy + faceH * 0.5,
        };
        const predBox = {
          xMin: baseBox.xMin + dxPred,
          yMin: baseBox.yMin + dyPred,
          xMax: baseBox.xMax + dxPred,
          yMax: baseBox.yMax + dyPred,
        };
        const dist = Math.hypot(cx - predCx, cy - predCy);
        const iou = bboxIoU(face.bbox, predBox);
        if (dist >= maxRadius && iou <= 0.12) return 0;

        const trArea = Math.max(
          1e-6,
          (predBox.xMax - predBox.xMin) * (predBox.yMax - predBox.yMin)
        );
        const areaRatio = Math.min(faceArea, trArea) / Math.max(faceArea, trArea);
        return iou * 45 + Math.exp(-dist / Math.max(0.03, faceScale)) * 35 + areaRatio * 20;
      });
    });

    const assignedCols = solveHungarianMax(affinityMatrix);
    for (let i = 0; i < rawFaces.length; i++) {
      const col = assignedCols[i];
      if (col >= 0 && affinityMatrix[i][col] > 0) {
        usedTracks.add(col);
        faceTracks[i] = tracks[col];
      }
    }
  }

  for (let i = 0; i < rawFaces.length; i++) {
    const face = rawFaces[i];
    const cx = (face.bbox.xMin + face.bbox.xMax) / 2;
    const cy = (face.bbox.yMin + face.bbox.yMax) / 2;
    let tr = faceTracks[i];

    if (!tr) {
      tr = {
        cx,
        cy,
        vx: 0,
        vy: 0,
        lastSeen: now,
        smoothBbox: { ...face.bbox },
        lastFaceSnapshot: null,
        cachedAppearance: null,
        cachedMaskInfo: null,
        cachedBoneRatios: null,
        cachedQuality: null,
        lastAppearanceMs: 0,
        deepDescriptor: null,
        deepQualitySum: 0,
        cnnEmotionScores: null,
        smoothedEmotionScores: null,
        smoothedMaskScore: 20,
        geomSeenCount: 0,
        baselineGeom: null,
        baselineCount: 0,
        personScoreEma: Object.create(null),
        lockedPerson: null,
        lockedScore: 0,
        lastDeepMs: 0,
        lastExprMs: 0,
        cachedUpgradeFacs: null,
        cachedUpgradeGeom: null,
        lastMeshUpgradeMs: 0,
      };
      tracks.push(tr);
      faceTracks[i] = tr;
    } else {
      const prevCx = tr.cx;
      const prevCy = tr.cy;
      const dtTrack = Math.max(0.016, Math.min(0.35, (now - tr.lastSeen) / 1000));
      const moveDist = Math.hypot(cx - prevCx, cy - prevCy);
      const instVx = Math.max(-1.5, Math.min(1.5, (cx - prevCx) / dtTrack));
      const instVy = Math.max(-1.5, Math.min(1.5, (cy - prevCy) / dtTrack));
      tr.vx = (tr.vx || 0) * 0.65 + instVx * 0.35;
      tr.vy = (tr.vy || 0) * 0.65 + instVy * 0.35;
      tr.cx = cx;
      tr.cy = cy;
      tr.lastSeen = now;

      if (tr.smoothBbox && moveDist < 0.08) {
        const alpha = Math.min(0.85, Math.max(0.22, 0.22 + moveDist * 14));
        tr.smoothBbox = {
          xMin: tr.smoothBbox.xMin * (1 - alpha) + face.bbox.xMin * alpha,
          yMin: tr.smoothBbox.yMin * (1 - alpha) + face.bbox.yMin * alpha,
          xMax: tr.smoothBbox.xMax * (1 - alpha) + face.bbox.xMax * alpha,
          yMax: tr.smoothBbox.yMax * (1 - alpha) + face.bbox.yMax * alpha,
        };
      } else {
        tr.smoothBbox = { ...face.bbox };
      }
      face.bbox = { ...tr.smoothBbox };
    }
    face.track = tr;
  }

  // 3) Cached Appearance, RootLBP, Quality, Mask Hysteresis & Bone Extraction (throttled per track on video)
  const appearanceIntervalMs = rawFaces.length <= 6 ? 260 : 550;
  let appearanceUpdates = 0;

  for (let i = 0; i < rawFaces.length; i++) {
    const face = rawFaces[i];
    const tr = faceTracks[i];
    const mustExtract =
      !isVideo ||
      !tr.cachedAppearance ||
      (appearanceUpdates < 6 && now - tr.lastAppearanceMs >= appearanceIntervalMs);

    if (mustExtract) {
      appearanceUpdates++;
      alignFaceToCanvas(
        sourceElement,
        face.rEye,
        face.lEye,
        width,
        height,
        face.bbox,
        face.pose?.yawDeg || 0
      );
      const alignedPixels = alignedCtx.getImageData(0, 0, 96, 96);
      const cvQuality = assessFaceCropQuality(alignedPixels, face.pose, face.facePx);
      const rawMaskInfo = detectMaskFromAlignedPixels(alignedPixels, face.pose, face.facePx);
      const { upperAppearance, fullAppearance } =
        extractAlignedAppearanceFeatures(alignedPixels);
      const periocularDescriptor = extractPeriocularDescriptor(alignedPixels);
      const lbpDescriptor = extractUniformLbpDescriptor(alignedPixels);
      const boneRatios = face.landmarks
        ? extractBoneProportions(face.landmarks, width, height)
        : null;

      tr.cachedAppearance = {
        upperAppearance,
        fullAppearance,
        periocularDescriptor,
        lbpDescriptor,
        _upperCentered: centerAppearanceChannels(upperAppearance, 7),
        _fullCentered: centerAppearanceChannels(fullAppearance, 7),
      };
      tr.cachedQuality = cvQuality;
      tr.cachedBoneRatios = boneRatios;
      tr.lastAppearanceMs = now;

      const rawScore = rawMaskInfo.maskScore ?? 20;
      tr.smoothedMaskScore =
        tr.cachedMaskInfo !== null ? tr.smoothedMaskScore * 0.65 + rawScore * 0.35 : rawScore;
      const isProfileMask = Math.abs(face.pose?.yawDeg || 0) >= 48;
      const enterThresh = isProfileMask ? 64 : 48;
      const exitThresh = isProfileMask ? 52 : 38;
      const prevMasked = Boolean(tr.cachedMaskInfo?.isMasked);
      const isMaskedSmooth = prevMasked
        ? tr.smoothedMaskScore > exitThresh
        : tr.smoothedMaskScore >= enterThresh;
      tr.cachedMaskInfo = {
        isMasked: isMaskedSmooth,
        maskScore: Math.round(tr.smoothedMaskScore),
        confidence: isMaskedSmooth
          ? Math.round(Math.max(60, tr.smoothedMaskScore))
          : Math.round(Math.max(60, 100 - tr.smoothedMaskScore)),
        statusText: isMaskedSmooth ? t("masked") : t("unmasked"),
      };
    }

    face.upperAppearance = tr.cachedAppearance.upperAppearance;
    face.fullAppearance = tr.cachedAppearance.fullAppearance;
    face.periocularDescriptor = tr.cachedAppearance.periocularDescriptor;
    face.lbpDescriptor = tr.cachedAppearance.lbpDescriptor;
    face._upperCentered = tr.cachedAppearance._upperCentered;
    face._fullCentered = tr.cachedAppearance._fullCentered;
    face.cvQuality = tr.cachedQuality;
    face.boneRatios = tr.cachedBoneRatios;
    face.maskInfo = { ...tr.cachedMaskInfo };
  }

  // 3b) Video round-robin zoomed 478-mesh upgrade for non-mesh crowd faces (SSD / BlazeFace)
  if (isVideo && forceImageMode && faceLandmarker && rawFaces.length > 0) {
    const missingCandidates = [];
    const refreshCandidates = [];
    const totalFaces = rawFaces.length;
    const startCursor = state.upgradeCursor % totalFaces;

    for (let step = 0; step < totalFaces; step++) {
      const idx = (startCursor + step) % totalFaces;
      const face = rawFaces[idx];
      const tr = faceTracks[idx];
      if (face.landmarks || face.coasted) continue;
      if (!tr.lastMeshUpgradeMs || now - tr.lastMeshUpgradeMs >= 1400) {
        if (!tr.cachedUpgradeFacs) {
          missingCandidates.push(idx);
        } else {
          refreshCandidates.push(idx);
        }
      }
    }

    const upgradeQueue = missingCandidates.concat(refreshCandidates).slice(0, 3);
    for (const idx of upgradeQueue) {
      const face = rawFaces[idx];
      const tr = faceTracks[idx];
      const upgraded = tryUpgradeSsdProfileWithMesh(sourceElement, width, height, face);
      tr.lastMeshUpgradeMs = now;
      if (upgraded) {
        face.landmarks = upgraded.landmarks;
        face.blendshapes = upgraded.blendshapes;
        const effMasked = Boolean(face.maskInfo.isMasked && maskModeCheckbox.checked);
        const upgFacs = computeFacsEmotionScores(
          upgraded.blendshapes,
          effMasked,
          face.facePx
        );
        const upgGeomAU = extractGeometricActionUnits(upgraded.landmarks, width, height);
        if (upgGeomAU) {
          updateTrackGeometricBaseline(tr, upgGeomAU, upgFacs);
        }
        const upgGeom = upgGeomAU
          ? computeGeometricEmotionScores(upgGeomAU, tr.baselineGeom, effMasked)
          : null;
        tr.cachedUpgradeFacs = upgFacs;
        tr.cachedUpgradeGeom = upgGeom;
      }
    }
    state.upgradeCursor = (startCursor + Math.max(1, upgradeQueue.length)) % totalFaces;
  }

  // 4) Independent Time-Budgeted Deep ResNet Identity + EmotionCNN Inference
  const minThreshold = parseInt(thresholdSlider.value, 10) || 55;
  const deepJobs = [];
  const exprJobs = [];

  for (let i = 0; i < rawFaces.length; i++) {
    const face = rawFaces[i];
    const tr = faceTracks[i];
    const isLockedStrong = Boolean(tr.lockedPerson && tr.lockedScore >= minThreshold + 8);
    const deepIntervalMs = isLockedStrong ? (rawFaces.length > 10 ? 1400 : 950) : 380;

    if (
      deepNetReady &&
      capturedSamples.length > 0 &&
      (!isVideo || !tr.deepDescriptor || now - tr.lastDeepMs >= deepIntervalMs)
    ) {
      const missingInitialDeep = !tr.deepDescriptor;
      if (!(isVideo && ranSsdThisFrame && !missingInitialDeep)) {
        deepJobs.push({
          idx: i,
          priority: missingInitialDeep ? -1000000 : tr.lastDeepMs || 0,
        });
      }
    }

    const hasMeshEmotion = Boolean(
      face.landmarks ||
        face.blendshapes?.length ||
        (tr.cachedUpgradeFacs && now - tr.lastMeshUpgradeMs <= 2200)
    );
    const exprIntervalMs =
      rawFaces.length <= 8 ? 300 : rawFaces.length <= 25 ? 600 : 1000;
    const allowExprForFace =
      (!face.maskInfo.isMasked && Math.abs(face.pose?.yawDeg || 0) < 75) ||
      !hasMeshEmotion;

    if (
      expressionNetReady &&
      allowExprForFace &&
      (!isVideo || !tr.cnnEmotionScores || now - tr.lastExprMs >= exprIntervalMs)
    ) {
      let priority = tr.lastExprMs || 0;
      if (!tr.cnnEmotionScores && !hasMeshEmotion) {
        priority = -3000000;
      } else if (!tr.cnnEmotionScores) {
        priority = -2000000;
      }
      exprJobs.push({ idx: i, priority });
    }
  }

  if (isVideo) {
    const deepBudget = ranSsdThisFrame ? 1 : MAX_NEURAL_PER_VIDEO_FRAME;
    if (deepJobs.length > deepBudget) {
      deepJobs.sort((a, b) => a.priority - b.priority);
      deepJobs.length = deepBudget;
    }

    const exprBudget = exprJobs.some((j) => j.priority <= -2000000)
      ? 12
      : MAX_EXPR_PER_VIDEO_FRAME;
    if (exprJobs.length > exprBudget) {
      exprJobs.sort((a, b) => a.priority - b.priority);
      exprJobs.length = exprBudget;
    }
  }

  // 4a) Run Deep ResNet-34 Identity Embeddings on 150x150 aligned crops
  for (let j = 0; j < deepJobs.length; j++) {
    const job = deepJobs[j];
    const face = rawFaces[job.idx];
    const tr = faceTracks[job.idx];

    try {
      if (tr.deepDescriptor && tr.deepQualitySum >= 1.4 && face.cvQuality?.isBlurry) {
        tr.lastDeepMs = now;
        continue;
      }

      alignFaceToCanvas(
        sourceElement,
        face.rEye,
        face.lEye,
        width,
        height,
        face.bbox,
        face.pose?.yawDeg || 0
      );

      if (
        (face.facePx > 0 && face.facePx < 85) ||
        face.cvQuality?.isPoorLighting ||
        face.cvQuality?.isBlurry
      ) {
        normalizeFacePhotometry(deepCropCtx, 150, 150, face.cvQuality);
      }

      const desc = await faceApi.computeFaceDescriptor(deepCropCanvas);
      if (desc) {
        const arr = Array.from(desc);
        const yawRad = (Math.abs(face.pose?.yawDeg || 0) * Math.PI) / 180;
        let blinkFactor = 1.0;
        if (face.blendshapes && face.blendshapes.length) {
          let blinkSum = 0;
          for (let bi = 0; bi < face.blendshapes.length; bi++) {
            const nm = face.blendshapes[bi].categoryName;
            if (nm === "eyeBlinkLeft" || nm === "eyeBlinkRight") {
              blinkSum += face.blendshapes[bi].score;
            }
          }
          if (blinkSum * 0.5 > 0.55) blinkFactor = 0.55;
        }
        const cropQ =
          face.cvQuality?.quality ??
          Math.max(0.25, Math.min(1.0, (face.facePx || 80) / 90));
        const q = cropQ * Math.max(0.35, Math.cos(yawRad)) * blinkFactor;

        if (tr.deepDescriptor) {
          const unitDist = euclideanDistance(
            l2Normalize(tr.deepDescriptor),
            l2Normalize(arr)
          );
          if (unitDist !== null && unitDist > 0.58) {
            tr.deepDescriptor = arr;
            tr.deepQualitySum = q;
            tr.personScoreEma = Object.create(null);
            tr.lockedPerson = null;
            tr.lockedScore = 0;
          } else {
            const prevW = Math.min(4.0, tr.deepQualitySum || 1.0);
            tr.deepDescriptor = averageFeatureVectors(
              [tr.deepDescriptor, arr],
              true,
              [prevW, q]
            );
            tr.deepQualitySum = Math.min(5.0, prevW + q);
          }
        } else {
          tr.deepDescriptor = arr;
          tr.deepQualitySum = q;
        }
        tr.lastDeepMs = now;
      }
    } catch (err) {
      console.warn("Deep ResNet inference error:", err);
    }

    if (!isVideo && deepJobs.length > 12 && j > 0 && j % 12 === 0) {
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  // 4b) Run EmotionCNN on dedicated 128x128 unclipped crops (+ Horizontal-Flip TTA on images)
  for (let j = 0; j < exprJobs.length; j++) {
    const job = exprJobs[j];
    const face = rawFaces[job.idx];
    const tr = faceTracks[job.idx];

    try {
      extractExpressionCrop(
        sourceElement,
        face.bbox,
        face.rEye,
        face.lEye,
        width,
        height,
        face.pose?.yawDeg || 0
      );

      if (face.cvQuality?.isPoorLighting) {
        normalizeFacePhotometry(exprCropCtx, 128, 128, face.cvQuality);
      }

      const expr = await faceApi.nets.faceExpressionNet.predictExpressions(exprCropCanvas);
      if (expr && typeof expr.happy === "number") {
        let scores = {
          neutral: expr.neutral || 0,
          happy: expr.happy || 0,
          sad: expr.sad || 0,
          angry: expr.angry || 0,
          fearful: expr.fearful || 0,
          disgusted: expr.disgusted || 0,
          surprised: expr.surprised || 0,
        };

        if (!isVideo) {
          const exprFlip = await faceApi.nets.faceExpressionNet.predictExpressions(
            getFlippedExprCropCanvas()
          );
          if (exprFlip && typeof exprFlip.happy === "number") {
            for (const k of EMOTION_KEYS) {
              scores[k] = (scores[k] + (exprFlip[k] || 0)) * 0.5;
            }
          }
        }

        tr.cnnEmotionScores = scores;
        tr.lastExprMs = now;
      }
    } catch (err) {
      console.warn("ExpressionCNN inference error:", err);
    }

    if (!isVideo && exprJobs.length > 10 && j > 0 && j % 10 === 9) {
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  // 5) Instant FACS + 3D Geometric AU + Online Baseline + Scale-Aware Hybrid Emotion Fusion
  for (let i = 0; i < rawFaces.length; i++) {
    const face = rawFaces[i];
    const tr = faceTracks[i];
    face.deepDescriptor = tr.deepDescriptor;

    const effectiveMasked = Boolean(face.maskInfo.isMasked && maskModeCheckbox.checked);
    let facsScores = null;
    let geomScores = null;

    if (face.landmarks || face.blendshapes?.length) {
      facsScores = computeFacsEmotionScores(
        face.blendshapes,
        effectiveMasked,
        face.facePx
      );
      const geomAU = face.landmarks
        ? extractGeometricActionUnits(face.landmarks, width, height)
        : null;
      if (isVideo && geomAU) {
        updateTrackGeometricBaseline(tr, geomAU, facsScores);
      }
      geomScores = geomAU
        ? computeGeometricEmotionScores(
            geomAU,
            isVideo ? tr.baselineGeom : null,
            effectiveMasked
          )
        : null;
      if (isVideo && (facsScores || geomScores)) {
        tr.cachedUpgradeFacs = facsScores;
        tr.cachedUpgradeGeom = geomScores;
        tr.lastMeshUpgradeMs = now;
      }
    } else if (isVideo && tr.cachedUpgradeFacs && now - tr.lastMeshUpgradeMs <= 2200) {
      facsScores = tr.cachedUpgradeFacs;
      geomScores = tr.cachedUpgradeGeom;
    }

    face.emotion = fuseAndBuildEmotion(
      facsScores,
      tr.cnnEmotionScores,
      tr.smoothedEmotionScores,
      effectiveMasked,
      isVideo,
      geomScores,
      face.facePx
    );
    tr.smoothedEmotionScores = face.emotion.smoothedRaw;
  }

  // Coast briefly (up to 350ms) with velocity projection for active tracks missed in a single frame
  if (isVideo) {
    for (let t = 0; t < tracks.length; t++) {
      if (usedTracks.has(t)) continue;
      const tr = tracks[t];
      if (now - tr.lastSeen < 350 && tr.lastFaceSnapshot && rawFaces.length < maxFaces) {
        const snap = tr.lastFaceSnapshot;
        const coastDt = Math.min(0.35, Math.max(0, (now - tr.lastSeen) / 1000));
        const shiftX = (tr.vx || 0) * coastDt * 0.5;
        const shiftY = (tr.vy || 0) * coastDt * 0.5;
        const coastedBox = {
          xMin: Math.max(0, Math.min(1, snap.bbox.xMin + shiftX)),
          yMin: Math.max(0, Math.min(1, snap.bbox.yMin + shiftY)),
          xMax: Math.max(0, Math.min(1, snap.bbox.xMax + shiftX)),
          yMax: Math.max(0, Math.min(1, snap.bbox.yMax + shiftY)),
        };
        const overlapsLive = rawFaces.some((live) =>
          isDuplicateFace(live.bbox, live.rEye, live.lEye, coastedBox, snap.rEye, snap.lEye)
        );
        if (!overlapsLive) {
          rawFaces.push({
            ...snap,
            bbox: coastedBox,
            landmarks: null,
            landmarks68: null,
            keypoints: null,
            coasted: true,
            track: tr,
          });
        }
      }
    }
  }

  // Prune stale tracks older than 1.5s
  for (let i = tracks.length - 1; i >= 0; i--) {
    if (now - tracks[i].lastSeen > 1500) {
      tracks.splice(i, 1);
    }
  }

  // 6) Run Multi-Person Identity Assignment across all detected faces
  assignIdentitiesToAllFaces(rawFaces, isVideo);

  // Save latest live snapshot per track for short dropout coasting
  for (let i = 0; i < rawFaces.length; i++) {
    const face = rawFaces[i];
    if (!face.coasted && face.track) {
      face.track.lastFaceSnapshot = { ...face };
    }
  }

  return rawFaces;
}

// ============================================================================
// 7. MULTI-CAMERA MANAGER, ROUND-ROBIN SCHEDULER & IMAGE UPLOAD
// ============================================================================

function isLikelyExternalCameraLabel(label) {
  if (!label) return false;
  return /usb|external|rear|back|environment|logitech|hdmi|capture|elgato|obs|virtual|droidcam|iriun|epoccam|camo|ndi|c920|c922|brio/i.test(
    label
  );
}

function getSlotMediaElement(slot) {
  return slot ? slot.videoEl || slot.imgEl || null : null;
}

function getSlotDimensions(slot) {
  const el = getSlotMediaElement(slot);
  if (!el) return { width: 0, height: 0 };
  return {
    width: el.videoWidth || el.naturalWidth || 0,
    height: el.videoHeight || el.naturalHeight || 0,
  };
}

function getActiveCameraSlot() {
  if (!activeCameras.length) return null;
  return activeCameras.find((c) => c.id === activeCameraId) || activeCameras[0];
}

function getActiveTargetContext() {
  const cam = getActiveCameraSlot();
  const camEl = getSlotMediaElement(cam);
  const { width: camW, height: camH } = getSlotDimensions(cam);
  if (cam && camEl && camW > 0 && camH > 0) {
    return {
      sourceElement: camEl,
      width: camW,
      height: camH,
      detections: cam.detections,
      isVideo: true,
      label: cam.label,
    };
  }
  if (!uploadedImage.hidden && uploadedImage.naturalWidth > 0) {
    return {
      sourceElement: uploadedImage,
      width: uploadedImage.naturalWidth,
      height: uploadedImage.naturalHeight,
      detections: imageDetections,
      isVideo: false,
      label: t("imageLabel"),
    };
  }
  return null;
}

async function refreshCameraDevices() {
  if (!navigator.mediaDevices?.enumerateDevices || !cameraSelect) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    availableVideoDevices = devices.filter((d) => d.kind === "videoinput");
    const prevVal = cameraSelect.value;

    cameraSelect.innerHTML = "";
    if (availableVideoDevices.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = t("cameraNotDetected");
      cameraSelect.appendChild(opt);
    } else {
      availableVideoDevices.forEach((dev, idx) => {
        const opt = document.createElement("option");
        opt.value = dev.deviceId;
        opt.textContent = dev.label || t("cameraNumbered", { n: idx + 1 });
        cameraSelect.appendChild(opt);
      });
      if (prevVal && availableVideoDevices.some((d) => d.deviceId === prevVal)) {
        cameraSelect.value = prevVal;
      }
    }
  } catch (err) {
    console.warn("Could not enumerate cameras:", err);
  }
}

if (navigator.mediaDevices?.addEventListener) {
  navigator.mediaDevices.addEventListener("devicechange", refreshCameraDevices);
}

if (refreshCamerasBtn) {
  refreshCamerasBtn.addEventListener("click", refreshCameraDevices);
}

function updateCameraGridLayout() {
  const count = activeCameras.length;
  if (activeCamerasCountEl) activeCamerasCountEl.textContent = count;

  if (count === 0) {
    if (cameraGrid) {
      cameraGrid.hidden = true;
      cameraGrid.className = "camera-grid";
    }
    webcamBtn.textContent = t("btnStartCamera");
    if (uploadedImage.hidden) {
      placeholder.hidden = false;
      canvasElement.hidden = true;
    }
    return;
  }

  uploadedImage.hidden = true;
  canvasElement.hidden = true;
  placeholder.hidden = true;
  if (cameraGrid) {
    cameraGrid.hidden = false;
    cameraGrid.className = `camera-grid count-${Math.min(4, count)}`;
  }
  webcamBtn.textContent = count > 1 ? t("btnStopAllCameras") : t("btnStopCamera");
  if (addCameraBtn) addCameraBtn.disabled = count >= MAX_CAMERAS || !faceLandmarker;
  if (externalCamConnectBtn) externalCamConnectBtn.disabled = count >= MAX_CAMERAS || !faceLandmarker;

  activeCameras.forEach((cam) => {
    cam.tileEl.classList.toggle("active", cam.id === activeCameraId);
    cam.tileEl.classList.toggle("mirrored", cam.mirrored);
  });
}

function setActiveCamera(slotId) {
  const target = activeCameras.find((c) => c.id === slotId);
  if (!target) return;
  activeCameraId = slotId;
  currentDetections = target.detections;
  updateCameraGridLayout();
  updateTelemetryUI(target.detections, true);
}

function removeCameraSlot(slotId) {
  const idx = activeCameras.findIndex((c) => c.id === slotId);
  if (idx < 0) return;
  const cam = activeCameras[idx];
  if (typeof cam.cleanup === "function") {
    cam.cleanup();
  }
  if (cam.stream) {
    cam.stream.getTracks().forEach((t) => t.stop());
  }
  if (cam.tileEl && cam.tileEl.parentNode) {
    cam.tileEl.parentNode.removeChild(cam.tileEl);
  }
  activeCameras.splice(idx, 1);

  if (activeCameras.length === 0) {
    activeCameraId = null;
    schedulerRunning = false;
    currentDetections = [];
    faceCountEl.textContent = "0";
    fpsCounterEl.textContent = "0";
    captureBtn.disabled = true;
    burstBtn.disabled = true;
    if (addCameraBtn) addCameraBtn.disabled = !faceLandmarker;
    if (externalCamConnectBtn) externalCamConnectBtn.disabled = !faceLandmarker;
    updateTelemetryUI([], true);
  } else {
    if (activeCameraId === slotId) {
      activeCameraId = activeCameras[0].id;
    }
    const activeCam = getActiveCameraSlot();
    currentDetections = activeCam ? activeCam.detections : [];
    updateTelemetryUI(currentDetections, true);
  }
  updateCameraGridLayout();
}

function stopAllCameras() {
  while (activeCameras.length > 0) {
    removeCameraSlot(activeCameras[0].id);
  }
}

async function createCameraSlot(deviceId, preferredLabel = "") {
  if (!faceLandmarker || activeCameras.length >= MAX_CAMERAS) return null;

  const isPrimary = activeCameras.length === 0;
  const videoConstraints = {
    width: { ideal: isPrimary ? 1920 : 1280 },
    height: { ideal: isPrimary ? 1080 : 720 },
  };
  if (deviceId) {
    videoConstraints.deviceId = { exact: deviceId };
  } else {
    videoConstraints.facingMode = "user";
  }

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints });
  } catch (err) {
    // Retry with relaxed constraints if exact resolution failed
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: deviceId ? { deviceId: { exact: deviceId } } : true,
      });
    } catch (err2) {
      alert(t("camAccessError", { error: err2.message }));
      return null;
    }
  }

  // Refresh device list now that permission has been granted (populates hardware names)
  await refreshCameraDevices();

  const track = stream.getVideoTracks()[0];
  const resolvedDeviceId = track?.getSettings?.().deviceId || deviceId || "";
  const slotId = `cam_${nextCameraSlotSeq++}`;
  const label =
    preferredLabel ||
    track?.label ||
    t("cameraNumbered", { n: activeCameras.length + 1 });
  const defaultMirrored = !isLikelyExternalCameraLabel(label);

  const tileEl = document.createElement("div");
  tileEl.className = `camera-tile${defaultMirrored ? " mirrored" : ""}`;
  tileEl.dataset.camId = slotId;

  const videoEl = document.createElement("video");
  videoEl.autoplay = true;
  videoEl.playsInline = true;
  videoEl.muted = true;
  videoEl.srcObject = stream;

  const tileCanvasEl = document.createElement("canvas");
  const tileCtx2d = tileCanvasEl.getContext("2d");
  const tileDrawingUtils = new DrawingUtils(tileCtx2d);

  const barEl = document.createElement("div");
  barEl.className = "camera-tile-bar";

  const labelEl = document.createElement("span");
  labelEl.className = "camera-tile-label";
  labelEl.textContent = label;

  const actionsEl = document.createElement("div");
  actionsEl.className = "camera-tile-actions";

  const statusSpan = document.createElement("span");
  statusSpan.dataset.state = "zero";
  statusSpan.textContent = t("camTileZeroFaces");

  const mirrorBtn = document.createElement("button");
  mirrorBtn.type = "button";
  mirrorBtn.className = "camera-tile-btn";
  mirrorBtn.title = t("camTileMirrorTitle");
  mirrorBtn.textContent = "⇄";

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "camera-tile-btn close";
  closeBtn.title = t("camTileCloseTitle");
  closeBtn.textContent = "×";

  actionsEl.append(statusSpan, mirrorBtn, closeBtn);
  barEl.append(labelEl, actionsEl);
  tileEl.append(videoEl, tileCanvasEl, barEl);
  cameraGrid.appendChild(tileEl);

  const slot = {
    id: slotId,
    deviceId: resolvedDeviceId,
    label,
    stream,
    isExternal: isLikelyExternalCameraLabel(label),
    isImageStream: false,
    streamKind: "usb-webcam",
    tileEl,
    videoEl,
    imgEl: null,
    canvasEl: tileCanvasEl,
    ctx: tileCtx2d,
    drawingUtils: tileDrawingUtils,
    statusSpan,
    mirrorBtn,
    closeBtn,
    mirrored: defaultMirrored,
    isProcessing: false,
    lastVideoTime: -1,
    lastImageProcessMs: 0,
    snapshotSeq: 0,
    lastProcessedSnapshotSeq: -1,
    lastFrameMs: performance.now(),
    fps: 0,
    detections: [],
    cleanup: null,
    ...createEmptyPipelineSlot(),
  };

  mirrorBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    slot.mirrored = !slot.mirrored;
    updateCameraGridLayout();
  });

  closeBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    removeCameraSlot(slotId);
  });

  tileEl.addEventListener("click", () => {
    setActiveCamera(slotId);
  });

  tileCanvasEl.addEventListener("click", (e) => {
    e.stopPropagation();
    if (activeCameraId !== slotId) {
      setActiveCamera(slotId);
    }
    handleCanvasFaceClick(e, tileCanvasEl, slot.detections, slot.mirrored, true);
  });

  activeCameras.push(slot);
  activeCameraId = slotId;
  updateCameraGridLayout();

  try {
    await videoEl.play();
  } catch {
    // Autoplay attribute handles playback once loaded
  }

  if (!schedulerRunning) {
    schedulerRunning = true;
    window.requestAnimationFrame(runCameraSchedulerLoop);
  }
  return slot;
}

/**
 * Connects an external IP / network / smartphone camera via `/api/cam-proxy`
 * supporting MJPEG streams, JPEG snapshot polling, and HTTP video streams.
 */
async function createExternalCameraSlot(rawUrl, preferredLabel = "", mode = "auto") {
  if (!faceLandmarker || activeCameras.length >= MAX_CAMERAS) return null;
  const trimmed = String(rawUrl || "").trim();
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    alert(t("extCamInvalidUrl"));
    return null;
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    alert(t("extCamInvalidProtocol"));
    return null;
  }

  let resolvedMode = mode;
  if (!resolvedMode || resolvedMode === "auto") {
    const low = `${parsed.pathname}${parsed.search}`.toLowerCase();
    if (/\.(mp4|webm|ogg)(\?|$)/i.test(low)) {
      resolvedMode = "video";
    } else if (
      /\.(jpe?g|png|webp)(\?|$)/i.test(low) ||
      /(shot\.jpg|snapshot|capture|still)/i.test(low)
    ) {
      resolvedMode = "snapshot";
    } else {
      resolvedMode = "mjpeg";
    }
  }

  try {
    localStorage.setItem("emotiongraph_last_ext_cam_url", trimmed);
  } catch {
    // Ignore storage quota errors
  }

  const slotId = `cam_${nextCameraSlotSeq++}`;
  const label =
    String(preferredLabel || "").trim() ||
    t("extCamDefaultLabel", { host: parsed.hostname });
  const proxyUrl = `/api/cam-proxy?url=${encodeURIComponent(trimmed)}`;

  const tileEl = document.createElement("div");
  tileEl.className = "camera-tile";
  tileEl.dataset.camId = slotId;

  const tileCanvasEl = document.createElement("canvas");
  const tileCtx2d = tileCanvasEl.getContext("2d");
  const tileDrawingUtils = new DrawingUtils(tileCtx2d);

  const barEl = document.createElement("div");
  barEl.className = "camera-tile-bar";

  const labelEl = document.createElement("span");
  labelEl.className = "camera-tile-label";
  labelEl.textContent = `IP: ${label}`;

  const actionsEl = document.createElement("div");
  actionsEl.className = "camera-tile-actions";

  const statusSpan = document.createElement("span");
  statusSpan.dataset.state = "connecting";
  statusSpan.textContent = t("camTileConnecting");

  const mirrorBtn = document.createElement("button");
  mirrorBtn.type = "button";
  mirrorBtn.className = "camera-tile-btn";
  mirrorBtn.title = t("camTileMirrorTitle");
  mirrorBtn.textContent = "⇄";

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "camera-tile-btn close";
  closeBtn.title = t("camTileCloseTitle");
  closeBtn.textContent = "×";

  actionsEl.append(statusSpan, mirrorBtn, closeBtn);
  barEl.append(labelEl, actionsEl);

  let videoEl = null;
  let imgEl = null;
  let snapshotTimer = null;
  let disposed = false;

  const slot = {
    id: slotId,
    deviceId: `ext:${trimmed}`,
    label,
    stream: null,
    isExternal: true,
    isImageStream: resolvedMode !== "video",
    streamKind: resolvedMode,
    tileEl,
    videoEl: null,
    imgEl: null,
    canvasEl: tileCanvasEl,
    ctx: tileCtx2d,
    drawingUtils: tileDrawingUtils,
    statusSpan,
    mirrorBtn,
    closeBtn,
    mirrored: false,
    isProcessing: false,
    lastVideoTime: -1,
    lastImageProcessMs: 0,
    snapshotSeq: 0,
    lastProcessedSnapshotSeq: -1,
    lastFrameMs: performance.now(),
    fps: 0,
    detections: [],
    cleanup: () => {
      disposed = true;
      if (snapshotTimer) {
        clearTimeout(snapshotTimer);
        snapshotTimer = null;
      }
      if (imgEl) {
        imgEl.onload = null;
        imgEl.onerror = null;
        imgEl.src = "";
      }
      if (videoEl) {
        videoEl.pause();
        videoEl.removeAttribute("src");
        videoEl.load();
      }
    },
    ...createEmptyPipelineSlot(),
  };

  if (resolvedMode === "video") {
    videoEl = document.createElement("video");
    videoEl.crossOrigin = "anonymous";
    videoEl.autoplay = true;
    videoEl.playsInline = true;
    videoEl.muted = true;
    videoEl.loop = true;
    videoEl.src = proxyUrl;
    videoEl.onerror = () => {
      statusSpan.dataset.state = "error";
      statusSpan.textContent = t("camTileError");
    };
    slot.videoEl = videoEl;
    tileEl.append(videoEl, tileCanvasEl, barEl);
  } else {
    imgEl = document.createElement("img");
    imgEl.crossOrigin = "anonymous";
    imgEl.alt = label;
    slot.imgEl = imgEl;
    tileEl.append(imgEl, tileCanvasEl, barEl);

    if (resolvedMode === "snapshot") {
      const fetchNextSnapshot = () => {
        if (disposed) return;
        const loader = new Image();
        loader.crossOrigin = "anonymous";
        loader.onload = () => {
          if (disposed) return;
          imgEl.src = loader.src;
          slot.snapshotSeq++;
          snapshotTimer = setTimeout(fetchNextSnapshot, 95);
        };
        loader.onerror = () => {
          if (disposed) return;
          statusSpan.dataset.state = "error";
          statusSpan.textContent = t("camTileError");
          snapshotTimer = setTimeout(fetchNextSnapshot, 650);
        };
        const sep = proxyUrl.includes("?") ? "&" : "?";
        loader.src = `${proxyUrl}${sep}_ts=${Date.now()}`;
      };
      fetchNextSnapshot();
    } else {
      imgEl.onload = () => {
        if (!disposed && statusSpan.dataset.state === "connecting") {
          statusSpan.dataset.state = "streaming";
          statusSpan.textContent = t("camTileStreaming");
        }
      };
      imgEl.onerror = () => {
        if (!disposed) {
          statusSpan.dataset.state = "error";
          statusSpan.textContent = t("camTileError");
        }
      };
      imgEl.src = proxyUrl;
    }
  }

  cameraGrid.appendChild(tileEl);

  mirrorBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    slot.mirrored = !slot.mirrored;
    updateCameraGridLayout();
  });

  closeBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    removeCameraSlot(slotId);
  });

  tileEl.addEventListener("click", () => {
    setActiveCamera(slotId);
  });

  tileCanvasEl.addEventListener("click", (e) => {
    e.stopPropagation();
    if (activeCameraId !== slotId) {
      setActiveCamera(slotId);
    }
    handleCanvasFaceClick(e, tileCanvasEl, slot.detections, slot.mirrored, true);
  });

  activeCameras.push(slot);
  activeCameraId = slotId;
  updateCameraGridLayout();

  if (videoEl) {
    try {
      await videoEl.play();
    } catch {
      // Autoplay handles start when metadata arrives
    }
  }

  if (!schedulerRunning) {
    schedulerRunning = true;
    window.requestAnimationFrame(runCameraSchedulerLoop);
  }
  return slot;
}

async function runCameraSchedulerLoop() {
  if (!schedulerRunning || activeCameras.length === 0) {
    schedulerRunning = false;
    return;
  }

  const nowLoop = performance.now();
  const total = activeCameras.length;
  let picked = null;
  for (let step = 0; step < total; step++) {
    const idx = (schedulerCamCursor + step) % total;
    const cam = activeCameras[idx];
    if (!cam || cam.isProcessing) continue;

    let ready = false;
    if (cam.videoEl) {
      ready =
        cam.videoEl.videoWidth > 0 &&
        cam.videoEl.videoHeight > 0 &&
        cam.lastVideoTime !== cam.videoEl.currentTime;
    } else if (cam.imgEl) {
      const hasDims = cam.imgEl.naturalWidth > 0 && cam.imgEl.naturalHeight > 0;
      if (hasDims) {
        if (cam.streamKind === "snapshot") {
          ready = cam.snapshotSeq !== cam.lastProcessedSnapshotSeq;
        } else {
          ready = nowLoop - cam.lastImageProcessMs >= 85;
        }
      }
    }

    if (ready) {
      picked = cam;
      schedulerCamCursor = (idx + 1) % total;
      break;
    }
  }

  if (picked) {
    picked.isProcessing = true;
    const mediaEl = getSlotMediaElement(picked);
    const { width: srcW, height: srcH } = getSlotDimensions(picked);

    if (picked.videoEl) {
      picked.lastVideoTime = picked.videoEl.currentTime;
    } else {
      picked.lastImageProcessMs = nowLoop;
      picked.lastProcessedSnapshotSeq = picked.snapshotSeq;
    }

    if (picked.canvasEl.width !== srcW) {
      picked.canvasEl.width = srcW;
    }
    if (picked.canvasEl.height !== srcH) {
      picked.canvasEl.height = srcH;
    }

    const nowMs = performance.now();
    const delta = nowMs - picked.lastFrameMs;
    if (delta > 0) {
      picked.fps = Math.round(1000 / delta);
    }
    picked.lastFrameMs = nowMs;

    try {
      picked.detections = await runHybridDetection(mediaEl, true, nowMs, picked);
      const isActiveCam = picked.id === activeCameraId;
      if (isActiveCam) {
        currentDetections = picked.detections;
      }

      renderDetectionsToCanvas(
        picked.detections,
        picked.canvasEl,
        picked.ctx,
        picked.drawingUtils,
        picked.mirrored,
        isActiveCam
      );

      picked.statusSpan.dataset.state = "faces";
      picked.statusSpan.textContent = t("camTileFacesFps", {
        count: picked.detections.length,
        fps: picked.fps,
      });

      const totalFaces = activeCameras.reduce((acc, c) => acc + c.detections.length, 0);
      faceCountEl.textContent =
        activeCameras.length > 1
          ? t("faceCountSelected", {
              total: totalFaces,
              active: getActiveCameraSlot()?.detections.length || 0,
            })
          : String(totalFaces);

      const avgFps =
        activeCameras.reduce((acc, c) => acc + (c.fps || 0), 0) / activeCameras.length;
      fpsCounterEl.textContent = String(Math.round(avgFps));
    } finally {
      picked.isProcessing = false;
    }
  }

  if (schedulerRunning && activeCameras.length > 0) {
    window.requestAnimationFrame(runCameraSchedulerLoop);
  }
}

webcamBtn.addEventListener("click", async () => {
  if (!faceLandmarker) return;
  if (activeCameras.length > 0) {
    stopAllCameras();
    return;
  }
  const chosenDeviceId = cameraSelect?.value || "";
  const chosenLabel =
    cameraSelect?.selectedOptions?.[0]?.textContent || t("cameraNumbered", { n: 1 });
  await createCameraSlot(chosenDeviceId, chosenLabel);
});

if (addCameraBtn) {
  addCameraBtn.addEventListener("click", async () => {
    if (!faceLandmarker || activeCameras.length >= MAX_CAMERAS) return;
    await refreshCameraDevices();

    const activeIds = new Set(activeCameras.map((c) => c.deviceId).filter(Boolean));
    const selectedId = cameraSelect?.value || "";

    let targetDevice = null;
    if (selectedId && !activeIds.has(selectedId)) {
      targetDevice = availableVideoDevices.find((d) => d.deviceId === selectedId) || {
        deviceId: selectedId,
        label: cameraSelect?.selectedOptions?.[0]?.textContent || "",
      };
    } else {
      targetDevice = availableVideoDevices.find((d) => !activeIds.has(d.deviceId)) || null;
    }

    if (!targetDevice && activeCameras.length > 0) {
      setStatusBadge("statusNoExtraCamera");
      setTimeout(() => {
        if (currentStatusState.key === "statusNoExtraCamera" && faceLandmarker) {
          setStatusBadge(getCurrentReadyStatusKey(), "badge ready");
        }
      }, 2400);
      return;
    }

    await createCameraSlot(
      targetDevice ? targetDevice.deviceId : "",
      targetDevice ? targetDevice.label : ""
    );
  });
}

if (externalCamToggleBtn && externalCamPanel) {
  externalCamToggleBtn.addEventListener("click", () => {
    externalCamPanel.hidden = !externalCamPanel.hidden;
    if (!externalCamPanel.hidden && externalCamUrlInput) {
      externalCamUrlInput.focus();
    }
  });
}

async function handleConnectExternalCamera() {
  if (!externalCamUrlInput) return;
  const url = externalCamUrlInput.value.trim();
  if (!url) {
    externalCamUrlInput.focus();
    return;
  }
  const label = externalCamNameInput ? externalCamNameInput.value.trim() : "";
  const mode = externalCamTypeSelect ? externalCamTypeSelect.value : "auto";
  const slot = await createExternalCameraSlot(url, label, mode);
  if (slot && externalCamPanel) {
    externalCamPanel.hidden = true;
  }
}

if (externalCamConnectBtn) {
  externalCamConnectBtn.addEventListener("click", handleConnectExternalCamera);
}

[externalCamUrlInput, externalCamNameInput].forEach((el) => {
  if (!el) return;
  el.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      handleConnectExternalCamera();
    }
  });
});

imageUpload.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file || !faceLandmarker) return;

  if (activeCameras.length > 0) {
    stopAllCameras();
  }

  const url = URL.createObjectURL(file);
  uploadedImage.onload = async () => {
    if (cameraGrid) cameraGrid.hidden = true;
    uploadedImage.hidden = false;
    canvasElement.hidden = false;
    placeholder.hidden = true;
    canvasElement.classList.remove("mirrored");

    if (canvasElement.width !== uploadedImage.naturalWidth) {
      canvasElement.width = uploadedImage.naturalWidth;
    }
    if (canvasElement.height !== uploadedImage.naturalHeight) {
      canvasElement.height = uploadedImage.naturalHeight;
    }

    if (!ssdNetReady && deepNetLoadPromise) {
      setStatusBadge("statusWaitingCrowdModels");
      await Promise.race([
        deepNetLoadPromise,
        new Promise((r) => setTimeout(r, 8000)),
      ]);
    }

    const prevStatusState = { ...currentStatusState };
    setStatusBadge("statusScanningCrowd");
    try {
      imageDetections = await runHybridDetection(
        uploadedImage,
        false,
        performance.now(),
        null
      );
      currentDetections = imageDetections;
      renderDetections(currentDetections, false);
    } finally {
      if (currentStatusState.key === "statusScanningCrowd") {
        setStatusBadge(prevStatusState.key, prevStatusState.className, prevStatusState.params);
      }
      URL.revokeObjectURL(url);
    }
  };
  uploadedImage.src = url;
});

// ============================================================================
// 8. CANVAS RENDERING, CROWD BADGES & CLICK-TO-INSPECT
// ============================================================================

function drawPillRow(targetCtx, bx, bw, topY, badgeH, fontSpec, pills, isMirrored) {
  targetCtx.save();
  targetCtx.font = fontSpec;
  const padX = badgeH <= 16 ? 8 : 12;
  const widths = pills.map((p) => targetCtx.measureText(p.text).width + padX);
  const textY = Math.round(badgeH * 0.72);

  if (isMirrored) {
    targetCtx.translate(bx + bw, topY);
    targetCtx.scale(-1, 1);
  } else {
    targetCtx.translate(bx, topY);
  }

  let offsetX = 0;
  for (let i = 0; i < pills.length; i++) {
    const pw = widths[i];
    targetCtx.fillStyle = pills[i].bg;
    targetCtx.fillRect(offsetX, 0, pw, badgeH);
    targetCtx.fillStyle = "#090b10";
    targetCtx.fillText(pills[i].text, offsetX + padX / 2, textY);
    offsetX += pw + 4;
  }
  targetCtx.restore();
}

function getSelectedFaceIndex(count) {
  if (!count) return -1;
  if (targetFaceSelect.value === "all") return 0;
  const parsed = Number(targetFaceSelect.value);
  return Number.isFinite(parsed) ? Math.min(Math.max(0, parsed), count - 1) : 0;
}

function getPersonColor(name) {
  if (!name) return PERSON_COLORS[0];
  let hash = 0;
  for (let i = 0; i < name.length; i++) {
    hash = (hash * 31 + name.charCodeAt(i)) | 0;
  }
  return PERSON_COLORS[Math.abs(hash) % PERSON_COLORS.length];
}

function renderDetections(faces, isMirrored) {
  faceCountEl.textContent = faces.length;
  renderDetectionsToCanvas(faces, canvasElement, canvasCtx, drawingUtils, isMirrored, true);
}

function renderDetectionsToCanvas(
  faces,
  targetCanvas,
  targetCtx,
  targetDrawingUtils,
  isMirrored,
  updateUI = true
) {
  const w = targetCanvas.width;
  const h = targetCanvas.height;

  targetCtx.save();
  targetCtx.clearRect(0, 0, w, h);

  if (updateUI) {
    const hasFace = faces.some((f) => !f.coasted);
    captureBtn.disabled = !hasFace;
    burstBtn.disabled = !hasFace;
    updateTargetFaceDropdown(faces.length);
  }

  const selectedIdx = getSelectedFaceIndex(faces.length);
  const showTesselation = faces.length <= 6 && activeCameras.length <= 1;

  faces.forEach((face, idx) => {
    const isMasked = face.maskInfo?.isMasked;
    const boxColor = face.recognition?.matched
      ? getPersonColor(face.recognition.name)
      : "#94a3b8";

    const drawMeshForFace =
      toggleMesh.checked && (faces.length <= 20 || idx === selectedIdx);

    if (drawMeshForFace) {
      if (face.landmarks) {
        if (showTesselation) {
          targetDrawingUtils.drawConnectors(
            face.landmarks,
            FaceLandmarker.FACE_LANDMARKS_TESSELATION,
            {
              color: isMasked ? "#C0C0C020" : "#C0C0C055",
              lineWidth: 1,
            }
          );
        }
        const featureWidth = faces.length > 25 ? 1.1 : 1.8;
        targetDrawingUtils.drawConnectors(
          face.landmarks,
          FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE,
          { color: "#FF3030", lineWidth: featureWidth }
        );
        targetDrawingUtils.drawConnectors(
          face.landmarks,
          FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW,
          { color: "#FF3030", lineWidth: featureWidth }
        );
        targetDrawingUtils.drawConnectors(
          face.landmarks,
          FaceLandmarker.FACE_LANDMARKS_LEFT_EYE,
          { color: "#30FF30", lineWidth: featureWidth }
        );
        targetDrawingUtils.drawConnectors(
          face.landmarks,
          FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW,
          { color: "#30FF30", lineWidth: featureWidth }
        );

        if (isMasked) {
          targetCtx.fillStyle = "#22d3ee";
          const dotRadius = faces.length > 25 ? 1.4 : 2.2;
          for (const ptIdx of UPPER_FACE_INDICES) {
            const pt = face.landmarks[ptIdx];
            if (!pt) continue;
            targetCtx.beginPath();
            targetCtx.arc(pt.x * w, pt.y * h, dotRadius, 0, Math.PI * 2);
            targetCtx.fill();
          }
        } else {
          targetDrawingUtils.drawConnectors(
            face.landmarks,
            FaceLandmarker.FACE_LANDMARKS_LIPS,
            { color: "#E0E0E0", lineWidth: faces.length > 25 ? 1.0 : 1.5 }
          );
        }
      } else if (face.landmarks68) {
        const lm68 = face.landmarks68;
        const drawChain = (indices, color, lineWidth, closed = false) => {
          targetCtx.beginPath();
          indices.forEach((pIdx, k) => {
            const pt = lm68[pIdx];
            if (!pt) return;
            if (k === 0) targetCtx.moveTo(pt.x * w, pt.y * h);
            else targetCtx.lineTo(pt.x * w, pt.y * h);
          });
          if (closed) targetCtx.closePath();
          targetCtx.strokeStyle = color;
          targetCtx.lineWidth = lineWidth;
          targetCtx.stroke();
        };
        const lw = faces.length > 25 ? 1.1 : 1.7;
        drawChain([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], "#38bdf8", lw);
        drawChain([17, 18, 19, 20, 21], "#FF3030", lw);
        drawChain([22, 23, 24, 25, 26], "#30FF30", lw);
        drawChain([27, 28, 29, 30], "#22d3ee", lw);
        drawChain([31, 32, 33, 34, 35], "#22d3ee", lw);
        drawChain([36, 37, 38, 39, 40, 41], "#FF3030", lw, true);
        drawChain([42, 43, 44, 45, 46, 47], "#30FF30", lw, true);
        if (!isMasked) {
          drawChain([48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59], "#E0E0E0", lw, true);
        }
      } else if (face.keypoints) {
        targetCtx.fillStyle = "#fbbf24";
        for (const kp of face.keypoints) {
          targetCtx.beginPath();
          targetCtx.arc(kp.x * w, kp.y * h, faces.length > 25 ? 2.5 : 4, 0, Math.PI * 2);
          targetCtx.fill();
        }
      }
    }

    // Bounding Box
    const bx = face.bbox.xMin * w;
    const by = face.bbox.yMin * h;
    const bw = (face.bbox.xMax - face.bbox.xMin) * w;
    const bh = (face.bbox.yMax - face.bbox.yMin) * h;

    const isDenseCrowd = faces.length >= 28 || bw < 62;
    const isMediumGroup = !isDenseCrowd && (faces.length >= 12 || bw < 98);
    const isSelected = faces.length > 1 && idx === selectedIdx && updateUI;

    if (isSelected) {
      targetCtx.strokeStyle = "#ffffff";
      targetCtx.lineWidth = 2;
      targetCtx.strokeRect(bx - 2.5, by - 2.5, bw + 5, bh + 5);
    }

    targetCtx.strokeStyle = boxColor;
    targetCtx.lineWidth = isSelected ? 3.2 : isDenseCrowd ? 2.0 : 2.8;
    targetCtx.strokeRect(bx, by, bw, bh);

    // Top Identity / Mask Pills (adapted for single/medium/50+ dense crowds)
    const rec = face.recognition || { name: t("recUnknown"), similarity: 0, matched: false };
    const displayRecName = formatRecognitionName(rec);
    const badgeH = isDenseCrowd ? 15 : isMediumGroup ? 18 : 22;
    const fontSpec = isDenseCrowd
      ? "bold 10px system-ui, sans-serif"
      : isMediumGroup
        ? "bold 11px system-ui, sans-serif"
        : "bold 13px system-ui, sans-serif";
    const topY = Math.max(4, by - badgeH - 4);

    let topPills;
    const isProfileView = Boolean(face.pose?.isProfile);
    const poseLabel = getPoseLabel(face.pose);
    if (isDenseCrowd) {
      const shortName = rec.matched ? `#${idx + 1} ${displayRecName}` : `#${idx + 1}`;
      topPills = [{ text: isMasked ? `${shortName} [M]` : shortName, bg: boxColor }];
    } else if (isMediumGroup) {
      const medName = rec.matched
        ? `#${idx + 1} ${displayRecName} (${rec.similarity}%)`
        : `#${idx + 1} ${displayRecName}`;
      topPills = [
        {
          text: `${medName}${isMasked ? t("maskTagShort") : ""}${isProfileView ? t("profileTagShort") : ""}`,
          bg: boxColor,
        },
      ];
    } else {
      const fullName = rec.matched
        ? `#${idx + 1} ${displayRecName} (${rec.similarity}%)`
        : `#${idx + 1} ${displayRecName}`;
      topPills = [
        { text: fullName, bg: boxColor },
        { text: isMasked ? t("masked") : t("unmasked"), bg: isMasked ? "#f59e0b" : "#10b981" },
      ];
      if (isProfileView && poseLabel) {
        topPills.push({ text: poseLabel, bg: "#38bdf8" });
      }
    }
    drawPillRow(targetCtx, bx, bw, topY, badgeH, fontSpec, topPills, isMirrored);

    // Bottom Emotion Pill
    if ((!toggleEmotion || toggleEmotion.checked) && face.emotion) {
      let emoText;
      if (face.emotion.key === "unknown") {
        emoText = getEmotionLabel(face.emotion);
      } else if (isDenseCrowd || isMediumGroup) {
        emoText = `${getEmotionLabel(face.emotion)} ${face.emotion.confidence}%`;
      } else {
        emoText = `${getEmotionDisplayPair(face.emotion)} ${face.emotion.confidence}%`;
      }

      const emoTopY =
        by + bh + 4 + badgeH <= h - 4
          ? by + bh + 4
          : Math.max(4, by + bh - badgeH - 4);
      drawPillRow(
        targetCtx,
        bx,
        bw,
        emoTopY,
        badgeH,
        fontSpec,
        [{ text: emoText, bg: face.emotion.color }],
        isMirrored
      );
    }
  });

  targetCtx.restore();
  if (updateUI) {
    updateTelemetryUI(faces);
  }
}

function handleCanvasFaceClick(e, targetCanvas, faces, isMirrored, isCamera) {
  if (!faces || !faces.length) return;
  const rect = targetCanvas.getBoundingClientRect();
  const contentW = targetCanvas.width;
  const contentH = targetCanvas.height;
  if (!contentW || !contentH || !rect.width || !rect.height) return;

  const scale = Math.min(rect.width / contentW, rect.height / contentH);
  const drawW = contentW * scale;
  const drawH = contentH * scale;
  const offsetX = (rect.width - drawW) / 2;
  const offsetY = (rect.height - drawH) / 2;

  let normX = (e.clientX - rect.left - offsetX) / drawW;
  const normY = (e.clientY - rect.top - offsetY) / drawH;
  if (isMirrored) {
    normX = 1 - normX;
  }

  let hitIdx = -1;
  let bestDist = Infinity;

  faces.forEach((f, idx) => {
    const pad = 0.01;
    const inside =
      normX >= f.bbox.xMin - pad &&
      normX <= f.bbox.xMax + pad &&
      normY >= f.bbox.yMin - pad &&
      normY <= f.bbox.yMax + pad;
    const cx = (f.bbox.xMin + f.bbox.xMax) / 2;
    const cy = (f.bbox.yMin + f.bbox.yMax) / 2;
    const d = Math.hypot(normX - cx, normY - cy);
    if (inside && d < bestDist) {
      bestDist = d;
      hitIdx = idx;
    }
  });

  if (hitIdx < 0) {
    let fallbackDist = 0.06;
    faces.forEach((f, idx) => {
      const cx = (f.bbox.xMin + f.bbox.xMax) / 2;
      const cy = (f.bbox.yMin + f.bbox.yMax) / 2;
      const d = Math.hypot(normX - cx, normY - cy);
      if (d < fallbackDist) {
        fallbackDist = d;
        hitIdx = idx;
      }
    });
  }

  if (hitIdx >= 0) {
    targetFaceSelect.value = String(hitIdx);
    if (!isCamera) {
      renderDetections(faces, false);
    } else {
      updateTelemetryUI(faces, true);
    }
  }
}

canvasElement.addEventListener("click", (e) => {
  handleCanvasFaceClick(
    e,
    canvasElement,
    currentDetections,
    canvasElement.classList.contains("mirrored"),
    activeCameras.length > 0
  );
});

const BLENDSHAPE_JA_LABELS = {
  browDownLeft: "左眉下げ",
  browDownRight: "右眉下げ",
  browInnerUp: "眉中央上げ",
  browOuterUpLeft: "左眉外側上げ",
  browOuterUpRight: "右眉外側上げ",
  cheekPuff: "頬を膨らませる",
  cheekSquintLeft: "左頬上げ",
  cheekSquintRight: "右頬上げ",
  eyeBlinkLeft: "左目まばたき",
  eyeBlinkRight: "右目まばたき",
  eyeLookDownLeft: "左目・下視線",
  eyeLookDownRight: "右目・下視線",
  eyeLookInLeft: "左目・内視線",
  eyeLookInRight: "右目・内視線",
  eyeLookOutLeft: "左目・外視線",
  eyeLookOutRight: "右目・外視線",
  eyeLookUpLeft: "左目・上視線",
  eyeLookUpRight: "右目・上視線",
  eyeSquintLeft: "左目を細める",
  eyeSquintRight: "右目を細める",
  eyeWideLeft: "左目を見開く",
  eyeWideRight: "右目を見開く",
  jawForward: "顎を前へ",
  jawLeft: "顎を左へ",
  jawOpen: "口を開ける",
  jawRight: "顎を右へ",
  mouthClose: "口を閉じる",
  mouthDimpleLeft: "左えくぼ",
  mouthDimpleRight: "右えくぼ",
  mouthFrownLeft: "左口角下げ",
  mouthFrownRight: "右口角下げ",
  mouthFunnel: "口をすぼめる",
  mouthLeft: "口を左へ",
  mouthLowerDownLeft: "左下唇下げ",
  mouthLowerDownRight: "右下唇下げ",
  mouthPressLeft: "左唇を結ぶ",
  mouthPressRight: "右唇を結ぶ",
  mouthPucker: "口をとがらせる",
  mouthRight: "口を右へ",
  mouthRollLower: "下唇を巻き込む",
  mouthRollUpper: "上唇を巻き込む",
  mouthShrugLower: "下唇を上げる",
  mouthShrugUpper: "上唇を上げる",
  mouthSmileLeft: "左口角スマイル",
  mouthSmileRight: "右口角スマイル",
  mouthStretchLeft: "左口角を横に引く",
  mouthStretchRight: "右口角を横に引く",
  mouthUpperUpLeft: "左上唇上げ",
  mouthUpperUpRight: "右上唇上げ",
  noseSneerLeft: "左鼻しわ寄せ",
  noseSneerRight: "右鼻しわ寄せ",
};

function updateTargetFaceDropdown(count) {
  if (targetFaceSelect.dataset.lastCount === String(count)) return;
  targetFaceSelect.dataset.lastCount = String(count);

  const prevValue = targetFaceSelect.value;
  const options = [];
  const total = Math.max(1, count);
  for (let i = 0; i < total; i++) {
    options.push(`<option value="${i}">${escapeHtml(t("targetFaceItemOption", { n: i + 1 }))}</option>`);
  }
  options.push(`<option value="all">${escapeHtml(t("targetFaceAllCountOption", { count }))}</option>`);
  targetFaceSelect.innerHTML = options.join("");
  if (prevValue === "all" || Number(prevValue) < total) {
    targetFaceSelect.value = prevValue;
  }
}

telemetrySummary.addEventListener("mousedown", (e) => {
  const row = e.target.closest("[data-face-idx]");
  if (!row || !currentDetections.length) return;
  const idx = row.getAttribute("data-face-idx");
  if (idx !== null) {
    targetFaceSelect.value = idx;
    if (activeCameras.length === 0) {
      renderDetections(currentDetections, false);
    } else {
      updateTelemetryUI(currentDetections, true);
    }
  }
});

function updateTelemetryUI(faces, force = false) {
  if (!faces.length) {
    const cam = getActiveCameraSlot();
    telemetrySummary.textContent = cam
      ? t("telemetryWaitingCam", { label: cam.label })
      : activeCameras.length > 0 || (!uploadedImage.hidden && uploadedImage.naturalWidth > 0)
        ? t("telemetryWaiting")
        : t("telemetryIdle");
    if (emotionPanel) emotionPanel.innerHTML = "";
    blendshapesList.innerHTML = "";
    return;
  }

  const nowMs = performance.now();
  if (activeCameras.length > 0 && !force && nowMs - lastTelemetryUpdateMs < 140) {
    return;
  }
  lastTelemetryUpdateMs = nowMs;

  const activeCam = getActiveCameraSlot();
  const camBannerHtml =
    activeCameras.length > 1 && activeCam
      ? `<div style="font-size:0.75rem;color:#93c5fd;margin-bottom:0.35rem;font-weight:600;">${escapeHtml(
          t("telemetryCamBanner", {
            label: activeCam.label,
            faces: faces.length,
            cams: activeCameras.length,
            total: activeCameras.reduce((a, c) => a + c.detections.length, 0),
          })
        )}</div>`
      : "";

  const selectedIdx = getSelectedFaceIndex(faces.length);
  const prevScrollTop = telemetrySummary.scrollTop;

  telemetrySummary.innerHTML =
    camBannerHtml +
    faces
      .map((f, idx) => {
      const isMasked = f.maskInfo?.isMasked;
      const maskBadge = isMasked
        ? `<span style="color:#fbbf24;font-weight:700;">${escapeHtml(t("maskedBadge", { conf: f.maskInfo.confidence }))}</span>`
        : `<span style="color:#34d399;font-weight:700;">${escapeHtml(t("bareFaceBadge", { conf: f.maskInfo.confidence }))}</span>`;

      const recName = formatRecognitionName(f.recognition);
      const recStr = f.recognition?.matched
        ? `<strong style="color:#fff;">${escapeHtml(recName)}</strong> (${f.recognition.similarity}%)`
        : `<span style="color:#94a3b8;">${escapeHtml(recName)}</span>`;

      const emoTag = f.emotion
        ? `<span style="color:${f.emotion.color};font-weight:700;">${escapeHtml(getEmotionLabel(f.emotion))}${f.emotion.confidence ? ` ${f.emotion.confidence}%` : ""}</span>`
        : "";

      const poseLabel = getPoseLabel(f.pose);
      const engineTag =
        f.source === "ssd-profile"
          ? t("engineSsdProfile")
          : f.source === "mesh-478"
            ? "478Mesh"
            : "Blaze";
      const poseTag = `<span style="color:${f.pose?.isProfile ? "#38bdf8" : "#94a3b8"};font-size:0.74rem;">[${escapeHtml(poseLabel)}・${escapeHtml(engineTag)}]</span>`;
      const qualityTag = f.cvQuality
        ? `<span style="color:#64748b;font-size:0.71rem;">${escapeHtml(t("telemetryQuality", { pct: Math.round(f.cvQuality.quality * 100) }))}</span>`
        : "";

      const candidates =
        faces.length <= 10 && (f.allScores || []).length > 0
          ? `<div style="font-size:0.71rem;color:#939bb2;">${escapeHtml(
              t("telemetryCandidates", {
                list: (f.allScores || [])
                  .slice(0, 3)
                  .map((c) => `${c.person}:${c.score}%`)
                  .join(", "),
              })
            )}</div>`
          : "";

      const selectedCls = idx === selectedIdx ? " selected" : "";
      return `<div class="telemetry-face-item${selectedCls}" data-face-idx="${idx}" title="${escapeHtml(t("telemetryFaceTitle", { n: idx + 1 }))}">
        <strong>#${idx + 1}:</strong> ${recStr} ${maskBadge} ${poseTag} ${qualityTag} ${emoTag}
        ${candidates}
      </div>`;
    })
    .join("");
  telemetrySummary.scrollTop = prevScrollTop;

  const targetFace = faces[selectedIdx] || faces[0];

  if (emotionPanel) {
    let crowdSummaryHtml = "";
    if (faces.length > 1) {
      const counts = Object.create(null);
      let analyzedCount = 0;
      for (const f of faces) {
        const k = f.emotion?.key;
        if (k && k !== "unknown") {
          counts[k] = (counts[k] || 0) + 1;
          analyzedCount++;
        }
      }
      const chips = EMOTION_KEYS.filter((k) => counts[k] > 0)
        .sort((a, b) => counts[b] - counts[a])
        .map((k) => {
          const def = EMOTION_DEFS[k];
          return `<span class="crowd-emo-chip" style="border-color:${def.color}55;"><span class="emotion-swatch" style="background:${def.color};margin-right:4px;"></span>${escapeHtml(getEmotionLabel(def))} <strong>${escapeHtml(t("crowdChipCount", { count: counts[k] }))}</strong></span>`;
        })
        .join("");
      if (chips) {
        const countLabel =
          analyzedCount < faces.length
            ? t("crowdCountPartial", { analyzed: analyzedCount, total: faces.length })
            : t("crowdCountTotal", { total: faces.length });
        crowdSummaryHtml = `<div class="crowd-emotion-summary"><span>${escapeHtml(t("crowdSummaryTitle", { count: countLabel }))}</span>${chips}</div>`;
      }
    }

    const emo = targetFace?.emotion;
    if (emo) {
      const barsHtml = (emo.breakdown || [])
        .map(
          (item, i) => `
          <div class="emotion-row${i === 0 ? " active" : ""}">
            <span class="emotion-name"><span class="emotion-swatch" style="background:${item.color};margin-right:5px;"></span>${escapeHtml(getEmotionDisplayPair(item))}</span>
            <div class="emotion-bar-track">
              <div class="emotion-bar-fill" style="width:${item.pct}%;background:${item.color};"></div>
            </div>
            <span class="emotion-score">${item.pct}%</span>
          </div>`
        )
        .join("");

      emotionPanel.innerHTML = `
        ${crowdSummaryHtml}
        <div class="emotion-hero">
          <div class="emotion-hero-left">
            <span class="emotion-swatch" style="background:${emo.color};"></span>
            <div>
              <div class="emotion-title">${escapeHtml(t("emotionHeroTitle", { n: selectedIdx + 1, label: getEmotionDisplayPair(emo) }))}</div>
              <div class="emotion-sub">${escapeHtml(getEmotionModeLabel(emo))}</div>
            </div>
          </div>
          <span class="emotion-conf" style="color:${emo.color};">${emo.confidence ? `${emo.confidence}%` : "--"}</span>
        </div>
        ${barsHtml ? `<div class="emotion-bars">${barsHtml}</div>` : ""}
      `;
    } else {
      emotionPanel.innerHTML = crowdSummaryHtml;
    }
  }

  const categories = targetFace?.blendshapes || [];
  const topBlendshapes = [...categories]
    .filter((c) => c.categoryName !== "_neutral")
    .sort((a, b) => b.score - a.score)
    .slice(0, 5);

  blendshapesList.innerHTML = topBlendshapes.length
    ? `<div class="blendshapes-header">${escapeHtml(t("blendshapesHeader", { n: selectedIdx + 1 }))}</div>` +
      topBlendshapes
        .map((b) => {
          const label = getBlendshapeLabel(b.categoryName, BLENDSHAPE_JA_LABELS);
          return `
          <div class="blend-row">
            <span class="blend-name" title="${escapeHtml(label)} (${escapeHtml(b.categoryName)})">${escapeHtml(label)}</span>
            <div class="blend-bar-track">
              <div class="blend-bar-fill" style="width: ${(b.score * 100).toFixed(1)}%"></div>
            </div>
            <span class="blend-score">${(b.score * 100).toFixed(0)}%</span>
          </div>`;
        })
        .join("")
    : "";
}

toggleEmotion.addEventListener("change", () => {
  if (activeCameras.length === 0 && currentDetections.length) {
    renderDetections(currentDetections, false);
  }
});

toggleMesh.addEventListener("change", () => {
  if (activeCameras.length === 0 && currentDetections.length) {
    renderDetections(currentDetections, false);
  }
});

targetFaceSelect.addEventListener("change", () => {
  if (!currentDetections.length) return;
  if (activeCameras.length === 0) {
    renderDetections(currentDetections, false);
  } else {
    updateTelemetryUI(currentDetections, true);
  }
});

crowdTileCheckbox.addEventListener("change", async () => {
  await rescanUploadedImageIfVisible();
});

// ============================================================================
// 9. ENROLL / CAPTURE FACE SAMPLES (COMPACT FOR 50–100+ PEOPLE)
// ============================================================================

async function captureCurrentFaceSample() {
  const ctx = getActiveTargetContext();
  if (!ctx) return false;
  const targetList = ctx.detections || [];
  const liveDetections = targetList.filter((f) => !f.coasted);
  if (!liveDetections.length) return false;

  if (!deepNetReady && deepNetLoadPromise) {
    await Promise.race([
      deepNetLoadPromise,
      new Promise((resolve) => setTimeout(resolve, 6000)),
    ]);
  }

  const baseName = personNameInput.value.trim() || t("defaultPersonName");
  const pose = sampleNoteSelect.value;
  const targetVal = targetFaceSelect.value;

  const { sourceElement, width, height, isVideo } = ctx;

  const indicesToCapture =
    targetVal === "all"
      ? targetList.map((_, i) => i)
      : [Math.min(Number(targetVal) || 0, targetList.length - 1)];

  let capturedCount = 0;
  for (const idx of indicesToCapture) {
    const face = targetList[idx];
    if (!face || face.coasted) continue;

    const personLabel =
      indicesToCapture.length > 1 ? `${baseName}_${t("faceSuffix")}${idx + 1}` : baseName;

    // Align crop for lazy JPEG thumbnail & fresh 128-D Deep ResNet descriptors
    let thumbDataUrl = face.thumbDataUrl || null;
    let deepDesc = face.deepDescriptor
      ? face.deepDescriptor.map((v) => Number(v.toFixed(5)))
      : null;
    let flippedDeepDesc = null;
    let sampleCvQuality = face.cvQuality || null;
    let sampleLbpDesc = face.lbpDescriptor || null;

    if (face.rEye && face.lEye && width && height) {
      alignFaceToCanvas(
        sourceElement,
        face.rEye,
        face.lEye,
        width,
        height,
        face.bbox,
        face.pose?.yawDeg || 0
      );
      const alignedSamplePixels = alignedCtx.getImageData(0, 0, 96, 96);
      sampleCvQuality = assessFaceCropQuality(alignedSamplePixels, face.pose, face.facePx);
      sampleLbpDesc = extractUniformLbpDescriptor(alignedSamplePixels);
      thumbDataUrl = alignedCanvas.toDataURL("image/jpeg", 0.78);

      if (deepNetReady) {
        try {
          if (sampleCvQuality.isPoorLighting || (face.facePx > 0 && face.facePx < 85)) {
            normalizeFacePhotometry(deepCropCtx, 150, 150, sampleCvQuality);
          }
          const rawDesc = await faceApi.computeFaceDescriptor(deepCropCanvas);
          if (rawDesc) {
            deepDesc = Array.from(rawDesc).map((v) => Number(v.toFixed(5)));
          }
          const flipCanvas = getFlippedDeepCropCanvas();
          const rawFlipDesc = await faceApi.computeFaceDescriptor(flipCanvas);
          if (rawFlipDesc) {
            flippedDeepDesc = Array.from(rawFlipDesc).map((v) => Number(v.toFixed(5)));
          }
        } catch (err) {
          console.warn("Enrollment deep descriptor error:", err);
        }
      }
    }

    const landmarkCount = face.landmarks
      ? face.landmarks.length
      : face.landmarks68
        ? face.landmarks68.length
        : face.keypoints?.length ?? 0;

    const sample = {
      version: 3,
      aspectFixed: true,
      id: crypto.randomUUID ? crypto.randomUUID() : `sample_${Date.now()}_${idx}`,
      person: personLabel,
      pose: face.maskInfo?.isMasked ? "masked" : pose,
      isMasked: Boolean(face.maskInfo?.isMasked),
      yawDeg: Math.round(face.pose?.yawDeg || 0),
      isProfile: Boolean(face.pose?.isProfile),
      emotion:
        face.emotion && face.emotion.key !== "unknown"
          ? {
              key: face.emotion.key,
              labelJa: face.emotion.labelJa,
              labelEn: face.emotion.labelEn,
              confidence: face.emotion.confidence,
            }
          : null,
      timestamp: new Date().toISOString(),
      landmarkCount,
      thumbDataUrl,
      deepDescriptor: deepDesc || null,
      flippedDeepDescriptor: flippedDeepDesc || null,
      periocularDescriptor: face.periocularDescriptor || null,
      lbpDescriptor: sampleLbpDesc || null,
      cvQuality: sampleCvQuality ? Math.round(sampleCvQuality.quality * 100) : null,
      upperAppearance: face.upperAppearance,
      fullAppearance: face.fullAppearance,
      boneRatios: face.boneRatios,
      landmarks: [],
    };

    capturedSamples.unshift(sample);
    capturedCount++;
  }

  if (capturedCount === 0) return false;

  invalidatePrototypeCache();
  assignIdentitiesToAllFaces(targetList, isVideo);
  renderDatasetList();
  syncSamplesToServer();
  return true;
}

captureBtn.addEventListener("click", () => {
  captureCurrentFaceSample();
});

window.addEventListener("keydown", (e) => {
  const tag = document.activeElement?.tagName;
  if (e.code === "Space" && tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") {
    e.preventDefault();
    if (!captureBtn.disabled) captureCurrentFaceSample();
  }
});

burstBtn.addEventListener("click", () => {
  let count = 0;
  let attempts = 0;
  let capturing = false;
  burstBtn.disabled = true;
  const interval = setInterval(async () => {
    if (capturing) return;
    attempts++;
    if (currentDetections.length > 0) {
      capturing = true;
      try {
        const ok = await captureCurrentFaceSample();
        if (ok) {
          count++;
          burstBtn.textContent = t("burstProgress", { count });
        }
      } finally {
        capturing = false;
      }
    }
    if (count >= 5 || attempts >= 10) {
      clearInterval(interval);
      burstBtn.textContent = t("btnBurstRegister");
      burstBtn.disabled = !currentDetections.length;
    }
  }, 420);
});

function renderDatasetList() {
  sampleCountEl.textContent = capturedSamples.length;
  const uniquePeople = new Set(capturedSamples.map((s) => s.person));
  registeredPeopleCountEl.textContent = uniquePeople.size;

  const hasSamples = capturedSamples.length > 0;
  exportBtn.disabled = !hasSamples;
  clearBtn.disabled = !hasSamples;

  if (!hasSamples) {
    datasetList.innerHTML = `<li class="empty-item">${escapeHtml(t("datasetEmpty"))}</li>`;
    return;
  }

  datasetList.innerHTML = capturedSamples
    .map(
      (s, idx) => `
      <li class="dataset-item">
        <div class="dataset-item-left">
          ${
            s.thumbDataUrl
              ? `<img src="${s.thumbDataUrl}" class="sample-thumb" alt="${escapeHtml(s.person)}" />`
              : ""
          }
          <div>
            <strong>${escapeHtml(s.person)}</strong>
            <span class="meta"> • ${escapeHtml(s.isMasked ? t("masked") : t("unmasked"))}${s.emotion ? ` • ${escapeHtml(getEmotionLabel(s.emotion))}` : ""}</span>
            <div class="meta">${escapeHtml(s.deepDescriptor ? "128D-ResNet + HOG" : t("highPrecisionHog"))} • ${new Date(s.timestamp).toLocaleTimeString(getLocale())}</div>
          </div>
        </div>
        <button class="btn secondary small" data-remove="${idx}">${escapeHtml(t("btnDelete"))}</button>
      </li>`
    )
    .join("");

  datasetList.querySelectorAll("[data-remove]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.getAttribute("data-remove"));
      capturedSamples.splice(idx, 1);
      invalidatePrototypeCache();
      renderDatasetList();
      syncSamplesToServer();
    });
  });
}

exportBtn.addEventListener("click", () => {
  if (!capturedSamples.length) return;
  const blob = new Blob([JSON.stringify(capturedSamples, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const safeName = (personNameInput.value.trim() || "face_data")
    .replace(/[\\/:*?"<>|\s]+/g, "_");
  a.href = url;
  a.download = `${safeName}_dataset.json`;
  a.click();
  URL.revokeObjectURL(url);
});

clearBtn.addEventListener("click", () => {
  capturedSamples.length = 0;
  invalidatePrototypeCache();
  renderDatasetList();
  syncSamplesToServer();
});

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[c]));
}

// ============================================================================
// 10. LECTURE EMOTION ANALYTICS (RECORDING, SCORING, CHARTS & EXPORT)
// ============================================================================

const lectureStatusBadge = document.getElementById("lecture-status-badge");
const lectureTitleInput = document.getElementById("lecture-title-input");
const lectureIntervalSelect = document.getElementById("lecture-interval-select");
const lectureToggleBtn = document.getElementById("lecture-toggle-btn");
const lectureSnapBtn = document.getElementById("lecture-snap-btn");
const lectureExportCsvBtn = document.getElementById("lecture-export-csv-btn");
const lectureExportJsonBtn = document.getElementById("lecture-export-json-btn");
const lectureResetBtn = document.getElementById("lecture-reset-btn");

const lectureScoreVal = document.getElementById("lecture-score-val");
const lectureVerdictBadge = document.getElementById("lecture-verdict-badge");
const lectureMetaInfo = document.getElementById("lecture-meta-info");
const lectureGoodPctEl = document.getElementById("lecture-good-pct");
const lectureNeutralPctEl = document.getElementById("lecture-neutral-pct");
const lectureBadPctEl = document.getElementById("lecture-bad-pct");

const ratioBarGood = document.getElementById("ratio-bar-good");
const ratioBarNeutral = document.getElementById("ratio-bar-neutral");
const ratioBarBad = document.getElementById("ratio-bar-bad");
const legendGood = document.getElementById("legend-good");
const legendNeutral = document.getElementById("legend-neutral");
const legendBad = document.getElementById("legend-bad");
const lectureTimerText = document.getElementById("lecture-timer-text");
const lecturePieMode = document.getElementById("lecture-pie-mode");

const lectureHistoryCount = document.getElementById("lecture-history-count");
const lectureHistoryList = document.getElementById("lecture-history-list");
const lectureClearHistoryBtn = document.getElementById("lecture-clear-history-btn");

const LECTURE_STORAGE_KEY = "face_recognition_lecture_sessions_v1";

let savedLectures = [];
let activeLecture = null;
let lectureRecording = false;
let lectureSampleTimer = null;
let lectureClockTimer = null;
let timelineChart = null;
let doughnutChart = null;

function formatElapsedTime(totalSeconds) {
  const s = Math.max(0, Math.floor(totalSeconds || 0));
  const mins = String(Math.floor(s / 60)).padStart(2, "0");
  const secs = String(s % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

function getDefaultLectureTitle() {
  const now = new Date();
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, "0");
  const d = String(now.getDate()).padStart(2, "0");
  const hh = String(now.getHours()).padStart(2, "0");
  const mm = String(now.getMinutes()).padStart(2, "0");
  return t("defaultLectureTitle", { y, m, d, hh, mm });
}

function createEmptyLectureSession() {
  return {
    id: `lec_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    title: lectureTitleInput?.value.trim() || getDefaultLectureTitle(),
    startedAt: new Date().toISOString(),
    endedAt: null,
    intervalSec: parseInt(lectureIntervalSelect?.value, 10) || 2,
    timeline: [],
    summary: null,
  };
}

function summarizeLectureTimeline(timeline) {
  if (!timeline || timeline.length === 0) {
    return {
      sampleCount: 0,
      avgFaceCount: 0,
      goodPct: 0,
      neutralPct: 0,
      badPct: 0,
      lectureScore: null,
      verdictLabel: getVerdictLabel("", false),
      verdictClass: "",
      avgEmotions: Object.fromEntries(EMOTION_KEYS.map((k) => [k, 0])),
    };
  }

  let totalWeight = 0;
  let faceSum = 0;
  let goodSum = 0;
  let neutralSum = 0;
  let badSum = 0;
  const emoSums = Object.fromEntries(EMOTION_KEYS.map((k) => [k, 0]));

  for (const snap of timeline) {
    const w = snap.faceCount || 1;
    totalWeight += w;
    faceSum += snap.faceCount || 0;
    goodSum += snap.goodPct * w;
    neutralSum += snap.neutralPct * w;
    badSum += snap.badPct * w;
    for (const k of EMOTION_KEYS) {
      emoSums[k] += ((snap.emotions && snap.emotions[k]) || 0) * w;
    }
  }

  const goodPct = Math.round(goodSum / totalWeight);
  const neutralPct = Math.round(neutralSum / totalWeight);
  const badPct = Math.max(0, 100 - goodPct - neutralPct);

  // Lecture quality score (0-100%):
  // Positive/Engaged = 100%, Attentive Neutral = 60%, Negative/Disengaged = 0%
  const lectureScore = Math.max(
    0,
    Math.min(100, Math.round(goodPct * 1.0 + neutralPct * 0.6))
  );

  let verdictClass = "poor";
  if (lectureScore >= 75) {
    verdictClass = "excellent";
  } else if (lectureScore >= 60) {
    verdictClass = "good";
  } else if (lectureScore >= 45) {
    verdictClass = "average";
  }
  const verdictLabel = getVerdictLabel(verdictClass, true);

  const avgEmotions = {};
  for (const k of EMOTION_KEYS) {
    avgEmotions[k] = emoSums[k] / totalWeight;
  }

  return {
    sampleCount: timeline.length,
    avgFaceCount: Math.round((faceSum / timeline.length) * 10) / 10,
    goodPct,
    neutralPct,
    badPct,
    lectureScore,
    verdictLabel,
    verdictClass,
    avgEmotions,
  };
}

function recordLectureSnapshot(showEmptyNotice = false) {
  let validFaces = [];
  if (activeCameras.length > 0) {
    const seenNamedPeople = new Set();
    for (const cam of activeCameras) {
      for (const f of cam.detections) {
        if (!f.emotion || !f.emotion.smoothedRaw) continue;
        if (f.recognition?.matched && f.recognition.name) {
          if (seenNamedPeople.has(f.recognition.name)) continue;
          seenNamedPeople.add(f.recognition.name);
        }
        validFaces.push(f);
      }
    }
  } else {
    validFaces = currentDetections.filter(
      (f) => f.emotion && f.emotion.smoothedRaw
    );
  }
  if (validFaces.length === 0) {
    if (showEmptyNotice && lectureStatusBadge && !lectureRecording) {
      lectureStatusBadge.textContent = t("lectureStatusNoFace");
      lectureStatusBadge.className = "badge loading";
      setTimeout(() => {
        if (!lectureRecording) {
          lectureStatusBadge.textContent = t("lectureStatusIdle");
          lectureStatusBadge.className = "badge idle";
        }
      }, 2200);
    }
    return false;
  }

  if (!activeLecture) {
    activeLecture = createEmptyLectureSession();
  }

  const avg = Object.fromEntries(EMOTION_KEYS.map((k) => [k, 0]));
  for (const face of validFaces) {
    for (const k of EMOTION_KEYS) {
      avg[k] += face.emotion.smoothedRaw[k] || 0;
    }
  }
  for (const k of EMOTION_KEYS) {
    avg[k] = Number((avg[k] / validFaces.length).toFixed(4));
  }

  const goodPct = Math.round((avg.happy + avg.surprised) * 100);
  const neutralPct = Math.round(avg.neutral * 100);
  const badPct = Math.max(0, 100 - goodPct - neutralPct);

  const nowMs = Date.now();
  const startMs = new Date(activeLecture.startedAt).getTime();
  const elapsedSec = Math.max(0, Math.round((nowMs - startMs) / 1000));

  activeLecture.timeline.push({
    t: nowMs,
    elapsedSec,
    faceCount: validFaces.length,
    emotions: avg,
    goodPct,
    neutralPct,
    badPct,
  });

  activeLecture.summary = summarizeLectureTimeline(activeLecture.timeline);
  updateLectureDashboard();
  return true;
}

function initLectureCharts() {
  if (typeof window.Chart === "undefined") return;

  const timelineCanvas = document.getElementById("lecture-timeline-chart");
  const doughnutCanvas = document.getElementById("lecture-doughnut-chart");
  if (!timelineCanvas || !doughnutCanvas) return;

  if (!timelineChart) {
    timelineChart = new window.Chart(timelineCanvas.getContext("2d"), {
      type: "line",
      data: {
        labels: [],
        datasets: [
          {
            label: t("chartGood"),
            data: [],
            borderColor: "#10b981",
            backgroundColor: "rgba(16, 185, 129, 0.14)",
            fill: true,
            tension: 0.3,
            pointRadius: 2,
          },
          {
            label: t("chartNeutral"),
            data: [],
            borderColor: "#94a3b8",
            backgroundColor: "rgba(148, 163, 184, 0.08)",
            fill: false,
            tension: 0.3,
            pointRadius: 2,
          },
          {
            label: t("chartBad"),
            data: [],
            borderColor: "#ef4444",
            backgroundColor: "rgba(239, 68, 68, 0.14)",
            fill: true,
            tension: 0.3,
            pointRadius: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 200 },
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: {
            labels: { color: "#cbd5e1", boxWidth: 12, font: { size: 11 } },
          },
        },
        scales: {
          x: {
            ticks: { color: "#939bb2", maxTicksLimit: 10 },
            grid: { color: "rgba(255,255,255,0.05)" },
          },
          y: {
            min: 0,
            max: 100,
            ticks: {
              color: "#939bb2",
              callback: (v) => `${v}%`,
            },
            grid: { color: "rgba(255,255,255,0.06)" },
          },
        },
      },
    });
  }

  if (!doughnutChart) {
    doughnutChart = new window.Chart(doughnutCanvas.getContext("2d"), {
      type: "doughnut",
      data: {
        labels: [t("chartGood"), t("chartNeutral"), t("chartBad")],
        datasets: [
          {
            data: [0, 0, 0],
            backgroundColor: ["#10b981", "#64748b", "#ef4444"],
            borderColor: "#10131a",
            borderWidth: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "58%",
        animation: { duration: 200 },
        plugins: {
          legend: {
            position: "bottom",
            labels: { color: "#cbd5e1", boxWidth: 11, font: { size: 11 } },
          },
        },
      },
    });
  }
}

function updateLectureDashboard() {
  initLectureCharts();

  const timeline = activeLecture ? activeLecture.timeline : [];
  const summary = activeLecture
    ? activeLecture.summary || summarizeLectureTimeline(timeline)
    : summarizeLectureTimeline([]);

  const hasData = timeline.length > 0;

  if (lectureExportCsvBtn) lectureExportCsvBtn.disabled = !hasData;
  if (lectureExportJsonBtn) lectureExportJsonBtn.disabled = !hasData;
  if (lectureResetBtn) lectureResetBtn.disabled = !hasData && !lectureRecording;

  if (lectureScoreVal) {
    lectureScoreVal.textContent =
      summary.lectureScore !== null ? `${summary.lectureScore}%` : "--%";
  }
  if (lectureVerdictBadge) {
    lectureVerdictBadge.textContent = getVerdictLabel(summary.verdictClass, hasData);
    lectureVerdictBadge.className = `verdict-pill ${summary.verdictClass}`.trim();
  }
  if (lectureMetaInfo) {
    lectureMetaInfo.textContent = t("kpiMetaInfo", {
      count: summary.sampleCount,
      avg: summary.avgFaceCount,
    });
  }

  if (lectureGoodPctEl) lectureGoodPctEl.textContent = `${summary.goodPct}%`;
  if (lectureNeutralPctEl) lectureNeutralPctEl.textContent = `${summary.neutralPct}%`;
  if (lectureBadPctEl) lectureBadPctEl.textContent = `${summary.badPct}%`;

  if (ratioBarGood) ratioBarGood.style.width = `${summary.goodPct}%`;
  if (ratioBarNeutral) ratioBarNeutral.style.width = `${summary.neutralPct}%`;
  if (ratioBarBad) ratioBarBad.style.width = `${summary.badPct}%`;
  if (legendGood) legendGood.textContent = `${summary.goodPct}%`;
  if (legendNeutral) legendNeutral.textContent = `${summary.neutralPct}%`;
  if (legendBad) legendBad.textContent = `${summary.badPct}%`;

  if (lectureTimerText && !lectureRecording) {
    const lastSec = hasData ? timeline[timeline.length - 1].elapsedSec : 0;
    lectureTimerText.textContent = t("chartElapsed", { time: formatElapsedTime(lastSec) });
  }

  if (timelineChart) {
    timelineChart.data.labels = timeline.map((p) => formatElapsedTime(p.elapsedSec));
    timelineChart.data.datasets[0].label = t("chartGood");
    timelineChart.data.datasets[1].label = t("chartNeutral");
    timelineChart.data.datasets[2].label = t("chartBad");
    timelineChart.data.datasets[0].data = timeline.map((p) => p.goodPct);
    timelineChart.data.datasets[1].data = timeline.map((p) => p.neutralPct);
    timelineChart.data.datasets[2].data = timeline.map((p) => p.badPct);
    timelineChart.update("none");
  }

  if (doughnutChart) {
    const mode = lecturePieMode ? lecturePieMode.value : "sentiment";
    if (mode === "emotions") {
      doughnutChart.data.labels = EMOTION_KEYS.map((k) =>
        getEmotionDisplayPair(EMOTION_DEFS[k])
      );
      doughnutChart.data.datasets[0].data = EMOTION_KEYS.map((k) =>
        Math.round((summary.avgEmotions[k] || 0) * 100)
      );
      doughnutChart.data.datasets[0].backgroundColor = EMOTION_KEYS.map(
        (k) => EMOTION_DEFS[k].color
      );
    } else {
      doughnutChart.data.labels = [t("chartGood"), t("chartNeutral"), t("chartBad")];
      doughnutChart.data.datasets[0].data = [
        summary.goodPct,
        summary.neutralPct,
        summary.badPct,
      ];
      doughnutChart.data.datasets[0].backgroundColor = [
        "#10b981",
        "#64748b",
        "#ef4444",
      ];
    }
    doughnutChart.update("none");
  }
}

async function loadLecturesFromServer() {
  try {
    const res = await fetch("/api/lectures");
    if (res.ok) {
      const data = await res.json();
      if (Array.isArray(data)) {
        savedLectures = data;
        renderLectureHistory();
        return;
      }
    }
  } catch (err) {
    console.warn("Could not load lectures from server, falling back to localStorage:", err);
  }
  try {
    const raw = localStorage.getItem(LECTURE_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) savedLectures = parsed;
    }
  } catch {
    savedLectures = [];
  }
  renderLectureHistory();
}

async function syncLecturesToServer() {
  try {
    localStorage.setItem(LECTURE_STORAGE_KEY, JSON.stringify(savedLectures));
  } catch {
    // Ignore storage quota errors
  }
  try {
    await fetch("/api/lectures", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(savedLectures, null, 2),
    });
  } catch (err) {
    console.warn("Could not sync lectures to server:", err);
  }
}

function renderLectureHistory() {
  if (!lectureHistoryList || !lectureHistoryCount) return;

  lectureHistoryCount.textContent = savedLectures.length;
  if (lectureClearHistoryBtn) {
    lectureClearHistoryBtn.disabled = savedLectures.length === 0;
  }

  if (savedLectures.length === 0) {
    lectureHistoryList.innerHTML = `<li class="empty-item">${escapeHtml(t("historyEmpty"))}</li>`;
    return;
  }

  lectureHistoryList.innerHTML = savedLectures
    .map((lec, idx) => {
      const s = lec.summary || summarizeLectureTimeline(lec.timeline);
      const hasTimeline = (lec.timeline || []).length > 0;
      const verdictText = getVerdictLabel(s.verdictClass, hasTimeline);
      const isSelected = activeLecture && activeLecture.id === lec.id;
      const dateStr = new Date(lec.startedAt).toLocaleString(getLocale(), {
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
      });
      return `
        <li class="lecture-history-item ${isSelected ? "active" : ""}">
          <div>
            <strong>${escapeHtml(lec.title)}</strong>
            <span class="verdict-pill ${s.verdictClass}" style="margin-left:0.4rem;">${escapeHtml(
              t("historyItemScore", {
                score: s.lectureScore ?? "--",
                verdict: verdictText,
              })
            )}</span>
            <div class="lecture-history-meta">
              ${escapeHtml(
                t("historyItemMeta", {
                  date: dateStr,
                  good: s.goodPct,
                  neutral: s.neutralPct,
                  bad: s.badPct,
                  samples: s.sampleCount,
                  avg: s.avgFaceCount,
                })
              )}
            </div>
          </div>
          <div class="lecture-history-actions">
            <button class="btn secondary small" data-load-lecture="${idx}">${escapeHtml(t("btnShowChart"))}</button>
            <button class="btn danger small" data-del-lecture="${idx}">${escapeHtml(t("btnDelete"))}</button>
          </div>
        </li>
      `;
    })
    .join("");

  lectureHistoryList.querySelectorAll("[data-load-lecture]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (lectureRecording) stopLectureRecording(true);
      const idx = Number(btn.getAttribute("data-load-lecture"));
      const target = savedLectures[idx];
      if (!target) return;
      activeLecture = target;
      if (lectureTitleInput) lectureTitleInput.value = target.title;
      updateLectureDashboard();
      renderLectureHistory();
    });
  });

  lectureHistoryList.querySelectorAll("[data-del-lecture]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.getAttribute("data-del-lecture"));
      const removed = savedLectures.splice(idx, 1)[0];
      if (activeLecture && removed && activeLecture.id === removed.id) {
        activeLecture = null;
        updateLectureDashboard();
      }
      renderLectureHistory();
      syncLecturesToServer();
    });
  });
}

function startLectureRecording() {
  activeLecture = createEmptyLectureSession();
  lectureRecording = true;

  if (lectureToggleBtn) {
    lectureToggleBtn.textContent = t("btnLectureStop");
    lectureToggleBtn.className = "btn danger";
  }
  if (lectureStatusBadge) {
    lectureStatusBadge.textContent = t("lectureStatusRecording");
    lectureStatusBadge.className = "badge recording";
  }

  // Record an immediate initial sample if faces are visible
  recordLectureSnapshot(false);
  updateLectureDashboard();

  const intervalMs = (activeLecture.intervalSec || 2) * 1000;
  lectureSampleTimer = setInterval(() => {
    recordLectureSnapshot(false);
  }, intervalMs);

  lectureClockTimer = setInterval(() => {
    if (!activeLecture || !lectureTimerText) return;
    const elapsed = Math.round(
      (Date.now() - new Date(activeLecture.startedAt).getTime()) / 1000
    );
    lectureTimerText.textContent = t("chartElapsed", { time: formatElapsedTime(elapsed) });
    if (lectureStatusBadge) {
      lectureStatusBadge.textContent = t("lectureStatusRecordingProgress", {
        time: formatElapsedTime(elapsed),
        count: activeLecture.timeline.length,
      });
    }
  }, 500);
}

function stopLectureRecording(saveToHistory = true) {
  lectureRecording = false;
  if (lectureSampleTimer) {
    clearInterval(lectureSampleTimer);
    lectureSampleTimer = null;
  }
  if (lectureClockTimer) {
    clearInterval(lectureClockTimer);
    lectureClockTimer = null;
  }

  if (lectureToggleBtn) {
    lectureToggleBtn.textContent = t("btnLectureStart");
    lectureToggleBtn.className = "btn accent";
  }
  if (lectureStatusBadge) {
    lectureStatusBadge.textContent = t("lectureStatusIdle");
    lectureStatusBadge.className = "badge idle";
  }

  if (activeLecture) {
    activeLecture.title =
      lectureTitleInput?.value.trim() || activeLecture.title || getDefaultLectureTitle();
    activeLecture.endedAt = new Date().toISOString();
    activeLecture.summary = summarizeLectureTimeline(activeLecture.timeline);

    if (saveToHistory && activeLecture.timeline.length > 0) {
      const existingIdx = savedLectures.findIndex((l) => l.id === activeLecture.id);
      if (existingIdx >= 0) {
        savedLectures[existingIdx] = activeLecture;
      } else {
        savedLectures.unshift(activeLecture);
      }
      renderLectureHistory();
      syncLecturesToServer();
    }
  }
  updateLectureDashboard();
}

function exportActiveLectureJson() {
  if (!activeLecture || activeLecture.timeline.length === 0) return;
  const payload = {
    ...activeLecture,
    summary: summarizeLectureTimeline(activeLecture.timeline),
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const safeName = (payload.title || "lecture_emotion").replace(/[\\/:*?"<>|\s]+/g, "_");
  a.href = url;
  a.download = `${safeName}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

function exportActiveLectureCsv() {
  if (!activeLecture || activeLecture.timeline.length === 0) return;
  const summary = summarizeLectureTimeline(activeLecture.timeline);
  const lines = [
    `# Lecture Title,${activeLecture.title.replace(/,/g, " ")}`,
    `# Lecture Score (%),${summary.lectureScore ?? 0}`,
    `# Good (%),${summary.goodPct},Neutral (%),${summary.neutralPct},Bad (%),${summary.badPct}`,
    "elapsedSec,timeLabel,faceCount,goodPct,neutralPct,badPct,happyPct,surprisedPct,neutralEmoPct,sadPct,angryPct,fearfulPct,disgustedPct",
  ];

  for (const row of activeLecture.timeline) {
    const e = row.emotions || {};
    lines.push(
      [
        row.elapsedSec,
        formatElapsedTime(row.elapsedSec),
        row.faceCount,
        row.goodPct,
        row.neutralPct,
        row.badPct,
        Math.round((e.happy || 0) * 100),
        Math.round((e.surprised || 0) * 100),
        Math.round((e.neutral || 0) * 100),
        Math.round((e.sad || 0) * 100),
        Math.round((e.angry || 0) * 100),
        Math.round((e.fearful || 0) * 100),
        Math.round((e.disgusted || 0) * 100),
      ].join(",")
    );
  }

  // Prepend UTF-8 BOM for Excel compatibility with Japanese headers/titles
  const blob = new Blob(["\uFEFF" + lines.join("\n")], {
    type: "text/csv;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const safeName = (activeLecture.title || "lecture_emotion").replace(/[\\/:*?"<>|\s]+/g, "_");
  a.href = url;
  a.download = `${safeName}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

if (lectureToggleBtn) {
  lectureToggleBtn.addEventListener("click", () => {
    if (lectureRecording) {
      stopLectureRecording(true);
    } else {
      startLectureRecording();
    }
  });
}

if (lectureSnapBtn) {
  lectureSnapBtn.addEventListener("click", () => {
    recordLectureSnapshot(true);
  });
}

if (lectureExportJsonBtn) {
  lectureExportJsonBtn.addEventListener("click", exportActiveLectureJson);
}

if (lectureExportCsvBtn) {
  lectureExportCsvBtn.addEventListener("click", exportActiveLectureCsv);
}

if (lectureResetBtn) {
  lectureResetBtn.addEventListener("click", () => {
    if (lectureRecording) stopLectureRecording(false);
    activeLecture = null;
    updateLectureDashboard();
    renderLectureHistory();
  });
}

if (lecturePieMode) {
  lecturePieMode.addEventListener("change", () => {
    updateLectureDashboard();
  });
}

if (lectureClearHistoryBtn) {
  lectureClearHistoryBtn.addEventListener("click", () => {
    savedLectures = [];
    renderLectureHistory();
    syncLecturesToServer();
  });
}

function applyLanguage(lang) {
  const activeLang = setLang(lang);

  if (langToggle) {
    langToggle.querySelectorAll(".lang-btn").forEach((btn) => {
      const isMatch = btn.dataset.lang === activeLang;
      btn.classList.toggle("active", isMatch);
      btn.setAttribute("aria-pressed", isMatch ? "true" : "false");
    });
  }

  applyStaticTranslations(document);

  // Re-apply dynamic status badge & engine label
  setStatusBadge(currentStatusState.key, currentStatusState.className, currentStatusState.params);
  refreshDetectorSourceText();
  if (currentStatusState.key === "statusModelError" && initErrorDetail) {
    telemetrySummary.textContent = t("initError", { error: initErrorDetail });
  }

  // Refresh camera select fallback labels & active camera tiles
  if (availableVideoDevices.length > 0 || (cameraSelect && cameraSelect.options.length > 0)) {
    if (availableVideoDevices.length > 0) {
      availableVideoDevices.forEach((dev, idx) => {
        const opt = cameraSelect.options[idx];
        if (opt && !dev.label) {
          opt.textContent = t("cameraNumbered", { n: idx + 1 });
        }
      });
    } else if (cameraSelect && cameraSelect.options[0]) {
      const firstOpt = cameraSelect.options[0];
      firstOpt.textContent = firstOpt.dataset.i18n
        ? t(firstOpt.dataset.i18n)
        : t("cameraNotDetected");
    }
  }

  updateCameraGridLayout();
  activeCameras.forEach((cam) => {
    if (cam.mirrorBtn) cam.mirrorBtn.title = t("camTileMirrorTitle");
    if (cam.closeBtn) cam.closeBtn.title = t("camTileCloseTitle");
    if (cam.statusSpan) {
      const state = cam.statusSpan.dataset.state;
      if (state === "connecting") cam.statusSpan.textContent = t("camTileConnecting");
      else if (state === "streaming") cam.statusSpan.textContent = t("camTileStreaming");
      else if (state === "error") cam.statusSpan.textContent = t("camTileError");
      else if (state === "faces") {
        cam.statusSpan.textContent = t("camTileFacesFps", {
          count: cam.detections.length,
          fps: cam.fps,
        });
      } else {
        cam.statusSpan.textContent = t("camTileZeroFaces");
      }
    }
    const isActiveCam = cam.id === activeCameraId;
    renderDetectionsToCanvas(
      cam.detections,
      cam.canvasEl,
      cam.ctx,
      cam.drawingUtils,
      cam.mirrored,
      isActiveCam
    );
  });

  if (activeCameras.length === 0 && !uploadedImage.hidden && uploadedImage.naturalWidth > 0) {
    renderDetections(currentDetections, false);
  }

  if (targetFaceSelect) {
    targetFaceSelect.dataset.lastCount = "";
    updateTargetFaceDropdown(currentDetections.length);
  }

  if (currentStatusState.key !== "statusModelError") {
    updateTelemetryUI(currentDetections, true);
  }

  renderDatasetList();
  updateLectureDashboard();
  renderLectureHistory();

  if (lectureRecording && activeLecture) {
    if (lectureToggleBtn) lectureToggleBtn.textContent = t("btnLectureStop");
    const elapsed = Math.round(
      (Date.now() - new Date(activeLecture.startedAt).getTime()) / 1000
    );
    if (lectureTimerText) {
      lectureTimerText.textContent = t("chartElapsed", { time: formatElapsedTime(elapsed) });
    }
    if (lectureStatusBadge) {
      lectureStatusBadge.textContent = t("lectureStatusRecordingProgress", {
        time: formatElapsedTime(elapsed),
        count: activeLecture.timeline.length,
      });
    }
  } else {
    if (lectureToggleBtn) lectureToggleBtn.textContent = t("btnLectureStart");
    if (lectureStatusBadge) lectureStatusBadge.textContent = t("lectureStatusIdle");
  }
}

if (langToggle) {
  langToggle.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-lang]");
    if (!btn) return;
    const nextLang = btn.dataset.lang;
    if (nextLang && nextLang !== getLang()) {
      applyLanguage(nextLang);
    }
  });
}

// Initialize lecture dashboard, language preference & load saved lecture sessions on startup
initLectureCharts();
applyLanguage(getLang());
loadLecturesFromServer();
