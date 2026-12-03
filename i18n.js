export const LANG_STORAGE_KEY = "emotiongraph_lang_v1";

const TRANSLATIONS = {
  ja: {
    pageTitle: "EmotionGraph — AI顔認識・感情解析スタジオ (マルチ/外部カメラ・50人以上対応)",
    appTitle: "EmotionGraph — AI顔認識・感情解析システム",
    appSubtitle:
      "50〜100人同時対応 • 478点 3Dランドマーク • SSD横顔・多角度対応 • 128D ResNet特徴量 • 7感情AI解析 • マルチ/外部カメラ対応",
    statusLoading: "AIモデルを読み込み中...",
    statusMediaPipeReady: "MediaPipe 準備完了 (深層認識モデル読込中...)",
    statusModelError: "モデル読込エラー",
    statusAllModelsReady: "全AIモデル準備完了 (MediaPipe + SSD横顔 + ResNet + 感情CNN)",
    statusAllModelsReadyNoSsd: "全AIモデル準備完了 (MediaPipe + ResNet + 感情CNN)",
    statusResNetSsdReady: "全AIモデル準備完了 (MediaPipe + SSD横顔 + 128D ResNet)",
    statusResNetFacsReady: "全AIモデル準備完了 (MediaPipe + 128D ResNet + FACS感情)",
    statusHybridFallback: "モデル準備完了 (MediaPipe + SSD/HOG + 感情CNN)",
    statusHogFacsFallback: "モデル準備完了 (MediaPipe + HOG + FACS感情)",
    statusNoExtraCamera: "追加可能な別カメラが検出されませんでした",
    statusWaitingCrowdModels: "AIモデル待機・大人数スキャン中...",
    statusScanningCrowd: "大人数AIスキャン中...",
    initError: "初期化エラー: {error}",

    detectorBase: "MediaPipe + ResNet-128D",
    detectorAll: "MP + SSD横顔 + ResNet-128D + EmotionCNN",
    detectorResNetCnn: "MP + ResNet-128D + EmotionCNN",
    detectorResNetSsdFacs: "MP + SSD横顔 + ResNet-128D + FACS",
    detectorResNetFacs: "MP + ResNet-128D + FACS",
    detectorHogPrefix: "MP",
    detectorSsdPart: " + SSD横顔",
    detectorHogPart: " + HOG",
    detectorCnnPart: " + EmotionCNN",
    detectorFacsPart: " + FACS",
    detectorHogFacs: "MP + HOG + FACS",

    btnStartCamera: "カメラ起動",
    btnStopCamera: "カメラ停止",
    btnStopAllCameras: "全カメラ停止",
    cameraLabel: "カメラ:",
    cameraSelectTitle: "起動するカメラデバイスを選択します",
    cameraDefaultOption: "既定のカメラ",
    cameraNotDetected: "カメラ未検出",
    cameraNumbered: "カメラ {n}",
    refreshCamerasTitle: "接続カメラを再スキャン",
    btnAddCamera: "+ カメラ追加",
    btnAddCameraTitle: "別の接続カメラを同時に追加表示します（最大4台）",
    btnExternalIpCamera: "外部IPカメラ",
    btnExternalIpCameraTitle:
      "IPカメラ・スマホカメラ(MJPEG/JPEG URL)などの外部ネットワークカメラを追加します",
    btnUploadImage: "画像アップロード",

    maxFacesLabel: "最大検出人数:",
    facesOption10: "10人",
    facesOption25: "25人",
    facesOption50: "50人",
    facesOption75: "75人",
    facesOption100: "100人",
    facesOption150: "150人",
    facesOption200: "200人",

    toggleUniqueMatch: "1対1 人物ロック",
    toggleUniqueMatchTitle:
      "同一フレーム内の複数の人に同じ登録名が重複して割り当てられるのを防ぎます",
    toggleMaskMode: "マスク対応モード",
    toggleMaskModeTitle:
      "目・眉・鼻筋など顔上部の特徴を重視し、マスク着用時でも正確に本人を認識します",
    toggleMesh: "メッシュ表示",
    toggleEmotion: "感情表示",
    toggleEmotionTitle:
      "7種類の感情（喜び・驚き・怒り・悲しみ・恐れ・嫌悪・平常）をリアルタイム検出して表示します",
    toggleCrowdTile: "広角・大人数タイル検出",
    toggleCrowdTileTitle:
      "集合写真や広い教室など、50人以上の小さく写る顔を分割タイル走査で高精細に検出します（大人数検出のため既定で有効。近距離で最大FPSが必要な場合はオフにできます）",

    extCamUrlPlaceholder: "http://192.168.1.100:8080/video (MJPEG) または .../shot.jpg (JPEG)",
    extCamNamePlaceholder: "カメラ名 (例: 教室後方)",
    extCamTypeTitle: "配信形式",
    extCamTypeAuto: "自動判別",
    extCamTypeMjpeg: "MJPEGストリーム",
    extCamTypeSnapshot: "JPEGスナップショット",
    extCamTypeVideo: "HTTP動画 (MP4/WebM)",
    extCamConnectBtn: "接続して追加",
    extCamHintHtml:
      '対応外部カメラ: USB/HDMIキャプチャカメラ（上の「カメラ」欄から選択）／ Android IP Webcam (<code>http://IP:8080/video</code>) ／ DroidCam (<code>http://IP:4747/video</code>) ／ ESP32-CAM・LAN IPカメラ（Basic認証 <code>http://user:pass@IP/...</code> 対応）',

    confidenceLabel: "検出感度",
    thresholdLabel: "一致判定の厳しさ",
    uploadedImageAlt: "アップロード画像のプレビュー",
    stagePlaceholderHtml:
      '<strong>「カメラ起動」</strong>（または<strong>「+ カメラ追加」</strong>で最大4台のマルチカメラ同時監視）か<strong>「画像アップロード」</strong>をクリックしてください。<br/>50人以上の集合写真・教室カメラにも対応。画面上の顔をクリックすると詳細感情を確認できます！',

    metricActiveCameras: "稼働カメラ:",
    metricCameraUnit: "台",
    metricFaceCount: "検出人数:",
    metricEngine: "エンジン:",
    metricRegisteredPeople: "登録人数:",
    metricFps: "FPS:",
    faceCountSelected: "{total} (選択: {active})",

    section1Title: "1. 顔データの登録・キャプチャ",
    personNameLabel: "名前 / ID",
    personNamePlaceholder: "例: 山田 太郎 / Manoj",
    targetFaceLabel: "フレーム内の対象の顔",
    targetFaceFirstOption: "顔 #1 (左端)",
    targetFaceAllOption: "検出された全員",
    targetFaceItemOption: "顔 #{n}",
    targetFaceAllCountOption: "検出された全員 ({count}人)",
    sampleNoteLabel: "顔の向き・マスク状態",
    noteNeutral: "マスクなし・正面（通常）",
    noteMaskedFront: "マスク着用・正面",
    noteSmile: "笑顔・表情あり",
    noteLeftTurn: "やや左向き",
    noteRightTurn: "やや右向き",
    noteLeftProfile: "横顔（左向き）",
    noteRightProfile: "横顔（右向き）",
    btnCaptureSingle: "1枚キャプチャ (Space)",
    btnBurstRegister: "5連写登録（推奨）",
    btnBurstTitle: "推奨：約2秒間で5枚のサンプルを自動撮影し、認識精度を高めます",
    burstProgress: "登録中 ({count}/5) 少し左右へ...",

    section2Title: "2. リアルタイム本人照合・感情解析",
    telemetryIdle: "まだ顔が検出されていません。",
    telemetryWaitingCam: "{label}: フレーム内の顔を待機中...",
    telemetryWaiting: "フレーム内の顔を待機中...",
    telemetryCamBanner: "選択カメラ: {label} ({faces}人 / 全{cams}台合計 {total}人)",
    telemetryQuality: "[画質 {pct}%]",
    telemetryCandidates: "候補 → {list}",
    telemetryFaceTitle: "クリックして顔 #{n} の感情詳細を表示",
    crowdSummaryTitle: "全体感情 ({count}):",
    crowdCountPartial: "{analyzed}/{total}人",
    crowdCountTotal: "{total}人",
    crowdChipCount: "{count}人",
    emotionHeroTitle: "顔 #{n}: {label}",
    blendshapesHeader: "上位ブレンドシェイプ (微表情筋 — 顔 #{n})",

    section3TitlePrefix: "3. 登録済み顔データ (",
    section3TitleSuffix: "件)",
    btnExportJson: "JSON保存",
    btnClearAll: "全削除",
    datasetEmpty:
      "登録データがありません。名前を入力して「5連写登録（推奨）」をクリックしてください。",
    highPrecisionHog: "高精度HOG",
    btnDelete: "削除",

    section4Title: "4. 講義評価・感情アナリティクス（良い・悪い% & 時間推移グラフ）",
    section4Subtitle:
      "講義中の受講者の感情データを一定間隔で記録し、講義の盛り上がり度・満足度（%）をリアルタイム可視化します",
    lectureStatusIdle: "待機中",
    lectureStatusNoFace: "顔が未検出のため記録できません",
    lectureStatusRecording: "● 記録中",
    lectureStatusRecordingProgress: "● 記録中 {time} ({count}件)",
    lectureTitlePlaceholder: "講義タイトル (例: 第1回 AI基礎講義)",
    lectureIntervalLabel: "記録間隔:",
    interval1s: "1秒ごと",
    interval2s: "2秒ごと",
    interval5s: "5秒ごと",
    interval10s: "10秒ごと",
    btnLectureStart: "講義記録を開始",
    btnLectureStop: "記録停止・保存",
    btnLectureSnap: "今すぐ1点記録",
    btnLectureSnapTitle:
      "現在の検出フレームから感情データを1点だけ記録します（画像アップロード時にも利用可）",
    btnExportCsv: "CSV保存",
    btnReset: "リセット",

    kpiScoreLabel: "総合講義評価スコア",
    kpiVerdictNone: "データなし",
    kpiMetaInfo: "サンプル数: {count}件 • 平均人数: {avg}人",
    kpiGoodLabel: "良い / ポジティブ (喜び・驚き)",
    kpiGoodSub: "興味・笑顔・反応あり",
    kpiNeutralLabel: "平常 / 集中 (ニュートラル)",
    kpiNeutralSub: "落ち着いて聴講中",
    kpiBadLabel: "悪い / ネガティブ (悲・怒・恐・嫌)",
    kpiBadSub: "退屈・困惑・不満の兆候",

    legendGood: "良い:",
    legendNeutral: "平常:",
    legendBad: "悪い:",
    chartTimelineTitle: "時間推移グラフ（良い / 平常 / 悪い %）",
    chartElapsed: "経過時間: {time}",
    chartDoughnutTitle: "感情構成比（%）",
    chartModeLabel: "表示:",
    chartModeSentiment: "良い / 平常 / 悪い (3分類)",
    chartModeEmotions: "7感情の詳細 (%)",
    chartGood: "良い (%)",
    chartNeutral: "平常 (%)",
    chartBad: "悪い (%)",

    historyTitlePrefix: "保存済み講義レポート (",
    historyTitleSuffix: "件)",
    btnClearHistory: "履歴を全削除",
    historyEmpty:
      "保存された講義データはまだありません。「講義記録を開始」して終了すると自動保存されます。",
    historyItemScore: "スコア {score}% ({verdict})",
    historyItemMeta:
      "{date} • 良い {good}% / 平常 {neutral}% / 悪い {bad}% • {samples}サンプル (平均{avg}人)",
    btnShowChart: "グラフ表示",

    verdictExcellent: "素晴らしい講義",
    verdictGood: "良好な講義",
    verdictAverage: "普通・標準的",
    verdictPoor: "改善の余地あり",

    camAccessError: "カメラにアクセスできませんでした: {error}",
    extCamInvalidUrl: "有効な http:// または https:// のカメラURLを入力してください。",
    extCamInvalidProtocol: "http:// または https:// のURLのみ対応しています。",
    extCamDefaultLabel: "外部カメラ ({host})",
    camTileZeroFaces: "0人",
    camTileFacesFps: "{count}人 • {fps}fps",
    camTileConnecting: "接続中...",
    camTileStreaming: "受信中",
    camTileError: "接続エラー",
    camTileMirrorTitle: "左右反転を切り替え",
    camTileCloseTitle: "このカメラを閉じる",

    imageLabel: "画像",
    masked: "マスク着用",
    unmasked: "マスクなし",
    bareFaceBadge: "[素顔 {conf}%]",
    maskedBadge: "[マスク {conf}%]",
    maskTagShort: " [マスク]",
    profileTagShort: " 横顔",
    poseRightProfile: "横顔(右)",
    poseLeftProfile: "横顔(左)",
    poseSlightAngle: "やや横向き",
    poseFrontal: "正面",
    engineSsdProfile: "SSD横顔",
    recUnregistered: "未登録",
    recUnknown: "不明",

    defaultPersonName: "人物_1",
    faceSuffix: "顔",
    defaultLectureTitle: "講義レポート {y}/{m}/{d} {hh}:{mm}",

    emoUnknownMasked: "マスク遮蔽",
    emoUnknownAnalyzing: "解析中...",
    modeMaskedOccluded: "遮蔽 (ランドマーク外)",
    modeAnalyzingWait: "感情解析待機中",
    modeFacs52: "52点FACS",
    modeFacs52GeomCnn: "52点FACS + 幾何AU + 補正CNN",
    modeFacs52Geom: "52点FACS + 幾何AU",
    modeFacs52Cnn: "52点FACS + 補正CNN",
    modeCnnMasked: "補正CNN (マスク推定)",
    modeCnn: "補正CNN",
    modeEyeFacsGeomMasked: "目元FACS + 幾何AU (マスク対応)",
    modeEyeFacsMasked: "目元FACS (マスク対応)",
  },

  en: {
    pageTitle: "EmotionGraph — AI Face Recognition & Emotion Studio (Multi/External Cam, 50+ Crowd)",
    appTitle: "EmotionGraph — AI Face Recognition & Emotion Analytics",
    appSubtitle:
      "50–100+ Faces • 478 3D Landmarks • SSD Profile & Multi-Angle • 128D ResNet • 7-Emotion AI • Multi & External IP Cameras",
    statusLoading: "Loading AI models...",
    statusMediaPipeReady: "MediaPipe ready (loading deep recognition models...)",
    statusModelError: "Model load error",
    statusAllModelsReady: "All AI models ready (MediaPipe + SSD Profile + ResNet + EmotionCNN)",
    statusAllModelsReadyNoSsd: "All AI models ready (MediaPipe + ResNet + EmotionCNN)",
    statusResNetSsdReady: "All AI models ready (MediaPipe + SSD Profile + 128D ResNet)",
    statusResNetFacsReady: "All AI models ready (MediaPipe + 128D ResNet + FACS Emotion)",
    statusHybridFallback: "Models ready (MediaPipe + SSD/HOG + EmotionCNN)",
    statusHogFacsFallback: "Models ready (MediaPipe + HOG + FACS Emotion)",
    statusNoExtraCamera: "No additional unused camera detected",
    statusWaitingCrowdModels: "Waiting for AI models • Scanning crowd...",
    statusScanningCrowd: "Scanning crowd with AI...",
    initError: "Initialization error: {error}",

    detectorBase: "MediaPipe + ResNet-128D",
    detectorAll: "MP + SSD Profile + ResNet-128D + EmotionCNN",
    detectorResNetCnn: "MP + ResNet-128D + EmotionCNN",
    detectorResNetSsdFacs: "MP + SSD Profile + ResNet-128D + FACS",
    detectorResNetFacs: "MP + ResNet-128D + FACS",
    detectorHogPrefix: "MP",
    detectorSsdPart: " + SSD Profile",
    detectorHogPart: " + HOG",
    detectorCnnPart: " + EmotionCNN",
    detectorFacsPart: " + FACS",
    detectorHogFacs: "MP + HOG + FACS",

    btnStartCamera: "Start Camera",
    btnStopCamera: "Stop Camera",
    btnStopAllCameras: "Stop All Cameras",
    cameraLabel: "Camera:",
    cameraSelectTitle: "Select a camera device to start",
    cameraDefaultOption: "Default Camera",
    cameraNotDetected: "No camera detected",
    cameraNumbered: "Camera {n}",
    refreshCamerasTitle: "Rescan connected cameras",
    btnAddCamera: "+ Add Camera",
    btnAddCameraTitle: "Add another simultaneous camera feed (up to 4)",
    btnExternalIpCamera: "External IP Cam",
    btnExternalIpCameraTitle:
      "Add an external network / smartphone IP camera (MJPEG / JPEG / HTTP URL)",
    btnUploadImage: "Upload Image",

    maxFacesLabel: "Max Faces:",
    facesOption10: "10",
    facesOption25: "25",
    facesOption50: "50",
    facesOption75: "75",
    facesOption100: "100",
    facesOption150: "150",
    facesOption200: "200",

    toggleUniqueMatch: "1-to-1 ID Lock",
    toggleUniqueMatchTitle:
      "Prevents the same registered person from being assigned to multiple faces in one frame",
    toggleMaskMode: "Mask-Aware Mode",
    toggleMaskModeTitle:
      "Prioritizes upper-face periocular features (eyes, brows, nose bridge) for masked recognition",
    toggleMesh: "Show Mesh",
    toggleEmotion: "Show Emotion",
    toggleEmotionTitle:
      "Detects and overlays 7 emotions (Happy, Surprised, Angry, Sad, Fearful, Disgusted, Neutral) in real time",
    toggleCrowdTile: "Wide / Crowd Tile Scan",
    toggleCrowdTileTitle:
      "Splits wide-angle or classroom feeds into overlapping tiles to detect 50+ small faces (enabled by default; disable for max close-up FPS)",

    extCamUrlPlaceholder: "http://192.168.1.100:8080/video (MJPEG) or .../shot.jpg (JPEG)",
    extCamNamePlaceholder: "Camera name (e.g. Room Rear)",
    extCamTypeTitle: "Stream format",
    extCamTypeAuto: "Auto-detect",
    extCamTypeMjpeg: "MJPEG Stream",
    extCamTypeSnapshot: "JPEG Snapshot",
    extCamTypeVideo: "HTTP Video (MP4/WebM)",
    extCamConnectBtn: "Connect & Add",
    extCamHintHtml:
      'Supported external cameras: USB/HDMI capture cards (select in Camera above) / Android IP Webcam (<code>http://IP:8080/video</code>) / DroidCam (<code>http://IP:4747/video</code>) / ESP32-CAM &amp; LAN IP cameras (Basic Auth <code>http://user:pass@IP/...</code> supported)',

    confidenceLabel: "Detection Sensitivity",
    thresholdLabel: "Match Strictness",
    uploadedImageAlt: "Uploaded image preview",
    stagePlaceholderHtml:
      'Click <strong>Start Camera</strong> (or <strong>+ Add Camera</strong> for up to 4 simultaneous feeds) or <strong>Upload Image</strong>.<br/>Supports 50+ face group photos and classrooms. Click any detected face to inspect detailed emotions!',

    metricActiveCameras: "Active Cams:",
    metricCameraUnit: "",
    metricFaceCount: "Faces:",
    metricEngine: "Engine:",
    metricRegisteredPeople: "Enrolled:",
    metricFps: "FPS:",
    faceCountSelected: "{total} (Selected: {active})",

    section1Title: "1. Enroll & Capture Face Data",
    personNameLabel: "Name / ID",
    personNamePlaceholder: "e.g. Taro Yamada / Manoj",
    targetFaceLabel: "Target Face in Frame",
    targetFaceFirstOption: "Face #1 (Leftmost)",
    targetFaceAllOption: "All Detected Faces",
    targetFaceItemOption: "Face #{n}",
    targetFaceAllCountOption: "All Detected ({count})",
    sampleNoteLabel: "Head Pose / Mask State",
    noteNeutral: "Unmasked • Frontal (Normal)",
    noteMaskedFront: "Masked • Frontal",
    noteSmile: "Smiling / Expressive",
    noteLeftTurn: "Slight Left Turn",
    noteRightTurn: "Slight Right Turn",
    noteLeftProfile: "Side Profile (Left)",
    noteRightProfile: "Side Profile (Right)",
    btnCaptureSingle: "Capture 1 (Space)",
    btnBurstRegister: "5-Shot Burst (Recommended)",
    btnBurstTitle: "Recommended: captures 5 samples over ~2s to boost recognition accuracy",
    burstProgress: "Capturing ({count}/5) Turn slightly...",

    section2Title: "2. Live Identity & Emotion Telemetry",
    telemetryIdle: "No faces detected yet.",
    telemetryWaitingCam: "{label}: Waiting for faces in frame...",
    telemetryWaiting: "Waiting for faces in frame...",
    telemetryCamBanner: "Selected Cam: {label} ({faces} faces / {total} total across {cams} cams)",
    telemetryQuality: "[Quality {pct}%]",
    telemetryCandidates: "Candidates → {list}",
    telemetryFaceTitle: "Click to view detailed emotions for Face #{n}",
    crowdSummaryTitle: "Group Emotions ({count}):",
    crowdCountPartial: "{analyzed}/{total}",
    crowdCountTotal: "{total} faces",
    crowdChipCount: "{count}",
    emotionHeroTitle: "Face #{n}: {label}",
    blendshapesHeader: "Top Blendshapes (Facial Muscles — Face #{n})",

    section3TitlePrefix: "3. Enrolled Faces (",
    section3TitleSuffix: ")",
    btnExportJson: "Export JSON",
    btnClearAll: "Clear All",
    datasetEmpty:
      'No enrolled faces yet. Enter a Name / ID and click "5-Shot Burst (Recommended)".',
    highPrecisionHog: "High-Precision HOG",
    btnDelete: "Delete",

    section4Title: "4. Lecture Engagement & Emotion Analytics (Good / Bad % & Timeline)",
    section4Subtitle:
      "Records audience emotions at fixed intervals during a lecture and visualizes engagement & sentiment (%) in real time",
    lectureStatusIdle: "Idle",
    lectureStatusNoFace: "No faces detected to record",
    lectureStatusRecording: "● Recording",
    lectureStatusRecordingProgress: "● Recording {time} ({count} pts)",
    lectureTitlePlaceholder: "Lecture title (e.g. Week 1 AI Foundations)",
    lectureIntervalLabel: "Interval:",
    interval1s: "Every 1s",
    interval2s: "Every 2s",
    interval5s: "Every 5s",
    interval10s: "Every 10s",
    btnLectureStart: "Start Recording",
    btnLectureStop: "Stop & Save",
    btnLectureSnap: "Record 1 Point Now",
    btnLectureSnapTitle:
      "Record a single emotion snapshot from the current frame (works for uploaded images too)",
    btnExportCsv: "Export CSV",
    btnReset: "Reset",

    kpiScoreLabel: "Overall Lecture Score",
    kpiVerdictNone: "No Data",
    kpiMetaInfo: "Samples: {count} • Avg Faces: {avg}",
    kpiGoodLabel: "Good / Positive (Happy, Surprised)",
    kpiGoodSub: "Engaged, smiling, responsive",
    kpiNeutralLabel: "Neutral / Attentive",
    kpiNeutralSub: "Calm, focused listening",
    kpiBadLabel: "Bad / Negative (Sad, Angry, Fear, Disgust)",
    kpiBadSub: "Signs of boredom, confusion, or fatigue",

    legendGood: "Good:",
    legendNeutral: "Neutral:",
    legendBad: "Bad:",
    chartTimelineTitle: "Timeline (Good / Neutral / Bad %)",
    chartElapsed: "Elapsed: {time}",
    chartDoughnutTitle: "Emotion Breakdown (%)",
    chartModeLabel: "View:",
    chartModeSentiment: "Good / Neutral / Bad (3-Class)",
    chartModeEmotions: "All 7 Emotions (%)",
    chartGood: "Good (%)",
    chartNeutral: "Neutral (%)",
    chartBad: "Bad (%)",

    historyTitlePrefix: "Saved Lecture Reports (",
    historyTitleSuffix: ")",
    btnClearHistory: "Clear History",
    historyEmpty:
      'No saved lecture sessions yet. Click "Start Recording" and stop when done to auto-save.',
    historyItemScore: "Score {score}% ({verdict})",
    historyItemMeta:
      "{date} • Good {good}% / Neutral {neutral}% / Bad {bad}% • {samples} samples (Avg {avg} faces)",
    btnShowChart: "View Chart",

    verdictExcellent: "Excellent Lecture",
    verdictGood: "Good Lecture",
    verdictAverage: "Average / Neutral",
    verdictPoor: "Needs Improvement",

    camAccessError: "Could not access camera: {error}",
    extCamInvalidUrl: "Please enter a valid http:// or https:// camera URL.",
    extCamInvalidProtocol: "Only http:// and https:// URLs are supported.",
    extCamDefaultLabel: "External Cam ({host})",
    camTileZeroFaces: "0 faces",
    camTileFacesFps: "{count} faces • {fps}fps",
    camTileConnecting: "Connecting...",
    camTileStreaming: "Streaming",
    camTileError: "Connection Error",
    camTileMirrorTitle: "Toggle horizontal mirror",
    camTileCloseTitle: "Close this camera",

    imageLabel: "Image",
    masked: "Masked",
    unmasked: "Unmasked",
    bareFaceBadge: "[Unmasked {conf}%]",
    maskedBadge: "[Masked {conf}%]",
    maskTagShort: " [Mask]",
    profileTagShort: " Profile",
    poseRightProfile: "Right Profile",
    poseLeftProfile: "Left Profile",
    poseSlightAngle: "Slight Angle",
    poseFrontal: "Frontal",
    engineSsdProfile: "SSD Profile",
    recUnregistered: "Unregistered",
    recUnknown: "Unknown",

    defaultPersonName: "Person_1",
    faceSuffix: "Face",
    defaultLectureTitle: "Lecture Report {y}/{m}/{d} {hh}:{mm}",

    emoUnknownMasked: "Masked",
    emoUnknownAnalyzing: "Analyzing...",
    modeMaskedOccluded: "Occluded (Outside landmarks)",
    modeAnalyzingWait: "Waiting for emotion analysis",
    modeFacs52: "52-pt FACS",
    modeFacs52GeomCnn: "52-pt FACS + Geom AU + Calibrated CNN",
    modeFacs52Geom: "52-pt FACS + Geom AU",
    modeFacs52Cnn: "52-pt FACS + Calibrated CNN",
    modeCnnMasked: "Calibrated CNN (Mask Est.)",
    modeCnn: "Calibrated CNN",
    modeEyeFacsGeomMasked: "Eye FACS + Geom AU (Mask-Aware)",
    modeEyeFacsMasked: "Eye FACS (Mask-Aware)",
  },
};

function loadInitialLang() {
  try {
    const saved = localStorage.getItem(LANG_STORAGE_KEY);
    if (saved === "ja" || saved === "en") return saved;
  } catch {
    // Ignore storage access errors
  }
  return "ja";
}

let currentLang = loadInitialLang();

export function getLang() {
  return currentLang;
}

export function setLang(lang) {
  const next = lang === "en" ? "en" : "ja";
  currentLang = next;
  try {
    localStorage.setItem(LANG_STORAGE_KEY, next);
  } catch {
    // Ignore storage access errors
  }
  if (typeof document !== "undefined") {
    document.documentElement.lang = next;
    document.title = t("pageTitle");
  }
  return currentLang;
}

export function t(key, params = {}) {
  const dict = TRANSLATIONS[currentLang] || TRANSLATIONS.ja;
  let template = dict[key] ?? TRANSLATIONS.ja[key] ?? key;
  for (const [k, v] of Object.entries(params)) {
    template = template.replaceAll(`{${k}}`, String(v));
  }
  return template;
}

export function applyStaticTranslations(root = document) {
  if (!root) return;
  root.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n;
    if (key) el.textContent = t(key);
  });
  root.querySelectorAll("[data-i18n-html]").forEach((el) => {
    const key = el.dataset.i18nHtml;
    if (key) el.innerHTML = t(key);
  });
  root.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    const key = el.dataset.i18nPlaceholder;
    if (key) el.placeholder = t(key);
  });
  root.querySelectorAll("[data-i18n-title]").forEach((el) => {
    const key = el.dataset.i18nTitle;
    if (key) el.title = t(key);
  });
  root.querySelectorAll("[data-i18n-alt]").forEach((el) => {
    const key = el.dataset.i18nAlt;
    if (key) el.alt = t(key);
  });
}

export function getLocale() {
  return currentLang === "en" ? "en-US" : "ja-JP";
}

export function getEmotionLabel(emo) {
  if (!emo) return "";
  if (emo.key === "unknown") {
    return currentLang === "en"
      ? emo.labelEn || t("emoUnknownAnalyzing")
      : emo.labelJa || t("emoUnknownAnalyzing");
  }
  return currentLang === "en" ? emo.labelEn || emo.labelJa || "" : emo.labelJa || emo.labelEn || "";
}

export function getEmotionDisplayPair(emo) {
  if (!emo) return "";
  if (currentLang === "en") {
    return emo.labelEn || emo.labelJa || "";
  }
  if (emo.labelJa && emo.labelEn && emo.labelJa !== emo.labelEn) {
    return `${emo.labelJa} (${emo.labelEn})`;
  }
  return emo.labelJa || emo.labelEn || "";
}

const MODE_KEY_MAP = {
  maskedOccluded: "modeMaskedOccluded",
  analyzingWait: "modeAnalyzingWait",
  facs52: "modeFacs52",
  facs52GeomCnn: "modeFacs52GeomCnn",
  facs52Geom: "modeFacs52Geom",
  facs52Cnn: "modeFacs52Cnn",
  cnnMasked: "modeCnnMasked",
  cnn: "modeCnn",
  eyeFacsGeomMasked: "modeEyeFacsGeomMasked",
  eyeFacsMasked: "modeEyeFacsMasked",
};

export function getEmotionModeLabel(modeKeyOrEmo) {
  if (modeKeyOrEmo && typeof modeKeyOrEmo === "object") {
    const k = modeKeyOrEmo.modeKey;
    if (k && MODE_KEY_MAP[k]) return t(MODE_KEY_MAP[k]);
    return modeKeyOrEmo.modeLabel || "";
  }
  if (typeof modeKeyOrEmo === "string" && MODE_KEY_MAP[modeKeyOrEmo]) {
    return t(MODE_KEY_MAP[modeKeyOrEmo]);
  }
  return "";
}

export function getPoseLabel(pose) {
  if (!pose) return t("poseFrontal");
  const yawDeg = Number(pose.yawDeg || 0);
  const absYaw = Math.abs(yawDeg);
  if (absYaw >= 52) {
    return yawDeg > 0 ? t("poseRightProfile") : t("poseLeftProfile");
  }
  if (absYaw >= 30) {
    return t("poseSlightAngle");
  }
  return t("poseFrontal");
}

export function getVerdictLabel(verdictClass, hasData = true) {
  if (!hasData || !verdictClass) return t("kpiVerdictNone");
  switch (verdictClass) {
    case "excellent":
      return t("verdictExcellent");
    case "good":
      return t("verdictGood");
    case "average":
      return t("verdictAverage");
    case "poor":
      return t("verdictPoor");
    default:
      return t("kpiVerdictNone");
  }
}

export function formatBlendshapeEnglish(categoryName) {
  if (!categoryName) return "";
  return String(categoryName)
    .replace(/^_+/, "")
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replace(/^./, (c) => c.toUpperCase());
}

export function getBlendshapeLabel(categoryName, jaMap) {
  if (currentLang === "en") {
    return formatBlendshapeEnglish(categoryName);
  }
  return (jaMap && jaMap[categoryName]) || categoryName;
}
