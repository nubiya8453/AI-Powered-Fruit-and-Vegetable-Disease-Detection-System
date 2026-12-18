/**
 * Live Webcam Detection + Independent MediaPipe Human Guard.
 *
 * Uses @mediapipe/tasks-vision (ObjectDetector + FaceDetector) directly on the
 * live <video> stream when available, and always enforces server-side ONNX human
 * detection before any frame reaches the untouched fruit/vegetable CNN.
 */

const HUMAN_MSG = "Human Detected! Please Show a Fruit or Vegetable.";

const els = {
  startCameraBtn: document.getElementById("startCameraBtn"),
  stopCameraBtn: document.getElementById("stopCameraBtn"),
  captureCameraBtn: document.getElementById("captureCameraBtn"),
  autoScanToggle: document.getElementById("autoScanToggle"),
  webcamPlaceholder: document.getElementById("webcamPlaceholder"),
  webcamVideo: document.getElementById("webcamVideo"),
  webcamCanvas: document.getElementById("webcamCanvas"),
  humanOverlay: document.getElementById("humanOverlay"),
  detectorStateText: document.getElementById("detectorStateText"),
  webcamScanStatus: document.getElementById("webcamScanStatus"),
  webcamError: document.getElementById("webcamError"),
};

let mediaStream = null;
let autoScanTimer = null;
let scanBusy = false;
let faceDetector = null;
let objectDetector = null;
let mediapipeState = "idle";

async function initMediaPipeDetectors() {
  if (mediapipeState === "ready" || mediapipeState === "loading") return;
  mediapipeState = "loading";
  els.detectorStateText.textContent = "Human Guard: Loading MediaPipe + ONNX…";

  try {
    const vision = await import(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm"
    );
    const fileset = await vision.FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    faceDetector = await vision.FaceDetector.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
      },
      runningMode: "IMAGE",
      minDetectionConfidence: 0.55,
    });

    objectDetector = await vision.ObjectDetector.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite",
      },
      runningMode: "IMAGE",
      scoreThreshold: 0.45,
      categoryAllowlist: ["person"],
    });

    mediapipeState = "ready";
    els.detectorStateText.textContent = "Human Guard: MediaPipe + ONNX Active";
  } catch (err) {
    mediapipeState = "fallback";
    els.detectorStateText.textContent = "Human Guard: Server ONNX Active";
    console.warn("MediaPipe browser initialization fell back to server ONNX:", err);
  }
}

function detectHumanWithMediaPipe(canvas) {
  if (mediapipeState !== "ready") return false;
  try {
    if (faceDetector) {
      const faces = faceDetector.detect(canvas);
      if (faces?.detections?.length > 0) return true;
    }
    if (objectDetector) {
      const objs = objectDetector.detect(canvas);
      const hasPerson = (objs?.detections || []).some((det) =>
        (det.categories || []).some(
          (cat) => String(cat.categoryName || "").toLowerCase() === "person"
        )
      );
      if (hasPerson) return true;
    }
  } catch (err) {
    console.warn("MediaPipe frame check failed:", err);
  }
  return false;
}

function showWebcamError(msg) {
  els.webcamError.textContent = msg;
  els.webcamError.classList.remove("hidden");
}

function clearWebcamError() {
  els.webcamError.textContent = "";
  els.webcamError.classList.add("hidden");
}

function captureFrameDataUrl() {
  const video = els.webcamVideo;
  if (!video.videoWidth || !video.videoHeight) return null;
  const canvas = els.webcamCanvas;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.9);
}

async function processWebcamFrame({ saveHistory }) {
  if (!mediaStream || scanBusy) return;
  const dataUrl = captureFrameDataUrl();
  if (!dataUrl) return;

  scanBusy = true;
  try {
    // Stage 1: Client-side MediaPipe person/face guard (never calls CNN if human present)
    if (detectHumanWithMediaPipe(els.webcamCanvas)) {
      els.humanOverlay.textContent = HUMAN_MSG;
      els.humanOverlay.classList.remove("hidden");
      els.webcamScanStatus.textContent = "Human detected — CNN blocked";
      window.ProduceUI?.showHumanDetected();
      return;
    }

    if (saveHistory) {
      window.ProduceUI?.showLoading();
    }

    // Stage 2: Server checks ONNX human detector first, then runs CNN only if no human
    const res = await fetch("/api/webcam-frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image: dataUrl,
        client_human_detected: false,
        save_history: saveHistory,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

    if (data.status === "human_detected" || data.human_detected) {
      els.humanOverlay.textContent = HUMAN_MSG;
      els.humanOverlay.classList.remove("hidden");
      els.webcamScanStatus.textContent = "Human detected — CNN blocked";
      window.ProduceUI?.showHumanDetected();
      return;
    }

    els.humanOverlay.classList.add("hidden");
    if (data.status === "no_produce") {
      els.webcamScanStatus.textContent = "No fruit or vegetable detected";
      window.ProduceUI?.showNoProduce(data.message);
      return;
    }

    if (data.status === "ok" && data.prediction) {
      const top = data.prediction.top_prediction;
      els.webcamScanStatus.textContent = `Detected: ${top.produce} (${top.condition})`;
      window.ProduceUI?.showPredictionResult(data.prediction);
      if (data.history_item) {
        window.ProduceUI?.prependHistoryItem(data.history_item);
      }
    }
  } catch (err) {
    els.webcamScanStatus.textContent = `Error: ${err.message}`;
  } finally {
    scanBusy = false;
  }
}

function startAutoScanLoop() {
  stopAutoScanLoop();
  if (!els.autoScanToggle.checked || !mediaStream) return;
  autoScanTimer = window.setInterval(() => {
    processWebcamFrame({ saveHistory: false });
  }, 950);
}

function stopAutoScanLoop() {
  if (autoScanTimer !== null) {
    window.clearInterval(autoScanTimer);
    autoScanTimer = null;
  }
}

async function openCameraStream() {
  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
    throw new Error("Webcam API is unavailable in this browser.");
  }
  try {
    return await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } },
      audio: false,
    });
  } catch (err) {
    if (err && (err.name === "OverconstrainedError" || err.name === "NotFoundError")) {
      return await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }
    throw err;
  }
}

async function startCamera() {
  clearWebcamError();
  els.startCameraBtn.disabled = true;
  els.startCameraBtn.textContent = "Starting…";
  try {
    initMediaPipeDetectors();
    mediaStream = await openCameraStream();
    els.webcamVideo.srcObject = mediaStream;
    await els.webcamVideo.play().catch(() => {});

    els.webcamPlaceholder.classList.add("hidden");
    els.webcamVideo.classList.remove("hidden");
    els.startCameraBtn.classList.add("hidden");
    els.stopCameraBtn.classList.remove("hidden");
    els.captureCameraBtn.classList.remove("hidden");
    els.webcamScanStatus.textContent = "Camera live";
    startAutoScanLoop();
  } catch (err) {
    stopCamera();
    const detail =
      err?.name === "NotAllowedError"
        ? "Webcam permission was denied. Allow camera access in your browser settings and try again."
        : `Could not start webcam (${err?.name || "Error"}: ${err?.message || "unavailable"}).`;
    showWebcamError(detail);
  } finally {
    els.startCameraBtn.disabled = false;
    els.startCameraBtn.textContent = "Start Camera";
  }
}

function stopCamera() {
  stopAutoScanLoop();
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
    mediaStream = null;
  }
  els.webcamVideo.srcObject = null;
  els.webcamVideo.classList.add("hidden");
  els.webcamPlaceholder.classList.remove("hidden");
  els.humanOverlay.classList.add("hidden");
  els.stopCameraBtn.classList.add("hidden");
  els.captureCameraBtn.classList.add("hidden");
  els.startCameraBtn.classList.remove("hidden");
  els.webcamScanStatus.textContent = "Camera off";
}

els.startCameraBtn.addEventListener("click", startCamera);
els.stopCameraBtn.addEventListener("click", stopCamera);
els.captureCameraBtn.addEventListener("click", () => {
  processWebcamFrame({ saveHistory: true });
});
els.autoScanToggle.addEventListener("change", () => {
  if (els.autoScanToggle.checked) {
    startAutoScanLoop();
  } else {
    stopAutoScanLoop();
  }
});

window.WebcamController = {
  start: startCamera,
  stop: stopCamera,
};
