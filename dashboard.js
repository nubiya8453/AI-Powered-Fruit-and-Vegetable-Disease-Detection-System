(() => {
  const els = {
    uploadTabBtn: document.getElementById("uploadTabBtn"),
    webcamTabBtn: document.getElementById("webcamTabBtn"),
    uploadPane: document.getElementById("uploadPane"),
    webcamPane: document.getElementById("webcamPane"),
    dropzone: document.getElementById("dropzone"),
    dropzoneEmpty: document.getElementById("dropzoneEmpty"),
    fileInput: document.getElementById("fileInput"),
    previewImg: document.getElementById("previewImg"),
    clearUploadBtn: document.getElementById("clearUploadBtn"),
    uploadError: document.getElementById("uploadError"),
    loadingIndicator: document.getElementById("loadingIndicator"),
    humanAlertCard: document.getElementById("humanAlertCard"),
    noProduceCard: document.getElementById("noProduceCard"),
    noProduceMsg: document.getElementById("noProduceMsg"),
    resultEmpty: document.getElementById("resultEmpty"),
    resultContent: document.getElementById("resultContent"),
    inferenceLatency: document.getElementById("inferenceLatency"),
    resProduce: document.getElementById("resProduce"),
    resRawLabel: document.getElementById("resRawLabel"),
    resConditionBadge: document.getElementById("resConditionBadge"),
    resConfidence: document.getElementById("resConfidence"),
    resHealthyPct: document.getElementById("resHealthyPct"),
    resUnhealthyPct: document.getElementById("resUnhealthyPct"),
    resHealthyBar: document.getElementById("resHealthyBar"),
    resUnhealthyBar: document.getElementById("resUnhealthyBar"),
    recentHistoryGrid: document.getElementById("recentHistoryGrid"),
  };

  function hideAllResultStates() {
    els.loadingIndicator.classList.add("hidden");
    els.humanAlertCard.classList.add("hidden");
    els.noProduceCard.classList.add("hidden");
    els.resultEmpty.classList.add("hidden");
    els.resultContent.classList.add("hidden");
  }

  function showLoading() {
    hideAllResultStates();
    els.loadingIndicator.classList.remove("hidden");
  }

  function resetResultCards() {
    hideAllResultStates();
    els.inferenceLatency.classList.add("hidden");
    els.resultEmpty.classList.remove("hidden");
  }

  function showHumanDetected() {
    hideAllResultStates();
    els.inferenceLatency.classList.add("hidden");
    els.humanAlertCard.classList.remove("hidden");
  }

  function showNoProduce(message) {
    hideAllResultStates();
    els.inferenceLatency.classList.add("hidden");
    els.noProduceMsg.textContent =
      message || "Camera could not clearly detect a fruit or vegetable.";
    els.noProduceCard.classList.remove("hidden");
  }

  function showPredictionResult(data) {
    hideAllResultStates();
    els.resultContent.classList.remove("hidden");
    if (typeof data.inference_ms === "number") {
      els.inferenceLatency.textContent = `${data.inference_ms} ms`;
      els.inferenceLatency.classList.remove("hidden");
    }

    const top = data.top_prediction;
    const hb = data.health_breakdown;
    const isHealthy = top.condition.toLowerCase() === "healthy";

    els.resProduce.textContent = top.produce;
    els.resRawLabel.textContent = `Class #${top.index} (${top.label})`;
    els.resConditionBadge.textContent = isHealthy ? "Healthy" : "Rotten";
    els.resConditionBadge.className = "cond-badge " + (isHealthy ? "healthy" : "rotten");
    els.resConfidence.textContent = `${top.confidence_pct.toFixed(2)}%`;

    els.resHealthyPct.textContent = `${hb.healthy_pct.toFixed(2)}%`;
    els.resUnhealthyPct.textContent = `${hb.unhealthy_pct.toFixed(2)}%`;
    els.resHealthyBar.style.width = `${Math.max(0, Math.min(100, hb.healthy_pct))}%`;
    els.resUnhealthyBar.style.width = `${Math.max(0, Math.min(100, hb.unhealthy_pct))}%`;
  }

  function prependHistoryItem(item) {
    if (!item || !els.recentHistoryGrid) return;
    const note = document.getElementById("noHistoryNote");
    if (note) note.remove();

    const article = document.createElement("article");
    article.className = "history-tile";
    const condClass = item.condition === "Healthy" ? "healthy" : "rotten";
    article.innerHTML = `
      <img src="${item.image_url}" alt="${item.produce_name}" loading="lazy" />
      <div class="history-tile-body">
        <div class="history-tile-top">
          <strong>${item.produce_name}</strong>
          <span class="cond-badge sm ${condClass}">${item.condition}</span>
        </div>
        <div class="history-meta">${Number(item.confidence).toFixed(2)}% confidence · ${item.source}</div>
        <div class="history-time">${item.created_at}</div>
      </div>
    `;
    els.recentHistoryGrid.prepend(article);
    while (els.recentHistoryGrid.children.length > 6) {
      els.recentHistoryGrid.lastElementChild.remove();
    }
  }

  window.ProduceUI = {
    showLoading,
    resetResultCards,
    showHumanDetected,
    showNoProduce,
    showPredictionResult,
    prependHistoryItem,
  };

  function showUploadError(msg) {
    els.uploadError.textContent = msg;
    els.uploadError.classList.remove("hidden");
  }

  function clearUploadError() {
    els.uploadError.textContent = "";
    els.uploadError.classList.add("hidden");
  }

  function switchTab(mode) {
    const isUpload = mode === "upload";
    els.uploadTabBtn.classList.toggle("active", isUpload);
    els.webcamTabBtn.classList.toggle("active", !isUpload);
    els.uploadTabBtn.setAttribute("aria-selected", String(isUpload));
    els.webcamTabBtn.setAttribute("aria-selected", String(!isUpload));
    els.uploadPane.classList.toggle("hidden", !isUpload);
    els.webcamPane.classList.toggle("hidden", isUpload);
    if (isUpload && window.WebcamController) {
      window.WebcamController.stop();
    }
  }

  els.uploadTabBtn.addEventListener("click", () => switchTab("upload"));
  els.webcamTabBtn.addEventListener("click", () => switchTab("webcam"));

  function resetUpload() {
    clearUploadError();
    els.previewImg.src = "";
    els.previewImg.classList.add("hidden");
    els.dropzoneEmpty.classList.remove("hidden");
    els.clearUploadBtn.disabled = true;
    els.fileInput.value = "";
    resetResultCards();
  }

  async function uploadAndPredict(file) {
    clearUploadError();
    const ext = (file.name || "").split(".").pop().toLowerCase();
    if (file.name && !["jpg", "jpeg", "png"].includes(ext)) {
      showUploadError("Unsupported file format. Please upload a JPG, JPEG, or PNG image.");
      return;
    }

    const previewUrl = URL.createObjectURL(file);
    els.previewImg.src = previewUrl;
    els.previewImg.classList.remove("hidden");
    els.dropzoneEmpty.classList.add("hidden");
    els.clearUploadBtn.disabled = false;

    showLoading();
    const formData = new FormData();
    formData.append("file", file);
    formData.append("source", "upload");

    try {
      const res = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || `Request failed (${res.status})`);
      }
      if (data.human_detected) {
        showHumanDetected();
        return;
      }
      showPredictionResult(data);
      if (data.history_item) {
        prependHistoryItem(data.history_item);
      }
    } catch (err) {
      resetResultCards();
      showUploadError(err.message);
    }
  }

  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.fileInput.click();
    }
  });

  els.fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) uploadAndPredict(file);
  });

  els.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
  els.dropzone.addEventListener("dragleave", () => {
    els.dropzone.classList.remove("dragover");
  });
  els.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) uploadAndPredict(file);
  });

  window.addEventListener("paste", (e) => {
    if (els.uploadPane.classList.contains("hidden")) return;
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const blob = item.getAsFile();
        if (blob) {
          const named = new File([blob], "pasted_image.png", { type: blob.type || "image/png" });
          uploadAndPredict(named);
        }
        break;
      }
    }
  });

  els.clearUploadBtn.addEventListener("click", resetUpload);
})();
