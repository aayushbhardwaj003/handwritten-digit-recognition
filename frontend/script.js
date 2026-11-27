(() => {
  "use strict";

  const canvas = document.getElementById("digitCanvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const canvasPlaceholder = document.getElementById("canvasPlaceholder");
  const canvasAlert = document.getElementById("canvasAlert");
  const canvasAlertText = document.getElementById("canvasAlertText");

  const drawToolBtn = document.getElementById("drawToolBtn");
  const eraseToolBtn = document.getElementById("eraseToolBtn");
  const brushSizeRange = document.getElementById("brushSizeRange");
  const brushSizeValue = document.getElementById("brushSizeValue");
  const undoBtn = document.getElementById("undoBtn");
  const clearBtn = document.getElementById("clearBtn");
  const predictBtn = document.getElementById("predictBtn");
  const predictBtnLabel = document.getElementById("predictBtnLabel");

  const predictionHero = document.getElementById("predictionHero");
  const predictedDigitEl = document.getElementById("predictedDigit");
  const confidencePercentEl = document.getElementById("confidencePercent");
  const confidenceFillEl = document.getElementById("confidenceFill");
  const predictionSummaryText = document.getElementById("predictionSummaryText");
  const latencyBadge = document.getElementById("latencyBadge");
  const segmentedDigitsStrip = document.getElementById("segmentedDigitsStrip");
  const segmentCountLabel = document.getElementById("segmentCountLabel");
  const probChartTitle = document.getElementById("probChartTitle");
  const probabilityChartEl = document.getElementById("probabilityChart");

  const modelStatusPill = document.getElementById("modelStatusPill");
  const heroMlpAcc = document.getElementById("heroMlpAcc");
  const metricsErrorBanner = document.getElementById("metricsErrorBanner");

  const mobileMenuBtn = document.getElementById("mobileMenuBtn");
  const navLinks = document.getElementById("navLinks");

  // State
  let isDrawing = false;
  let activePointerId = null;
  let lastPoint = null;
  let currentTool = "draw"; // "draw" | "erase"
  let brushSize = Number(brushSizeRange.value) || 14;
  let hasDrawn = false;
  let strokeHistory = [];
  let loadedMetrics = null;
  let activeCmModel = "mlp";
  let lastPredictionDigits = [];
  let selectedDigitIndex = 0;

  function initCanvas() {
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    strokeHistory = [ctx.getImageData(0, 0, canvas.width, canvas.height)];
    hasDrawn = false;
    updatePlaceholder();
  }

  function updatePlaceholder() {
    canvasPlaceholder.classList.toggle("hidden-overlay", hasDrawn);
  }

  function showAlert(message) {
    canvasAlertText.textContent = message;
    canvasAlert.classList.remove("hidden");
  }

  function hideAlert() {
    canvasAlert.classList.add("hidden");
  }

  function getCanvasCoords(event) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (event.clientX - rect.left) * scaleX,
      y: (event.clientY - rect.top) * scaleY,
    };
  }

  function checkCanvasHasInk() {
    const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
    let brightPixels = 0;
    for (let i = 0; i < data.length; i += 4) {
      if (data[i] > 20 || data[i + 1] > 20 || data[i + 2] > 20) {
        brightPixels++;
        if (brightPixels >= 12) return true;
      }
    }
    return false;
  }

  function startStroke(event) {
    if (event.button !== undefined && event.button !== 0 && event.pointerType === "mouse") {
      return;
    }
    event.preventDefault();
    canvas.setPointerCapture(event.pointerId);
    activePointerId = event.pointerId;
    isDrawing = true;
    hideAlert();

    const pt = getCanvasCoords(event);
    lastPoint = pt;

    ctx.strokeStyle = currentTool === "draw" ? "#ffffff" : "#000000";
    ctx.fillStyle = currentTool === "draw" ? "#ffffff" : "#000000";
    ctx.lineWidth = currentTool === "draw" ? brushSize : Math.max(brushSize + 8, 22);

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, ctx.lineWidth / 2, 0, Math.PI * 2);
    ctx.fill();

    if (currentTool === "draw") {
      hasDrawn = true;
      updatePlaceholder();
    }
  }

  function moveStroke(event) {
    if (!isDrawing || event.pointerId !== activePointerId) return;
    event.preventDefault();

    const pt = getCanvasCoords(event);
    ctx.beginPath();
    ctx.moveTo(lastPoint.x, lastPoint.y);
    const midX = (lastPoint.x + pt.x) / 2;
    const midY = (lastPoint.y + pt.y) / 2;
    ctx.quadraticCurveTo(lastPoint.x, lastPoint.y, midX, midY);
    ctx.lineTo(pt.x, pt.y);
    ctx.stroke();

    lastPoint = pt;
  }

  function endStroke(event) {
    if (!isDrawing || event.pointerId !== activePointerId) return;
    isDrawing = false;
    activePointerId = null;
    lastPoint = null;

    if (strokeHistory.length >= 25) {
      strokeHistory.shift();
    }
    strokeHistory.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    hasDrawn = checkCanvasHasInk();
    updatePlaceholder();
  }

  function clearCanvas() {
    initCanvas();
    hideAlert();
    resetPredictionDisplay();
  }

  function undoStroke() {
    if (strokeHistory.length <= 1) {
      clearCanvas();
      return;
    }
    strokeHistory.pop();
    const prev = strokeHistory[strokeHistory.length - 1];
    ctx.putImageData(prev, 0, 0);
    hasDrawn = checkCanvasHasInk();
    updatePlaceholder();
    hideAlert();
  }

  function initProbabilityBars() {
    probabilityChartEl.innerHTML = "";
    for (let digit = 0; digit < 10; digit++) {
      const row = document.createElement("div");
      row.className = "prob-row";
      row.dataset.digit = String(digit);

      row.innerHTML = `
        <span class="prob-digit">${digit}</span>
        <div class="prob-bar-track">
          <div class="prob-bar-fill"></div>
        </div>
        <span class="prob-val">0.0%</span>
      `;
      probabilityChartEl.appendChild(row);
    }
  }

  function updateProbabilityChart(digitInfo) {
    if (!digitInfo) return;
    const probabilities = digitInfo.probabilities || [];
    const predicted = digitInfo.predicted_digit;
    const positionLabel =
      lastPredictionDigits.length > 1
        ? `Digit #${digitInfo.index + 1} ("${predicted}")`
        : `Digit "${predicted}"`;

    probChartTitle.textContent = `Class Probabilities — ${positionLabel}`;

    const rows = probabilityChartEl.querySelectorAll(".prob-row");
    rows.forEach((row, digit) => {
      const prob = Number(probabilities[digit] || 0);
      const pct = prob * 100;
      row.classList.toggle("winner", digit === predicted);
      row.querySelector(".prob-bar-fill").style.width = `${pct.toFixed(2)}%`;
      row.querySelector(".prob-val").textContent = `${pct.toFixed(1)}%`;
    });
  }

  function renderSegmentedStrip(digits) {
    segmentedDigitsStrip.innerHTML = "";
    if (!digits || digits.length === 0) {
      segmentedDigitsStrip.innerHTML = '<div class="segmented-empty">No segmented digits yet</div>';
      segmentCountLabel.textContent = "Click a digit to inspect probabilities";
      return;
    }

    segmentCountLabel.textContent = `${digits.length} digit${digits.length > 1 ? "s" : ""} detected · Click to inspect`;

    digits.forEach((d, idx) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = `seg-card${idx === selectedDigitIndex ? " active" : ""}`;
      card.title = `Inspect Digit #${idx + 1} probabilities`;
      card.innerHTML = `
        <img class="seg-thumb" src="${d.processed_preview}" alt="Segmented digit ${idx + 1}" />
        <span class="seg-pred">${d.predicted_digit}</span>
        <span class="seg-conf">${Number(d.confidence_percent).toFixed(1)}%</span>
      `;
      card.addEventListener("click", () => {
        selectedDigitIndex = idx;
        segmentedDigitsStrip.querySelectorAll(".seg-card").forEach((el, cIdx) => {
          el.classList.toggle("active", cIdx === idx);
        });
        updateProbabilityChart(digits[idx]);
      });
      segmentedDigitsStrip.appendChild(card);
    });
  }

  function resetPredictionDisplay() {
    lastPredictionDigits = [];
    selectedDigitIndex = 0;
    predictedDigitEl.textContent = "—";
    predictedDigitEl.classList.remove("len-medium", "len-long");
    confidencePercentEl.textContent = "0.00%";
    confidenceFillEl.style.width = "0%";
    latencyBadge.textContent = "Ready";
    predictionSummaryText.innerHTML =
      "Draw 1 to 6 digits on the canvas and click <strong>Predict Number</strong> to run inference.";
    probChartTitle.textContent = "Class Probability Distribution (Digits 0–9)";
    renderSegmentedStrip([]);
    predictionHero.classList.remove("pop");

    const rows = probabilityChartEl.querySelectorAll(".prob-row");
    rows.forEach((row) => {
      row.classList.remove("winner");
      row.querySelector(".prob-bar-fill").style.width = "0%";
      row.querySelector(".prob-val").textContent = "0.0%";
    });
  }

  function renderPredictionResult(data) {
    const predictedNumber = String(data.predicted_number ?? data.predicted_digit ?? "—");
    const confidencePct = Number(data.confidence_percent).toFixed(2);
    const digits = data.digits || [];

    lastPredictionDigits = digits;
    selectedDigitIndex = 0;

    predictedDigitEl.textContent = predictedNumber;
    predictedDigitEl.classList.remove("len-medium", "len-long");
    if (predictedNumber.length >= 5) {
      predictedDigitEl.classList.add("len-long");
    } else if (predictedNumber.length >= 3) {
      predictedDigitEl.classList.add("len-medium");
    }

    confidencePercentEl.textContent = `${confidencePct}%`;
    confidenceFillEl.style.width = `${Math.min(100, Math.max(0, Number(confidencePct)))}%`;
    latencyBadge.textContent = `${data.latency_ms} ms`;

    const digitWord = digits.length === 1 ? "digit" : "digits";
    predictionSummaryText.innerHTML = `MLP neural network recognized <strong>${digits.length} ${digitWord}</strong> as <strong>${predictedNumber}</strong> with <strong>${confidencePct}%</strong> average confidence.`;

    renderSegmentedStrip(digits);
    if (digits.length > 0) {
      updateProbabilityChart(digits[0]);
    }

    predictionHero.classList.remove("pop");
    void predictionHero.offsetWidth;
    predictionHero.classList.add("pop");
  }

  async function predictDigit() {
    if (!checkCanvasHasInk()) {
      showAlert("The canvas is empty. Please draw a number (up to 6 digits) before predicting.");
      return;
    }

    hideAlert();
    predictBtn.disabled = true;
    predictBtnLabel.textContent = "Predicting...";

    try {
      const imageDataUrl = canvas.toDataURL("image/png");
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: imageDataUrl }),
      });

      const data = await response.json();
      if (!response.ok) {
        showAlert(data.error || "Prediction failed. Please try again.");
        return;
      }

      renderPredictionResult(data);
    } catch (err) {
      showAlert("Unable to reach the prediction server. Ensure the Flask backend is running.");
    } finally {
      predictBtn.disabled = false;
      predictBtnLabel.textContent = "Predict Number";
    }
  }

  async function checkBackendHealth() {
    const statusText = modelStatusPill.querySelector(".status-text");
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (res.ok && data.model_loaded) {
        modelStatusPill.classList.add("ready");
        modelStatusPill.classList.remove("error");
        statusText.textContent = "MLP Model Ready";
      } else {
        modelStatusPill.classList.add("error");
        modelStatusPill.classList.remove("ready");
        statusText.textContent = "Model Not Loaded";
      }
    } catch {
      modelStatusPill.classList.add("error");
      modelStatusPill.classList.remove("ready");
      statusText.textContent = "Server Offline";
    }
  }

  function pct(val) {
    return `${(Number(val) * 100).toFixed(2)}%`;
  }

  function populateModelCards(models) {
    const mappings = [
      { key: "mlp", prefix: "mlp" },
      { key: "svm", prefix: "svm" },
      { key: "knn", prefix: "knn" },
    ];

    mappings.forEach(({ key, prefix }) => {
      const m = models[key];
      if (!m) return;
      document.getElementById(`${prefix}AccBadge`).textContent = pct(m.accuracy);
      document.getElementById(`${prefix}Desc`).textContent = m.description;
      document.getElementById(`${prefix}Precision`).textContent = pct(m.precision);
      document.getElementById(`${prefix}Recall`).textContent = pct(m.recall);
      document.getElementById(`${prefix}F1`).textContent = pct(m.f1_score);
    });

    if (models.mlp) {
      heroMlpAcc.textContent = pct(models.mlp.accuracy);
    }
  }

  function renderComparisonChart(models) {
    const container = document.getElementById("interactiveComparisonView");
    const tableBody = document.getElementById("metricsTableBody");
    container.innerHTML = "";
    tableBody.innerHTML = "";

    const metricMeta = [
      { key: "accuracy", label: "Accuracy", color: "#6366f1" },
      { key: "precision", label: "Precision", color: "#22d3ee" },
      { key: "recall", label: "Recall", color: "#10b981" },
      { key: "f1_score", label: "F1-Score", color: "#f59e0b" },
    ];

    ["mlp", "svm", "knn"].forEach((key) => {
      const m = models[key];
      if (!m) return;

      const group = document.createElement("div");
      group.className = "cmp-group";
      const barsHtml = metricMeta
        .map((meta) => {
          const scorePct = Number(m[meta.key]) * 100;
          const visualWidth = Math.max(8, ((scorePct - 85) / 15) * 100);
          return `
            <div class="cmp-bar-row">
              <span class="cmp-bar-label">${meta.label}</span>
              <div class="cmp-bar-track">
                <div class="cmp-bar-fill" style="width:${Math.min(100, visualWidth).toFixed(1)}%;background:${meta.color};"></div>
              </div>
              <span class="cmp-bar-val">${scorePct.toFixed(2)}%</span>
            </div>
          `;
        })
        .join("");

      group.innerHTML = `
        <div class="cmp-group-title">
          <span>${m.name}</span>
          <span style="color: var(--cyan); font-family: 'JetBrains Mono', monospace;">${pct(m.accuracy)}</span>
        </div>
        <div class="cmp-bars">${barsHtml}</div>
      `;
      container.appendChild(group);

      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${m.name}</td>
        <td>${pct(m.accuracy)}</td>
        <td>${pct(m.precision)}</td>
        <td>${pct(m.recall)}</td>
        <td>${pct(m.f1_score)}</td>
        <td>${m.train_time_seconds}s</td>
      `;
      tableBody.appendChild(tr);
    });
  }

  function renderConfusionMatrix(modelKey) {
    if (!loadedMetrics || !loadedMetrics.models || !loadedMetrics.models[modelKey]) return;
    const model = loadedMetrics.models[modelKey];
    const matrix = model.confusion_matrix;
    const grid = document.getElementById("confusionMatrixGrid");
    const tooltip = document.getElementById("cmTooltip");
    const subtitle = document.getElementById("cmSubtitle");

    subtitle.textContent = `${model.name} · MNIST 10,000 Test Samples`;
    grid.innerHTML = "";

    let maxVal = 1;
    matrix.forEach((row) =>
      row.forEach((v) => {
        if (v > maxVal) maxVal = v;
      })
    );

    const corner = document.createElement("div");
    corner.className = "cm-header-cell";
    grid.appendChild(corner);

    for (let c = 0; c < 10; c++) {
      const h = document.createElement("div");
      h.className = "cm-header-cell";
      h.textContent = String(c);
      grid.appendChild(h);
    }

    for (let r = 0; r < 10; r++) {
      const rowHeader = document.createElement("div");
      rowHeader.className = "cm-header-cell";
      rowHeader.textContent = String(r);
      grid.appendChild(rowHeader);

      for (let c = 0; c < 10; c++) {
        const count = matrix[r][c];
        const ratio = count / maxVal;
        const cell = document.createElement("div");
        cell.className = "cm-cell";
        cell.textContent = String(count);

        if (r === c) {
          const alpha = 0.25 + ratio * 0.65;
          cell.style.background = `rgba(99, 102, 241, ${alpha.toFixed(2)})`;
          cell.style.color = ratio > 0.45 ? "#ffffff" : "#e2e8f0";
          cell.style.fontWeight = "700";
        } else if (count > 0) {
          const alpha = Math.min(0.8, 0.14 + (count / Math.max(15, maxVal * 0.03)) * 0.55);
          cell.style.background = `rgba(244, 63, 94, ${alpha.toFixed(2)})`;
          cell.style.color = "#ffe4e6";
        } else {
          cell.style.background = "rgba(255, 255, 255, 0.025)";
          cell.style.color = "rgba(148, 163, 184, 0.45)";
        }

        cell.addEventListener("mouseenter", () => {
          const tag = r === c ? "Correctly classified" : "Misclassified";
          tooltip.innerHTML = `<strong>${tag}:</strong> True digit <strong>${r}</strong> predicted as <strong>${c}</strong> → <strong>${count}</strong> samples`;
        });
        grid.appendChild(cell);
      }
    }
  }

  async function loadMetrics() {
    try {
      const res = await fetch("/api/metrics");
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.error || "Metrics unavailable.");
      }
      loadedMetrics = await res.json();
      metricsErrorBanner.classList.add("hidden");
      populateModelCards(loadedMetrics.models);
      renderComparisonChart(loadedMetrics.models);
      renderConfusionMatrix(activeCmModel);
    } catch (err) {
      metricsErrorBanner.textContent =
        err.message || "Could not load evaluation metrics. Run 'python train.py' first.";
      metricsErrorBanner.classList.remove("hidden");
    }
  }

  // Tool & UI Listeners
  drawToolBtn.addEventListener("click", () => {
    currentTool = "draw";
    drawToolBtn.classList.add("active");
    eraseToolBtn.classList.remove("active");
  });

  eraseToolBtn.addEventListener("click", () => {
    currentTool = "erase";
    eraseToolBtn.classList.add("active");
    drawToolBtn.classList.remove("active");
  });

  brushSizeRange.addEventListener("input", (e) => {
    brushSize = Number(e.target.value);
    brushSizeValue.textContent = `${brushSize} px`;
  });

  canvas.addEventListener("pointerdown", startStroke);
  canvas.addEventListener("pointermove", moveStroke);
  canvas.addEventListener("pointerup", endStroke);
  canvas.addEventListener("pointercancel", endStroke);

  clearBtn.addEventListener("click", clearCanvas);
  undoBtn.addEventListener("click", undoStroke);
  predictBtn.addEventListener("click", predictDigit);

  // Keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA") return;
    if (e.key === "Enter") {
      e.preventDefault();
      predictDigit();
    } else if (e.key.toLowerCase() === "c") {
      clearCanvas();
    }
  });

  // Comparison view tabs
  document.querySelectorAll("[data-cmp-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-cmp-view]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const mode = btn.dataset.cmpView;
      document
        .getElementById("interactiveComparisonView")
        .classList.toggle("hidden", mode !== "interactive");
      document
        .getElementById("matplotlibComparisonView")
        .classList.toggle("hidden", mode !== "matplotlib");
    });
  });

  // Confusion matrix tabs
  document.querySelectorAll("[data-cm-model]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-cm-model]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.cmModel;
      const isPng = target === "png";
      document.getElementById("interactiveCmView").classList.toggle("hidden", isPng);
      document.getElementById("pngCmView").classList.toggle("hidden", !isPng);
      if (!isPng) {
        activeCmModel = target;
        renderConfusionMatrix(activeCmModel);
      }
    });
  });

  // Mobile navigation
  mobileMenuBtn.addEventListener("click", () => {
    const isOpen = navLinks.classList.toggle("open");
    mobileMenuBtn.setAttribute("aria-expanded", String(isOpen));
  });

  navLinks.querySelectorAll(".nav-link").forEach((link) => {
    link.addEventListener("click", () => {
      navLinks.classList.remove("open");
      mobileMenuBtn.setAttribute("aria-expanded", "false");
    });
  });

  // Active nav link on scroll
  const sections = document.querySelectorAll("main section[id]");
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          const id = entry.target.getAttribute("id");
          navLinks.querySelectorAll(".nav-link").forEach((a) => {
            a.classList.toggle("active", a.getAttribute("href") === `#${id}`);
          });
        }
      });
    },
    { rootMargin: "-40% 0px -50% 0px" }
  );
  sections.forEach((sec) => observer.observe(sec));

  // Initialize app
  initCanvas();
  initProbabilityBars();
  checkBackendHealth();
  loadMetrics();
})();
