const CLASS_META = [
  { id: 0, label: "No DR", color: "#16a34a" },
  { id: 1, label: "Mild", color: "#65a30d" },
  { id: 2, label: "Moderate", color: "#d97706" },
  { id: 3, label: "Severe", color: "#ea580c" },
  { id: 4, label: "Proliferative DR", color: "#dc2626" },
];

const VIEW_TITLES = {
  dashboard: "Dashboard Klasifikasi Diabetic Retinopathy",
  history: "Riwayat & Tabel Hasil Klasifikasi",
  evaluation: "Evaluasi Model & Ringkasan Dataset",
};

const state = {
  activeView: "dashboard",
  uploadMode: "images", // "images" | "npz"
  queuedFiles: [],
  queuedObjectUrls: [],
  selectedNpzFile: null,
  isRunning: false,
  records: [], // All prediction records in current session
  activeRecordId: null,
  nextId: 1,
};

const els = {
  sidebar: document.getElementById("sidebar"),
  sidebarToggleBtn: document.getElementById("sidebarToggleBtn"),
  menuToggleBtn: document.getElementById("menuToggleBtn"),
  topbarTitle: document.getElementById("topbarTitle"),
  sidebarStatusDot: document.getElementById("sidebarStatusDot"),
  sidebarModelStatus: document.getElementById("sidebarModelStatus"),
  sidebarModelFile: document.getElementById("sidebarModelFile"),
  sidebarModelSpec: document.getElementById("sidebarModelSpec"),
  sidebarReloadBtn: document.getElementById("sidebarReloadBtn"),
  alertReloadBtn: document.getElementById("alertReloadBtn"),
  setupAlert: document.getElementById("setupAlert"),
  setupAlertText: document.getElementById("setupAlertText"),
  exportCsvBtn: document.getElementById("exportCsvBtn"),
  navHistoryCount: document.getElementById("navHistoryCount"),

  kpiTotal: document.getElementById("kpiTotal"),
  kpiTotalSub: document.getElementById("kpiTotalSub"),
  kpiDrPositive: document.getElementById("kpiDrPositive"),
  kpiDrPct: document.getElementById("kpiDrPct"),
  kpiAvgConf: document.getElementById("kpiAvgConf"),
  kpiAvgMs: document.getElementById("kpiAvgMs"),

  clearUploadBtn: document.getElementById("clearUploadBtn"),
  tabImagesBtn: document.getElementById("tabImagesBtn"),
  tabNpzBtn: document.getElementById("tabNpzBtn"),
  modeImagesPanel: document.getElementById("modeImagesPanel"),
  modeNpzPanel: document.getElementById("modeNpzPanel"),
  imageDropzone: document.getElementById("imageDropzone"),
  imageFileInput: document.getElementById("imageFileInput"),
  selectedQueueBox: document.getElementById("selectedQueueBox"),
  selectedQueueCount: document.getElementById("selectedQueueCount"),
  selectedQueueThumbs: document.getElementById("selectedQueueThumbs"),
  runImagesBtn: document.getElementById("runImagesBtn"),
  runImagesSpinner: document.getElementById("runImagesSpinner"),
  runImagesText: document.getElementById("runImagesText"),

  npzDropzone: document.getElementById("npzDropzone"),
  npzFileInput: document.getElementById("npzFileInput"),
  npzFileLabel: document.getElementById("npzFileLabel"),
  npzSplitSelect: document.getElementById("npzSplitSelect"),
  npzLimitSelect: document.getElementById("npzLimitSelect"),
  runNpzBtn: document.getElementById("runNpzBtn"),
  runNpzSpinner: document.getElementById("runNpzSpinner"),
  runNpzText: document.getElementById("runNpzText"),
  uploadErrorBox: document.getElementById("uploadErrorBox"),

  inspectorSourceName: document.getElementById("inspectorSourceName"),
  inspectorLatencyBadge: document.getElementById("inspectorLatencyBadge"),
  inspectorEmpty: document.getElementById("inspectorEmpty"),
  inspectorContent: document.getElementById("inspectorContent"),
  inspectorThumb: document.getElementById("inspectorThumb"),
  inspectorBadge: document.getElementById("inspectorBadge"),
  inspectorTitle: document.getElementById("inspectorTitle"),
  inspectorSubtitle: document.getElementById("inspectorSubtitle"),
  inspectorConfidence: document.getElementById("inspectorConfidence"),
  inspectorGroundTruth: document.getElementById("inspectorGroundTruth"),
  inspectorBpnnSection: document.getElementById("inspectorBpnnSection"),
  bpnnOrigImg: document.getElementById("bpnnOrigImg"),
  bpnnProcImg: document.getElementById("bpnnProcImg"),
  bpnnGrayImg: document.getElementById("bpnnGrayImg"),
  bpnnTopFeatures: document.getElementById("bpnnTopFeatures"),
  bpnnFeatureGrid: document.getElementById("bpnnFeatureGrid"),
  bpnnExplainNote: document.getElementById("bpnnExplainNote"),
  inspectorProbBars: document.getElementById("inspectorProbBars"),
  inspectorRgbEmpty: document.getElementById("inspectorRgbEmpty"),
  inspectorRgbSection: document.getElementById("inspectorRgbSection"),
  inspectorRgbChips: document.getElementById("inspectorRgbChips"),
  inspectorRgbSvg: document.getElementById("inspectorRgbSvg"),
  inspectorClinicalSummary: document.getElementById("inspectorClinicalSummary"),
  inspectorRecommendation: document.getElementById("inspectorRecommendation"),

  batchAccuracyPill: document.getElementById("batchAccuracyPill"),
  distDonutSvg: document.getElementById("distDonutSvg"),
  donutTotalNum: document.getElementById("donutTotalNum"),
  distBarsList: document.getElementById("distBarsList"),

  recentEmpty: document.getElementById("recentEmpty"),
  recentTableWrap: document.getElementById("recentTableWrap"),
  recentTableBody: document.getElementById("recentTableBody"),
  goFullHistoryBtn: document.getElementById("goFullHistoryBtn"),
  liveCurvesBadge: document.getElementById("liveCurvesBadge"),
  liveCurvesEmpty: document.getElementById("liveCurvesEmpty"),
  liveCurvesGrid: document.getElementById("liveCurvesGrid"),
  liveTrendSvg: document.getElementById("liveTrendSvg"),
  liveProfileSvg: document.getElementById("liveProfileSvg"),
  chartTooltip: document.getElementById("chartTooltip"),

  historySearchInput: document.getElementById("historySearchInput"),
  historyClassFilter: document.getElementById("historyClassFilter"),
  clearHistoryBtn: document.getElementById("clearHistoryBtn"),
  fullHistoryEmpty: document.getElementById("fullHistoryEmpty"),
  fullHistoryTableWrap: document.getElementById("fullHistoryTableWrap"),
  fullHistoryBody: document.getElementById("fullHistoryBody"),

  datasetOverviewSub: document.getElementById("datasetOverviewSub"),
  datasetSplitTabs: document.getElementById("datasetSplitTabs"),
  datasetDistSvg: document.getElementById("datasetDistSvg"),
  splitDonutSvg: document.getElementById("splitDonutSvg"),
  splitDonutTotal: document.getElementById("splitDonutTotal"),
  splitProportionBars: document.getElementById("splitProportionBars"),
  datasetRgbBars: document.getElementById("datasetRgbBars"),
  bpnnComparisonCard: document.getElementById("bpnnComparisonCard"),
  bpnnComparisonWrap: document.getElementById("bpnnComparisonWrap"),
  runEvalBtn: document.getElementById("runEvalBtn"),
  runEvalSpinner: document.getElementById("runEvalSpinner"),
  runEvalText: document.getElementById("runEvalText"),
  evalErrorBox: document.getElementById("evalErrorBox"),
  evalEmpty: document.getElementById("evalEmpty"),
  evalResultsBox: document.getElementById("evalResultsBox"),
  evalAcc: document.getElementById("evalAcc"),
  evalBalAcc: document.getElementById("evalBalAcc"),
  evalMacroF1: document.getElementById("evalMacroF1"),
  evalAucMacro: document.getElementById("evalAucMacro"),
  evalQwk: document.getElementById("evalQwk"),
  rocLegendRow: document.getElementById("rocLegendRow"),
  rocCurveSvg: document.getElementById("rocCurveSvg"),
  perClassBarSvg: document.getElementById("perClassBarSvg"),
  cmRawWrap: document.getElementById("cmRawWrap"),
  cmNormWrap: document.getElementById("cmNormWrap"),
  perClassMetricsWrap: document.getElementById("perClassMetricsWrap"),
  evalSampleGrid: document.getElementById("evalSampleGrid"),
};

function switchView(viewName) {
  state.activeView = viewName;
  els.topbarTitle.textContent = VIEW_TITLES[viewName] || "RetinaScan AI";

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });

  document.querySelectorAll(".view-section").forEach((sec) => {
    sec.hidden = sec.id !== `view-${viewName}`;
  });

  els.sidebar.classList.remove("open");
}

function setUploadMode(mode) {
  state.uploadMode = mode;
  els.tabImagesBtn.classList.toggle("active", mode === "images");
  els.tabNpzBtn.classList.toggle("active", mode === "npz");
  els.tabImagesBtn.setAttribute("aria-selected", String(mode === "images"));
  els.tabNpzBtn.setAttribute("aria-selected", String(mode === "npz"));
  els.modeImagesPanel.hidden = mode !== "images";
  els.modeNpzPanel.hidden = mode !== "npz";
  hideUploadError();
}

function showUploadError(msg) {
  els.uploadErrorBox.hidden = false;
  els.uploadErrorBox.textContent = msg;
}

function hideUploadError() {
  els.uploadErrorBox.hidden = true;
}

function renderHealth(data) {
  els.sidebarStatusDot.classList.remove("ready", "error");
  els.sidebarModelFile.textContent = data.model_filename || "bpnn_best_model.keras";
  els.sidebarModelSpec.textContent = `${data.architecture || "16 -> 32 -> 16 -> 5"} • 16 Fitur`;

  if (data.model_loaded) {
    els.sidebarStatusDot.classList.add("ready");
    els.sidebarModelStatus.textContent = `Aktif (BPNN • ${data.best_model_name || "Terbaik"})`;
    els.setupAlert.hidden = true;
  } else {
    els.sidebarStatusDot.classList.add("error");
    els.sidebarModelStatus.textContent = "Belum Siap";
    els.setupAlert.hidden = false;
    els.setupAlertText.textContent = data.message;
  }

  if (data.comparison_results) {
    renderBpnnComparison(data.comparison_results, data.best_model_name);
  }
}

async function fetchHealth(reload = false) {
  try {
    const res = await fetch(reload ? "/api/reload-model" : "/api/health", {
      method: reload ? "POST" : "GET",
    });
    const data = await res.json();
    renderHealth(data);
  } catch (err) {
    els.sidebarStatusDot.classList.remove("ready");
    els.sidebarStatusDot.classList.add("error");
    els.sidebarModelStatus.textContent = "Terputus";
  }
}

function handleImageSelection(fileList) {
  const validFiles = Array.from(fileList || []).filter((f) => f.type.startsWith("image/"));
  if (!validFiles.length) {
    showUploadError("Pilih minimal 1 file gambar valid (PNG, JPG, JPEG, WEBP, BMP).");
    return;
  }
  if (validFiles.length > 50) {
    showUploadError("Maksimal 50 foto per sekali upload batch.");
    return;
  }

  hideUploadError();
  state.queuedFiles = validFiles;
  state.queuedObjectUrls = validFiles.map((f) => URL.createObjectURL(f));

  els.selectedQueueBox.hidden = false;
  els.selectedQueueCount.textContent = `${validFiles.length} foto siap dianalisis`;
  els.selectedQueueThumbs.innerHTML = "";

  validFiles.forEach((file, i) => {
    const img = document.createElement("img");
    img.className = "queue-thumb-item";
    img.src = state.queuedObjectUrls[i];
    img.alt = file.name;
    img.title = file.name;
    els.selectedQueueThumbs.appendChild(img);
  });

  els.runImagesBtn.disabled = false;
  els.clearUploadBtn.hidden = false;
}

function handleNpzSelection(file) {
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".npz")) {
    showUploadError("File dataset harus berformat .npz.");
    return;
  }
  hideUploadError();
  state.selectedNpzFile = file;
  const sizeMb = (file.size / (1024 ** 2)).toFixed(2);
  els.npzFileLabel.textContent = `${file.name} (${sizeMb} MB)`;
  els.runNpzBtn.disabled = false;
  els.clearUploadBtn.hidden = false;
}

function clearUploads() {
  state.queuedFiles = [];
  state.queuedObjectUrls = [];
  state.selectedNpzFile = null;
  els.imageFileInput.value = "";
  els.npzFileInput.value = "";
  els.selectedQueueBox.hidden = true;
  els.selectedQueueThumbs.innerHTML = "";
  els.npzFileLabel.textContent = "Pilih atau seret file dataset (.npz)";
  els.runImagesBtn.disabled = true;
  els.runNpzBtn.disabled = true;
  els.clearUploadBtn.hidden = true;
  hideUploadError();
}

function addRecords(items, objectUrls = []) {
  const created = items.map((item, idx) => {
    const record = {
      ...item,
      id: state.nextId++,
      previewUrl: item.thumbnail_url || objectUrls[idx] || "",
    };
    return record;
  });

  // Prepend newest batch at the top while keeping upload order inside the batch
  state.records = [...created, ...state.records];
  state.activeRecordId = created[0]?.id || state.activeRecordId;

  updateDashboard();
}

function updateDashboard() {
  const total = state.records.length;
  els.navHistoryCount.textContent = String(total);
  els.exportCsvBtn.disabled = total === 0;

  // KPI cards
  els.kpiTotal.textContent = String(total);
  if (total === 0) {
    els.kpiTotalSub.textContent = "Belum ada upload sesi ini";
    els.kpiDrPositive.textContent = "0";
    els.kpiDrPct.textContent = "0.0% dari total upload";
    els.kpiAvgConf.textContent = "—";
    els.kpiAvgMs.textContent = "—";
  } else {
    const drPos = state.records.filter((r) => r.predicted_class > 0).length;
    const avgConf = state.records.reduce((s, r) => s + r.confidence, 0) / total;
    const avgMs = state.records.reduce((s, r) => s + r.inference_ms, 0) / total;
    els.kpiTotalSub.textContent = "Citra fundus terklasifikasi";
    els.kpiDrPositive.textContent = String(drPos);
    els.kpiDrPct.textContent = `${((drPos / total) * 100).toFixed(1)}% dari total upload`;
    els.kpiAvgConf.textContent = `${avgConf.toFixed(1)}%`;
    els.kpiAvgMs.textContent = `${avgMs.toFixed(1)} ms`;
  }

  // Ground-truth accuracy pill if any labeled .npz items exist
  const labeled = state.records.filter((r) => r.is_correct !== undefined);
  if (labeled.length > 0) {
    const correct = labeled.filter((r) => r.is_correct).length;
    els.batchAccuracyPill.hidden = false;
    els.batchAccuracyPill.textContent = `Akurasi Sampel Berlabel: ${((correct / labeled.length) * 100).toFixed(1)}% (${correct}/${labeled.length})`;
  } else {
    els.batchAccuracyPill.hidden = true;
  }

  renderDistributionChart();
  renderRecentTable();
  renderFullHistoryTable();

  const activeRecord = state.records.find((r) => r.id === state.activeRecordId) || state.records[0];
  if (activeRecord) {
    renderInspector(activeRecord);
  }
  renderLiveAnalyticsCurves();
}

function renderInspector(rec) {
  els.inspectorEmpty.hidden = true;
  els.inspectorContent.hidden = false;
  els.inspectorSourceName.textContent = rec.source_name;
  els.inspectorLatencyBadge.textContent = `${rec.inference_ms} ms`;
  els.inspectorLatencyBadge.hidden = false;

  els.inspectorThumb.src = rec.previewUrl;
  els.inspectorBadge.textContent = rec.severity_level;
  els.inspectorBadge.style.backgroundColor = rec.badge_color;
  els.inspectorTitle.textContent = `Kelas ${rec.predicted_class}: ${rec.label}`;
  els.inspectorSubtitle.textContent = rec.indonesian_label;
  els.inspectorConfidence.textContent = `${rec.confidence.toFixed(2)}%`;

  if (rec.true_class !== undefined && rec.true_class !== null) {
    els.inspectorGroundTruth.hidden = false;
    els.inspectorGroundTruth.className = `ground-truth-box ${rec.is_correct ? "match" : "mismatch"}`;
    els.inspectorGroundTruth.textContent = rec.is_correct
      ? `Sesuai Ground Truth — Label Aktual: Kelas ${rec.true_class} (${rec.true_label})`
      : `Berbeda dari Ground Truth — Label Aktual: Kelas ${rec.true_class} (${rec.true_label})`;
  } else {
    els.inspectorGroundTruth.hidden = true;
  }

  document.querySelectorAll(".step-item").forEach((item) => {
    const grade = Number(item.dataset.grade);
    const active = grade === rec.predicted_class;
    item.classList.toggle("active", active);
    if (active) {
      item.style.setProperty("--step-color", rec.badge_color);
    }
  });

  els.inspectorProbBars.innerHTML = "";
  rec.probabilities.forEach((p) => {
    const row = document.createElement("div");
    row.className = "prob-row";

    const top = document.createElement("div");
    top.className = "prob-row-top";
    const lbl = document.createElement("span");
    lbl.className = "prob-row-label";
    lbl.textContent = `${p.class_id} — ${p.label}`;
    const pct = document.createElement("span");
    pct.className = "prob-row-pct";
    pct.textContent = `${p.probability.toFixed(2)}%`;
    top.append(lbl, pct);

    const track = document.createElement("div");
    track.className = "prob-track";
    const fill = document.createElement("div");
    fill.className = "prob-fill";
    fill.style.width = `${Math.max(p.probability, 0.5)}%`;
    fill.style.backgroundColor = p.class_id === rec.predicted_class ? p.badge_color : "#94a3b8";
    track.appendChild(fill);

    row.append(top, track);
    els.inspectorProbBars.appendChild(row);
  });

  els.inspectorClinicalSummary.textContent = rec.clinical_summary;
  els.inspectorRecommendation.textContent = rec.recommendation;
  renderBpnnExplanation(rec);
  renderRgbHistogram(rec.rgb_stats);
}

function renderBpnnExplanation(rec) {
  const exp = rec.bpnn_explanation;
  if (!exp || !Array.isArray(exp.features)) {
    els.inspectorBpnnSection.hidden = true;
    return;
  }
  els.inspectorBpnnSection.hidden = false;
  els.bpnnOrigImg.src = rec.previewUrl || "";
  els.bpnnProcImg.src = exp.preprocessed_url || rec.previewUrl || "";
  els.bpnnGrayImg.src = exp.grayscale_url || rec.previewUrl || "";

  const topList = exp.top_features || [];
  const maxImp = Math.max(...topList.map((f) => Number(f.importance_pct) || 0), 1);
  els.bpnnTopFeatures.innerHTML = "";
  topList.forEach((f) => {
    const row = document.createElement("div");
    row.className = "bpnn-top-row";
    const meta = document.createElement("div");
    meta.className = "bpnn-top-meta";
    const nameEl = document.createElement("span");
    nameEl.className = "bpnn-top-name";
    nameEl.textContent = `[${f.group}] ${f.label}`;
    const valEl = document.createElement("span");
    valEl.className = "bpnn-top-val";
    valEl.textContent = `Nilai: ${Number(f.raw_value).toFixed(4)} • Pengaruh: ${f.importance_pct}%`;
    meta.append(nameEl, valEl);

    const track = document.createElement("div");
    track.className = "prob-track";
    const fill = document.createElement("div");
    fill.className = "prob-fill";
    fill.style.width = `${Math.max((Number(f.importance_pct) / maxImp) * 100, 4).toFixed(1)}%`;
    fill.style.backgroundColor = rec.badge_color || "#3b5bdb";
    track.appendChild(fill);

    row.append(meta, track);
    els.bpnnTopFeatures.appendChild(row);
  });

  const groups = [
    { key: "RGB", title: "Warna RGB (6 Fitur)" },
    { key: "HSV", title: "Warna HSV (6 Fitur)" },
    { key: "GLCM", title: "Tekstur GLCM (4 Fitur)" },
  ];
  els.bpnnFeatureGrid.innerHTML = "";
  groups.forEach((grp) => {
    const card = document.createElement("div");
    card.className = "bpnn-group-card";
    const heading = document.createElement("h6");
    heading.className = "bpnn-group-title";
    heading.textContent = grp.title;
    card.appendChild(heading);

    exp.features
      .filter((f) => f.group === grp.key)
      .forEach((f) => {
        const fRow = document.createElement("div");
        fRow.className = "bpnn-feature-row";
        const lbl = document.createElement("span");
        lbl.textContent = f.label;
        const val = document.createElement("strong");
        val.textContent = Number(f.raw_value).toFixed(4);
        fRow.append(lbl, val);
        card.appendChild(fRow);
      });
    els.bpnnFeatureGrid.appendChild(card);
  });

  els.bpnnExplainNote.textContent = exp.summary_note || "";
}

function renderBpnnComparison(comparisonResults, bestModelName) {
  if (!els.bpnnComparisonWrap) return;
  if (!Array.isArray(comparisonResults) || !comparisonResults.length) {
    els.bpnnComparisonWrap.innerHTML =
      '<div class="table-empty">Data perbandingan 3 konfigurasi BPNN belum tersedia. Jalankan <code>train_bpnn_experiments.py</code>.</div>';
    return;
  }

  let html =
    '<table class="data-table"><thead><tr>' +
    "<th>Konfigurasi</th><th>Arsitektur</th><th>LR</th><th>Epoch</th>" +
    "<th>Val Acc</th><th>Val Macro F1</th><th>Test Acc</th><th>Test Macro F1</th>" +
    "<th>Precision</th><th>Recall</th><th>ROC-AUC</th>" +
    "</tr></thead><tbody>";

  comparisonResults.forEach((row) => {
    const isWinner = row.name === bestModelName;
    const valM = row.val_metrics || {};
    const testM = row.test_metrics || {};
    const winnerBadge = isWinner ? '<span class="winner-pill">Terbaik</span>' : "";
    html += `<tr class="${isWinner ? "bpnn-winner-row" : ""}">
      <td><strong>${escapeHtml(row.name)}</strong>${winnerBadge}</td>
      <td><code>${escapeHtml(row.architecture)}</code></td>
      <td>${row.learning_rate}</td>
      <td>${row.epochs_ran}/${row.max_epochs}</td>
      <td>${valM.accuracy ?? "—"}%</td>
      <td><strong>${valM.macro_f1 ?? "—"}%</strong></td>
      <td>${testM.accuracy ?? "—"}%</td>
      <td><strong>${testM.macro_f1 ?? "—"}%</strong></td>
      <td>${testM.macro_precision ?? "—"}%</td>
      <td>${testM.macro_recall ?? "—"}%</td>
      <td>${testM.macro_auc ?? "—"}</td>
    </tr>`;
  });

  html += "</tbody></table>";
  els.bpnnComparisonWrap.innerHTML = html;
}

function buildSmoothPath(points, minY, maxY) {
  if (!points.length) return "";
  if (points.length === 1) return `M ${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)}`;
  const clampY = (v) => Math.max(minY, Math.min(maxY, v));
  let d = `M ${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)}`;
  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[Math.max(i - 1, 0)];
    const p1 = points[i];
    const p2 = points[i + 1];
    const p3 = points[Math.min(i + 2, points.length - 1)];
    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1y = clampY(p1.y + (p2.y - p0.y) / 6);
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2y = clampY(p2.y - (p3.y - p1.y) / 6);
    d += ` C ${cp1x.toFixed(1)} ${cp1y.toFixed(1)}, ${cp2x.toFixed(1)} ${cp2y.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
  }
  return d;
}

function attachChartTooltips(svgEl) {
  if (!svgEl) return;
  svgEl.querySelectorAll("[data-tooltip]").forEach((node) => {
    node.addEventListener("mouseenter", (e) => {
      els.chartTooltip.innerHTML = node.dataset.tooltip;
      els.chartTooltip.hidden = false;
      positionTooltip(e);
    });
    node.addEventListener("mousemove", positionTooltip);
    node.addEventListener("mouseleave", () => {
      els.chartTooltip.hidden = true;
    });
  });
}

function positionTooltip(e) {
  const pad = 14;
  const tip = els.chartTooltip;
  let left = e.clientX + pad;
  let top = e.clientY - tip.offsetHeight - 10;
  if (left + tip.offsetWidth > window.innerWidth - 10) {
    left = e.clientX - tip.offsetWidth - pad;
  }
  if (top < 10) {
    top = e.clientY + pad;
  }
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
}

function renderRgbHistogram(rgbStats) {
  if (!rgbStats || !rgbStats.r) {
    els.inspectorRgbEmpty.hidden = false;
    els.inspectorRgbSection.hidden = true;
    return;
  }
  els.inspectorRgbEmpty.hidden = true;
  els.inspectorRgbSection.hidden = false;
  els.inspectorRgbChips.innerHTML = `
    <span class="rgb-chip r">R: μ=${rgbStats.mean_255[0]} (σ=${rgbStats.std_255[0]})</span>
    <span class="rgb-chip g">G: μ=${rgbStats.mean_255[1]} (σ=${rgbStats.std_255[1]})</span>
    <span class="rgb-chip b">B: μ=${rgbStats.mean_255[2]} (σ=${rgbStats.std_255[2]})</span>
  `;

  const W = 460;
  const H = 155;
  const padL = 38;
  const padR = 12;
  const padT = 14;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxCount = Math.max(...rgbStats.r, ...rgbStats.g, ...rgbStats.b, 1);
  const bins = rgbStats.r.length;

  let svg = `
    <defs>
      <linearGradient id="rgbGradR" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#ef4444" stop-opacity="0.32"/><stop offset="100%" stop-color="#ef4444" stop-opacity="0.02"/></linearGradient>
      <linearGradient id="rgbGradG" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#22c55e" stop-opacity="0.32"/><stop offset="100%" stop-color="#22c55e" stop-opacity="0.02"/></linearGradient>
      <linearGradient id="rgbGradB" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#3b82f6" stop-opacity="0.32"/><stop offset="100%" stop-color="#3b82f6" stop-opacity="0.02"/></linearGradient>
    </defs>
  `;

  [0, 0.25, 0.5, 0.75, 1].forEach((frac) => {
    const y = padT + plotH * (1 - frac);
    svg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="3 3" />`;
  });
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#94a3b8" />`;
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#94a3b8" />`;

  [
    { arr: rgbStats.r, stroke: "#ef4444", grad: "url(#rgbGradR)" },
    { arr: rgbStats.g, stroke: "#22c55e", grad: "url(#rgbGradG)" },
    { arr: rgbStats.b, stroke: "#3b82f6", grad: "url(#rgbGradB)" },
  ].forEach((ch) => {
    const pts = ch.arr.map((val, idx) => ({
      x: padL + (idx / Math.max(bins - 1, 1)) * plotW,
      y: padT + plotH - (val / maxCount) * plotH,
    }));
    const curve = buildSmoothPath(pts, padT, padT + plotH);
    const area = `${curve} L ${(padL + plotW).toFixed(1)} ${(padT + plotH).toFixed(1)} L ${padL} ${(padT + plotH).toFixed(1)} Z`;
    svg += `<path d="${area}" fill="${ch.grad}" />`;
    svg += `<path d="${curve}" fill="none" stroke="${ch.stroke}" stroke-width="2.2" stroke-linecap="round" />`;
  });

  // Hover bands per bin
  const binW = plotW / bins;
  for (let i = 0; i < bins; i++) {
    const x = padL + i * binW;
    const lo = Math.round((i * 256) / bins);
    const hi = Math.round(((i + 1) * 256) / bins) - 1;
    const tip = `<strong>Intensitas ${lo}–${hi}</strong><br/>R: ${rgbStats.r[i]} | G: ${rgbStats.g[i]} | B: ${rgbStats.b[i]}`;
    svg += `<g class="chart-epoch-group" data-tooltip="${escapeHtml(tip)}">`;
    svg += `<line class="chart-crosshair" x1="${(x + binW / 2).toFixed(1)}" y1="${padT}" x2="${(x + binW / 2).toFixed(1)}" y2="${padT + plotH}" stroke="#64748b" stroke-dasharray="3 3" />`;
    svg += `<rect class="chart-epoch-band" x="${x.toFixed(1)}" y="${padT}" width="${binW.toFixed(1)}" height="${plotH}" fill="transparent" />`;
    svg += `</g>`;
  }

  [0, 64, 128, 192, 255].forEach((val) => {
    const x = padL + (val / 255) * plotW;
    svg += `<text x="${x.toFixed(1)}" y="${H - 6}" text-anchor="middle" font-size="10" fill="#64748b">${val}</text>`;
  });
  svg += `<text x="${padL - 5}" y="${padT + 8}" text-anchor="end" font-size="9" fill="#64748b">${maxCount}</text>`;
  svg += `<text x="${padL - 5}" y="${padT + plotH}" text-anchor="end" font-size="9" fill="#64748b">0</text>`;

  els.inspectorRgbSvg.innerHTML = svg;
  attachChartTooltips(els.inspectorRgbSvg);
}

function renderLiveAnalyticsCurves() {
  const total = state.records.length;
  if (!total) {
    els.liveCurvesBadge.textContent = "Menunggu data uji";
    els.liveCurvesEmpty.hidden = false;
    els.liveCurvesGrid.hidden = true;
    return;
  }

  els.liveCurvesEmpty.hidden = true;
  els.liveCurvesGrid.hidden = false;

  // Chronological order (oldest upload #1 -> newest #N)
  const ordered = [...state.records].reverse();
  const activeRecord = state.records.find((r) => r.id === state.activeRecordId) || state.records[0];
  const avgConf = ordered.reduce((s, r) => s + r.confidence, 0) / total;
  els.liveCurvesBadge.textContent = `${total} Citra Diuji • Rata-rata Confidence: ${avgConf.toFixed(1)}%`;

  renderLiveTrendCurveSvg(ordered, activeRecord, avgConf);
  renderLiveProfileCurveSvg(ordered, activeRecord);
}

function renderLiveTrendCurveSvg(ordered, activeRecord, avgConf) {
  const W = 540;
  const H = 280;
  const padL = 50;
  const padR = 18;
  const padT = 32;
  const padB = 42;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const confVals = ordered.map((r) => Number(r.confidence));
  const drRiskVals = ordered.map((r) => {
    const p0 = r.probabilities?.[0]?.probability ?? 0;
    return Number(Math.max(0, Math.min(100, 100 - p0)).toFixed(2));
  });

  const n = ordered.length;
  const xFor = (idx) => (n === 1 ? padL + plotW / 2 : padL + (idx / (n - 1)) * plotW);
  const yFor = (val) => padT + (1 - val / 100) * plotH;

  const confColor = "#0284c7";
  const riskColor = "#f97316";

  let svg = `
    <defs>
      <linearGradient id="liveGradConf" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="${confColor}" stop-opacity="0.22"/>
        <stop offset="100%" stop-color="${confColor}" stop-opacity="0.01"/>
      </linearGradient>
      <linearGradient id="liveGradRisk" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="${riskColor}" stop-opacity="0.20"/>
        <stop offset="100%" stop-color="${riskColor}" stop-opacity="0.01"/>
      </linearGradient>
    </defs>
  `;

  [0, 25, 50, 75, 100].forEach((val) => {
    const y = yFor(val);
    svg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="3 3" />`;
    svg += `<text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#64748b">${val}%</text>`;
  });

  // X ticks
  const step = Math.max(1, Math.ceil(n / 8));
  for (let i = 0; i < n; i++) {
    if (i % step === 0 || i === n - 1) {
      const x = xFor(i);
      svg += `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="#e2e8f0" stroke-dasharray="3 3" />`;
      svg += `<text x="${x.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle" font-size="10" fill="#64748b">#${i + 1}</text>`;
    }
  }

  svg += `<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="none" stroke="#94a3b8" />`;

  // Dashed horizontal average confidence line
  const avgY = yFor(avgConf);
  svg += `<line x1="${padL}" y1="${avgY.toFixed(1)}" x2="${W - padR}" y2="${avgY.toFixed(1)}" stroke="#64748b" stroke-width="1.4" stroke-dasharray="5 4" />`;
  svg += `<rect x="${padL + 8}" y="${Math.max(padT + 4, avgY - 19).toFixed(1)}" width="128" height="16" rx="4" fill="rgba(255,255,255,0.92)" stroke="#cbd5e1" />`;
  svg += `<text x="${padL + 13}" y="${Math.max(padT + 15, avgY - 8).toFixed(1)}" font-size="9.5" font-weight="600" fill="#475569">Rata-rata Conf: ${avgConf.toFixed(1)}%</text>`;

  const confPts = confVals.map((v, i) => ({ x: xFor(i), y: yFor(v) }));
  const riskPts = drRiskVals.map((v, i) => ({ x: xFor(i), y: yFor(v) }));

  if (n >= 2) {
    const confPath = buildSmoothPath(confPts, padT, padT + plotH);
    const riskPath = buildSmoothPath(riskPts, padT, padT + plotH);
    const confArea = `${confPath} L ${confPts[n - 1].x.toFixed(1)} ${(padT + plotH).toFixed(1)} L ${confPts[0].x.toFixed(1)} ${(padT + plotH).toFixed(1)} Z`;
    const riskArea = `${riskPath} L ${riskPts[n - 1].x.toFixed(1)} ${(padT + plotH).toFixed(1)} L ${riskPts[0].x.toFixed(1)} ${(padT + plotH).toFixed(1)} Z`;

    svg += `<path d="${confArea}" fill="url(#liveGradConf)" />`;
    svg += `<path d="${riskArea}" fill="url(#liveGradRisk)" />`;
    svg += `<path d="${confPath}" fill="none" stroke="${confColor}" stroke-width="2.5" stroke-linecap="round" />`;
    svg += `<path d="${riskPath}" fill="none" stroke="${riskColor}" stroke-width="2.5" stroke-linecap="round" />`;
  }

  // Legend
  svg += `<line x1="${padL + 8}" y1="14" x2="${padL + 24}" y2="14" stroke="${confColor}" stroke-width="2.5" />`;
  svg += `<circle cx="${padL + 16}" cy="14" r="3" fill="${confColor}" />`;
  svg += `<text x="${padL + 29}" y="17.5" font-size="11" font-weight="600" fill="#334155">Confidence (%)</text>`;

  svg += `<line x1="${padL + 135}" y1="14" x2="${padL + 151}" y2="14" stroke="${riskColor}" stroke-width="2.5" />`;
  svg += `<circle cx="${padL + 143}" cy="14" r="3" fill="${riskColor}" />`;
  svg += `<text x="${padL + 156}" y="17.5" font-size="11" font-weight="600" fill="#334155">Risiko DR K1–4 (%)</text>`;

  const bandW = plotW / Math.max(n, 1);
  ordered.forEach((rec, i) => {
    const cp = confPts[i];
    const rp = riskPts[i];
    const isActive = activeRecord && rec.id === activeRecord.id;
    const tip = `<strong>#${i + 1} • ${rec.source_name}</strong><br/>Prediksi: <strong>K${rec.predicted_class} (${rec.label})</strong><br/>Confidence: <strong>${confVals[i].toFixed(1)}%</strong><br/>Risiko DR (K1–4): <strong>${drRiskVals[i].toFixed(1)}%</strong><br/><em>Klik untuk lihat detail</em>`;

    svg += `<g class="chart-epoch-group" data-record-id="${rec.id}" data-tooltip="${escapeHtml(tip)}">`;
    svg += `<line class="chart-crosshair" x1="${cp.x.toFixed(1)}" y1="${padT}" x2="${cp.x.toFixed(1)}" y2="${padT + plotH}" stroke="#64748b" stroke-dasharray="3 3" />`;
    if (isActive) {
      svg += `<circle cx="${cp.x.toFixed(1)}" cy="${cp.y.toFixed(1)}" r="7.5" fill="none" stroke="#0f766e" stroke-width="2" />`;
    }
    svg += `<circle class="chart-dot" cx="${cp.x.toFixed(1)}" cy="${cp.y.toFixed(1)}" r="3.6" fill="${confColor}" stroke="#ffffff" stroke-width="1.3" />`;
    svg += `<circle class="chart-dot" cx="${rp.x.toFixed(1)}" cy="${rp.y.toFixed(1)}" r="3.6" fill="${riskColor}" stroke="#ffffff" stroke-width="1.3" />`;
    svg += `<rect class="chart-epoch-band" x="${(cp.x - bandW / 2).toFixed(1)}" y="${padT}" width="${bandW.toFixed(1)}" height="${plotH}" fill="transparent" />`;
    svg += `</g>`;
  });

  svg += `<text x="${padL + plotW / 2}" y="${H - 6}" text-anchor="middle" font-size="11" font-weight="600" fill="#475569">Urutan Citra Retina yang Diuji</text>`;
  svg += `<text x="14" y="${padT + plotH / 2}" text-anchor="middle" font-size="11" font-weight="600" fill="#475569" transform="rotate(-90 14 ${padT + plotH / 2})">Persentase (%)</text>`;

  els.liveTrendSvg.innerHTML = svg;
  attachChartTooltips(els.liveTrendSvg);
  els.liveTrendSvg.querySelectorAll("[data-record-id]").forEach((node) => {
    node.addEventListener("click", () => {
      const recId = Number(node.dataset.recordId);
      const found = state.records.find((r) => r.id === recId);
      if (found) {
        state.activeRecordId = recId;
        renderInspector(found);
        renderRecentTable();
        renderLiveAnalyticsCurves();
      }
    });
  });
}

function renderLiveProfileCurveSvg(ordered, activeRecord) {
  const W = 540;
  const H = 280;
  const padL = 50;
  const padR = 22;
  const padT = 32;
  const padB = 42;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const activeProbs = CLASS_META.map((c) => Number(activeRecord?.probabilities?.[c.id]?.probability ?? 0));
  const avgProbs = CLASS_META.map((c) => {
    const sum = ordered.reduce((acc, r) => acc + Number(r.probabilities?.[c.id]?.probability ?? 0), 0);
    return Number((sum / Math.max(ordered.length, 1)).toFixed(2));
  });

  const maxY = Math.min(100, Math.max(25, Math.ceil(Math.max(...activeProbs, ...avgProbs) / 10) * 10 + 10));
  const xFor = (cid) => padL + (cid / 4) * plotW;
  const yFor = (val) => padT + (1 - val / maxY) * plotH;

  const activeColor = "#0f766e";
  const avgColor = "#f97316";

  let svg = `
    <defs>
      <linearGradient id="profGradActive" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="${activeColor}" stop-opacity="0.24"/>
        <stop offset="100%" stop-color="${activeColor}" stop-opacity="0.01"/>
      </linearGradient>
      <linearGradient id="profGradAvg" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="${avgColor}" stop-opacity="0.18"/>
        <stop offset="100%" stop-color="${avgColor}" stop-opacity="0.01"/>
      </linearGradient>
    </defs>
  `;

  for (let i = 0; i <= 4; i++) {
    const val = (maxY * i) / 4;
    const y = yFor(val);
    svg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="3 3" />`;
    svg += `<text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#64748b">${Math.round(val)}%</text>`;
  }

  CLASS_META.forEach((c) => {
    const x = xFor(c.id);
    svg += `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="#e2e8f0" stroke-dasharray="3 3" />`;
    svg += `<text x="${x.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#475569">K${c.id} (${c.label})</text>`;
  });

  svg += `<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="none" stroke="#94a3b8" />`;

  const actPts = activeProbs.map((v, cid) => ({ x: xFor(cid), y: yFor(v) }));
  const avgPts = avgProbs.map((v, cid) => ({ x: xFor(cid), y: yFor(v) }));

  const actPath = buildSmoothPath(actPts, padT, padT + plotH);
  const avgPath = buildSmoothPath(avgPts, padT, padT + plotH);
  const actArea = `${actPath} L ${actPts[4].x.toFixed(1)} ${(padT + plotH).toFixed(1)} L ${actPts[0].x.toFixed(1)} ${(padT + plotH).toFixed(1)} Z`;
  const avgArea = `${avgPath} L ${avgPts[4].x.toFixed(1)} ${(padT + plotH).toFixed(1)} L ${avgPts[0].x.toFixed(1)} ${(padT + plotH).toFixed(1)} Z`;

  svg += `<path d="${avgArea}" fill="url(#profGradAvg)" />`;
  svg += `<path d="${actArea}" fill="url(#profGradActive)" />`;
  svg += `<path d="${avgPath}" fill="none" stroke="${avgColor}" stroke-width="2.4" stroke-dasharray="6 4" stroke-linecap="round" />`;
  svg += `<path d="${actPath}" fill="none" stroke="${activeColor}" stroke-width="2.6" stroke-linecap="round" />`;

  // Legend
  svg += `<line x1="${padL + 8}" y1="14" x2="${padL + 24}" y2="14" stroke="${activeColor}" stroke-width="2.6" />`;
  svg += `<circle cx="${padL + 16}" cy="14" r="3" fill="${activeColor}" />`;
  svg += `<text x="${padL + 29}" y="17.5" font-size="11" font-weight="600" fill="#334155">Citra Aktif</text>`;

  svg += `<line x1="${padL + 115}" y1="14" x2="${padL + 131}" y2="14" stroke="${avgColor}" stroke-width="2.4" stroke-dasharray="5 3" />`;
  svg += `<circle cx="${padL + 123}" cy="14" r="3" fill="${avgColor}" />`;
  svg += `<text x="${padL + 136}" y="17.5" font-size="11" font-weight="600" fill="#334155">Rata-rata ${ordered.length} Citra Diuji</text>`;

  const bandW = plotW / 5;
  CLASS_META.forEach((c, i) => {
    const ap = actPts[i];
    const vp = avgPts[i];
    const tip = `<strong>Kelas ${c.id}: ${c.label}</strong><br/>Citra Aktif: <strong>${activeProbs[i].toFixed(2)}%</strong><br/>Rata-rata Upload: <strong>${avgProbs[i].toFixed(2)}%</strong>`;

    svg += `<g class="chart-epoch-group" data-tooltip="${escapeHtml(tip)}">`;
    svg += `<line class="chart-crosshair" x1="${ap.x.toFixed(1)}" y1="${padT}" x2="${ap.x.toFixed(1)}" y2="${padT + plotH}" stroke="#64748b" stroke-dasharray="3 3" />`;
    svg += `<circle class="chart-dot" cx="${vp.x.toFixed(1)}" cy="${vp.y.toFixed(1)}" r="3.5" fill="${avgColor}" stroke="#ffffff" stroke-width="1.3" />`;
    svg += `<circle class="chart-dot" cx="${ap.x.toFixed(1)}" cy="${ap.y.toFixed(1)}" r="4" fill="${activeColor}" stroke="#ffffff" stroke-width="1.4" />`;
    svg += `<rect class="chart-epoch-band" x="${(ap.x - bandW / 2).toFixed(1)}" y="${padT}" width="${bandW.toFixed(1)}" height="${plotH}" fill="transparent" />`;
    svg += `</g>`;
  });

  svg += `<text x="${padL + plotW / 2}" y="${H - 6}" text-anchor="middle" font-size="11" font-weight="600" fill="#475569">Tingkat Keparahan Diabetic Retinopathy</text>`;
  svg += `<text x="14" y="${padT + plotH / 2}" text-anchor="middle" font-size="11" font-weight="600" fill="#475569" transform="rotate(-90 14 ${padT + plotH / 2})">Probabilitas (%)</text>`;

  els.liveProfileSvg.innerHTML = svg;
  attachChartTooltips(els.liveProfileSvg);
}

function renderDistributionChart() {
  const total = state.records.length;
  els.donutTotalNum.textContent = String(total);

  const counts = CLASS_META.map((c) => state.records.filter((r) => r.predicted_class === c.id).length);

  // SVG Donut
  const radius = 56;
  const circumference = 2 * Math.PI * radius;
  let svgInner = `<circle cx="80" cy="80" r="${radius}" fill="none" stroke="#e2e8f0" stroke-width="20" />`;

  if (total > 0) {
    let offset = 0;
    counts.forEach((cnt, idx) => {
      if (cnt === 0) return;
      const frac = cnt / total;
      const dash = frac * circumference;
      svgInner += `<circle cx="80" cy="80" r="${radius}" fill="none" stroke="${CLASS_META[idx].color}" stroke-width="20" stroke-dasharray="${dash} ${circumference - dash}" stroke-dashoffset="${-offset}" transform="rotate(-90 80 80)" />`;
      offset += dash;
    });
  }
  els.distDonutSvg.innerHTML = svgInner;

  // Bars list
  els.distBarsList.innerHTML = "";
  CLASS_META.forEach((cls, idx) => {
    const cnt = counts[idx];
    const pct = total > 0 ? (cnt / total) * 100 : 0;

    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <div class="prob-row-top">
        <span class="prob-row-label">${cls.id} — ${cls.label}</span>
        <span class="prob-row-pct">${cnt} (${pct.toFixed(1)}%)</span>
      </div>
      <div class="prob-track">
        <div class="prob-fill" style="width:${pct}%;background:${cls.color}"></div>
      </div>
    `;
    els.distBarsList.appendChild(row);
  });
}

function renderRecentTable() {
  const recent = state.records.slice(0, 8);
  if (!recent.length) {
    els.recentEmpty.hidden = false;
    els.recentTableWrap.hidden = true;
    return;
  }
  els.recentEmpty.hidden = true;
  els.recentTableWrap.hidden = false;
  els.recentTableBody.innerHTML = "";

  recent.forEach((rec) => {
    const tr = document.createElement("tr");
    if (rec.id === state.activeRecordId) {
      tr.classList.add("selected-row");
    }

    tr.innerHTML = `
      <td><img class="table-thumb" src="${rec.previewUrl}" alt="" /></td>
      <td>${escapeHtml(rec.source_name)}</td>
      <td><span class="class-chip" style="background:${rec.badge_color}">Kelas ${rec.predicted_class}: ${rec.label}</span></td>
      <td><strong>${rec.confidence.toFixed(1)}%</strong></td>
    `;
    tr.addEventListener("click", () => {
      state.activeRecordId = rec.id;
      renderInspector(rec);
      renderRecentTable();
      renderLiveAnalyticsCurves();
    });
    els.recentTableBody.appendChild(tr);
  });
}

function renderFullHistoryTable() {
  const query = els.historySearchInput.value.trim().toLowerCase();
  const clsFilter = els.historyClassFilter.value;

  const filtered = state.records.filter((rec) => {
    const matchesText = !query || rec.source_name.toLowerCase().includes(query);
    const matchesClass = clsFilter === "all" || String(rec.predicted_class) === clsFilter;
    return matchesText && matchesClass;
  });

  if (!filtered.length) {
    els.fullHistoryEmpty.hidden = false;
    els.fullHistoryTableWrap.hidden = true;
    return;
  }
  els.fullHistoryEmpty.hidden = true;
  els.fullHistoryTableWrap.hidden = false;
  els.fullHistoryBody.innerHTML = "";

  filtered.forEach((rec, i) => {
    const tr = document.createElement("tr");
    const gtText =
      rec.true_class !== undefined && rec.true_class !== null
        ? `${rec.true_class} (${rec.true_label}) ${rec.is_correct ? "✓" : "✗"}`
        : "—";

    tr.innerHTML = `
      <td>${i + 1}</td>
      <td><img class="table-thumb" src="${rec.previewUrl}" alt="" /></td>
      <td>${escapeHtml(rec.source_name)}</td>
      <td><span class="class-chip" style="background:${rec.badge_color}">Kelas ${rec.predicted_class}: ${rec.label}</span></td>
      <td>${escapeHtml(gtText)}</td>
      <td><strong>${rec.confidence.toFixed(2)}%</strong></td>
      <td>${rec.inference_ms} ms</td>
      <td><button type="button" class="btn-ghost btn-sm">Lihat</button></td>
    `;
    tr.querySelector("button").addEventListener("click", (e) => {
      e.stopPropagation();
      state.activeRecordId = rec.id;
      switchView("dashboard");
      renderInspector(rec);
      renderRecentTable();
      renderLiveAnalyticsCurves();
    });
    els.fullHistoryBody.appendChild(tr);
  });
}

async function runImageClassification() {
  if (state.isRunning || !state.queuedFiles.length) return;
  state.isRunning = true;
  hideUploadError();
  els.runImagesBtn.disabled = true;
  els.runImagesSpinner.hidden = false;
  els.runImagesText.textContent = `Memproses ${state.queuedFiles.length} foto...`;

  try {
    const formData = new FormData();
    state.queuedFiles.forEach((f) => formData.append("files", f));

    const res = await fetch("/api/predict-batch", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      const msg = typeof data.detail === "object" ? data.detail.message : data.detail;
      showUploadError(msg || "Gagal mengklasifikasikan foto.");
      fetchHealth(false);
      return;
    }

    addRecords(data.results, state.queuedObjectUrls);
  } catch (err) {
    showUploadError("Tidak dapat terhubung ke server FastAPI.");
  } finally {
    state.isRunning = false;
    els.runImagesSpinner.hidden = true;
    els.runImagesText.textContent = "Klasifikasikan Foto Sekarang";
    els.runImagesBtn.disabled = !state.queuedFiles.length;
  }
}

async function runNpzClassification() {
  if (state.isRunning || !state.selectedNpzFile) return;
  state.isRunning = true;
  hideUploadError();
  els.runNpzBtn.disabled = true;
  els.runNpzSpinner.hidden = false;
  els.runNpzText.textContent = "Membaca & memproses .npz...";

  try {
    const formData = new FormData();
    formData.append("file", state.selectedNpzFile);
    formData.append("split", els.npzSplitSelect.value);
    formData.append("limit", els.npzLimitSelect.value);

    const res = await fetch("/api/predict-npz", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      const msg = typeof data.detail === "object" ? data.detail.message : data.detail;
      showUploadError(msg || "Gagal memproses file .npz.");
      fetchHealth(false);
      return;
    }

    addRecords(data.results);
  } catch (err) {
    showUploadError("Tidak dapat terhubung ke server FastAPI.");
  } finally {
    state.isRunning = false;
    els.runNpzSpinner.hidden = true;
    els.runNpzText.textContent = "Proses & Klasifikasikan Dataset .npz";
    els.runNpzBtn.disabled = !state.selectedNpzFile;
  }
}

let cachedDatasetOverview = null;
let activeDatasetSplit = "all";

const VIZ_CLASS_COLORS = ["#10b981", "#3b82f6", "#f59e0b", "#f97316", "#f43f5e"];

async function loadDatasetOverview() {
  try {
    const res = await fetch("/api/dataset-overview");
    const data = await res.json();
    if (!data.available) {
      els.datasetOverviewSub.textContent = data.message;
      return;
    }
    cachedDatasetOverview = data;
    els.datasetOverviewSub.textContent = `${data.filename} (${data.size_mb} MB) • Total ${data.total_samples.toLocaleString("id-ID")} citra fundus (${data.image_shape.join("×")})`;

    renderDatasetDistChart(data, activeDatasetSplit);
    renderSplitDonutAndBars(data);
    renderDatasetRgbBars(data.rgb_stats);
  } catch (err) {
    els.datasetOverviewSub.textContent = "Gagal memuat ringkasan dataset.";
  }
}

function renderSplitDonutAndBars(overview) {
  const splitDefs = [
    { key: "train", label: "Train Set", color: "#3b5bdb" },
    { key: "test", label: "Test Set", color: "#14b8a6" },
    { key: "val", label: "Validation", color: "#38bdf8" },
  ];
  const total = Math.max(overview.total_samples || 1, 1);
  els.splitDonutTotal.textContent = overview.total_samples.toLocaleString("id-ID");

  const radius = 50;
  const circ = 2 * Math.PI * radius;
  let offset = 0;
  let svg = `<circle cx="75" cy="75" r="${radius}" fill="none" stroke="#eef2f7" stroke-width="18" />`;

  els.splitProportionBars.innerHTML = "";
  splitDefs.forEach((sp) => {
    const cnt = overview.splits[sp.key]?.count || 0;
    const pct = (cnt / total) * 100;
    const dash = (cnt / total) * circ;
    const tip = `<strong>${sp.label}</strong><br/>${cnt} citra (${pct.toFixed(1)}%)`;
    svg += `<circle class="chart-hover-bar" data-tooltip="${escapeHtml(tip)}" cx="75" cy="75" r="${radius}" fill="none" stroke="${sp.color}" stroke-width="18" stroke-dasharray="${dash} ${circ - dash}" stroke-dashoffset="${-offset}" transform="rotate(-90 75 75)" />`;
    offset += dash;

    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <div class="prob-row-top">
        <span class="prob-row-label">${sp.label}</span>
        <span class="prob-row-pct">${cnt} (${pct.toFixed(1)}%)</span>
      </div>
      <div class="prob-track">
        <div class="prob-fill" style="width:${pct}%;background:${sp.color}"></div>
      </div>
    `;
    els.splitProportionBars.appendChild(row);
  });

  els.splitDonutSvg.innerHTML = svg;
  attachChartTooltips(els.splitDonutSvg);
}

function renderDatasetRgbBars(rgbStats) {
  if (!rgbStats) return;
  const channels = [
    { name: "Red Channel", mean: rgbStats.mean_255[0], std: rgbStats.std_255[0], norm: rgbStats.mean_norm[0], color: "#ef4444" },
    { name: "Green Channel", mean: rgbStats.mean_255[1], std: rgbStats.std_255[1], norm: rgbStats.mean_norm[1], color: "#10b981" },
    { name: "Blue Channel", mean: rgbStats.mean_255[2], std: rgbStats.std_255[2], norm: rgbStats.mean_norm[2], color: "#3b82f6" },
  ];
  els.datasetRgbBars.innerHTML = channels
    .map((ch) => {
      const pct = Math.min(100, (ch.mean / 255) * 100);
      return `
        <div class="rgb-bar-row">
          <div class="rgb-bar-top">
            <strong>${ch.name}</strong>
            <span>μ=${ch.mean} (±${ch.std}) • norm ${ch.norm}</span>
          </div>
          <div class="prob-track">
            <div class="prob-fill" style="width:${pct.toFixed(1)}%;background:${ch.color}"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderDatasetDistChart(overview, splitKey) {
  let counts = [0, 0, 0, 0, 0];
  let splitTitle = "Semua Split (Train + Val + Test)";
  if (splitKey === "all") {
    ["train", "val", "test"].forEach((k) => {
      const arr = overview.splits[k]?.class_counts || [0, 0, 0, 0, 0];
      arr.forEach((v, i) => {
        counts[i] += v;
      });
    });
  } else {
    counts = overview.splits[splitKey]?.class_counts || [0, 0, 0, 0, 0];
    const labelMap = { train: "Train Set", val: "Validation Set", test: "Test Set" };
    splitTitle = labelMap[splitKey] || splitKey;
  }

  const totalSplit = counts.reduce((a, b) => a + b, 0) || 1;
  const maxCnt = Math.max(...counts, 1);

  const W = 640;
  const H = 310;
  const padL = 48;
  const padR = 20;
  const padT = 36;
  const padB = 54;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  let svg = `<defs>`;
  VIZ_CLASS_COLORS.forEach((color, cid) => {
    svg += `<linearGradient id="dsModernGrad${cid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${color}" stop-opacity="0.96"/><stop offset="100%" stop-color="${color}" stop-opacity="0.65"/></linearGradient>`;
  });
  svg += `</defs>`;

  [0, 0.25, 0.5, 0.75, 1].forEach((frac) => {
    const y = padT + plotH * (1 - frac);
    svg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="4 4" />`;
    svg += `<text x="${padL - 10}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b">${Math.round(maxCnt * frac)}</text>`;
  });

  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#cbd5e1" />`;

  const slotW = plotW / 5;
  const barW = 58;
  counts.forEach((cnt, cid) => {
    const x = padL + cid * slotW + (slotW - barW) / 2;
    const h = (cnt / maxCnt) * (plotH - 10);
    const y = padT + plotH - h;
    const pct = ((cnt / totalSplit) * 100).toFixed(1);
    const shortLabel = CLASS_META[cid].label.replace("Proliferative DR", "Prolif. DR");
    const tip = `<strong>${splitTitle}</strong><br/>Kelas ${cid}: ${CLASS_META[cid].label}<br/>Jumlah: <strong>${cnt} citra</strong> (${pct}%)`;

    // Soft background track behind bar
    svg += `<rect x="${x.toFixed(1)}" y="${padT}" width="${barW}" height="${plotH}" rx="10" fill="#eef2f7" opacity="0.55" />`;
    svg += `<rect class="chart-hover-bar" data-tooltip="${escapeHtml(tip)}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW}" height="${h.toFixed(1)}" rx="10" fill="url(#dsModernGrad${cid})" />`;
    svg += `<text x="${(x + barW / 2).toFixed(1)}" y="${(y - 16).toFixed(1)}" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">${cnt}</text>`;
    svg += `<text x="${(x + barW / 2).toFixed(1)}" y="${(y - 4).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="600" fill="#64748b">${pct}%</text>`;
    svg += `<text x="${(x + barW / 2).toFixed(1)}" y="${padT + plotH + 20}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#334155">Kelas ${cid}</text>`;
    svg += `<text x="${(x + barW / 2).toFixed(1)}" y="${padT + plotH + 35}" text-anchor="middle" font-size="10.5" fill="#64748b">${shortLabel}</text>`;
  });

  els.datasetDistSvg.innerHTML = svg;
  attachChartTooltips(els.datasetDistSvg);
}

function renderRocCurveSvg(rocCurves, macroAuc) {
  els.rocLegendRow.innerHTML = `<span class="roc-legend-pill">Macro AUC: <strong>${Number(macroAuc).toFixed(4)}</strong></span>`;
  (rocCurves || []).forEach((c, idx) => {
    const col = VIZ_CLASS_COLORS[idx] || c.badge_color;
    els.rocLegendRow.innerHTML += `
      <span class="roc-legend-pill">
        <span class="roc-legend-swatch" style="background:${col}"></span>
        K${c.class_id} ${c.label}: <strong>${c.auc.toFixed(3)}</strong>
      </span>
    `;
  });

  const W = 520;
  const H = 310;
  const padL = 48;
  const padR = 16;
  const padT = 16;
  const padB = 44;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  let svg = `<defs>`;
  (rocCurves || []).forEach((c, idx) => {
    const col = VIZ_CLASS_COLORS[idx] || c.badge_color;
    svg += `<linearGradient id="rocGrad${c.class_id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${col}" stop-opacity="0.14"/><stop offset="100%" stop-color="${col}" stop-opacity="0.0"/></linearGradient>`;
  });
  svg += `</defs>`;

  [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
    const x = padL + v * plotW;
    const y = padT + (1 - v) * plotH;
    svg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="4 4" />`;
    svg += `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="#e2e8f0" stroke-dasharray="4 4" />`;
    svg += `<text x="${x.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle" font-size="10" fill="#64748b">${v.toFixed(2)}</text>`;
    svg += `<text x="${padL - 8}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-size="10" fill="#64748b">${v.toFixed(2)}</text>`;
  });

  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#cbd5e1" />`;
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#cbd5e1" />`;
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT}" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="6 4" />`;

  (rocCurves || []).forEach((c, idx) => {
    const col = VIZ_CLASS_COLORS[idx] || c.badge_color;
    const pts = c.fpr.map((fp, i) => ({
      x: padL + fp * plotW,
      y: padT + (1 - c.tpr[i]) * plotH,
    }));
    const pathD = buildSmoothPath(pts, padT, padT + plotH);
    const areaD = `${pathD} L ${(padL + plotW).toFixed(1)} ${(padT + plotH).toFixed(1)} L ${padL} ${(padT + plotH).toFixed(1)} Z`;
    const tip = `<strong>Kelas ${c.class_id}: ${c.label}</strong><br/>ROC-AUC (OvR): <strong>${c.auc.toFixed(4)}</strong>`;
    svg += `<path d="${areaD}" fill="url(#rocGrad${c.class_id})" />`;
    svg += `<path d="${pathD}" fill="none" stroke="${col}" stroke-width="2.6" stroke-linecap="round" class="chart-hover-bar" data-tooltip="${escapeHtml(tip)}" />`;
  });

  svg += `<text x="${padL + plotW / 2}" y="${H - 8}" text-anchor="middle" font-size="11" font-weight="600" fill="#475569">False Positive Rate (1 - Specificity)</text>`;
  svg += `<text x="14" y="${padT + plotH / 2}" text-anchor="middle" font-size="11" font-weight="600" fill="#475569" transform="rotate(-90 14 ${padT + plotH / 2})">True Positive Rate (Recall)</text>`;

  els.rocCurveSvg.innerHTML = svg;
  attachChartTooltips(els.rocCurveSvg);
}

function renderPerClassBarsSvg(perClass) {
  const W = 520;
  const H = 340;
  const padL = 44;
  const padR = 16;
  const padT = 38;
  const padB = 46;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const series = [
    { key: "precision", label: "Precision", color: "#3b5bdb" },
    { key: "recall", label: "Recall", color: "#0ea5e9" },
    { key: "f1", label: "F1-Score", color: "#10b981" },
  ];

  let svg = `<defs>`;
  series.forEach((s) => {
    svg += `<linearGradient id="pcGrad_${s.key}" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${s.color}" stop-opacity="0.96"/><stop offset="100%" stop-color="${s.color}" stop-opacity="0.68"/></linearGradient>`;
  });
  svg += `</defs>`;

  series.forEach((s, i) => {
    const lx = padL + i * 115;
    svg += `<rect x="${lx}" y="10" width="12" height="12" rx="4" fill="${s.color}" />`;
    svg += `<text x="${lx + 18}" y="20" font-size="11" font-weight="600" fill="#334155">${s.label}</text>`;
  });

  [0, 25, 50, 75, 100].forEach((val) => {
    const y = padT + (1 - val / 100) * plotH;
    svg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="4 4" />`;
    svg += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#64748b">${val}%</text>`;
  });
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#cbd5e1" />`;

  const groupW = plotW / Math.max(perClass.length, 1);
  const bw = 20;
  const gap = 5;

  perClass.forEach((p, idx) => {
    const gx = padL + idx * groupW + (groupW - (bw * 3 + gap * 2)) / 2;
    series.forEach((s, si) => {
      const val = Number(p[s.key] || 0);
      const h = (val / 100) * plotH;
      const x = gx + si * (bw + gap);
      const y = padT + plotH - h;
      const tip = `<strong>K${p.class_id}: ${p.label}</strong> (n=${p.support})<br/>${s.label}: <strong>${val.toFixed(2)}%</strong>`;
      svg += `<rect x="${x.toFixed(1)}" y="${padT}" width="${bw}" height="${plotH}" rx="6" fill="#eef2f7" opacity="0.55" />`;
      svg += `<rect class="chart-hover-bar" data-tooltip="${escapeHtml(tip)}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${h.toFixed(1)}" rx="6" fill="url(#pcGrad_${s.key})" />`;
      svg += `<text x="${(x + bw / 2).toFixed(1)}" y="${(y - 4).toFixed(1)}" text-anchor="middle" font-size="9" font-weight="700" fill="#334155">${Math.round(val)}</text>`;
    });
    const shortLbl = p.label.replace("Proliferative DR", "Prolif.");
    svg += `<text x="${(padL + idx * groupW + groupW / 2).toFixed(1)}" y="${padT + plotH + 18}" text-anchor="middle" font-size="11" font-weight="600" fill="#475569">K${p.class_id}: ${shortLbl}</text>`;
  });

  els.perClassBarSvg.innerHTML = svg;
  attachChartTooltips(els.perClassBarSvg);
}

function renderConfusionMatrixTable(matrix, isPercent) {
  const maxVal = Math.max(...matrix.flat(), 1);
  let html = '<table class="cm-table"><thead><tr><th>Aktual \\ Pred</th>';
  CLASS_META.forEach((c) => {
    html += `<th>K${c.id}</th>`;
  });
  html += "</tr></thead><tbody>";

  matrix.forEach((row, i) => {
    html += `<tr><th>K${i} (${CLASS_META[i].label})</th>`;
    row.forEach((val, j) => {
      const alpha = (val / maxVal) * 0.78;
      const bg = i === j ? `rgba(15, 118, 110, ${Math.max(alpha, 0.08)})` : `rgba(220, 38, 38, ${alpha * 0.65})`;
      const color = alpha > 0.45 ? "#ffffff" : "#0f172a";
      const text = isPercent ? `${Number(val).toFixed(1)}%` : String(val);
      html += `<td style="background:${bg};color:${color};font-weight:${i === j ? 700 : 500}">${text}</td>`;
    });
    html += "</tr>";
  });
  html += "</tbody></table>";
  return html;
}

function renderEvalSampleGrid(samples) {
  els.evalSampleGrid.innerHTML = "";
  (samples || []).forEach((s) => {
    const card = document.createElement("div");
    card.className = `eval-sample-card ${s.is_correct ? "correct" : "incorrect"}`;
    card.innerHTML = `
      <img src="${s.thumbnail_url}" alt="Test #${s.test_index}" />
      <div class="eval-sample-meta">
        <strong>${s.is_correct ? "✓ Benar" : "✗ Salah"} (#${s.test_index})</strong>
        <div>Aktual: K${s.true_class} (${s.true_label})</div>
        <div>Prediksi: K${s.predicted_class} (${s.predicted_label}) • ${s.confidence}%</div>
      </div>
    `;
    els.evalSampleGrid.appendChild(card);
  });
}

async function runLocalTestEvaluation() {
  els.runEvalBtn.disabled = true;
  els.runEvalSpinner.hidden = false;
  els.runEvalText.textContent = "Mengevaluasi 400 citra...";
  els.evalErrorBox.hidden = true;

  try {
    const res = await fetch("/api/evaluate-local-test", { method: "POST" });
    const data = await res.json();
    if (!res.ok) {
      const msg = typeof data.detail === "object" ? data.detail.message : data.detail;
      els.evalErrorBox.hidden = false;
      els.evalErrorBox.textContent = msg || "Gagal mengevaluasi test set.";
      return;
    }

    els.evalEmpty.hidden = true;
    els.evalResultsBox.hidden = false;
    els.evalAcc.textContent = `${data.accuracy}%`;
    els.evalBalAcc.textContent = `${data.balanced_accuracy}%`;
    els.evalMacroF1.textContent = `${data.macro_f1}%`;
    els.evalAucMacro.textContent = data.macro_auc !== undefined ? String(data.macro_auc) : "—";
    els.evalQwk.textContent = String(data.qwk);

    renderRocCurveSvg(data.roc_curves, data.macro_auc);
    renderPerClassBarsSvg(data.per_class);
    els.cmRawWrap.innerHTML = renderConfusionMatrixTable(data.confusion_matrix, false);
    els.cmNormWrap.innerHTML = renderConfusionMatrixTable(data.cm_normalized, true);
    renderEvalSampleGrid(data.sample_predictions);
    if (data.model_comparison) {
      renderBpnnComparison(data.model_comparison, data.best_model_name);
    }

    // Per-class metrics table
    let mHtml = '<table class="data-table"><thead><tr><th>Kelas</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr></thead><tbody>';
    data.per_class.forEach((p) => {
      mHtml += `<tr><td>K${p.class_id}: ${p.label}</td><td>${p.precision}%</td><td>${p.recall}%</td><td>${p.f1}%</td><td>${p.support}</td></tr>`;
    });
    mHtml += "</tbody></table>";
    els.perClassMetricsWrap.innerHTML = mHtml;
  } catch (err) {
    els.evalErrorBox.hidden = false;
    els.evalErrorBox.textContent = "Tidak dapat terhubung ke server FastAPI.";
  } finally {
    els.runEvalBtn.disabled = false;
    els.runEvalSpinner.hidden = true;
    els.runEvalText.textContent = "Jalankan Evaluasi Test Set";
  }
}

function exportCsv() {
  if (!state.records.length) return;
  const headers = ["No", "Sumber", "Prediksi_Kelas", "Label_Prediksi", "Confidence_Persen", "Ground_Truth", "Inferensi_ms"];
  const rows = state.records.map((r, i) => [
    i + 1,
    `"${String(r.source_name).replace(/"/g, '""')}"`,
    r.predicted_class,
    `"${r.label}"`,
    r.confidence,
    r.true_class !== undefined ? `${r.true_class} (${r.true_label})` : "",
    r.inference_ms,
  ]);
  const csv = [headers.join(","), ...rows.map((row) => row.join(","))].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "hasil_klasifikasi_retinamnist.csv";
  a.click();
  URL.revokeObjectURL(url);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Navigation & Global Event Listeners
document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});

function toggleSidebar() {
  if (window.innerWidth <= 860) {
    els.sidebar.classList.remove("collapsed");
    const isOpen = els.sidebar.classList.toggle("open");
    els.menuToggleBtn.setAttribute("aria-expanded", String(isOpen));
    els.sidebarToggleBtn.setAttribute("aria-expanded", String(isOpen));
  } else {
    els.sidebar.classList.remove("open");
    const isCollapsed = els.sidebar.classList.toggle("collapsed");
    els.menuToggleBtn.setAttribute("aria-expanded", String(!isCollapsed));
    els.sidebarToggleBtn.setAttribute("aria-expanded", String(!isCollapsed));
    try {
      localStorage.setItem("retinascan_sidebar_collapsed", String(isCollapsed));
    } catch (_) {}
  }
}

function restoreSidebarState() {
  if (window.innerWidth > 860) {
    let savedCollapsed = false;
    try {
      savedCollapsed = localStorage.getItem("retinascan_sidebar_collapsed") === "true";
    } catch (_) {}
    els.sidebar.classList.toggle("collapsed", savedCollapsed);
    els.menuToggleBtn.setAttribute("aria-expanded", String(!savedCollapsed));
    els.sidebarToggleBtn.setAttribute("aria-expanded", String(!savedCollapsed));
  } else {
    els.sidebar.classList.remove("collapsed");
    els.menuToggleBtn.setAttribute("aria-expanded", "false");
    els.sidebarToggleBtn.setAttribute("aria-expanded", "false");
  }
}

els.menuToggleBtn.addEventListener("click", toggleSidebar);
els.sidebarToggleBtn.addEventListener("click", toggleSidebar);
els.goFullHistoryBtn.addEventListener("click", () => switchView("history"));
els.exportCsvBtn.addEventListener("click", exportCsv);

els.sidebarReloadBtn.addEventListener("click", () => fetchHealth(true));
els.alertReloadBtn.addEventListener("click", () => fetchHealth(true));

els.tabImagesBtn.addEventListener("click", () => setUploadMode("images"));
els.tabNpzBtn.addEventListener("click", () => setUploadMode("npz"));
els.clearUploadBtn.addEventListener("click", clearUploads);

// Image Dropzone
els.imageDropzone.addEventListener("click", () => els.imageFileInput.click());
els.imageDropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    els.imageFileInput.click();
  }
});
els.imageFileInput.addEventListener("change", (e) => {
  if (e.target.files?.length) handleImageSelection(e.target.files);
});
els.imageDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.imageDropzone.classList.add("drag-over");
});
els.imageDropzone.addEventListener("dragleave", () => els.imageDropzone.classList.remove("drag-over"));
els.imageDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.imageDropzone.classList.remove("drag-over");
  if (e.dataTransfer.files?.length) handleImageSelection(e.dataTransfer.files);
});

// NPZ Dropzone
els.npzDropzone.addEventListener("click", () => els.npzFileInput.click());
els.npzDropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    els.npzFileInput.click();
  }
});
els.npzFileInput.addEventListener("change", (e) => {
  if (e.target.files?.[0]) handleNpzSelection(e.target.files[0]);
});
els.npzDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.npzDropzone.classList.add("drag-over");
});
els.npzDropzone.addEventListener("dragleave", () => els.npzDropzone.classList.remove("drag-over"));
els.npzDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.npzDropzone.classList.remove("drag-over");
  if (e.dataTransfer.files?.[0]) handleNpzSelection(e.dataTransfer.files[0]);
});

els.runImagesBtn.addEventListener("click", runImageClassification);
els.runNpzBtn.addEventListener("click", runNpzClassification);

els.historySearchInput.addEventListener("input", renderFullHistoryTable);
els.historyClassFilter.addEventListener("change", renderFullHistoryTable);
els.clearHistoryBtn.addEventListener("click", () => {
  state.records = [];
  state.activeRecordId = null;
  els.inspectorEmpty.hidden = false;
  els.inspectorContent.hidden = true;
  els.inspectorLatencyBadge.hidden = true;
  els.inspectorRgbEmpty.hidden = false;
  els.inspectorRgbSection.hidden = true;
  els.inspectorSourceName.textContent = "Unggah foto atau dataset untuk melihat analisis per citra.";
  updateDashboard();
});

els.runEvalBtn.addEventListener("click", runLocalTestEvaluation);

els.datasetSplitTabs.querySelectorAll(".split-tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    activeDatasetSplit = btn.dataset.split;
    els.datasetSplitTabs.querySelectorAll(".split-tab-btn").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });
    if (cachedDatasetOverview) {
      renderDatasetDistChart(cachedDatasetOverview, activeDatasetSplit);
    }
  });
});

// Initialize
restoreSidebarState();
fetchHealth(false);
loadDatasetOverview();
renderLiveAnalyticsCurves();
renderDistributionChart();
