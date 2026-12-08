import { api, toast, escapeHtml } from "./core.js";

const $ = (id) => document.getElementById(id);
const form = $("edgeAnalysisForm");
const result = $("edgeAnalysisResult");
const history = $("edgeHistory");

const shown = (value, suffix = "", digits = 1) =>
    value == null || !Number.isFinite(Number(value)) ? "--" : `${Number(value).toFixed(digits)}${suffix}`;
const hasNumber = (value) => value !== null && value !== undefined && value !== "" && Number.isFinite(Number(value));
const when = (value) => {
    if (!value) return "Not yet reported";
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? escapeHtml(value) : escapeHtml(date.toLocaleString());
};
const parseStatuses = (row) => String(row?.model_status || "").split(";");
const detectionsOf = (row) => Array.isArray(row?.detections) ? row.detections : [];

function renderDetections(detections) {
    const target = $("piDetectionList");
    if (!target) return;
    if (!detections.length) {
        target.innerHTML = '<p class="muted">No detections reported for this capture.</p>';
        return;
    }
    target.innerHTML = detections.map((detection) => {
        const box = detection.bbox || {};
        const coords = [box.x1, box.y1, box.x2, box.y2].every(hasNumber)
            ? `Box: (${[box.x1, box.y1, box.x2, box.y2].map((v) => Number(v).toFixed(0)).join(", ")})`
            : "Bounding box not reported";
        const confidence = hasNumber(detection.confidence)
            ? `${(Number(detection.confidence) * 100).toFixed(1)}%` : "Confidence not reported";
        return `<article class="alert-row"><div class="alert-row__body"><strong>${escapeHtml(detection.class_name || detection.identity || "Unknown class")}</strong> · ${escapeHtml(confidence)}<br><span class="muted">${escapeHtml(coords)}</span></div></article>`;
    }).join("");
}

function shelfLifeText(days, status, warnings, model, modelKind) {
    if (status !== "ok" || days == null || !Number.isFinite(Number(days))) {
        return { value: status && status !== "ok" ? status.replaceAll("_", " ") : "Not run", note: "No valid trained-model estimate was reported." };
    }
    const text = (Array.isArray(warnings) ? warnings : []).join(" ");
    if (Number(days) < 0 || Number(days) > 11 || /clamp|outside every reading|extrapolat|out.of.envelope|unreliable/i.test(text)) {
        return { value: "Withheld", note: "The model flagged this estimate as clamped or outside its supported input range." };
    }
    if (modelKind !== "trained-model") {
        return { value: "Not shown", note: "The returned estimate is not identified as a trained-model result." };
    }
    return { value: `${Number(days).toFixed(2)} days`, note: `Trained-model prediction · ${model || "RSL model"}` };
}

function renderLatestCapture(row) {
    const state = $("piCaptureState"), frame = $("latestPiImageFrame");
    if (!row) {
        if (state) { state.className = "pill pill--muted"; state.textContent = "Not yet reported"; }
        if (frame) frame.innerHTML = '<p class="small muted">No Raspberry Pi capture has been reported yet.</p>';
        ["piCaptureTimestamp", "piProduceIdentity"].forEach((id) => { if ($(id)) $(id).textContent = "Not yet reported"; });
        ["piBananaVariety", "piVisualAdvisory"].forEach((id) => { if ($(id)) $(id).textContent = "Not yet reported"; });
        if ($("piVisualObservations")) $("piVisualObservations").textContent = "";
        ["piRipeness", "piShelfLife"].forEach((id) => { if ($(id)) $(id).textContent = "Not available"; });
        $("piDaysToRipen").textContent = "Not run";
        $("piShelfLifeNote").textContent = "";
        renderDetections([]);
        return;
    }
    const statuses = parseStatuses(row);
    const routeName = row.variety_info?.route || "";
    if (state) {
        const unavailable = routeName === "invalid";
        state.className = unavailable ? "pill pill--muted" : "pill pill--ok";
        state.textContent = unavailable ? "Analysis unavailable · capture a clearer image" : "Capture received";
    }
    if (frame) frame.innerHTML = row.image_url
        ? `<img src="${escapeHtml(row.image_url)}" alt="Original Raspberry Pi capture" style="max-width:100%;height:auto;max-height:420px;object-fit:contain;border-radius:12px">`
        : '<p class="small muted">Image reference was not stored.</p>';
    const cameraSource = row.hardware_status?.camera_capture;
    $("piCaptureTimestamp").textContent = cameraSource === "captured"
        ? `CSI capture ${when(row.captured_at)}`
        : `${cameraSource === "explicit_image" ? "Explicit image" : cameraSource === "fallback_image" ? "Configured fallback image" : "Image"}; capture time unverified; processed ${when(row.created_at)}`;
    const confidence = hasNumber(row.identity_confidence)
        ? ` · ${(Number(row.identity_confidence) * 100).toFixed(1)}% confidence` : " · confidence unavailable";
    $("piProduceIdentity").textContent = `${row.identity || "Identity unavailable"}${confidence}`;
    const varietyInfo = row.variety_info || {};
    const identification = varietyInfo.identification || {};
    const variety = varietyInfo.variety || "Unknown";
    const varietyConfidence = hasNumber(identification.confidence)
        ? ` · ${(Number(identification.confidence) * 100).toFixed(1)}% confidence` : "";
    $("piBananaVariety").textContent = `${variety}${varietyConfidence} · ${(varietyInfo.route || "unknown route").replaceAll("_", " ")}`;
    if ($("piVarietyScope")) $("piVarietyScope").textContent = identification.source === "item_metadata"
        ? `User selected; not model classified. ${varietyInfo.validation_scope || "Cultivar validation is not established."}`
        : (varietyInfo.validation_scope || "No automatic banana variety model is configured.");
    const advisory = row.visual_advisory || {};
    $("piVisualAdvisory").textContent = advisory.advisory || "No visual advisory reported.";
    const observations = advisory.observations || {};
    $("piVisualObservations").textContent = Object.entries(observations)
        .map(([key, value]) => `${key.replaceAll("_", " ")}: ${value}`).join(" · ");
    $("piRipeness").textContent = row.ripeness
        ? `${row.ripeness}${hasNumber(row.ripeness_confidence) ? ` · ${(Number(row.ripeness_confidence) * 100).toFixed(1)}% confidence` : ""}`
        : (statuses[1] || "Not applicable").replaceAll("_", " ");
    $("piDaysToRipen").textContent = row.days_to_ripen != null && statuses[2] === "ok"
        ? shown(row.days_to_ripen, " days", 2) : (statuses[2] || "not_run").replaceAll("_", " ");
    const legacyPiModel = !row.shelf_model_kind && row.prediction_source === "raspberry-pi-local" && statuses[3] === "ok";
    const legacyBoundary = legacyPiModel && hasNumber(row.remaining_shelf_life_days)
        && (Number(row.remaining_shelf_life_days) <= 0 || Number(row.remaining_shelf_life_days) >= 11);
    const shelf = legacyBoundary
        ? { value: "Withheld", note: "This older record lacks raw-output warnings and is at the model output boundary." }
        : shelfLifeText(row.remaining_shelf_life_days, statuses[3], row.shelf_warnings,
            row.shelf_model || (legacyPiModel ? "Raspberry Pi trained model" : null),
            row.shelf_model_kind || (legacyPiModel ? "trained-model" : null));
    $("piShelfLife").textContent = shelf.value;
    $("piShelfLifeNote").textContent = shelf.note;
    renderDetections(detectionsOf(row));
}

function renderPiSensors(reading) {
    const values = [
        ["piTemperatureValue", shown(reading?.temperature_c, " °C")],
        ["piHumidityValue", shown(reading?.humidity_pct, " %", 1)],
        ["piPressureValue", shown(reading?.pressure_hpa, " hPa")],
        ["piAdcValue", reading?.mq135_adc == null ? "--" : String(reading.mq135_adc)],
        ["piGasFeatureValue", reading?.gas_feature == null ? "--" : shown(reading.gas_feature, "", 3)],
    ];
    values.forEach(([id, value]) => { if ($(id)) $(id).textContent = value; });
    $("piHumiditySource").textContent = reading?.humidity_source || "Not yet reported";
    const readingSource = reading?.source === "live" || reading?.source === "raspberry-pi-local"
        ? "Raspberry Pi" : reading?.source;
    $("piSensorStamp").textContent = reading?.recorded_at
        ? `Reported ${when(reading.recorded_at)} · Source: ${readingSource || "Not yet reported"}`
        : "Not yet reported";
    if ($("pressureValue")) $("pressureValue").innerHTML = reading?.pressure_hpa == null ? "--" : `${shown(reading.pressure_hpa)}<small> hPa</small>`;
    if ($("mq135Value")) $("mq135Value").textContent = reading?.mq135_adc == null ? "--" : String(reading.mq135_adc);
    if ($("gasFeatureValue")) $("gasFeatureValue").textContent = reading?.gas_feature == null ? "--" : shown(reading.gas_feature, "", 3);
}

function renderStatus(status) {
    const backend = status.windows_backend || {};
    $("windowsBackendStatus").innerHTML = `<p>Flask backend: <strong>${escapeHtml(backend.status || "Not reported")}</strong></p><p>Database: <strong>${escapeHtml(backend.database || status.database || "Not reported")}</strong></p>`;
    const pi = status.raspberry_pi || {};
    if (!pi.device) $("remotePiStatus").textContent = "Not yet reported";
    else {
        const remoteLabel = pi.status === "online" ? "Online" : pi.status === "offline" ? "Offline" : "Not yet reported";
        $("remotePiStatus").innerHTML = `<p>Status: <strong>${remoteLabel}</strong></p><p>Device: ${escapeHtml(pi.device.name || "Raspberry Pi")}</p><p>Last seen: ${when(pi.device.last_seen_at)}</p>`;
    }
    const hardware = pi.hardware_status;
    if (!hardware) $("piHardwareStatus").textContent = "Not yet reported";
    else {
        const sensors = hardware.sensors || {};
        const camera = hardware.camera_capture === "captured" ? "CSI capture received"
            : hardware.camera_capture === "explicit_image" ? "explicit image used; CSI not used"
            : hardware.camera_capture === "fallback_image" ? "fallback image; camera not confirmed" : "Not yet reported";
        const parts = [
            `Camera: ${camera}`,
            `BME280: ${sensors.bme280 == null ? "Not yet reported" : sensors.bme280 ? "reported connected" : "reported unavailable"}`,
            `PCF8591: ${sensors.pcf8591 == null ? "Not yet reported" : sensors.pcf8591 ? "reported connected" : "reported unavailable"}`,
            `Humidity: ${sensors.humidity == null ? "Not yet reported" : sensors.humidity ? "reported" : "not reported"}`,
        ];
        const diagnostics = Array.isArray(hardware.diagnostics) ? hardware.diagnostics : [];
        $("piHardwareStatus").innerHTML = `<p>${parts.map(escapeHtml).join("<br>")}</p>${diagnostics.length ? `<p class="muted">${diagnostics.map(escapeHtml).join("; ")}</p>` : ""}`;
    }
    $("piModelStatus").textContent = pi.model_status || "Not yet reported";
    if ($("edgeSystemStatus")) $("edgeSystemStatus").textContent = "Backend and remote Pi status are shown above.";
    renderPiSensors(pi.reading);
}

async function loadHistory() {
    if (!history) return;
    try {
        const data = await api("/api/v1/edge/history?limit=20");
        const rows = data.predictions || [];
        history.innerHTML = rows.length ? rows.map((row) => {
            const names = detectionsOf(row).map((d) => d.class_name).filter(Boolean).join(", ");
            const states = parseStatuses(row);
            const days = row.days_to_ripen != null && states[2] === "ok"
                ? `${Number(row.days_to_ripen).toFixed(2)} days` : (states[2] || "not_run").replaceAll("_", " ");
            const oldPiModel = !row.shelf_model_kind && row.prediction_source === "raspberry-pi-local" && states[3] === "ok";
            const oldBoundary = oldPiModel && hasNumber(row.remaining_shelf_life_days)
                && (Number(row.remaining_shelf_life_days) <= 0 || Number(row.remaining_shelf_life_days) >= 11);
            const shelf = oldBoundary
                ? { value: "Withheld", note: "older result at model output boundary" }
                : shelfLifeText(row.remaining_shelf_life_days, states[3], row.shelf_warnings,
                    row.shelf_model || (oldPiModel ? "Raspberry Pi trained model" : null),
                    row.shelf_model_kind || (oldPiModel ? "trained-model" : null));
            const varietyInfo = row.variety_info || {};
            const advisory = row.visual_advisory?.advisory || "No visual advisory reported.";
            return `<article class="alert-row">${row.image_url ? `<img src="${escapeHtml(row.image_url)}" alt="Analyzed produce" style="width:64px;height:64px;object-fit:cover;border-radius:8px">` : ""}<div class="alert-row__body"><strong>${escapeHtml(row.identity || "Identity unavailable")}</strong> · ${escapeHtml(row.ripeness || "Not applicable")}<br><span class="muted">${when(row.captured_at || row.created_at)} · detections: ${escapeHtml(names || "not reported")} · days to ripe ${escapeHtml(days)} · shelf life ${escapeHtml(shelf.value)} (${escapeHtml(shelf.note)}) · ${escapeHtml(row.model_status || "status unavailable")}</span><br><span>Variety: ${escapeHtml(varietyInfo.variety || "Unknown")} · ${escapeHtml((varietyInfo.route || "unknown route").replaceAll("_", " "))}</span><br><span class="muted">Visual advisory: ${escapeHtml(advisory)}</span></div></article>`;
        }).join("") : "No saved analyses yet.";
    } catch (error) { history.textContent = error.message; }
}

async function refreshMonitoring() {
    try {
        const [status, latest] = await Promise.all([
            api("/api/v1/edge/status"),
            api("/api/v1/edge/history?source=raspberry-pi-local&limit=1"),
        ]);
        renderStatus(status);
        renderLatestCapture((latest.predictions || [])[0] || null);
    } catch (error) {
        if ($("windowsBackendStatus")) $("windowsBackendStatus").textContent = `Unable to refresh status: ${error.message}`;
    }
}

function shelfForManual(shelf) {
    return shelfLifeText(shelf.days, shelf.status, shelf.warnings, shelf.model, shelf.model_kind);
}

function renderResult(data) {
    const i = data.identity || {}, r = data.ripeness || {}, d = data.days_to_ripen || {}, s = data.remaining_shelf_life || {};
    const safeShelf = shelfForManual(s);
    const detections = Array.isArray(i.detections) ? i.detections : [];
    result.innerHTML = `<div class="card" style="margin-top:1rem"><div class="card__body stack">
      ${data.image_url ? `<img src="${escapeHtml(data.image_url)}" alt="Analyzed produce" style="max-width:280px;border-radius:12px">` : ""}
      <p><strong>Produce:</strong> ${escapeHtml(i.identity || "Unavailable")} ${i.confidence == null ? "" : `(${(Number(i.confidence) * 100).toFixed(1)}%)`} · ${escapeHtml(i.status || "unknown")}</p>
      <p><strong>Detections:</strong> ${escapeHtml(detections.map((x) => x.class_name).join(", ") || "none reported")}</p>
      <p><strong>Banana variety:</strong> ${escapeHtml(data.variety || "Unknown")} · ${escapeHtml((data.processing_route || "unknown route").replaceAll("_", " "))}</p>
      <p><strong>Visual advisory:</strong> ${escapeHtml(data.visual_advisory?.advisory || "Not available")}</p>
      <p><strong>Banana ripeness:</strong> ${escapeHtml(r.class || r.status || "Not run")} ${r.confidence == null ? "" : `(${(Number(r.confidence) * 100).toFixed(1)}%)`}</p>
      <p><strong>Days to ripen:</strong> ${d.days == null ? escapeHtml(d.status || "Not applicable") : `${Number(d.days).toFixed(2)} days`}</p>
      <p><strong>Remaining shelf life:</strong> ${escapeHtml(safeShelf.value)} · ${escapeHtml(safeShelf.note)}</p>
    </div></div>`;
}

if (form) form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const fd = new FormData(form);
    if (fd.get("humidity_pct")) fd.set("humidity_source", "manual-demonstration");
    try {
        renderResult(await api("/api/v1/edge/predict", { method: "POST", formData: fd }));
        await loadHistory();
    } catch (error) {
        result.textContent = error.message;
        toast(error.message, "error");
    }
});

$("piStatusRefresh")?.addEventListener("click", refreshMonitoring);
refreshMonitoring();
loadHistory();
window.setInterval(() => {
    if (document.visibilityState === "visible") { refreshMonitoring(); loadHistory(); }
}, 30000);
document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") refreshMonitoring();
});
