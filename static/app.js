const statusDot = document.getElementById("status-dot");
const sourceBadge = document.getElementById("source-badge");
const fpsVal = document.getElementById("fps-val");
const infFpsVal = document.getElementById("inf-fps-val");
const cntTracked = document.getElementById("cnt-tracked");
const cntFound = document.getElementById("cnt-found");
const cntRead = document.getElementById("cnt-read");
const cntSpeeds = document.getElementById("cnt-speeds");
const vehicleList = document.getElementById("vehicle-list");
const debugList = document.getElementById("debug-list");

const btnDemo = document.getElementById("btn-demo");
const btnCamera = document.getElementById("btn-camera");
const calibrateBtn = document.getElementById("calibrate-btn");
const resetBtn = document.getElementById("reset-btn");
const calPanel = document.getElementById("cal-panel");
const calLineA = document.getElementById("cal-line-a");
const calLineB = document.getElementById("cal-line-b");
const calDist = document.getElementById("cal-dist");
const calSaveBtn = document.getElementById("cal-save");
const calCancelBtn = document.getElementById("cal-cancel");

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const counters = data.counters || {};

    cntTracked.textContent = counters.tracked ?? 0;
    cntFound.textContent = counters.plates_found ?? 0;
    cntRead.textContent = counters.plates_read ?? 0;
    cntSpeeds.textContent = counters.speeds ?? 0;
    fpsVal.textContent = Number(data.display_fps ?? data.fps ?? 0).toFixed(1);
    infFpsVal.textContent = Number(data.inference_fps ?? 0).toFixed(1);
    sourceBadge.textContent = `${data.mode || "demo"} (${data.source_status})`;

    btnDemo.classList.toggle("active", data.mode === "demo");
    btnCamera.classList.toggle("active", data.mode !== "demo");

    statusDot.classList.remove("live", "error");
    if (data.source_status === "streaming") {
      statusDot.classList.add("live");
    } else if (data.source_status && data.source_status.includes("failed")) {
      statusDot.classList.add("error");
    }
  } catch {
    statusDot.classList.add("error");
  }
}

async function refreshVehicles() {
  try {
    const res = await fetch("/api/vehicles");
    const data = await res.json();
    const vehicles = data.vehicles || [];
    if (vehicles.length === 0) {
      vehicleList.innerHTML = '<div class="empty-state">Waiting for vehicles...</div>';
      return;
    }

    vehicleList.innerHTML = vehicles
      .map((v) => {
        const plateThumb = v.plate_image_url
          ? `<img class="v-plate-img" src="${escapeHtml(v.plate_image_url)}" alt="Plate ${v.track_id}" />`
          : '<div class="v-plate-placeholder">No Crop</div>';

        const state = v.plate_state || "looking";
        let stateClass = "";
        let displayText = "";
        if (state === "read") {
          stateClass = "read";
          displayText = v.plate_text;
        } else if (state === "uncertain") {
          stateClass = "uncertain";
          displayText = "?";
        } else if (state === "found but too blurry to read") {
          stateClass = "blurry";
          displayText = "";
        }

        const speedCls = v.speed_exact ? "v-speed" : "v-speed est";

        return `
          <div class="vehicle-card">
            <div class="v-meta">
              <div class="v-top">
                <span class="v-id">#${v.track_id}</span>
                <span class="v-type">${escapeHtml(v.type)}</span>
                <span class="${speedCls}">${escapeHtml(v.speed_display || "measuring")}</span>
              </div>
              <div class="v-plate-row">
                ${displayText ? `<span class="v-plate-text">${escapeHtml(displayText)}</span>` : ""}
                <span class="v-plate-state ${stateClass}">${escapeHtml(state)}</span>
              </div>
            </div>
            ${plateThumb}
          </div>
        `;
      })
      .join("");
  } catch {
    // ignore transient poll errors
  }
}

async function refreshDebug() {
  try {
    const res = await fetch("/api/debug");
    const data = await res.json();
    const items = data.top_vehicles || [];
    if (items.length === 0) {
      debugList.innerHTML = '<div class="debug-row">No vehicles yet</div>';
      return;
    }
    debugList.innerHTML = items
      .map((d) => {
        const box = `${d.box_size_px[0]}x${d.box_size_px[1]}px`;
        const pbox = d.plate_box_size_px
          ? `${d.plate_box_size_px[0]}x${d.plate_box_size_px[1]}px`
          : "none";
        const ocr = d.ocr_text ? `${d.ocr_text} (${d.ocr_confidence})` : d.plate_state;
        return `<div class="debug-row"><strong>#${d.track_id} ${escapeHtml(d.type)}</strong> | box:${box} | plate:${pbox} | ocr:${escapeHtml(ocr)}</div>`;
      })
      .join("");
  } catch {
    // ignore transient errors
  }
}

btnDemo.addEventListener("click", async () => {
  await fetch("/api/source", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode: "demo" }),
  });
  refreshStatus();
  refreshVehicles();
});

btnCamera.addEventListener("click", async () => {
  await fetch("/api/source", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode: "camera", source: "0" }),
  });
  refreshStatus();
  refreshVehicles();
});

calibrateBtn.addEventListener("click", async () => {
  const res = await fetch("/api/calibration");
  if (res.ok) {
    const cal = await res.json();
    calLineA.value = cal.line_a ?? 0.45;
    calLineB.value = cal.line_b ?? 0.75;
    calDist.value = cal.line_distance_m ?? 10.0;
  }
  calPanel.classList.remove("hidden");
});

calCancelBtn.addEventListener("click", () => {
  calPanel.classList.add("hidden");
});

calSaveBtn.addEventListener("click", async () => {
  const res = await fetch("/api/calibration", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      line_a: parseFloat(calLineA.value),
      line_b: parseFloat(calLineB.value),
      line_distance_m: parseFloat(calDist.value),
    }),
  });
  if (res.ok) {
    calPanel.classList.add("hidden");
    refreshStatus();
  }
});

resetBtn.addEventListener("click", async () => {
  await fetch("/api/reset", { method: "POST" });
  refreshVehicles();
  refreshStatus();
});

setInterval(refreshStatus, 1000);
setInterval(refreshVehicles, 800);
setInterval(refreshDebug, 1000);
refreshStatus();
refreshVehicles();
refreshDebug();
