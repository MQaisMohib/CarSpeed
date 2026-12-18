const statusDot = document.getElementById("status-dot");
const sourceBadge = document.getElementById("source-badge");
const fpsVal = document.getElementById("fps-val");
const detFpsVal = document.getElementById("det-fps-val");
const sheetSyncVal = document.getElementById("sheet-sync-val");
const cntTracked = document.getElementById("cnt-tracked");
const cntFound = document.getElementById("cnt-found");
const cntRead = document.getElementById("cnt-read");
const vehicleList = document.getElementById("vehicle-list");
const debugList = document.getElementById("debug-list");

const btnDemo = document.getElementById("btn-demo");
const btnCamera = document.getElementById("btn-camera");
const clearLogBtn = document.getElementById("clear-log-btn");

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
    fpsVal.textContent = Number(data.display_fps ?? data.fps ?? 0).toFixed(1);
    detFpsVal.textContent = Number(data.detection_fps ?? 0).toFixed(1);
    sourceBadge.textContent = `${data.mode || "demo"} (${data.source_status})`;

    const sync = data.sheet_sync || {};
    const syncState = sync.state || "waiting";
    const lastWrite = sync.last_write ? ` (last write ${sync.last_write})` : "";
    sheetSyncVal.textContent = `${syncState}${lastWrite}`;
    sheetSyncVal.style.color =
      syncState === "OK" ? "#22c55e" : syncState === "locked" ? "#ef4444" : "#facc15";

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

        return `
          <div class="vehicle-card">
            <div class="v-meta">
              <div class="v-top">
                <span class="v-id">#${v.track_id}</span>
                <span class="v-type">${escapeHtml(v.type)}</span>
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

clearLogBtn.addEventListener("click", async () => {
  await fetch("/api/clear_log", { method: "POST" });
  refreshVehicles();
  refreshStatus();
  refreshDebug();
});

setInterval(refreshStatus, 1000);
setInterval(refreshVehicles, 800);
setInterval(refreshDebug, 1000);
refreshStatus();
refreshVehicles();
refreshDebug();
