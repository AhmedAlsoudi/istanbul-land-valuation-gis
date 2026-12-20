/* Istanbul GIS & ML Land Parcel Valuation DSS — Frontend Controller */
const STATE = {
  bootstrap: null,
  map: null,
  clickMode: "inspect", // "inspect" | "pick-fair" | "place-infra"
  pendingInfraType: null,
  scenarioInfra: [],
  lastInspected: null,
  layers: {
    onlineTiles: null,
    offlineVec: null,
    districtIndex: null,
    gridIndex: null,
    parcels: null,
    searchHighlight: null,
    scenarioMarkers: null,
    clickedMarker: null,
  },
};

function fmtNum(v, dec = 0) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toLocaleString("en-US", {
    minimumFractionDigits: dec,
    maximumFractionDigits: dec,
  });
}

function fmtTL(v) {
  return `${fmtNum(v, 0)} TL`;
}

function indexColor(idx) {
  const x = Number(idx || 100);
  if (x < 60) return "#1e3a8a";
  if (x < 90) return "#0284c7";
  if (x < 120) return "#10b981";
  if (x < 180) return "#f59e0b";
  return "#dc2626";
}

function fairColor(cls) {
  if (cls === "Underpriced") return "#10b981";
  if (cls === "Overpriced") return "#ef4444";
  return "#38bdf8";
}

function fairBadgeClass(cls) {
  if (cls === "Underpriced") return "badge badge-under";
  if (cls === "Overpriced") return "badge badge-over";
  return "badge badge-fair";
}

function setBanner(msg) {
  const el = document.getElementById("map-mode-banner");
  if (!msg) {
    el.style.display = "none";
    el.textContent = "";
  } else {
    el.style.display = "block";
    el.textContent = msg;
  }
}

function switchTab(tabName) {
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  const workspace = document.getElementById("workspace");
  const sidebar = document.getElementById("sidebar");
  const mapWrap = document.getElementById("map-wrap");
  const analyticsPanel = document.getElementById("analytics-panel");

  if (tabName === "analytics") {
    workspace.classList.add("analytics-mode");
    sidebar.style.display = "none";
    mapWrap.style.display = "none";
    analyticsPanel.classList.add("active");
  } else {
    workspace.classList.remove("analytics-mode");
    sidebar.style.display = "flex";
    mapWrap.style.display = "block";
    analyticsPanel.classList.remove("active");
    document.querySelectorAll(".tab-pane").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    });
    setTimeout(() => STATE.map && STATE.map.invalidateSize(), 60);
  }
}

function initMap() {
  const map = L.map("map", {
    center: [41.08, 28.95],
    zoom: 10,
    preferCanvas: true,
    zoomControl: true,
  });

  STATE.layers.onlineTiles = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
    maxZoom: 19,
  });

  STATE.layers.offlineVec = L.layerGroup().addTo(map);
  STATE.layers.districtIndex = L.layerGroup().addTo(map);
  STATE.layers.gridIndex = L.layerGroup();
  STATE.layers.parcels = L.layerGroup().addTo(map);
  STATE.layers.searchHighlight = L.layerGroup().addTo(map);
  STATE.layers.scenarioMarkers = L.layerGroup().addTo(map);

  map.on("click", async (e) => {
    const { lat, lng } = e.latlng;
    if (STATE.clickMode === "pick-fair") {
      document.getElementById("fp-lat").value = lat.toFixed(6);
      document.getElementById("fp-lon").value = lng.toFixed(6);
      STATE.clickMode = "inspect";
      setBanner("");
      placeClickedMarker(lat, lng, "Fair-Price Target");
      await runFairPriceCheck();
      return;
    }
    if (STATE.clickMode === "place-infra" && STATE.pendingInfraType) {
      addScenarioInfra(STATE.pendingInfraType, lat, lng);
      STATE.clickMode = "inspect";
      STATE.pendingInfraType = null;
      setBanner("");
      return;
    }
    await inspectLocation(lat, lng);
  });

  STATE.map = map;
}

function placeClickedMarker(lat, lng, title) {
  if (STATE.layers.clickedMarker) {
    STATE.map.removeLayer(STATE.layers.clickedMarker);
  }
  STATE.layers.clickedMarker = L.marker([lat, lng])
    .addTo(STATE.map)
    .bindPopup(`<strong>${title}</strong><br>${lat.toFixed(5)}, ${lng.toFixed(5)}`)
    .openPopup();
}

async function loadOfflineBasemap() {
  try {
    const res = await fetch("/api/layers/basemap");
    const gj = await res.json();
    STATE.layers.offlineVec.clearLayers();
    L.geoJSON(gj, {
      style: (feat) => {
        const t = feat.properties?.layer_type;
        if (t === "coastline") return { color: "#38bdf8", weight: 1.4, opacity: 0.7 };
        if (t === "waterway") return { color: "#0ea5e9", weight: 0.9, opacity: 0.45 };
        return { color: "#64748b", weight: 0.8, opacity: 0.35 };
      },
      interactive: false,
    }).addTo(STATE.layers.offlineVec);
  } catch (err) {
    console.warn("Offline basemap failed:", err);
  }
}

function populateHeaderAndOptions(data) {
  const info = data.project_info;
  document.getElementById("hdr-title").textContent = info.project_title;
  document.getElementById("hdr-course").textContent = `${info.course} • ${info.university}`;
  document.getElementById("hdr-supervisor").textContent = info.supervisor;
  const membersContainer = document.getElementById("hdr-members");
  membersContainer.innerHTML = "";
  (info.group_members || []).forEach((m, idx) => {
    if (idx > 0) {
      membersContainer.appendChild(document.createTextNode(" • "));
    }
    const chip = document.createElement("span");
    chip.className = "member-chip";
    chip.tabIndex = 0;
    chip.textContent = m.name;
    const rawId = String(m.student_number || "").trim();
    const isTodo = !rawId || rawId.startsWith("TODO");
    const tipText = isTodo
      ? `Student ID: Not set yet (edit config/project_info.json)`
      : `Student ID: ${rawId}`;
    chip.setAttribute("data-tooltip", tipText);
    chip.setAttribute("title", tipText);
    membersContainer.appendChild(chip);
  });
  document.getElementById("ftr-disclaimer").textContent = info.disclaimer;

  const meta = data.model_metadata;
  document.getElementById("hdr-model-pill").textContent =
    `Model ${meta.version} | ${meta.best_model_name} | R²=${meta.spatial_r2} | ${meta.updated_at}`;

  document.getElementById("kpi-parcels").textContent = fmtNum(meta.n_samples);
  document.getElementById("kpi-median").textContent = `${fmtNum(meta.grid_median_tl_m2, 0)} TL/m²`;
  document.getElementById("kpi-r2").textContent = meta.spatial_r2;
  document.getElementById("kpi-rmse").textContent = `${fmtNum(meta.spatial_rmse, 0)} TL/m²`;

  const opts = data.options;
  const fillSelect = (id, items, includeAll = false, allLabel = "All") => {
    const sel = document.getElementById(id);
    const prev = sel.value;
    sel.innerHTML = "";
    if (includeAll) {
      const o = document.createElement("option");
      o.value = "ALL";
      o.textContent = allLabel;
      sel.appendChild(o);
    }
    items.forEach((v) => {
      const o = document.createElement("option");
      o.value = v;
      o.textContent = v;
      sel.appendChild(o);
    });
    if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
  };

  fillSelect("flt-district", opts.districts, true, "All 39 Districts");
  fillSelect("flt-imar", opts.imar_list, true, "All Zoning Types");
  fillSelect("fp-imar", opts.imar_list, false);
  fillSelect("sr-imar", opts.imar_list, true, "All Zoning Types");
  fillSelect("sc-new-imar", opts.imar_list, false);
  fillSelect("fp-emsal", opts.emsal_list, false);
  fillSelect("sc-new-emsal", opts.emsal_list, false);
  fillSelect("fp-tapu", opts.tapu_list, false);
  fillSelect("sc-new-gabari", opts.gabari_list, false);

  if (opts.imar_list.includes("Konut Imarli")) {
    document.getElementById("fp-imar").value = "Konut Imarli";
    document.getElementById("sc-new-imar").value = "Konut Imarli";
  }

  // Scenario parcel dropdown
  const scParcel = document.getElementById("sc-parcel");
  scParcel.innerHTML = '<option value="">-- Use Custom Map Coordinates Below --</option>';
  data.parcels.forEach((p) => {
    const o = document.createElement("option");
    o.value = p.parcel_id;
    o.textContent = `${p.parcel_id} | ${p.district} | ${p.Imar_Durumu} (${fmtNum(p.m2)} m²)`;
    scParcel.appendChild(o);
  });

  // Analytics tables
  const mTbody = document.getElementById("an-models-tbody");
  mTbody.innerHTML = data.models_comparison
    .map(
      (r, idx) => `
      <tr style="${idx === 0 ? "background:rgba(16,185,129,0.12);font-weight:700;" : ""}">
        <td>${r.Model}${idx === 0 ? " (Best)" : ""}</td>
        <td>${r.Samples}</td>
        <td>${r["Spatial_R2 (TL/m2)"]}</td>
        <td>${fmtNum(r["Spatial_RMSE (TL/m2)"], 2)}</td>
      </tr>`
    )
    .join("");

  const hTbody = document.getElementById("an-history-tbody");
  hTbody.innerHTML = (data.model_history || [])
    .map(
      (h) => `
      <tr>
        <td><strong>${h.version}</strong></td>
        <td>${h.updated_at}</td>
        <td>${h.n_samples}</td>
        <td>${h.spatial_r2}</td>
        <td>${fmtNum(h.spatial_rmse, 2)}</td>
        <td>${fmtNum(h.grid_median_tl_m2, 0)} TL/m²</td>
      </tr>`
    )
    .join("");

  const mi = data.moran_summary;
  document.getElementById("an-moran-box").innerHTML =
    `<strong>Spatial Autocorrelation (log unit_tl_m2, k=8 KNN):</strong> Global Moran's I = <strong>${mi.global_morans_i}</strong> (z = ${mi.z_score_sim}, p = ${mi.p_value_sim}). Strong statistically significant clustering confirms spatial regression modeling.`;
}

function renderIndexLayers() {
  const data = STATE.bootstrap;
  STATE.layers.districtIndex.clearLayers();
  STATE.layers.gridIndex.clearLayers();

  // District choropleth
  L.geoJSON(data.ilce_geojson, {
    style: (feat) => ({
      fillColor: indexColor(feat.properties.median_price_index),
      fillOpacity: 0.42,
      color: "#cbd5e1",
      weight: 1.1,
      opacity: 0.75,
    }),
    onEachFeature: (feat, layer) => {
      const p = feat.properties;
      layer.bindTooltip(
        `<strong>${p.ilce_name}</strong><br>Median Pred: ${fmtNum(p.median_pred_tl_m2, 0)} TL/m²<br>Price Index: <strong>${p.median_price_index}</strong> (Med=100)`,
        { sticky: true }
      );
    },
  }).addTo(STATE.layers.districtIndex);

  // Regular 1 km grid cells (rendered on Canvas via circleMarker / rectangle)
  const dLat = 0.0044;
  const dLon = 0.0059;
  data.grid_points.forEach((g) => {
    const col = indexColor(g.price_index);
    const rect = L.rectangle(
      [
        [g.latitude - dLat, g.longitude - dLon],
        [g.latitude + dLat, g.longitude + dLon],
      ],
      {
        color: col,
        weight: 0,
        fillColor: col,
        fillOpacity: 0.52,
      }
    );
    rect.bindTooltip(
      `<strong>Grid ${g.cell_id} (${g.district})</strong><br>Pred: ${fmtNum(g.pred_tl_m2, 0)} TL/m²<br>Price Index: <strong>${g.price_index}</strong> (${g.value_tier})`
    );
    rect.addTo(STATE.layers.gridIndex);
  });

  applyIndexLayerMode();
}

function applyIndexLayerMode() {
  const mode = document.getElementById("lyr-index-mode").value;
  if (mode === "district") {
    if (!STATE.map.hasLayer(STATE.layers.districtIndex)) STATE.map.addLayer(STATE.layers.districtIndex);
    if (STATE.map.hasLayer(STATE.layers.gridIndex)) STATE.map.removeLayer(STATE.layers.gridIndex);
  } else if (mode === "grid") {
    if (STATE.map.hasLayer(STATE.layers.districtIndex)) STATE.map.removeLayer(STATE.layers.districtIndex);
    if (!STATE.map.hasLayer(STATE.layers.gridIndex)) STATE.map.addLayer(STATE.layers.gridIndex);
  } else {
    if (STATE.map.hasLayer(STATE.layers.districtIndex)) STATE.map.removeLayer(STATE.layers.districtIndex);
    if (STATE.map.hasLayer(STATE.layers.gridIndex)) STATE.map.removeLayer(STATE.layers.gridIndex);
  }
}

function renderParcelsLayer() {
  const parcels = STATE.bootstrap.parcels;
  const distFlt = document.getElementById("flt-district").value;
  const vcFlt = document.getElementById("flt-value-class").value;
  const imarFlt = document.getElementById("flt-imar").value;

  const filtered = parcels.filter((p) => {
    if (distFlt !== "ALL" && p.district !== distFlt) return false;
    if (vcFlt !== "ALL" && p.fair_price_class !== vcFlt) return false;
    if (imarFlt !== "ALL" && p.Imar_Durumu !== imarFlt) return false;
    return true;
  });

  document.getElementById("flt-count").textContent = `Showing ${filtered.length} / ${parcels.length} listings`;

  STATE.layers.parcels.clearLayers();
  filtered.forEach((p) => {
    const isNew = p.source === "uploaded";
    const marker = L.circleMarker([p.latitude, p.longitude], {
      radius: isNew ? 7 : 5.5,
      fillColor: fairColor(p.fair_price_class),
      color: isNew ? "#facc15" : "#0f172a",
      weight: isNew ? 2 : 1,
      fillOpacity: 0.9,
    });
    marker.bindTooltip(
      `<strong>${p.parcel_id}</strong> (${p.district})<br>${p.Imar_Durumu} • ${fmtNum(p.m2)} m²<br>Asking: ${fmtNum(p.unit_tl_m2, 0)} TL/m²<br>Pred: ${fmtNum(p.pred_oof_tl_m2, 0)} TL/m² (${p.fair_price_class})`
    );
    marker.on("click", (e) => {
      L.DomEvent.stopPropagation(e);
      inspectParcel(p);
    });
    marker.addTo(STATE.layers.parcels);
  });
}

async function inspectLocation(lat, lng) {
  placeClickedMarker(lat, lng, "Selected Map Point");
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ latitude: lat, longitude: lng, m2: 500 }),
  });
  const d = await res.json();
  STATE.lastInspected = {
    latitude: lat,
    longitude: lng,
    m2: 500,
    Imar_Durumu: "Konut Imarli",
    Kaks_Emsal: "0.5",
    Tapu_Durumu: "Müstakil Tapulu",
    Gabari: "9.5",
    parcel_id: null,
  };

  document.getElementById("inspector-hint").style.display = "none";
  document.getElementById("inspector-result").style.display = "block";
  document.getElementById("ins-listing-box").style.display = "none";

  document.getElementById("ins-pred-tl").textContent = `${fmtNum(d.predicted_unit_tl_m2, 0)} TL/m²`;
  document.getElementById("ins-index").textContent = `${d.price_index} (${d.value_tier})`;
  document.getElementById("ins-district").textContent = `${d.district}${d.in_study_area ? "" : " (Border)"}`;
  document.getElementById("ins-total").textContent = fmtTL(d.predicted_total_tl);

  renderFeaturesList(d.computed_features);
}

async function inspectParcel(p) {
  placeClickedMarker(p.latitude, p.longitude, `Parcel ${p.parcel_id}`);
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      latitude: p.latitude,
      longitude: p.longitude,
      m2: Number(p.m2),
      Imar_Durumu: p.Imar_Durumu,
      Tapu_Durumu: p.Tapu_Durumu,
      Kimden: p.Kimden || "Emlakci",
      Kaks_Emsal: String(p.Kaks_Emsal),
      Gabari: String(p.Gabari),
      asking_unit_tl_m2: Number(p.unit_tl_m2),
    }),
  });
  const d = await res.json();
  STATE.lastInspected = p;

  document.getElementById("inspector-hint").style.display = "none";
  document.getElementById("inspector-result").style.display = "block";
  document.getElementById("ins-listing-box").style.display = "block";

  document.getElementById("ins-pred-tl").textContent = `${fmtNum(p.pred_oof_tl_m2, 0)} TL/m²`;
  document.getElementById("ins-index").textContent = `${p.price_index} (${classifyIndexTierJS(p.price_index)})`;
  document.getElementById("ins-district").textContent = `${p.district}`;
  document.getElementById("ins-total").textContent = fmtTL(Number(p.pred_oof_tl_m2) * Number(p.m2));

  document.getElementById("ins-pid").textContent = `${p.parcel_id} (${p.listing_date})`;
  const badge = document.getElementById("ins-fair-badge");
  badge.className = fairBadgeClass(p.fair_price_class);
  badge.textContent = `${p.fair_price_class} (${p.price_diff_pct > 0 ? "+" : ""}${p.price_diff_pct}%)`;

  document.getElementById("ins-listing-meta").innerHTML = `
    <div class="feat-item"><span>Asking Price</span><span>${fmtNum(p.unit_tl_m2, 0)} TL/m²</span></div>
    <div class="feat-item"><span>Total Asking</span><span>${fmtTL(p.Fiyat_TL)}</span></div>
    <div class="feat-item"><span>Area (m²)</span><span>${fmtNum(p.m2)} m²</span></div>
    <div class="feat-item"><span>Zoning</span><span>${p.Imar_Durumu}</span></div>
    <div class="feat-item"><span>Emsal / Gabari</span><span>${p.Kaks_Emsal} / ${p.Gabari}</span></div>
    <div class="feat-item"><span>Tapu</span><span>${p.Tapu_Durumu}</span></div>
  `;

  renderFeaturesList(d.computed_features);
}

function classifyIndexTierJS(idx) {
  if (idx < 75) return "Low";
  if (idx < 125) return "Moderate";
  if (idx < 200) return "High";
  return "Prime";
}

function renderFeaturesList(f) {
  const keys = [
    ["Road Dist", `${f.dist_main_road_m} m`],
    ["Transit Dist", `${f.dist_public_transport_m} m`],
    ["Park Dist", `${f.dist_park_m} m`],
    ["School Dist", `${f.dist_school_m} m`],
    ["Hospital Dist", `${f.dist_hospital_m} m`],
    ["Coast Dist", `${f.dist_coastline_m} m`],
    ["NDVI (Veg)", Number(f.NDVI).toFixed(3)],
    ["NDBI (Built)", Number(f.NDBI).toFixed(3)],
    ["Night Lights", Number(f.viirs_nightlights).toFixed(1)],
    ["Elevation", `${Number(f.elevation).toFixed(1)} m`],
  ];
  document.getElementById("ins-features").innerHTML = keys
    .map(([k, v]) => `<div class="feat-item"><span>${k}</span><span>${v}</span></div>`)
    .join("");
}

async function runFairPriceCheck() {
  const lat = parseFloat(document.getElementById("fp-lat").value);
  const lon = parseFloat(document.getElementById("fp-lon").value);
  const m2 = parseFloat(document.getElementById("fp-m2").value);
  const askingTotal = parseFloat(document.getElementById("fp-asking").value);
  const imar = document.getElementById("fp-imar").value;
  const emsal = document.getElementById("fp-emsal").value;
  const tapu = document.getElementById("fp-tapu").value;

  const box = document.getElementById("fp-result");
  box.style.display = "block";
  box.innerHTML = '<div class="alert alert-info">Calculating local features &amp; ML valuation...</div>';

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      latitude: lat,
      longitude: lon,
      m2,
      Imar_Durumu: imar,
      Kaks_Emsal: emsal,
      Tapu_Durumu: tapu,
      asking_price_tl: askingTotal,
    }),
  });
  if (!res.ok) {
    const err = await res.json();
    box.innerHTML = `<div class="alert alert-error">${JSON.stringify(err.detail)}</div>`;
    return;
  }
  const d = await res.json();
  const fc = d.fair_check;
  const alertCls = fc.label === "Underpriced" ? "alert-success" : fc.label === "Overpriced" ? "alert-error" : "alert-info";

  placeClickedMarker(lat, lon, `Fair-Price: ${fc.label}`);
  STATE.map.setView([lat, lon], Math.max(STATE.map.getZoom(), 12));

  box.innerHTML = `
    <div class="alert ${alertCls}">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
        <strong>Verdict: ${fc.label} (${fc.diff_pct > 0 ? "+" : ""}${fc.diff_pct}% vs Model)</strong>
        <span class="${fairBadgeClass(fc.label)}">${fc.label}</span>
      </div>
      <div>District: <strong>${d.district}</strong> • Land Price Index: <strong>${d.price_index}</strong></div>
      <div>Asking: <strong>${fmtNum(fc.asking_unit_tl_m2, 0)} TL/m²</strong> (${fmtTL(fc.asking_total_tl)})</div>
      <div>Predicted Fair Value: <strong>${fmtNum(fc.predicted_unit_tl_m2, 0)} TL/m²</strong> (${fmtTL(fc.predicted_total_tl)})</div>
    </div>
  `;
}

async function runSearch() {
  const params = new URLSearchParams();
  const minB = document.getElementById("sr-min-budget").value;
  const maxB = document.getElementById("sr-max-budget").value;
  const minM = document.getElementById("sr-min-m2").value;
  const maxM = document.getElementById("sr-max-m2").value;
  const imar = document.getElementById("sr-imar").value;
  if (minB) params.set("min_budget", minB);
  if (maxB) params.set("max_budget", maxB);
  if (minM) params.set("min_m2", minM);
  if (maxM) params.set("max_m2", maxM);
  if (imar && imar !== "ALL") params.set("imar", imar);

  const res = await fetch(`/api/search?${params.toString()}`);
  const d = await res.json();

  document.getElementById("sr-status").textContent =
    `Found ${d.total_matches} matching listings (sorted by best value first). Highlighted top ${d.results.length} on map.`;

  const tbody = document.getElementById("sr-tbody");
  tbody.innerHTML = d.results
    .map(
      (r) => `
      <tr class="clickable" data-pid="${r.parcel_id}">
        <td><strong>${r.parcel_id}</strong></td>
        <td>${r.district}</td>
        <td>${fmtNum(r.m2)}</td>
        <td>${fmtNum(r.unit_tl_m2, 0)}</td>
        <td>${fmtNum(r.pred_oof_tl_m2, 0)}</td>
        <td><span class="${fairBadgeClass(r.fair_price_class)}">${r.price_diff_pct > 0 ? "+" : ""}${r.price_diff_pct}%</span></td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      const p = d.results.find((x) => x.parcel_id === tr.dataset.pid);
      if (p) {
        STATE.map.setView([p.latitude, p.longitude], 14);
        inspectParcel(p);
      }
    });
  });

  STATE.layers.searchHighlight.clearLayers();
  const bounds = [];
  d.results.slice(0, 25).forEach((r, idx) => {
    bounds.push([r.latitude, r.longitude]);
    L.circleMarker([r.latitude, r.longitude], {
      radius: idx < 5 ? 10 : 7,
      color: "#facc15",
      weight: 2.5,
      fillColor: "#10b981",
      fillOpacity: 0.7,
    })
      .bindTooltip(`#${idx + 1} Best Value: ${r.parcel_id} (${r.price_diff_pct}% vs model)`)
      .addTo(STATE.layers.searchHighlight);
  });
  if (bounds.length > 0) STATE.map.fitBounds(bounds, { padding: [35, 35], maxZoom: 13 });
}

function addScenarioInfra(type, lat, lng) {
  const labels = {
    public_transport: "New Metro/Rail Station",
    park: "New Park",
    school: "New School",
    hospital: "New Hospital",
  };
  STATE.scenarioInfra.push({ type, latitude: lat, longitude: lng, name: labels[type] || type });
  renderScenarioInfra();
}

function renderScenarioInfra() {
  const listEl = document.getElementById("sc-infra-list");
  STATE.layers.scenarioMarkers.clearLayers();
  listEl.innerHTML = "";
  STATE.scenarioInfra.forEach((item, idx) => {
    const chip = document.createElement("span");
    chip.className = "infra-chip";
    chip.innerHTML = `${item.name} (${item.latitude.toFixed(4)}, ${item.longitude.toFixed(4)}) <button title="Remove">&times;</button>`;
    chip.querySelector("button").addEventListener("click", () => {
      STATE.scenarioInfra.splice(idx, 1);
      renderScenarioInfra();
    });
    listEl.appendChild(chip);

    L.circleMarker([item.latitude, item.longitude], {
      radius: 9,
      color: "#ffffff",
      weight: 2,
      fillColor: "#a855f7",
      fillOpacity: 0.95,
    })
      .bindTooltip(`Scenario Facility: ${item.name}`)
      .addTo(STATE.layers.scenarioMarkers);
  });
}

async function runScenario() {
  const pid = document.getElementById("sc-parcel").value || null;
  const lat = parseFloat(document.getElementById("sc-lat").value);
  const lon = parseFloat(document.getElementById("sc-lon").value);
  const body = {
    parcel_id: pid,
    latitude: pid ? null : lat,
    longitude: pid ? null : lon,
    new_emsal: document.getElementById("sc-new-emsal").value,
    new_gabari: document.getElementById("sc-new-gabari").value,
    new_imar: document.getElementById("sc-new-imar").value,
    extra_infra: STATE.scenarioInfra,
  };

  const res = await fetch("/api/scenario", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const d = await res.json();
  const t = d.target;

  document.getElementById("sc-result-card").style.display = "block";
  const sign = t.delta_tl_m2 >= 0 ? "+" : "";
  const cls = t.delta_tl_m2 >= 0 ? "alert-success" : "alert-error";

  document.getElementById("sc-summary").innerHTML = `
    <div class="alert ${cls}">
      <div><strong>${t.district}</strong> (${t.latitude.toFixed(5)}, ${t.longitude.toFixed(5)})</div>
      <div style="margin-top:4px;">Before: <strong>${fmtNum(t.before_tl_m2, 0)} TL/m²</strong> (Index ${t.before_price_index})</div>
      <div>After Scenario: <strong>${fmtNum(t.after_tl_m2, 0)} TL/m²</strong> (Index ${t.after_price_index})</div>
      <div style="font-size:13px; margin-top:4px;">Change: <strong>${sign}${fmtNum(t.delta_tl_m2, 0)} TL/m² (${sign}${t.delta_pct}%)</strong></div>
      <div style="font-size:11.5px; margin-top:4px; opacity:0.9;">
        Transit dist: ${t.before_dist_public_transport_m} m &rarr; ${t.after_dist_public_transport_m} m |
        Park dist: ${t.before_dist_park_m} m &rarr; ${t.after_dist_park_m} m
      </div>
    </div>
  `;

  const tbody = document.getElementById("sc-affected-tbody");
  if (!d.affected_parcels.length) {
    tbody.innerHTML = '<tr><td colspan="5" style="color:var(--muted);">Add a Metro, Park, School, or Hospital on the map to see spillover impacts on surrounding parcels.</td></tr>';
  } else {
    tbody.innerHTML = d.affected_parcels
      .map(
        (r) => `
        <tr class="clickable">
          <td>${r.parcel_id}</td>
          <td>${r.district}</td>
          <td>${fmtNum(r.before_tl_m2, 0)}</td>
          <td>${fmtNum(r.after_tl_m2, 0)}</td>
          <td style="color:${r.delta_pct >= 0 ? "#34d399" : "#f87171"}; font-weight:700;">
            ${r.delta_pct >= 0 ? "+" : ""}${r.delta_pct}%
          </td>
        </tr>`
      )
      .join("");
  }
}

async function handleUpload() {
  const input = document.getElementById("upload-file");
  const fb = document.getElementById("upload-feedback");
  if (!input.files || !input.files.length) {
    fb.innerHTML = '<div class="alert alert-error">Please select a .csv or .geojson file first.</div>';
    return;
  }
  const fd = new FormData();
  fd.append("file", input.files[0]);
  fb.innerHTML = '<div class="alert alert-info">Validating schema, coordinates &amp; computing local GIS features...</div>';

  const res = await fetch("/api/upload", { method: "POST", body: fd });
  const d = await res.json();
  if (!res.ok) {
    const det = d.detail;
    const errs = det?.errors ? `<ul>${det.errors.map((e) => `<li>${e}</li>`).join("")}</ul>` : JSON.stringify(det);
    fb.innerHTML = `<div class="alert alert-error"><strong>${det?.message || "Upload failed"}</strong>${errs}</div>`;
    document.getElementById("btn-retrain").disabled = true;
    return;
  }

  document.getElementById("btn-retrain").disabled = false;
  fb.innerHTML = `
    <div class="alert alert-success">
      <strong>Validated ${d.n_rows} row(s) from ${d.filename}!</strong>
      ${d.auto_computed_gis_features ? " Local OSM &amp; Remote Sensing features were automatically computed." : ""}
      <div style="margin-top:6px; font-size:11.5px;">Ready to retrain model and update study-area maps.</div>
    </div>
  `;
}

async function handleRetrain() {
  const compBox = document.getElementById("retrain-comparison");
  compBox.innerHTML = '<div class="alert alert-info">Retraining ML model with 5-Fold Spatial Block CV and regenerating Istanbul grid &amp; Price Index...</div>';

  const res = await fetch("/api/retrain", { method: "POST" });
  const d = await res.json();
  if (!res.ok) {
    compBox.innerHTML = `<div class="alert alert-error">${d.detail || "Retraining failed"}</div>`;
    return;
  }

  const cmp = d.comparison;
  STATE.bootstrap = d;
  populateHeaderAndOptions(d);
  renderIndexLayers();
  renderParcelsLayer();
  document.getElementById("btn-retrain").disabled = true;

  compBox.innerHTML = `
    <div class="alert alert-success">
      <strong>Model Updated: ${cmp.before.version} &rarr; ${cmp.after.version}</strong> (${cmp.after.updated_at})
      <table style="margin-top:6px; width:100%;">
        <thead><tr><th>Metric</th><th>Before (${cmp.before.version})</th><th>After (${cmp.after.version})</th></tr></thead>
        <tbody>
          <tr><td>Training Samples</td><td>${cmp.before.n_samples}</td><td>${cmp.after.n_samples}</td></tr>
          <tr><td>Spatial CV R²</td><td>${cmp.before.spatial_r2}</td><td><strong>${cmp.after.spatial_r2}</strong></td></tr>
          <tr><td>Spatial CV RMSE</td><td>${fmtNum(cmp.before.spatial_rmse, 2)}</td><td><strong>${fmtNum(cmp.after.spatial_rmse, 2)}</strong></td></tr>
          <tr><td>Grid Median (Index=100)</td><td>${fmtNum(cmp.before.grid_median_tl_m2, 0)}</td><td><strong>${fmtNum(cmp.after.grid_median_tl_m2, 0)}</strong></td></tr>
        </tbody>
      </table>
    </div>
  `;
}

async function handleResetModel() {
  const compBox = document.getElementById("retrain-comparison");
  compBox.innerHTML = '<div class="alert alert-info">Restoring base model v1.0.0...</div>';
  const res = await fetch("/api/reset", { method: "POST" });
  const d = await res.json();
  STATE.bootstrap = d;
  populateHeaderAndOptions(d);
  renderIndexLayers();
  renderParcelsLayer();
  document.getElementById("btn-retrain").disabled = true;
  compBox.innerHTML = '<div class="alert alert-info">Restored to Base Model <strong>v1.0.0</strong>.</div>';
}

function wireEvents() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("lyr-offline-vec").addEventListener("change", (e) => {
    if (e.target.checked) STATE.map.addLayer(STATE.layers.offlineVec);
    else STATE.map.removeLayer(STATE.layers.offlineVec);
  });

  document.getElementById("lyr-online-osm").addEventListener("change", (e) => {
    if (e.target.checked) STATE.layers.onlineTiles.addTo(STATE.map).bringToBack();
    else STATE.map.removeLayer(STATE.layers.onlineTiles);
  });

  document.getElementById("lyr-parcels").addEventListener("change", (e) => {
    if (e.target.checked) STATE.map.addLayer(STATE.layers.parcels);
    else STATE.map.removeLayer(STATE.layers.parcels);
  });

  document.getElementById("lyr-index-mode").addEventListener("change", applyIndexLayerMode);

  document.getElementById("btn-apply-filter").addEventListener("click", renderParcelsLayer);
  document.getElementById("btn-reset-filter").addEventListener("click", () => {
    document.getElementById("flt-district").value = "ALL";
    document.getElementById("flt-value-class").value = "ALL";
    document.getElementById("flt-imar").value = "ALL";
    renderParcelsLayer();
  });

  document.getElementById("btn-send-fair").addEventListener("click", () => {
    const p = STATE.lastInspected;
    if (!p) return;
    document.getElementById("fp-lat").value = Number(p.latitude).toFixed(6);
    document.getElementById("fp-lon").value = Number(p.longitude).toFixed(6);
    document.getElementById("fp-m2").value = Number(p.m2 || 500);
    if (p.Fiyat_TL) document.getElementById("fp-asking").value = Number(p.Fiyat_TL);
    if (p.Imar_Durumu) document.getElementById("fp-imar").value = p.Imar_Durumu;
    if (p.Kaks_Emsal) document.getElementById("fp-emsal").value = String(p.Kaks_Emsal);
    if (p.Tapu_Durumu) document.getElementById("fp-tapu").value = p.Tapu_Durumu;
    switchTab("buyer");
  });

  document.getElementById("btn-send-scenario").addEventListener("click", () => {
    const p = STATE.lastInspected;
    if (!p) return;
    document.getElementById("sc-parcel").value = p.parcel_id || "";
    document.getElementById("sc-lat").value = Number(p.latitude).toFixed(6);
    document.getElementById("sc-lon").value = Number(p.longitude).toFixed(6);
    if (p.Imar_Durumu) document.getElementById("sc-new-imar").value = p.Imar_Durumu;
    if (p.Kaks_Emsal) document.getElementById("sc-new-emsal").value = String(p.Kaks_Emsal);
    if (p.Gabari) document.getElementById("sc-new-gabari").value = String(p.Gabari);
    switchTab("scenario");
  });

  document.getElementById("btn-run-fair").addEventListener("click", runFairPriceCheck);
  document.getElementById("btn-pick-fair-map").addEventListener("click", () => {
    STATE.clickMode = "pick-fair";
    setBanner("Click anywhere on the map to set Fair-Price target location");
  });

  document.getElementById("btn-search").addEventListener("click", runSearch);
  document.getElementById("btn-clear-search").addEventListener("click", () => {
    STATE.layers.searchHighlight.clearLayers();
    document.getElementById("sr-tbody").innerHTML = "";
    document.getElementById("sr-status").textContent = "";
  });

  document.getElementById("sc-parcel").addEventListener("change", (e) => {
    const pid = e.target.value;
    if (!pid) return;
    const p = STATE.bootstrap.parcels.find((x) => x.parcel_id === pid);
    if (p) {
      document.getElementById("sc-lat").value = Number(p.latitude).toFixed(6);
      document.getElementById("sc-lon").value = Number(p.longitude).toFixed(6);
      document.getElementById("sc-new-imar").value = p.Imar_Durumu;
      document.getElementById("sc-new-emsal").value = String(p.Kaks_Emsal);
      document.getElementById("sc-new-gabari").value = String(p.Gabari);
      STATE.map.setView([p.latitude, p.longitude], 13);
    }
  });

  document.querySelectorAll(".sc-place-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.clickMode = "place-infra";
      STATE.pendingInfraType = btn.dataset.infra;
      setBanner(`Click on the map to place a new ${btn.dataset.infra.replace("_", " ")}`);
    });
  });

  document.getElementById("btn-run-scenario").addEventListener("click", runScenario);
  document.getElementById("btn-clear-scenario").addEventListener("click", () => {
    STATE.scenarioInfra = [];
    renderScenarioInfra();
    document.getElementById("sc-result-card").style.display = "none";
  });

  document.getElementById("btn-upload").addEventListener("click", handleUpload);
  document.getElementById("btn-retrain").addEventListener("click", handleRetrain);
  document.getElementById("btn-reset-model").addEventListener("click", handleResetModel);
}

async function boot() {
  initMap();
  wireEvents();
  const [bootRes] = await Promise.all([
    fetch("/api/bootstrap"),
    loadOfflineBasemap(),
  ]);
  STATE.bootstrap = await bootRes.json();
  populateHeaderAndOptions(STATE.bootstrap);
  renderIndexLayers();
  renderParcelsLayer();
}

boot();
