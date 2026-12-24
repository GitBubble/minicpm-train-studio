// SPDX-License-Identifier: MIT
/* MiniCPM-1B Train Studio — 3Blue1Brown / Manim Interactive Renderer */
const MANIM = {
  blue: "#58C4DD",
  blueD: "#29ABCA",
  blueE: "#236B8E",
  blueDeep: "#0D2436",
  gold: "#F0AC5F",
  yellow: "#F4D345",
  teal: "#5CD0B3",
  green: "#83C167",
  red: "#FC6255",
  purple: "#9A72AC",
  chalk: "#ECE6E2",
  muted: "#8B9BB4",
  grid: "rgba(88, 196, 221, 0.13)",
  axis: "rgba(236, 230, 226, 0.45)",
  mathFont: '"STIX Two Text", "CMU Serif", Georgia, serif',
  monoFont: '"JetBrains Mono", "SF Mono", Menlo, monospace',
};

// Authentic Manim colormaps
const PAL_SEQ_BLUE_GOLD = ["#07131E", "#1C5372", "#29ABCA", "#58C4DD", "#F0AC5F", "#F4D345"];
const PAL_SEQ_BLUE_RED  = ["#07131E", "#236B8E", "#58C4DD", "#F0AC5F", "#FC6255"];
const PAL_SQNR_HEALTH   = ["#FC6255", "#F0AC5F", "#F4D345", "#5CD0B3", "#58C4DD"];
const PAL_ESD_BAND      = ["#FC6255", "#F0AC5F", "#83C167", "#58C4DD", "#9A72AC"];
const PAL_OUTLIER_HEAT  = ["#091C22", "#236B8E", "#5CD0B3", "#F4D345", "#F0AC5F", "#FC6255"];

const STAGE_METRICS = {
  cpt: [
    { key: "rel_update_pct", label: "‖ΔW‖ / ‖W₀‖ 相对更新 (%)", unit: "%", palette: PAL_SEQ_BLUE_GOLD },
    { key: "cos_drift", label: "1 − cos(W, W₀) 方向漂移", unit: "", palette: PAL_SEQ_BLUE_RED },
    { key: "esd_alpha", label: "α_ESD 经验谱幂律指数", unit: "", palette: PAL_ESD_BAND },
    { key: "effective_rank", label: "Rank_eff 有效秩", unit: "", palette: PAL_SEQ_BLUE_GOLD },
    { key: "w8_sqnr_db", label: "SQNR_W8 量化信噪比 (dB)", unit: " dB", palette: PAL_SQNR_HEALTH },
    { key: "max_over_rms", label: "max|W| / RMS 离群比", unit: "×", palette: PAL_OUTLIER_HEAT },
    { key: "w8_grid_flip_pct", label: "INT8 格点翻转率 (%)", unit: "%", palette: PAL_SEQ_BLUE_RED },
  ],
  sft: [
    { key: "rel_update_pct", label: "‖ΔW_LoRA‖ / ‖W₀‖ 扰动 (%)", unit: "%", palette: PAL_SEQ_BLUE_GOLD },
    { key: "delta_top16_energy_pct", label: "Top-16 奇异能量占比 (%)", unit: "%", palette: PAL_SEQ_BLUE_GOLD },
    { key: "delta_effective_rank", label: "Rank_eff(ΔW) 增量有效秩", unit: "", palette: PAL_ESD_BAND },
    { key: "w8_grid_flip_pct", label: "INT8 格点翻转率 (%)", unit: "%", palette: PAL_SEQ_BLUE_RED },
    { key: "w8_sqnr_db", label: "SQNR_W8 合并后信噪比 (dB)", unit: " dB", palette: PAL_SQNR_HEALTH },
    { key: "max_over_rms", label: "max|W| / RMS 合并后离群比", unit: "×", palette: PAL_OUTLIER_HEAT },
    { key: "esd_alpha", label: "α_ESD 合并后谱指数", unit: "", palette: PAL_ESD_BAND },
  ],
  qat: [
    { key: "w8_sqnr_db", label: "SQNR_W8 量化信噪比 (dB)", unit: " dB", palette: PAL_SQNR_HEALTH },
    { key: "w8_outlier_tax_db", label: "ΔSQNR 离群量化税 (dB)", unit: " dB", palette: PAL_OUTLIER_HEAT },
    { key: "max_over_rms", label: "max|W| / RMS 离群比", unit: "×", palette: PAL_OUTLIER_HEAT },
    { key: "w8_scale_max_over_med", label: "Scale 通道动态范围偏斜", unit: "×", palette: PAL_OUTLIER_HEAT },
    { key: "w8_grid_flip_pct", label: "INT8 格点翻转率 (%)", unit: "%", palette: PAL_SEQ_BLUE_RED },
    { key: "kurtosis", label: "κ 分布峰度 (Kurtosis)", unit: "", palette: PAL_OUTLIER_HEAT },
  ],
};

const state = {
  overview: null,
  orderedXrays: [],
  currentXrayId: null,
  currentXray: null,
  currentMetricKey: null,
  selectedCell: null,
  spotlightMode: true,
  playTimer: null,
  currentRunId: null,
  charts: {},
};

function getChart(id) {
  const dom = document.getElementById(id);
  if (!dom) return null;
  if (!state.charts[id]) {
    state.charts[id] = echarts.init(dom, null, { renderer: "canvas" });
  }
  return state.charts[id];
}

window.addEventListener("resize", () => {
  Object.values(state.charts).forEach((c) => c && c.resize());
});

async function apiGet(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

async function apiPost(url, body) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
  return data;
}

function fmt(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return "--";
  if (typeof v === "number") return Number(v.toFixed(digits)).toString();
  return String(v);
}

// Interpolate hex color along a Manim palette for SVG layer nodes
function lerpHex(c1, c2, t) {
  const a = parseInt(c1.slice(1), 16), b = parseInt(c2.slice(1), 16);
  const r = Math.round(((a >> 16) & 255) * (1 - t) + ((b >> 16) & 255) * t);
  const g = Math.round(((a >> 8) & 255) * (1 - t) + ((b >> 8) & 255) * t);
  const bl = Math.round((a & 255) * (1 - t) + (b & 255) * t);
  return `#${((1 << 24) + (r << 16) + (g << 8) + bl).toString(16).slice(1)}`;
}

function samplePalette(palette, norm01) {
  const clamped = Math.max(0, Math.min(1, norm01));
  const scaled = clamped * (palette.length - 1);
  const idx = Math.min(palette.length - 2, Math.floor(scaled));
  return lerpHex(palette[idx], palette[idx + 1], scaled - idx);
}

// Tabs
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const panel = document.getElementById(`tab-${btn.dataset.tab}`);
    if (panel) panel.classList.add("active");
    if (btn.dataset.tab === "video") loadVideos();
    setTimeout(() => Object.values(state.charts).forEach((c) => c && c.resize()), 60);
  });
});

async function loadOverview() {
  const ov = await apiGet("/api/overview");
  state.overview = ov;
  document.getElementById("badge-runs").textContent = `Runs: ${ov.runs.length}`;
  document.getElementById("badge-xrays").textContent = `X-Rays: ${ov.xrays.length}`;
  const swanBadge = document.getElementById("badge-swan");
  if (swanBadge) swanBadge.textContent = `SwanLab (${ov.swanlab.local_runs_count} local)`;

  renderXraySelector(ov.xrays);
  renderRuns(ov.runs);
  renderMilestones(ov.milestones);
  loadVideos();
}

function sortXraysChronologically(xrays) {
  const stageRank = { base: 0, cpt: 1, sft: 2, qat: 3, eagle: 4 };
  return [...xrays].sort((a, b) => {
    const sa = stageRank[a.stage] ?? 9;
    const sb = stageRank[b.stage] ?? 9;
    if (sa !== sb) return sa - sb;
    return String(a.xray_id).localeCompare(String(b.xray_id));
  });
}

function getTopSpotlights(rep, spec, topK = 5) {
  const lowerIsWorse = spec.key === "w8_sqnr_db";
  const valid = (rep.layers || []).filter((r) => typeof r[spec.key] === "number" && !Number.isNaN(r[spec.key]));
  valid.sort((a, b) => (lowerIsWorse ? a[spec.key] - b[spec.key] : b[spec.key] - a[spec.key]));
  return valid.slice(0, topK);
}

function renderTimelineControls() {
  const slider = document.getElementById("timeline-slider");
  const ticks = document.getElementById("timeline-ticks");
  const list = state.orderedXrays;
  if (!slider || !ticks || !list.length) return;
  slider.min = "0";
  slider.max = String(Math.max(0, list.length - 1));
  const curIdx = Math.max(0, list.findIndex((x) => x.xray_id === state.currentXrayId));
  slider.value = String(curIdx);
  ticks.innerHTML = list.map((x, i) => `
    <span data-idx="${i}" style="cursor:pointer;" class="${i === curIdx ? "active" : ""}">
      ${i + 1}. ${x.stage.toUpperCase()}·${x.xray_id.replace(/^v\d+_/, "").slice(0, 12)}
    </span>
  `).join("");
  ticks.querySelectorAll("span").forEach((sp) => {
    sp.addEventListener("click", () => {
      stopTimelinePlay();
      const idx = Number(sp.dataset.idx);
      if (list[idx]) loadXray(list[idx].xray_id);
    });
  });
  const st = document.getElementById("timeline-status");
  if (st && list[curIdx]) {
    st.textContent = `Step ${curIdx + 1}/${list.length} · [${list[curIdx].stage.toUpperCase()}] ${list[curIdx].label}`;
  }
}

function stopTimelinePlay() {
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  const btn = document.getElementById("btn-timeline-play");
  if (btn) btn.textContent = "▶ 演化播放";
}

function renderXraySelector(xrays) {
  const sel = document.getElementById("xray-select");
  sel.innerHTML = "";
  state.orderedXrays = sortXraysChronologically(xrays);
  if (!state.orderedXrays.length) {
    sel.innerHTML = `<option value="">暂无 X 光报告</option>`;
    return;
  }
  state.orderedXrays.forEach((x) => {
    const opt = document.createElement("option");
    opt.value = x.xray_id;
    const refPart = x.ref_label ? ` vs ${x.ref_label}` : "";
    opt.textContent = `[${x.stage.toUpperCase()}] ${x.label}${refPart}`;
    sel.appendChild(opt);
  });
  const target = state.currentXrayId && state.orderedXrays.some((x) => x.xray_id === state.currentXrayId)
    ? state.currentXrayId
    : state.orderedXrays[0].xray_id;
  sel.value = target;
  loadXray(target);
}

document.getElementById("xray-select").addEventListener("change", (e) => {
  stopTimelinePlay();
  if (e.target.value) loadXray(e.target.value);
});

document.getElementById("timeline-slider").addEventListener("input", (e) => {
  stopTimelinePlay();
  const idx = Number(e.target.value);
  if (state.orderedXrays[idx]) {
    loadXray(state.orderedXrays[idx].xray_id);
  }
});

document.getElementById("btn-timeline-play").addEventListener("click", () => {
  if (state.playTimer) {
    stopTimelinePlay();
    return;
  }
  if (state.orderedXrays.length < 2) return;
  const btn = document.getElementById("btn-timeline-play");
  btn.textContent = "⏸ 暂停演化";
  const stepNext = () => {
    const curIdx = Math.max(0, state.orderedXrays.findIndex((x) => x.xray_id === state.currentXrayId));
    const nextIdx = (curIdx + 1) % state.orderedXrays.length;
    loadXray(state.orderedXrays[nextIdx].xray_id);
  };
  stepNext();
  state.playTimer = setInterval(stepNext, 2600);
});

document.getElementById("btn-spotlight").addEventListener("click", () => {
  state.spotlightMode = !state.spotlightMode;
  const btn = document.getElementById("btn-spotlight");
  btn.classList.toggle("active", state.spotlightMode);
  btn.textContent = state.spotlightMode ? "🔦 聚光灯: Top-5 聚焦" : "🌐 全览: 全部 168 层";
  if (state.currentXray) {
    const specs = STAGE_METRICS[state.currentXray.stage || "cpt"] || STAGE_METRICS.cpt;
    const activeSpec = specs.find((m) => m.key === state.currentMetricKey) || specs[0];
    renderNNFlowStrip(state.currentXray, activeSpec);
    renderXrayHeatmap(state.currentXray, activeSpec);
    renderSpecialAndRisks(state.currentXray, activeSpec);
  }
});

async function loadXray(xrayId) {
  state.currentXrayId = xrayId;
  const sel = document.getElementById("xray-select");
  if (sel && sel.value !== xrayId) sel.value = xrayId;
  renderTimelineControls();

  const rep = await apiGet(`/api/xrays/${encodeURIComponent(xrayId)}`);
  state.currentXray = rep;
  const stage = rep.stage || "cpt";
  document.getElementById("xray-stage-badge").textContent = `PLUGIN · ${stage.toUpperCase()}`;

  const specs = STAGE_METRICS[stage] || STAGE_METRICS.cpt;
  const sample = (rep.layers && rep.layers[0]) || {};
  const available = specs.filter((m) => sample[m.key] !== undefined && sample[m.key] !== null);
  const pillsDiv = document.getElementById("xray-metric-pills");
  pillsDiv.innerHTML = "";

  if (!available.length) {
    renderEagleView(rep);
    return;
  }

  if (!state.currentMetricKey || !available.some((m) => m.key === state.currentMetricKey)) {
    state.currentMetricKey = available[0].key;
  }

  available.forEach((m) => {
    const b = document.createElement("button");
    b.className = "metric-pill" + (m.key === state.currentMetricKey ? " active" : "");
    b.textContent = m.label;
    b.addEventListener("click", () => {
      state.currentMetricKey = m.key;
      document.querySelectorAll(".metric-pill").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      renderNNFlowStrip(rep, m);
      renderXrayHeatmap(rep, m);
      renderDepthProfile(rep, m);
      renderSpecialAndRisks(rep, m);
    });
    pillsDiv.appendChild(b);
  });

  renderXrayKPIs(rep);
  const activeSpec = available.find((m) => m.key === state.currentMetricKey) || available[0];
  renderNNFlowStrip(rep, activeSpec);
  renderXrayHeatmap(rep, activeSpec);
  renderDepthProfile(rep, activeSpec);
  renderSpecialAndRisks(rep, activeSpec);

  const spots = getTopSpotlights(rep, activeSpec, 5);
  const pick = spots[0] || rep.layers[0];
  if (pick) renderInspector(pick);
}

// 3Blue1Brown-style Interactive Transformer Depth Flow SVG
function renderNNFlowStrip(rep, spec) {
  const svg = document.getElementById("nn-flow-svg");
  if (!svg) return;
  const numLayers = rep.num_layers || 24;
  const layerMeans = [];
  for (let i = 0; i < numLayers; i++) {
    const vals = rep.layers
      .filter((r) => r.layer === i && typeof r[spec.key] === "number" && !Number.isNaN(r[spec.key]))
      .map((r) => r[spec.key]);
    layerMeans.push(vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0);
  }
  const vmin = Math.min(...layerMeans);
  const vmax = Math.max(...layerMeans);
  const span = Math.max(vmax - vmin, 1e-9);
  const selLayer = state.selectedCell ? state.selectedCell.layer : -1;

  document.getElementById("nn-strip-caption").textContent =
    `当前投影均值映射：${spec.label} (${fmt(vmin, 2)}${spec.unit} → ${fmt(vmax, 2)}${spec.unit}) · 点击任意层 Lₖ 钻取`;

  let html = `
    <defs>
      <filter id="glowGold" x="-40%" y="-40%" width="180%" height="180%">
        <feGaussianBlur stdDeviation="3.2" result="blur" />
        <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
      </filter>
    </defs>
    <line x1="78" y1="36" x2="1082" y2="36" stroke="rgba(88,196,221,0.32)" stroke-width="1.6" stroke-dasharray="4 4" />
    <g>
      <rect x="8" y="18" width="68" height="36" rx="4" fill="#081421" stroke="${MANIM.blue}" stroke-width="1.4" />
      <text x="42" y="34" text-anchor="middle" fill="${MANIM.chalk}" font-family="${MANIM.mathFont}" font-size="11.5" font-style="italic">Embed</text>
      <text x="42" y="48" text-anchor="middle" fill="${MANIM.muted}" font-family="${MANIM.monoFont}" font-size="9">122K</text>
    </g>
    <g>
      <rect x="1084" y="18" width="68" height="36" rx="4" fill="#081421" stroke="${MANIM.gold}" stroke-width="1.4" />
      <text x="1118" y="34" text-anchor="middle" fill="${MANIM.yellow}" font-family="${MANIM.mathFont}" font-size="11.5" font-style="italic">LM Head</text>
      <text x="1118" y="48" text-anchor="middle" fill="${MANIM.muted}" font-family="${MANIM.monoFont}" font-size="9">122K</text>
    </g>
  `;

  const startX = 104;
  const stepX = (1056 - startX) / Math.max(1, numLayers - 1);
  const spotLayers = new Set(getTopSpotlights(rep, spec, 5).map((r) => r.layer));
  for (let i = 0; i < numLayers; i++) {
    const cx = startX + i * stepX;
    const norm = (layerMeans[i] - vmin) / span;
    const fill = samplePalette(spec.palette, norm);
    const isSel = i === selLayer;
    const isSpot = spotLayers.has(i);
    const dim = state.spotlightMode && !isSel && !isSpot;
    const r = isSel ? 15 : (isSpot ? 13.5 : 12);
    const stroke = isSel ? MANIM.yellow : (isSpot ? MANIM.gold : "rgba(236,230,226,0.45)");
    const sw = isSel ? 2.5 : (isSpot ? 1.8 : 1.0);
    html += `
      <g class="nn-node" data-layer="${i}" opacity="${dim ? "0.26" : "1"}" ${(isSel || (state.spotlightMode && isSpot)) ? 'filter="url(#glowGold)"' : ""}>
        <circle cx="${cx.toFixed(1)}" cy="36" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" />
        <text x="${cx.toFixed(1)}" y="39.5" text-anchor="middle" fill="#FFFFFF" font-family="${MANIM.monoFont}" font-size="9.5" font-weight="700">${i}</text>
        <text x="${cx.toFixed(1)}" y="66" text-anchor="middle" fill="${isSel ? MANIM.yellow : (isSpot ? MANIM.gold : MANIM.muted)}" font-family="${MANIM.monoFont}" font-size="9">${fmt(layerMeans[i], Math.abs(layerMeans[i]) >= 10 ? 1 : 2)}</text>
      </g>
    `;
  }
  svg.innerHTML = html;

  svg.querySelectorAll(".nn-node").forEach((el) => {
    el.addEventListener("click", () => {
      const li = Number(el.dataset.layer);
      const candidates = rep.layers.filter((r) => r.layer === li && typeof r[spec.key] === "number");
      if (!candidates.length) return;
      // Pick the most extreme projection inside that layer for the active metric
      candidates.sort((a, b) => (spec.key === "w8_sqnr_db" ? a[spec.key] - b[spec.key] : b[spec.key] - a[spec.key]));
      renderInspector(candidates[0]);
      renderNNFlowStrip(rep, spec);
    });
  });
}

function renderXrayKPIs(rep) {
  const s = rep.summary || {};
  const stage = rep.stage;
  const kpis = [];

  if (stage === "cpt") {
    kpis.push({ label: "Mean ‖ΔW‖ / ‖W₀‖", val: s.mean_rel_update_pct != null ? `${fmt(s.mean_rel_update_pct, 3)}%` : "--", sub: `Attn ${fmt(s.attn_mean_update_pct, 3)}% · MLP ${fmt(s.mlp_mean_update_pct, 3)}%` });
    kpis.push({ label: "Mean ESD α (HT-SR)", val: fmt(s.mean_esd_alpha, 2), sub: `Range ${fmt(s.min_esd_alpha, 2)} ~ ${fmt(s.max_esd_alpha, 2)} (ideal 2–4)`, cls: (s.min_esd_alpha && s.min_esd_alpha < 1.9) ? "kpi-warn" : "kpi-good" });
    kpis.push({ label: "Min W8 Cube SQNR", val: `${fmt(s.min_w8_sqnr_db, 2)} dB`, sub: `Global mean ${fmt(s.mean_w8_sqnr_db, 2)} dB`, cls: (s.min_w8_sqnr_db < 36) ? "kpi-crit" : (s.min_w8_sqnr_db < 40 ? "kpi-warn" : "kpi-good") });
    kpis.push({ label: "Peak max|W| / RMS", val: `${fmt(s.max_outlier_ratio, 1)}×`, sub: "Hi3403 S8/W8 outlier watch 12× / 18×", cls: (s.max_outlier_ratio >= 18) ? "kpi-crit" : (s.max_outlier_ratio >= 12 ? "kpi-warn" : "kpi-good") });
  } else if (stage === "sft") {
    kpis.push({ label: "Mean LoRA ‖ΔW‖ / ‖W₀‖", val: `${fmt(s.mean_rel_update_pct, 3)}%`, sub: `Max ${fmt(s.max_rel_update_pct, 3)}% · Attn ${fmt(s.attn_mean_update_pct, 3)}% / MLP ${fmt(s.mlp_mean_update_pct, 3)}%` });
    kpis.push({ label: "Mean ΔW EffRank", val: fmt(s.mean_delta_eff_rank, 1), sub: `Range ${fmt(s.min_delta_eff_rank, 1)} ~ ${fmt(s.max_delta_eff_rank, 1)} (r=${s.lora_r || 64})` });
    kpis.push({ label: "INT8 Grid Flip Rate", val: `${fmt(s.mean_w8_grid_flip_pct, 2)}%`, sub: "Post-SFT integer lattice shift" });
    kpis.push({ label: "Min W8 Cube SQNR", val: `${fmt(s.min_w8_sqnr_db, 2)} dB`, sub: `Peak outlier ${fmt(s.max_outlier_ratio, 1)}×`, cls: (s.min_w8_sqnr_db < 36) ? "kpi-crit" : "kpi-good" });
  } else if (stage === "qat") {
    kpis.push({ label: "Native-S8 Top-1 Gate", val: s.native_s8_top1_pct != null ? `${fmt(s.native_s8_top1_pct, 2)}%` : "Pre-QAT Scan", sub: s.native_s8_mean_kl != null ? `KL=${fmt(s.native_s8_mean_kl, 5)} · cos=${fmt(s.native_s8_mean_cos, 5)}` : "Target ≥ 96.5%", cls: (s.native_s8_top1_pct >= 96.5) ? "kpi-good" : "" });
    kpis.push({ label: "Min W8 Cube SQNR", val: `${fmt(s.min_w8_sqnr_db, 2)} dB`, sub: `Global mean ${fmt(s.mean_w8_sqnr_db, 2)} dB`, cls: (s.min_w8_sqnr_db < 36) ? "kpi-crit" : "kpi-good" });
    kpis.push({ label: "Max Outlier Tax", val: `${fmt(s.max_outlier_tax_db, 2)} dB`, sub: "Inlier SQNR lost to extreme outliers" });
    kpis.push({ label: "Max Scale Skew", val: `${fmt(s.max_scale_skew, 2)}×`, sub: `Peak max|W|/RMS ${fmt(s.max_outlier_ratio, 1)}×` });
  }
  const ac = s.alert_counts || { crit: 0, warn: 0, info: 0 };
  kpis.push({
    label: "Geometry Alerts",
    val: `${ac.crit} crit / ${ac.warn} warn`,
    sub: `${s.num_projs_analyzed || 0} matrices · ${fmt(s.elapsed_sec, 1)}s CPU`,
    cls: ac.crit > 0 ? "kpi-crit" : (ac.warn > 0 ? "kpi-warn" : "kpi-good"),
  });

  document.getElementById("xray-kpis").innerHTML = kpis.map((k) => `
    <div class="kpi ${k.cls || ""}">
      <div class="k-label">${k.label}</div>
      <div class="k-val">${k.val}</div>
      <div class="k-sub">${k.sub}</div>
    </div>
  `).join("");
}

function renderXrayHeatmap(rep, spec) {
  const projs = rep.projs || ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
  const numLayers = rep.num_layers || 24;
  const yLabels = Array.from({ length: numLayers }, (_, i) => `L${String(i).padStart(2, "0")}`);

  const spots = getTopSpotlights(rep, spec, 5);
  const spotSet = new Set(spots.map((r) => `${r.layer}:${r.proj}`));

  const vals = [];
  const data = [];
  rep.layers.forEach((r) => {
    const xi = projs.indexOf(r.proj);
    const v = r[spec.key];
    if (xi >= 0 && typeof v === "number" && !Number.isNaN(v)) {
      vals.push(v);
      const isSpot = spotSet.has(`${r.layer}:${r.proj}`);
      const item = { value: [xi, r.layer, Number(v.toFixed(4))] };
      if (state.spotlightMode) {
        if (isSpot) {
          item.itemStyle = {
            opacity: 1,
            borderColor: MANIM.yellow,
            borderWidth: 2.2,
            shadowBlur: 10,
            shadowColor: "rgba(244, 211, 69, 0.7)",
          };
          item.label = { color: "#FFFFFF", fontWeight: "bold", fontSize: 10.5 };
        } else {
          item.itemStyle = { opacity: 0.22, borderColor: "rgba(0,0,0,0.4)", borderWidth: 1 };
          item.label = { color: "rgba(236,230,226,0.35)", fontSize: 9.5 };
        }
      }
      data.push(item);
    }
  });
  const vmin = vals.length ? Math.min(...vals) : 0;
  const vmax = vals.length ? Math.max(...vals) : 1;

  document.getElementById("heatmap-title").innerHTML =
    `${numLayers} × ${projs.length} 核心层矩阵 · <span class="math-expr">${spec.label}</span>`;
  document.getElementById("heatmap-legend-note").textContent =
    `[${fmt(vmin, 3)}${spec.unit}, ${fmt(vmax, 3)}${spec.unit}]`;

  const chart = getChart("chart-heatmap");
  chart.off("click");
  chart.setOption({
    backgroundColor: "transparent",
    animationDuration: 650,
    animationEasing: "cubicInOut",
    tooltip: {
      position: "top",
      backgroundColor: "rgba(4, 7, 13, 0.96)",
      borderColor: MANIM.yellow,
      borderWidth: 1,
      textStyle: { color: MANIM.chalk, fontFamily: MANIM.monoFont, fontSize: 12 },
      formatter: (p) => {
        const [xi, li, val] = p.value;
        const proj = projs[xi];
        const rec = rep.layers.find((r) => r.layer === li && r.proj === proj);
        let extra = "";
        if (rec) {
          extra = `<br/>ΔW/W: <b style="color:${MANIM.blue}">${fmt(rec.rel_update_pct, 3)}%</b> · SQNR: <b style="color:${MANIM.teal}">${fmt(rec.w8_sqnr_db, 2)} dB</b>` +
                  `<br/>Max/RMS: <b style="color:${MANIM.gold}">${fmt(rec.max_over_rms, 1)}×</b> · α: <b>${fmt(rec.esd_alpha, 2)}</b>`;
        }
        return `<b style="color:${MANIM.yellow}">Layer ${li} · ${proj}</b><br/>${spec.label}: <b>${val}${spec.unit}</b>${extra}`;
      },
    },
    grid: { top: 18, left: 48, right: 18, bottom: 58 },
    xAxis: {
      type: "category",
      data: projs,
      axisLine: { lineStyle: { color: MANIM.axis } },
      axisLabel: { color: MANIM.chalk, fontFamily: MANIM.monoFont, fontSize: 11 },
    },
    yAxis: {
      type: "category",
      data: yLabels,
      axisLine: { lineStyle: { color: MANIM.axis } },
      axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont, fontSize: 11 },
    },
    visualMap: {
      min: vmin,
      max: vmax === vmin ? vmin + 1e-6 : vmax,
      calculable: true,
      orient: "horizontal",
      left: "center",
      bottom: 4,
      textStyle: { color: MANIM.muted, fontFamily: MANIM.monoFont, fontSize: 11 },
      inRange: { color: spec.palette },
    },
    series: [{
      type: "heatmap",
      data,
      itemStyle: { borderColor: "rgba(0, 0, 0, 0.55)", borderWidth: 1.5, borderRadius: 2 },
      label: {
        show: numLayers <= 28,
        fontSize: 10,
        fontFamily: MANIM.monoFont,
        color: "#FFFFFF",
        textShadowColor: "rgba(0,0,0,0.85)",
        textShadowBlur: 3,
        formatter: (p) => {
          const v = p.value[2];
          return Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2);
        },
      },
      emphasis: {
        itemStyle: { borderColor: MANIM.yellow, borderWidth: 2.5, shadowBlur: 12, shadowColor: MANIM.yellow },
      },
    }],
  }, true);

  chart.on("click", (params) => {
    if (!params || !params.value) return;
    const [xi, li] = params.value;
    const proj = projs[xi];
    const rec = rep.layers.find((r) => r.layer === li && r.proj === proj);
    if (rec) {
      renderInspector(rec);
      renderNNFlowStrip(rep, spec);
    }
  });
}

function renderInspector(rec) {
  state.selectedCell = rec;
  document.getElementById("insp-title").innerHTML =
    `Layer <span class="math-expr" style="color:var(--manim-yellow)">L${rec.layer}</span> · ${rec.proj} <span style="font-size:12px;color:var(--manim-muted)">(${rec.block.toUpperCase()})</span>`;
  document.getElementById("insp-subtitle").textContent = `${rec.key} · [${(rec.shape || []).join(" × ")}]`;

  const alertsDiv = document.getElementById("insp-alerts");
  if (rec.alerts && rec.alerts.length) {
    alertsDiv.innerHTML = rec.alerts.map((a) => `<span class="badge badge-${a.level}">${a.code}: ${a.msg}</span>`).join("");
  } else {
    alertsDiv.innerHTML = `<span class="badge badge-ok">HEALTHY · 谱结构与量化动态范围正常</span>`;
  }

  const items = [
    ["‖ΔW‖ / ‖W₀‖", rec.rel_update_pct != null ? `${fmt(rec.rel_update_pct, 3)}%` : "--"],
    ["1 − cos", rec.cos_drift != null ? fmt(rec.cos_drift, 5) : "--"],
    ["INT8 Flip", rec.w8_grid_flip_pct != null ? `${fmt(rec.w8_grid_flip_pct, 2)}%` : "--"],
    ["SQNR_W8", `${fmt(rec.w8_sqnr_db, 2)} dB`],
    ["Outlier Tax", `${fmt(rec.w8_outlier_tax_db, 2)} dB`],
    ["max|W|/RMS", `${fmt(rec.max_over_rms, 2)}×`],
    ["α_ESD", fmt(rec.esd_alpha, 2)],
    ["Rank_eff", fmt(rec.effective_rank, 1)],
    ["Top-16 E%", rec.delta_top16_energy_pct != null ? `${fmt(rec.delta_top16_energy_pct, 1)}%` : "--"],
  ];
  document.getElementById("insp-metrics").innerHTML = items.map(([k, v]) => `
    <div class="mini-stat"><div class="m-k">${k}</div><div class="m-v">${v}</div></div>
  `).join("");

  renderInt8Ruler(rec);

  // Manim-styled Log Singular Value Spectrum
  const svChart = getChart("chart-sv");
  const svSeries = [];
  if (rec.sv_top32 && rec.sv_top32.length) {
    svSeries.push({
      name: "σₖ(W)",
      type: "line",
      smooth: 0.25,
      symbol: "circle",
      symbolSize: 4,
      data: rec.sv_top32,
      lineStyle: { width: 2.2, color: MANIM.blue },
      itemStyle: { color: MANIM.blue },
      areaStyle: { color: "rgba(88, 196, 221, 0.14)" },
    });
  }
  if (rec.delta_sv_top32 && rec.delta_sv_top32.length) {
    svSeries.push({
      name: "σₖ(ΔW)",
      type: "line",
      smooth: 0.25,
      symbol: "circle",
      symbolSize: 4,
      data: rec.delta_sv_top32,
      lineStyle: { width: 2.2, color: MANIM.gold },
      itemStyle: { color: MANIM.gold },
      areaStyle: { color: "rgba(240, 172, 95, 0.12)" },
    });
  }
  svChart.setOption({
    backgroundColor: "transparent",
    animationDuration: 600,
    animationEasing: "cubicInOut",
    tooltip: { trigger: "axis", backgroundColor: "rgba(4,7,13,0.95)", borderColor: MANIM.blue, textStyle: { color: MANIM.chalk, fontFamily: MANIM.monoFont, fontSize: 11 } },
    legend: { top: 0, textStyle: { color: MANIM.chalk, fontFamily: MANIM.mathFont, fontSize: 12 } },
    grid: { top: 26, left: 48, right: 14, bottom: 24 },
    xAxis: { type: "category", data: Array.from({ length: 32 }, (_, i) => `${i + 1}`), axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont, fontSize: 10 } },
    yAxis: { type: "log", axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont, fontSize: 10 }, splitLine: { lineStyle: { color: MANIM.grid, type: "dashed" } } },
    series: svSeries,
  }, true);

  // Manim-styled Riemann Histogram
  const hChart = getChart("chart-hist");
  const hist = rec.hist || { centers: [], counts: [] };
  hChart.setOption({
    backgroundColor: "transparent",
    animationDuration: 600,
    animationEasing: "cubicInOut",
    tooltip: { trigger: "axis", backgroundColor: "rgba(4,7,13,0.95)", borderColor: MANIM.purple, textStyle: { color: MANIM.chalk, fontFamily: MANIM.monoFont, fontSize: 11 } },
    grid: { top: 14, left: 48, right: 14, bottom: 26 },
    xAxis: { type: "category", data: hist.centers.map((c) => c.toFixed(3)), axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont, fontSize: 9, interval: 7 } },
    yAxis: { type: "value", axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont, fontSize: 10 }, splitLine: { lineStyle: { color: MANIM.grid, type: "dashed" } } },
    series: [{
      type: "bar",
      data: hist.counts,
      barCategoryGap: "8%",
      itemStyle: {
        color: "rgba(154, 114, 172, 0.72)",
        borderColor: MANIM.purple,
        borderWidth: 1,
        borderRadius: [2, 2, 0, 0],
      },
    }],
  }, true);
}

function renderDepthProfile(rep, spec) {
  const numLayers = rep.num_layers || 24;
  const xs = Array.from({ length: numLayers }, (_, i) => `L${i}`);
  const attnAvg = [];
  const mlpAvg = [];
  for (let i = 0; i < numLayers; i++) {
    const aVals = rep.layers.filter((r) => r.layer === i && r.block === "attn" && typeof r[spec.key] === "number").map((r) => r[spec.key]);
    const mVals = rep.layers.filter((r) => r.layer === i && r.block === "mlp" && typeof r[spec.key] === "number").map((r) => r[spec.key]);
    attnAvg.push(aVals.length ? Number((aVals.reduce((a, b) => a + b, 0) / aVals.length).toFixed(4)) : null);
    mlpAvg.push(mVals.length ? Number((mVals.reduce((a, b) => a + b, 0) / mVals.length).toFixed(4)) : null);
  }
  const chart = getChart("chart-depth");
  chart.setOption({
    backgroundColor: "transparent",
    animationDuration: 750,
    animationEasing: "cubicInOut",
    tooltip: { trigger: "axis", backgroundColor: "rgba(4,7,13,0.95)", borderColor: MANIM.blue, textStyle: { color: MANIM.chalk, fontFamily: MANIM.monoFont, fontSize: 12 } },
    legend: { top: 0, textStyle: { color: MANIM.chalk, fontFamily: MANIM.mathFont, fontSize: 13 } },
    grid: { top: 36, left: 54, right: 20, bottom: 30 },
    xAxis: { type: "category", data: xs, axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont, fontSize: 11 } },
    yAxis: { type: "value", name: spec.unit, nameTextStyle: { color: MANIM.muted, fontFamily: MANIM.monoFont }, axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont }, splitLine: { lineStyle: { color: MANIM.grid, type: "dashed" } } },
    series: [
      {
        name: `Attention (${spec.label})`,
        type: "line",
        universalTransition: true,
        smooth: 0.3,
        symbolSize: 6,
        data: attnAvg,
        lineStyle: { width: 2.6, color: MANIM.blue },
        itemStyle: { color: MANIM.blue },
        areaStyle: { color: "rgba(88, 196, 221, 0.10)" },
      },
      {
        name: `MLP (${spec.label})`,
        type: "line",
        universalTransition: true,
        smooth: 0.3,
        symbolSize: 6,
        data: mlpAvg,
        lineStyle: { width: 2.6, color: MANIM.gold },
        itemStyle: { color: MANIM.gold },
        areaStyle: { color: "rgba(240, 172, 95, 0.10)" },
      },
    ],
  }, true);
}

function renderInt8Ruler(rec) {
  const svg = document.getElementById("int8-ruler-svg");
  const cap = document.getElementById("int8-ruler-caption");
  if (!svg || !cap) return;

  const rms = Math.max(rec.rms || 1e-4, 1e-6);
  const mor = Math.max(rec.max_over_rms || 3.5, 3.0);
  const maxAbs = rec.max_abs || (rms * mor);
  const bodyHalfFrac = Math.min(1.0, 3.0 / mor); // ±3·RMS fraction of ±max_abs
  const bodyIntLevels = Math.max(1, Math.round(127 * bodyHalfFrac));
  const wastedPct = Math.max(0, (1.0 - bodyHalfFrac) * 100);
  const p999BodyFrac = Math.min(0.95, 3.0 / 3.5);
  const p999Levels = Math.round(127 * p999BodyFrac);

  const cx = 230;
  const halfW = 192; // axis spans [38, 422]
  const yTop = 34;
  const yBot = 92;
  const topBodyHalf = Math.max(4, halfW * bodyHalfFrac);
  const botBodyHalf = halfW * p999BodyFrac;

  // Generate subtle INT8 tick marks
  let topTicks = "";
  let botTicks = "";
  for (let i = -16; i <= 16; i++) {
    const x = cx + (i / 16) * halfW;
    const h = i % 4 === 0 ? 6 : 3;
    topTicks += `<line x1="${x.toFixed(1)}" y1="${yTop - h}" x2="${x.toFixed(1)}" y2="${yTop + h}" stroke="rgba(236,230,226,0.28)" stroke-width="1"/>`;
    botTicks += `<line x1="${x.toFixed(1)}" y1="${yBot - h}" x2="${x.toFixed(1)}" y2="${yBot + h}" stroke="rgba(92,208,179,0.38)" stroke-width="1"/>`;
  }

  svg.innerHTML = `
    <defs>
      <filter id="glowRed" x="-50%" y="-50%" width="200%" height="200%">
        <feGaussianBlur stdDeviation="2.5" result="b"/>
        <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
      </filter>
    </defs>
    <!-- Manim zoom projection rays from compressed top body to expanded bottom body -->
    <polygon points="${(cx - topBodyHalf).toFixed(1)},${yTop + 6} ${(cx + topBodyHalf).toFixed(1)},${yTop + 6} ${(cx + botBodyHalf).toFixed(1)},${yBot - 6} ${(cx - botBodyHalf).toFixed(1)},${yBot - 6}"
      fill="rgba(88, 196, 221, 0.08)" stroke="rgba(88, 196, 221, 0.28)" stroke-width="1" stroke-dasharray="3 3" />

    <!-- TOP AXIS: Absmax INT8 -->
    <text x="14" y="15" fill="${MANIM.muted}" font-family="${MANIM.monoFont}" font-size="10">Absmax Scale (Δ = max|W|/127)</text>
    <text x="446" y="15" text-anchor="end" fill="${MANIM.red}" font-family="${MANIM.monoFont}" font-size="10">outlier = ${fmt(mor, 1)}× RMS</text>
    <line x1="${cx - halfW}" y1="${yTop}" x2="${cx + halfW}" y2="${yTop}" stroke="rgba(236,230,226,0.55)" stroke-width="1.4" />
    ${topTicks}
    <!-- Compressed ±3 RMS body band -->
    <rect x="${(cx - topBodyHalf).toFixed(1)}" y="${yTop - 7}" width="${(2 * topBodyHalf).toFixed(1)}" height="14" rx="2"
      fill="rgba(88, 196, 221, 0.45)" stroke="${MANIM.blue}" stroke-width="1.5" />
    <text x="${cx}" y="${yTop - 11}" text-anchor="middle" fill="${MANIM.blue}" font-family="${MANIM.monoFont}" font-size="9.5">99.7% 权重仅占 [−${bodyIntLevels}, +${bodyIntLevels}]</text>
    <!-- Outlier spike dot at +127 -->
    <circle cx="${cx + halfW}" cy="${yTop}" r="4.5" fill="${MANIM.red}" filter="url(#glowRed)" />
    <text x="${cx - halfW}" y="${yTop + 17}" text-anchor="middle" fill="${MANIM.muted}" font-family="${MANIM.monoFont}" font-size="9">−127</text>
    <text x="${cx}" y="${yTop + 17}" text-anchor="middle" fill="${MANIM.muted}" font-family="${MANIM.monoFont}" font-size="9">0</text>
    <text x="${cx + halfW}" y="${yTop + 17}" text-anchor="middle" fill="${MANIM.red}" font-family="${MANIM.monoFont}" font-size="9">+127 (${fmt(maxAbs, 3)})</text>

    <!-- BOTTOM AXIS: Clipped / SmoothQuant INT8 -->
    <text x="14" y="${yBot - 15}" fill="${MANIM.teal}" font-family="${MANIM.monoFont}" font-size="10">P99.9 Clipped Scale (解放有效整数格点)</text>
    <line x1="${cx - halfW}" y1="${yBot}" x2="${cx + halfW}" y2="${yBot}" stroke="${MANIM.teal}" stroke-width="1.4" />
    ${botTicks}
    <rect x="${(cx - botBodyHalf).toFixed(1)}" y="${yBot - 7}" width="${(2 * botBodyHalf).toFixed(1)}" height="14" rx="2"
      fill="rgba(92, 208, 179, 0.25)" stroke="${MANIM.teal}" stroke-width="1.5" />
    <text x="${cx}" y="${yBot + 3.5}" text-anchor="middle" fill="#FFFFFF" font-family="${MANIM.monoFont}" font-size="9.5">±3·RMS 舒展至 [−${p999Levels}, +${p999Levels}] / ±127 整数格</text>
    <text x="${cx - halfW}" y="${yBot + 18}" text-anchor="middle" fill="${MANIM.muted}" font-family="${MANIM.monoFont}" font-size="9">−127</text>
    <text x="${cx + halfW}" y="${yBot + 18}" text-anchor="middle" fill="${MANIM.muted}" font-family="${MANIM.monoFont}" font-size="9">+127</text>
  `;

  cap.innerHTML =
    `Absmax 模式下，99.7% 主体权重被挤在 <b>[−${bodyIntLevels}, +${bodyIntLevels}]</b>，` +
    `<span class="crit-txt">${fmt(wastedPct, 1)}%</span> 的 INT8 动态范围被极端离群点浪费；` +
    `离群量化税 <span class="teal-txt">+${fmt(rec.w8_outlier_tax_db, 2)} dB</span>（当前 SQNR = <b>${fmt(rec.w8_sqnr_db, 2)} dB</b>）。`;
}

function renderSpecialAndRisks(rep, spec) {
  const sc = document.getElementById("special-cards");
  const specials = rep.special_layers || [];
  sc.innerHTML = specials.map((s) => `
    <div class="special-card">
      <h3>${s.name} [${(s.shape || []).join("×")}]</h3>
      <div>ΔW/W: <b style="color:${MANIM.blue}">${s.rel_update_pct != null ? fmt(s.rel_update_pct, 3) + "%" : "--"}</b> · cos漂移: <b>${fmt(s.cos_drift, 5)}</b></div>
      <div>SQNR: <b style="color:${MANIM.teal}">${fmt(s.w8_sqnr_db, 2)} dB</b> · Max/RMS: <b style="color:${MANIM.gold}">${fmt(s.max_over_rms, 1)}×</b></div>
      <div>α_ESD: <b>${fmt(s.esd_alpha, 2)}</b> · Rank_eff: <b>${fmt(s.effective_rank, 1)}</b></div>
    </div>
  `).join("") || `<div class="hint">无边界投影记录</div>`;

  let rows = [];
  if (state.spotlightMode && spec) {
    // Spotlight mode: show ONLY the Top-5 highest-signal layers for the active metric!
    rows = getTopSpotlights(rep, spec, 5).map((r, idx) => ({
      level: idx < 2 ? "crit" : "warn",
      layer: r.layer,
      proj: r.proj,
      code: `SPOTLIGHT #${idx + 1}`,
      msg: `${spec.label}=${fmt(r[spec.key], 3)}${spec.unit} · SQNR=${fmt(r.w8_sqnr_db, 2)} dB · Max/RMS=${fmt(r.max_over_rms, 1)}×`,
    }));
  } else {
    rows = (rep.alerts && rep.alerts.length)
      ? rep.alerts.slice(0, 24)
      : (rep.summary && rep.summary.worst_sqnr || []).map((w) => ({
          level: w.w8_sqnr_db < 40 ? "warn" : "info",
          layer: w.layer,
          proj: w.proj,
          code: "W8_SQNR_WATCH",
          msg: `SQNR=${fmt(w.w8_sqnr_db, 2)} dB · OutlierTax=${fmt(w.w8_outlier_tax_db, 2)} dB`,
        }));
  }

  const tbl = document.getElementById("xray-risk-table");
  if (!rows.length) {
    tbl.innerHTML = `<div class="hint">全网零告警</div>`;
    return;
  }
  tbl.innerHTML = `
    <table>
      <thead><tr><th>级别</th><th>位置</th><th>标签</th><th>详情</th></tr></thead>
      <tbody>
        ${rows.map((r) => `
          <tr class="clickable" data-layer="${r.layer}" data-proj="${r.proj}">
            <td><span class="badge badge-${r.level}">${r.level.toUpperCase()}</span></td>
            <td>L${r.layer} · ${r.proj}</td>
            <td>${r.code}</td>
            <td>${r.msg}</td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;
  tbl.querySelectorAll("tr.clickable").forEach((tr) => {
    tr.addEventListener("click", () => {
      const li = Number(tr.dataset.layer);
      const pr = tr.dataset.proj;
      const rec = rep.layers.find((x) => x.layer === li && x.proj === pr);
      if (rec) {
        renderInspector(rec);
        const specs = STAGE_METRICS[rep.stage || "cpt"] || STAGE_METRICS.cpt;
        const activeSpec = specs.find((m) => m.key === state.currentMetricKey) || specs[0];
        renderNNFlowStrip(rep, activeSpec);
      }
    });
  });
}

function renderEagleView(rep) {
  document.getElementById("xray-kpis").innerHTML = `
    <div class="kpi kpi-good"><div class="k-label">Short Context τ</div><div class="k-val">${fmt(rep.summary.short_tau, 2)}</div></div>
    <div class="kpi"><div class="k-label">Long Context τ</div><div class="k-val">${fmt(rep.summary.longctx_tau, 2)}</div></div>
    <div class="kpi"><div class="k-label">30K Vocab Coverage</div><div class="k-val">${fmt(rep.summary.vocab_coverage_pct, 2)}%</div></div>
  `;
}

document.getElementById("btn-export-swanlab").addEventListener("click", async () => {
  if (!state.currentXrayId) return;
  const btn = document.getElementById("btn-export-swanlab");
  btn.disabled = true;
  btn.textContent = "导出中...";
  try {
    const res = await apiPost(`/api/xrays/${encodeURIComponent(state.currentXrayId)}/export_swanlab`, {});
    alert(`已导出到 SwanLab 本地目录！\n实验名: ${res.experiment}\n查看命令: swanlab watch ${res.logdir}`);
    loadOverview();
  } catch (e) {
    alert(`导出失败: ${e.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "↗ 同步导出到 SwanLab";
  }
});

// TAB 2: RUNS
function renderRuns(runs) {
  const cards = document.getElementById("run-cards");
  const sel = document.getElementById("run-select");
  sel.innerHTML = "";
  if (!runs.length) {
    cards.innerHTML = `<div class="card"><div class="hint">暂无训练记录，请在下方粘贴日志或接入 MiniCPMTelemetry</div></div>`;
    return;
  }
  const activeId = state.currentRunId && runs.some((r) => r.run_id === state.currentRunId)
    ? state.currentRunId
    : runs[0].run_id;
  state.currentRunId = activeId;

  cards.innerHTML = runs.map((r) => {
    const lat = r.latest || {};
    const step = lat.step || 0;
    const tot = r.total_steps || 0;
    const pct = tot > 0 ? Math.min(100, Math.round((100 * step) / tot)) : 0;
    const mainMetric = r.stage === "cpt"
      ? `loss=${fmt(lat.loss, 4)} · gn=${fmt(lat.grad_norm, 2)}`
      : `new_ce=${fmt(lat.new_ce, 4)} · an_ce=${fmt(lat.an_ce, 4)} · kl=${fmt(lat.kl, 4)}`;
    return `
      <div class="run-card ${r.run_id === activeId ? "active" : ""}" data-run="${r.run_id}">
        <div class="run-head">
          <span class="run-name">${r.name}</span>
          <span class="badge ${r.status === "completed" ? "badge-ok" : "badge-info"}">${r.status.toUpperCase()}</span>
        </div>
        <div class="hint" style="font-family:var(--font-mono);">${r.host} · ${r.device} · Step ${step}/${tot || "?"} (${pct}%)</div>
        <div class="progress-bar"><div class="progress-fill" style="width:${pct}%"></div></div>
        <div style="font-size:12px;font-family:var(--font-mono);color:${MANIM.chalk};">${mainMetric}</div>
        <div class="hint" style="font-family:var(--font-mono);">${lat.tok_s ? Math.round(lat.tok_s).toLocaleString() + " tok/s" : "--"} · Mem ${fmt(lat.mem_gb, 2)}G · Elapsed ${fmt(lat.elapsed_min, 1)}m</div>
      </div>
    `;
  }).join("");

  runs.forEach((r) => {
    const opt = document.createElement("option");
    opt.value = r.run_id;
    opt.textContent = `${r.name} (${r.host})`;
    sel.appendChild(opt);
  });
  sel.value = activeId;

  cards.querySelectorAll(".run-card").forEach((el) => {
    el.addEventListener("click", () => {
      state.currentRunId = el.dataset.run;
      renderRuns(runs);
      loadRunCharts(state.currentRunId);
    });
  });

  loadRunCharts(activeId);
}

document.getElementById("run-select").addEventListener("change", (e) => {
  state.currentRunId = e.target.value;
  loadRunCharts(state.currentRunId);
});

async function loadRunCharts(runId) {
  const data = await apiGet(`/api/runs/${encodeURIComponent(runId)}/metrics`);
  const rows = data.rows || [];
  const run = (state.overview.runs || []).find((r) => r.run_id === runId) || {};
  const steps = rows.map((r) => r.step);

  const lossChart = getChart("chart-run-loss");
  const lossSeries = [];
  if (run.stage === "cpt") {
    lossSeries.push({ name: "CPT Loss", type: "line", smooth: 0.3, data: rows.map((r) => r.loss), lineStyle: { width: 2.6, color: MANIM.blue }, itemStyle: { color: MANIM.blue }, areaStyle: { color: "rgba(88,196,221,0.10)" } });
    lossSeries.push({ name: "Grad Norm", type: "line", yAxisIndex: 1, smooth: 0.3, data: rows.map((r) => r.grad_norm), lineStyle: { width: 1.8, type: "dashed", color: MANIM.gold }, itemStyle: { color: MANIM.gold } });
  } else {
    lossSeries.push({ name: "new_ce (新知识/工具)", type: "line", smooth: 0.3, data: rows.map((r) => r.new_ce), lineStyle: { width: 2.6, color: MANIM.blue }, itemStyle: { color: MANIM.blue } });
    lossSeries.push({ name: "an_ce (锚点保底)", type: "line", smooth: 0.3, data: rows.map((r) => r.an_ce), lineStyle: { width: 2.2, color: MANIM.teal }, itemStyle: { color: MANIM.teal } });
    lossSeries.push({ name: "KL (教师散度)", type: "line", yAxisIndex: 1, smooth: 0.3, data: rows.map((r) => r.kl), lineStyle: { width: 2.0, type: "dashed", color: MANIM.red }, itemStyle: { color: MANIM.red } });
  }
  document.getElementById("run-loss-title").textContent = `${run.name || runId} · 收敛轨迹`;
  lossChart.setOption({
    backgroundColor: "transparent",
    animationDuration: 700,
    animationEasing: "cubicInOut",
    tooltip: { trigger: "axis", backgroundColor: "rgba(4,7,13,0.95)", borderColor: MANIM.blue, textStyle: { color: MANIM.chalk, fontFamily: MANIM.monoFont, fontSize: 12 } },
    legend: { top: 0, textStyle: { color: MANIM.chalk, fontFamily: MANIM.mathFont, fontSize: 12.5 } },
    grid: { top: 36, left: 50, right: 50, bottom: 28 },
    xAxis: { type: "category", data: steps, axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont } },
    yAxis: [
      { type: "value", name: "Loss", axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont }, splitLine: { lineStyle: { color: MANIM.grid, type: "dashed" } } },
      { type: "value", name: run.stage === "cpt" ? "GradNorm" : "KL", axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont }, splitLine: { show: false } },
    ],
    series: lossSeries,
  }, true);

  const sysChart = getChart("chart-run-sys");
  sysChart.setOption({
    backgroundColor: "transparent",
    animationDuration: 700,
    animationEasing: "cubicInOut",
    tooltip: { trigger: "axis", backgroundColor: "rgba(4,7,13,0.95)", borderColor: MANIM.purple, textStyle: { color: MANIM.chalk, fontFamily: MANIM.monoFont, fontSize: 12 } },
    legend: { top: 0, textStyle: { color: MANIM.chalk, fontFamily: MANIM.mathFont, fontSize: 12.5 } },
    grid: { top: 36, left: 58, right: 54, bottom: 28 },
    xAxis: { type: "category", data: steps, axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont } },
    yAxis: [
      { type: "value", name: "tok/s", axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont }, splitLine: { lineStyle: { color: MANIM.grid, type: "dashed" } } },
      { type: "value", name: "GB", axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont }, splitLine: { show: false } },
    ],
    series: [
      { name: "吞吐 (tok/s)", type: "line", smooth: 0.3, data: rows.map((r) => r.tok_s), lineStyle: { width: 2.5, color: MANIM.purple }, itemStyle: { color: MANIM.purple }, areaStyle: { color: "rgba(154,114,172,0.12)" } },
      { name: "显存/内存 (GB)", type: "line", yAxisIndex: 1, smooth: 0.3, data: rows.map((r) => r.mem_gb), lineStyle: { width: 2.2, color: MANIM.gold }, itemStyle: { color: MANIM.gold } },
    ],
  }, true);
}

document.getElementById("btn-ingest").addEventListener("click", async () => {
  const msg = document.getElementById("ingest-msg");
  try {
    const res = await apiPost("/api/runs/ingest_log", {
      run_id: document.getElementById("ingest-run-id").value.trim() || "manual_run",
      name: document.getElementById("ingest-name").value.trim() || "Manual Run",
      host: document.getElementById("ingest-host").value.trim() || "local",
      device: document.getElementById("ingest-device").value.trim() || "GPU",
      stage: "auto",
      log_text: document.getElementById("ingest-text").value,
    });
    msg.textContent = `入库成功: ${JSON.stringify(res.inserted)}`;
    await loadOverview();
  } catch (e) {
    msg.textContent = `解析失败: ${e.message}`;
  }
});

// TAB 3: MILESTONES & CLOZE
function renderMilestones(milestones) {
  const gateMs = milestones.filter((m) => m.metrics && m.metrics.overall_97 != null);
  const clozeMs = milestones.filter((m) => m.metrics && m.metrics.cloze_overall_pct != null);
  const barColors = [MANIM.blueE, MANIM.purple, MANIM.blue, MANIM.red, MANIM.teal, MANIM.gold];

  const gChart = getChart("chart-gate-a");
  const cats = ["overall_97", "chat_30", "agent_30", "code_25", "longctx_12"];
  const catNames = ["Overall (97)", "Chat-30", "Agent-30", "Code-25", "LongCtx-12"];
  gChart.setOption({
    backgroundColor: "transparent",
    animationDuration: 750,
    animationEasing: "cubicInOut",
    tooltip: { trigger: "axis", backgroundColor: "rgba(4,7,13,0.95)", borderColor: MANIM.blue, textStyle: { color: MANIM.chalk, fontFamily: MANIM.monoFont, fontSize: 12 } },
    legend: { top: 0, textStyle: { color: MANIM.chalk, fontFamily: MANIM.mathFont, fontSize: 12 } },
    grid: { top: 38, left: 48, right: 20, bottom: 30 },
    xAxis: { type: "category", data: catNames, axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.chalk, fontFamily: MANIM.monoFont } },
    yAxis: { type: "value", max: 100, name: "%", axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont }, splitLine: { lineStyle: { color: MANIM.grid, type: "dashed" } } },
    series: gateMs.map((m, idx) => ({
      name: m.label,
      type: "bar",
      data: cats.map((k) => m.metrics[k]),
      barMaxWidth: 26,
      itemStyle: { color: barColors[idx % barColors.length], borderRadius: [3, 3, 0, 0] },
    })),
  }, true);

  const cChart = getChart("chart-cloze");
  const cKeys = ["cloze_overall_pct", "cloze_dualcore_pct", "cloze_compat_pct", "cloze_modelzoo_pct", "cloze_hardware_pct"];
  const cNames = ["总分 (30)", "双核架构 (10)", "6.6兼容层 (8)", "双引擎MZ (7)", "硬件规格 (5)"];
  cChart.setOption({
    backgroundColor: "transparent",
    animationDuration: 750,
    animationEasing: "cubicInOut",
    tooltip: { trigger: "axis", backgroundColor: "rgba(4,7,13,0.95)", borderColor: MANIM.gold, textStyle: { color: MANIM.chalk, fontFamily: MANIM.monoFont, fontSize: 12 } },
    legend: { top: 0, textStyle: { color: MANIM.chalk, fontFamily: MANIM.mathFont, fontSize: 12 } },
    grid: { top: 38, left: 48, right: 20, bottom: 30 },
    xAxis: { type: "category", data: cNames, axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.chalk, fontFamily: MANIM.monoFont } },
    yAxis: { type: "value", max: 100, name: "%", axisLine: { lineStyle: { color: MANIM.axis } }, axisLabel: { color: MANIM.muted, fontFamily: MANIM.monoFont }, splitLine: { lineStyle: { color: MANIM.grid, type: "dashed" } } },
    series: clozeMs.map((m, idx) => ({
      name: `${m.label} (Margin ${fmt(m.metrics.cloze_margin, 2)})`,
      type: "bar",
      data: cKeys.map((k) => m.metrics[k]),
      barMaxWidth: 32,
      itemStyle: { color: idx === 0 ? MANIM.blueE : MANIM.yellow, borderColor: idx === 0 ? MANIM.blue : MANIM.gold, borderWidth: 1, borderRadius: [3, 3, 0, 0] },
    })),
  }, true);

  const tbl = document.getElementById("milestone-table");
  tbl.innerHTML = `
    <table>
      <thead><tr><th>版本</th><th>阶段</th><th>Overall 97</th><th>Chat</th><th>Agent</th><th>Code-25</th><th>LongCtx</th><th>Cloze 30</th><th>PPL (Domain / WikiZH)</th><th>备注</th></tr></thead>
      <tbody>
        ${milestones.map((m) => {
          const x = m.metrics || {};
          return `<tr>
            <td><b style="color:${MANIM.chalk}">${m.label}</b></td>
            <td>${m.stage.toUpperCase()}</td>
            <td>${x.overall_97 != null ? fmt(x.overall_97, 2) + "%" : "--"}</td>
            <td>${x.chat_30 != null ? fmt(x.chat_30, 2) + "%" : "--"}</td>
            <td>${x.agent_30 != null ? fmt(x.agent_30, 2) + "%" : "--"}</td>
            <td>${x.code_25 != null ? fmt(x.code_25, 2) + "%" : "--"}</td>
            <td>${x.longctx_12 != null ? fmt(x.longctx_12, 2) + "%" : "--"}</td>
            <td>${x.cloze_overall_pct != null ? `${fmt(x.cloze_overall_pct, 1)}% (M=${fmt(x.cloze_margin, 2)})` : "--"}</td>
            <td>${x.domain_ppl != null ? `${fmt(x.domain_ppl, 3)} / ${fmt(x.wiki_zh_ppl, 2)}` : "--"}</td>
            <td class="hint">${x.note || ""}</td>
          </tr>`;
        }).join("")}
      </tbody>
    </table>
  `;
}

// TAB 5: MANIM VIDEO
async function loadVideos() {
  try {
    const data = await apiGet("/api/videos");
    const st = data.render_state || {};
    const stEl = document.getElementById("video-render-status");
    if (stEl) {
      stEl.textContent = `渲染状态: ${st.status || "idle"}${st.last_error ? " | ERR: " + st.last_error : ""}`;
    }
    const vids = data.videos || [];
    const player = document.getElementById("recap-video");
    const empty = document.getElementById("video-empty");
    const listDiv = document.getElementById("video-list");
    if (!vids.length) {
      if (player) player.style.display = "none";
      if (empty) empty.style.display = "block";
      if (listDiv) listDiv.innerHTML = "";
      return;
    }
    if (empty) empty.style.display = "none";
    if (player) {
      player.style.display = "inline-block";
      const targetUrl = `${vids[0].url}?t=${encodeURIComponent(vids[0].updated_at)}`;
      if (player.dataset.src !== targetUrl) {
        player.src = targetUrl;
        player.dataset.src = targetUrl;
      }
    }
    if (listDiv) {
      listDiv.innerHTML = vids.map((v, idx) => `
        <a class="metric-pill ${idx === 0 ? "active" : ""}" style="text-decoration:none;" href="${v.url}" download="${v.filename}">
          ⬇ ${v.filename} (${(v.size_bytes / 1048576).toFixed(2)} MB)
        </a>
      `).join("");
    }
  } catch (e) {
    console.error("loadVideos error:", e);
  }
}

async function startRenderVideo(quality) {
  const stEl = document.getElementById("video-render-status");
  if (stEl) stEl.textContent = `正在启动 ManimCE (${quality}) 渲染任务...`;
  try {
    await apiPost("/api/videos/render", { quality });
    const poll = setInterval(async () => {
      const data = await apiGet("/api/videos");
      await loadVideos();
      if (!data.render_state.running) clearInterval(poll);
    }, 3000);
  } catch (e) {
    if (stEl) stEl.textContent = `启动失败: ${e.message}`;
  }
}

const btn720 = document.getElementById("btn-render-720");
if (btn720) btn720.addEventListener("click", () => startRenderVideo("preview"));
const btn1080 = document.getElementById("btn-render-1080");
if (btn1080) btn1080.addEventListener("click", () => startRenderVideo("hd"));

document.getElementById("btn-refresh").addEventListener("click", loadOverview);
loadOverview().catch((err) => console.error(err));
