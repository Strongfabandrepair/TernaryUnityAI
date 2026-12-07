// TernaryUnityAI v2.3 Studio — Interactive Normal Map Inspector, 3D Mesh Integrity Overlay,
// Extended Telemetry Breakdown, Preset Profile Sync, Snapshot Diff & Parameter Sweeps.

const $ = (id) => document.getElementById(id);

const inspectorState = {
  THREE: null,
  integrityEnabled: false,
  integrityGroup: null,
  integrityStats: null,
  normalImgData: null,
  normalWidth: 0,
  normalHeight: 0,
  normalGain: 1.0,
  normalMode: "tangent", // "tangent" | "lit" | "world"
  backendPresets: [],
  activePresetId: null,
  compareIds: [],
};

// ── 1. Normal Map Inspection Canvas (Gain + Tangent / Lit / World Modes) ─────

function clamp255(v) {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

function renderNormalCanvas() {
  const canvas = $("canvas-normal-inspect");
  const img = $("img-normal");
  const statsEl = $("normal-dynamic-stats");
  if (!canvas || !inspectorState.normalImgData) return;

  const src = inspectorState.normalImgData;
  const w = inspectorState.normalWidth;
  const h = inspectorState.normalHeight;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const gain = Number(inspectorState.normalGain) || 1.0;
  const mode = inspectorState.normalMode || "tangent";
  const dstData = new Uint8ClampedArray(src.data.length);

  // Light direction for Lit Relief inspection
  const lx = 0.44;
  const ly = 0.56;
  const lz = 0.70;

  let minR = 255;
  let maxR = 0;
  let minG = 255;
  let maxG = 0;
  let sumTiltSq = 0;
  const pxCount = w * h;

  for (let i = 0; i < src.data.length; i += 4) {
    const r0 = src.data[i];
    const g0 = src.data[i + 1];
    const b0 = src.data[i + 2];
    if (r0 < minR) minR = r0;
    if (r0 > maxR) maxR = r0;
    if (g0 < minG) minG = g0;
    if (g0 > maxG) maxG = g0;

    let nx = (r0 / 255) * 2 - 1;
    let ny = (g0 / 255) * 2 - 1;
    let nz = (b0 / 255) * 2 - 1;
    sumTiltSq += nx * nx + ny * ny;

    nx *= gain;
    ny *= gain;
    const invLen = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz + 1e-8);
    nx *= invLen;
    ny *= invLen;
    nz *= invLen;

    if (mode === "lit") {
      // Sculptural Lambert + blinn half-vector highlight on warm gypsumclay albedo
      const ndl = Math.max(0, nx * lx + ny * ly + nz * lz);
      const spec = Math.pow(Math.max(0, 0.3 * nx + 0.38 * ny + 0.87 * nz), 28);
      const shade = 0.14 + 0.76 * ndl + 0.34 * spec;
      dstData[i] = clamp255(shade * 238);
      dstData[i + 1] = clamp255(shade * 228);
      dstData[i + 2] = clamp255(shade * 214);
    } else if (mode === "world") {
      // World-azimuth tilt slope visualization: highlights subtle horizontal/vertical curvature
      const tilt = Math.min(1, Math.sqrt(nx * nx + ny * ny) * 1.35);
      const az = (Math.atan2(ny, nx) + Math.PI) / (2 * Math.PI);
      const wr = 35 + 215 * tilt * (0.55 + 0.45 * Math.cos(az * 6.283));
      const wg = 45 + 195 * tilt * (0.55 + 0.45 * Math.sin(az * 6.283));
      const wb = 220 * (1 - 0.55 * tilt) + 35;
      dstData[i] = clamp255(wr);
      dstData[i + 1] = clamp255(wg);
      dstData[i + 2] = clamp255(wb);
    } else {
      dstData[i] = clamp255((nx * 0.5 + 0.5) * 255);
      dstData[i + 1] = clamp255((ny * 0.5 + 0.5) * 255);
      dstData[i + 2] = clamp255((nz * 0.5 + 0.5) * 255);
    }
    dstData[i + 3] = 255;
  }

  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.putImageData(new ImageData(dstData, w, h), 0, 0);
    canvas.hidden = false;
    if (img) img.style.display = "none";
  }

  if (statsEl) {
    const rms = pxCount > 0 ? Math.sqrt(sumTiltSq / pxCount) : 0;
    statsEl.textContent = `R [${minR}–${maxR}] • G [${minG}–${maxG}] • Relief RMS ${(rms * 100).toFixed(1)}%`;
  }
}

export function loadNormalMapUrl(url) {
  const canvas = $("canvas-normal-inspect");
  const img = $("img-normal");
  const statsEl = $("normal-dynamic-stats");
  if (!url) {
    inspectorState.normalImgData = null;
    if (canvas) canvas.hidden = true;
    if (img) img.style.display = "";
    if (statsEl) statsEl.textContent = "Awaiting normal map...";
    return;
  }

  const loaderImg = new Image();
  loaderImg.crossOrigin = "anonymous";
  loaderImg.onload = () => {
    try {
      const off = document.createElement("canvas");
      off.width = loaderImg.naturalWidth || loaderImg.width;
      off.height = loaderImg.naturalHeight || loaderImg.height;
      const octx = off.getContext("2d");
      if (!octx || off.width === 0 || off.height === 0) return;
      octx.drawImage(loaderImg, 0, 0);
      inspectorState.normalImgData = octx.getImageData(0, 0, off.width, off.height);
      inspectorState.normalWidth = off.width;
      inspectorState.normalHeight = off.height;
      renderNormalCanvas();
    } catch {
      if (canvas) canvas.hidden = true;
      if (img) img.style.display = "";
    }
  };
  loaderImg.src = url;
}

// ── 2. 3D Viewport Mesh Integrity Overlay ────────────────────────────────────

function buildOverlayFromRoot(root) {
  const THREE = inspectorState.THREE;
  if (!THREE || !root) return null;

  const old = root.getObjectByName("__ternary_integrity_overlay");
  if (old) {
    old.traverse((child) => {
      if (child.geometry) child.geometry.dispose();
      if (child.material) child.material.dispose();
    });
    root.remove(old);
  }

  const vertMap = new Map();
  let nextVid = 0;
  const getVid = (x, y, z) => {
    const key = `${Math.round(x * 1e4)}_${Math.round(y * 1e4)}_${Math.round(z * 1e4)}`;
    let id = vertMap.get(key);
    if (id === undefined) {
      id = nextVid++;
      vertMap.set(key, id);
    }
    return id;
  };

  // Global undirected edge stats + local per-mesh seam tracking
  const edgeCounts = new Map();
  const edgeLayers = new Map();
  const coords = [];

  root.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry) return;
    const geom = obj.geometry;
    const pos = geom.getAttribute("position");
    if (!pos) return;
    const idxAttr = geom.getIndex();
    const layerTag = obj.name || "mesh";

    const vMapLocal = new Int32Array(pos.count);
    for (let i = 0; i < pos.count; i++) {
      const vx = pos.getX(i);
      const vy = pos.getY(i);
      const vz = pos.getZ(i);
      const gid = getVid(vx, vy, vz);
      vMapLocal[i] = gid;
      if (gid === coords.length / 3) {
        coords.push(vx, vy, vz);
      }
    }

    const triCount = idxAttr ? Math.floor(idxAttr.count / 3) : Math.floor(pos.count / 3);
    const localBndEdges = new Map();
    const recordEdge = (a, b) => {
      const u = a < b ? a : b;
      const v = a < b ? b : a;
      const ek = `${u}:${v}`;
      edgeCounts.set(ek, (edgeCounts.get(ek) || 0) + 1);
      localBndEdges.set(ek, (localBndEdges.get(ek) || 0) + 1);
      let s = edgeLayers.get(ek);
      if (!s) {
        s = new Set();
        edgeLayers.set(ek, s);
      }
      s.add(layerTag);
    };

    for (let t = 0; t < triCount; t++) {
      const i0 = idxAttr ? idxAttr.getX(t * 3) : t * 3;
      const i1 = idxAttr ? idxAttr.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = idxAttr ? idxAttr.getX(t * 3 + 2) : t * 3 + 2;
      const g0 = vMapLocal[i0];
      const g1 = vMapLocal[i1];
      const g2 = vMapLocal[i2];
      recordEdge(g0, g1);
      recordEdge(g1, g2);
      recordEdge(g2, g0);
    }
  });

  const boundaryPos = [];
  const nonManifoldPos = [];
  const seamPos = [];
  let boundaryCount = 0;
  let nonManifoldCount = 0;
  let seamCount = 0;

  for (const [ek, count] of edgeCounts.entries()) {
    const layers = edgeLayers.get(ek);
    const isSeam = layers && layers.size > 1;
    if (count !== 1 && count <= 2 && !isSeam) continue;

    const sep = ek.indexOf(":");
    const u = parseInt(ek.slice(0, sep), 10);
    const v = parseInt(ek.slice(sep + 1), 10);
    const ux = coords[u * 3];
    const uy = coords[u * 3 + 1];
    const uz = coords[u * 3 + 2];
    const vx = coords[v * 3];
    const vy = coords[v * 3 + 1];
    const vz = coords[v * 3 + 2];

    if (count > 2) {
      nonManifoldPos.push(ux, uy, uz, vx, vy, vz);
      nonManifoldCount++;
    } else if (isSeam) {
      seamPos.push(ux, uy, uz, vx, vy, vz);
      seamCount++;
    } else if (count === 1) {
      boundaryPos.push(ux, uy, uz, vx, vy, vz);
      boundaryCount++;
    }
  }

  const group = new THREE.Group();
  group.name = "__ternary_integrity_overlay";
  group.visible = inspectorState.integrityEnabled;

  const makeLines = (posArray, hexColor, opacity) => {
    if (!posArray.length) return null;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(posArray, 3));
    const mat = new THREE.LineBasicMaterial({
      color: hexColor,
      transparent: true,
      opacity,
      depthTest: true,
    });
    return new THREE.LineSegments(g, mat);
  };

  const bLines = makeLines(boundaryPos, 0xf59e0b, 0.90);
  const nmLines = makeLines(nonManifoldPos, 0xfb7185, 0.98);
  const sLines = makeLines(seamPos, 0x22d3ee, 0.92);
  if (bLines) group.add(bLines);
  if (nmLines) group.add(nmLines);
  if (sLines) group.add(sLines);

  root.add(group);
  inspectorState.integrityGroup = group;
  inspectorState.integrityStats = { boundaryCount, nonManifoldCount, seamCount };

  const legend = $("vp-integrity-legend");
  if (legend) {
    legend.innerHTML =
      `<span class="int-tag int-bnd">Boundary ${boundaryCount}</span>` +
      `<span class="int-tag int-nm">Non-Manifold ${nonManifoldCount}</span>` +
      `<span class="int-tag int-seam">Seams ${seamCount}</span>`;
  }
  return inspectorState.integrityStats;
}

export function toggleIntegrityOverlay(enabled) {
  inspectorState.integrityEnabled = Boolean(enabled);
  if (inspectorState.integrityGroup) {
    inspectorState.integrityGroup.visible = inspectorState.integrityEnabled;
  }
  const legend = $("vp-integrity-legend");
  if (legend) {
    legend.hidden = !inspectorState.integrityEnabled;
  }
}

export function renderHealthBadge(job) {
  const badge = $("hud-health-badge");
  if (!badge) return;
  const mh = job?.mesh_health;
  if (!mh) {
    badge.hidden = true;
    return;
  }
  badge.hidden = false;
  badge.classList.remove("health-ok", "health-repaired", "health-warn");
  if (mh.status === "healthy") {
    badge.classList.add("health-ok");
    badge.textContent = `Manifold OK • ${mh.interior_hole_count || 0} holes • ${mh.component_count || 1} parts`;
  } else if (mh.status === "repaired") {
    badge.classList.add("health-repaired");
    badge.textContent = `Auto-Repaired (${mh.holes_filled || 0} filled) • 0 holes`;
  } else {
    badge.classList.add("health-warn");
    badge.textContent = `Check: ${mh.interior_hole_count || 0} holes • ${mh.non_manifold_edge_count || 0} non-manifold`;
  }
  badge.title = (job.warnings && job.warnings.length)
    ? job.warnings.join(" | ")
    : "Topological health report from pre-export validator";
}

// ── 3. Extended Telemetry Breakdown (RTT vs Inference + Health + Breakdown) ─

export function renderExtendedTelemetry(job) {
  if (!job) return;
  const summaryEl = $("tele-summary");
  const stagesEl = $("tele-stages");

  if (summaryEl) {
    const bd = job.timing_breakdown || {};
    const chips = [
      ["Prep", bd.image_prep_ms],
      ["Depth", bd.depth_estimation_ms],
      ["Net RTT", bd.depth_estimation_rtt_ms ?? bd.foreground_segmentation_rtt_ms],
      ["Matting", bd.foreground_segmentation_ms ?? bd.subject_matting_ms],
      ["PBR Bake", bd.normal_pbr_bake_ms],
      ["Mesh", bd.mesh_reconstruction_ms],
      ["Repair", bd.mesh_health_repair_ms],
      ["Export", bd.export_ms],
    ]
      .filter(([, val]) => typeof val === "number" && val >= 0)
      .map(([lbl, val]) => `<span class="tb-chip"><b>${lbl}:</b> ${val.toFixed(1)} ms</span>`)
      .join("");

    if (chips) {
      const row = document.createElement("div");
      row.className = "timing-breakdown-row";
      row.innerHTML = chips;
      summaryEl.appendChild(row);
    }

    if (job.mesh_health) {
      const mh = job.mesh_health;
      const healthBox = document.createElement("div");
      healthBox.className = "health-summary-row";
      healthBox.innerHTML = `
        <span class="tb-chip"><b>Parts:</b> ${mh.component_count} (LCR ${(Number(mh.largest_component_ratio || 1) * 100).toFixed(1)}%)</span>
        <span class="tb-chip"><b>Loops:</b> ${mh.boundary_loop_count} (${mh.interior_hole_count} interior)</span>
        <span class="tb-chip"><b>Non-Manifold:</b> ${mh.non_manifold_edge_count}</span>
        ${mh.auto_repaired ? `<span class="tb-chip tb-ok"><b>Repaired:</b> ${mh.holes_filled} holes, ${mh.degenerate_removed} degen</span>` : ""}
      `;
      summaryEl.appendChild(healthBox);
    }

    if (Array.isArray(job.warnings) && job.warnings.length > 0) {
      const warnBox = document.createElement("div");
      warnBox.className = "tele-warnings-list";
      warnBox.innerHTML = job.warnings.map((w) => `<div class="tele-warn-item">${w}</div>`).join("");
      summaryEl.appendChild(warnBox);
    }
  }

  if (stagesEl && Array.isArray(job.stages)) {
    stagesEl.innerHTML = "";
    const totalMs = Math.max(job.total_ms || 1, 1);
    job.stages.forEach((st) => {
      const isEdge = st.node_id !== "cyberpowerpc";
      const pctTotal = Math.max(4, Math.min(100, (st.duration_ms / totalMs) * 100));
      const hasRtt = typeof st.network_rtt_ms === "number" && typeof st.inference_ms === "number";
      let trackHtml = `<div class="meter-fill ${isEdge ? "fill-cyan" : "fill-violet"}" style="width:${pctTotal.toFixed(1)}%"></div>`;
      let timeDetail = "";
      if (hasRtt) {
        const rttShare = Math.min(100, (st.network_rtt_ms / Math.max(st.duration_ms, 0.1)) * pctTotal);
        const infShare = Math.min(100 - rttShare, (st.inference_ms / Math.max(st.duration_ms, 0.1)) * pctTotal);
        const ohShare = Math.max(0, pctTotal - rttShare - infShare);
        trackHtml =
          `<div class="meter-fill fill-emerald" style="width:${infShare.toFixed(1)}%" title="Inference ${st.inference_ms.toFixed(1)} ms"></div>` +
          `<div class="meter-fill fill-cyan" style="width:${rttShare.toFixed(1)}%" title="Network RTT ${st.network_rtt_ms.toFixed(1)} ms"></div>` +
          (ohShare > 0.5 ? `<div class="meter-fill fill-amber" style="width:${ohShare.toFixed(1)}%" title="Decode/Overhead ${Number(st.overhead_ms || 0).toFixed(1)} ms"></div>` : "");
        timeDetail = ` <small class="rtt-split">(Inf ${st.inference_ms.toFixed(1)} + RTT ${st.network_rtt_ms.toFixed(1)} ms)</small>`;
      }

      const row = document.createElement("div");
      row.className = "stage-row";
      row.innerHTML = `
        <div class="stage-row-top">
          <span>
            <strong>${st.stage}</strong>
            <span class="stage-node-pill ${isEdge ? "stage-node-edge" : "stage-node-primary"}">${st.node_id}</span>
            <small style="color:#94a3b8;margin-left:6px;">${st.backend}${st.detail ? ` (${st.detail})` : ""}</small>
          </span>
          <span style="font-weight:700;color:#22d3ee;">${st.duration_ms.toFixed(1)} ms${timeDetail}</span>
        </div>
        <div class="meter-track meter-track-stacked">${trackHtml}</div>
      `;
      stagesEl.appendChild(row);
    });
  }
}

// ── 4. Job Snapshot Diff & Preset Sync ───────────────────────────────────────

export function renderJobsDiffPanel(jobs) {
  const box = $("job-diff-box");
  if (!box) return;
  const selected = (jobs || []).filter((j) => inspectorState.compareIds.includes(j.job_id));
  if (selected.length !== 2) {
    box.hidden = inspectorState.compareIds.length === 0;
    if (!box.hidden) {
      box.innerHTML = `<div class="diff-hint">Select 1 more job to compare (${inspectorState.compareIds.length}/2 selected).</div>`;
    }
    return;
  }

  const [a, b] = selected;
  const delta = (vB, vA, unit = "", digits = 0) => {
    if (vB == null || vA == null) return "—";
    const d = Number(vB) - Number(vA);
    const sign = d > 0 ? "+" : "";
    return `${sign}${d.toFixed(digits)}${unit}`;
  };
  const hA = a.mesh_health || {};
  const hB = b.mesh_health || {};
  box.hidden = false;
  box.innerHTML = `
    <div class="diff-head">
      <strong>Comparing:</strong> ${a.source_name} vs ${b.source_name}
      <button type="button" class="btn btn-xs btn-ghost" id="btn-clear-diff">Clear</button>
    </div>
    <div class="diff-grid">
      <div><span>Latency</span><b>${Math.round(a.total_ms)} &rarr; ${Math.round(b.total_ms)} ms (${delta(b.total_ms, a.total_ms, " ms")})</b></div>
      <div><span>Faces</span><b>${(a.face_count || 0).toLocaleString()} &rarr; ${(b.face_count || 0).toLocaleString()} (${delta(b.face_count, a.face_count)})</b></div>
      <div><span>Culled</span><b>${a.culled_faces || 0} &rarr; ${b.culled_faces || 0} (${delta(b.culled_faces, a.culled_faces)})</b></div>
      <div><span>Holes / NM</span><b>${hA.interior_hole_count ?? "—"}/${hA.non_manifold_edge_count ?? "—"} &rarr; ${hB.interior_hole_count ?? "—"}/${hB.non_manifold_edge_count ?? "—"}</b></div>
    </div>
  `;
  const clearBtn = $("btn-clear-diff");
  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      inspectorState.compareIds = [];
      renderJobsDiffPanel(jobs);
      window.dispatchEvent(new CustomEvent("ternary:jobs-compare-changed"));
    });
  }
}

export function toggleCompareJob(jobId, jobs) {
  const idx = inspectorState.compareIds.indexOf(jobId);
  if (idx >= 0) {
    inspectorState.compareIds.splice(idx, 1);
  } else {
    if (inspectorState.compareIds.length >= 2) inspectorState.compareIds.shift();
    inspectorState.compareIds.push(jobId);
  }
  renderJobsDiffPanel(jobs);
}

export function isJobCompared(jobId) {
  return inspectorState.compareIds.includes(jobId);
}

async function syncCustomPresets() {
  const row = $("custom-presets-row");
  if (!row) return;
  try {
    const res = await fetch("/api/v1/presets");
    if (!res.ok) return;
    const data = await res.json();
    inspectorState.backendPresets = data.presets || [];
    const customs = inspectorState.backendPresets.filter((p) => !p.builtin);
    row.innerHTML = "";
    customs.forEach((p) => {
      const chip = document.createElement("div");
      chip.className = "custom-preset-pill";
      chip.innerHTML = `
        <button type="button" class="custom-preset-apply" data-custom-id="${p.id}" title="${p.short_summary || p.name}">${p.name}</button>
        <button type="button" class="custom-preset-del" data-del-id="${p.id}" aria-label="Delete preset ${p.name}" title="Delete custom preset">&times;</button>
      `;
      chip.querySelector(".custom-preset-apply").addEventListener("click", () => applyBackendProfile(p));
      chip.querySelector(".custom-preset-del").addEventListener("click", async () => {
        await fetch(`/api/v1/presets/${encodeURIComponent(p.id)}`, { method: "DELETE" });
        await syncCustomPresets();
      });
      row.appendChild(chip);
    });
  } catch {
    // Non-critical offline fallback
  }
}

function applyBackendProfile(profile) {
  const p = profile?.params;
  if (!p) return;
  const sceneBtn = document.querySelector(`#scene-segment .seg-btn[data-value="${p.scene_preset}"]`);
  if (sceneBtn) sceneBtn.click();
  const qBtn = document.querySelector(`#quality-segment .seg-btn[data-value="${p.quality}"]`);
  if (qBtn) qBtn.click();
  if ($("routing-select") && p.routing_policy) {
    $("routing-select").value = p.routing_policy;
    $("routing-select").dispatchEvent(new Event("change", { bubbles: true }));
  }
  const setRange = (id, val) => {
    const el = $(id);
    if (el && typeof val === "number") {
      el.value = String(val);
      el.dispatchEvent(new Event("input", { bubbles: true }));
    }
  };
  setRange("depth-scale", p.depth_scale);
  setRange("disc-threshold", p.discontinuity_threshold);
  const setChk = (id, v) => {
    const el = $(id);
    if (el && typeof v === "boolean" && el.checked !== v) {
      el.checked = v;
      el.dispatchEvent(new Event("change", { bubbles: true }));
    }
  };
  setChk("toggle-foreground", p.isolate_foreground);
  setChk("toggle-fast-portrait", p.fast_portrait);
  setChk("toggle-oblique", p.oblique_synthesis);
  setChk("toggle-full360", p.full_360);
  setChk("toggle-auto-repair", p.auto_repair);
  setChk("toggle-ternary", p.ternary_compress);
  setChk("toggle-ecc", p.ternary_ecc);
  const badge = $("preset-active-badge");
  if (badge) badge.textContent = profile.name;
}

function wireInspectorUI() {
  const gainEl = $("normal-gain");
  const gainVal = $("normal-gain-val");
  if (gainEl) {
    gainEl.addEventListener("input", () => {
      inspectorState.normalGain = parseFloat(gainEl.value) || 1.0;
      if (gainVal) gainVal.textContent = `${inspectorState.normalGain.toFixed(1)}×`;
      renderNormalCanvas();
    });
  }

  document.querySelectorAll("#normal-mode-seg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#normal-mode-seg .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      inspectorState.normalMode = btn.dataset.mode || "tangent";
      renderNormalCanvas();
    });
  });

  const vpIntBtn = $("vp-integrity");
  if (vpIntBtn) {
    vpIntBtn.addEventListener("click", () => {
      const next = !inspectorState.integrityEnabled;
      toggleIntegrityOverlay(next);
      vpIntBtn.classList.toggle("active", next);
    });
  }

  const saveBtn = $("btn-save-preset");
  if (saveBtn) {
    saveBtn.addEventListener("click", async () => {
      const name = window.prompt("Save current sliders & toggles as custom profile:", "My Custom Profile");
      if (!name || !name.trim()) return;
      const slug = name.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "_");
      const params = window.ternaryStudio?.gatherParams ? window.ternaryStudio.gatherParams() : {};
      const payload = {
        id: `custom_${slug}`,
        name: name.trim(),
        badge: "Saved",
        builtin: false,
        short_summary: "Saved custom user reconstruction profile",
        params: {
          scene_preset: params.scene_preset || "auto",
          quality: params.quality || "balanced",
          routing_policy: params.routing_policy || "auto",
          depth_scale: params.depth_scale ?? 1.0,
          fov_deg: 55.0,
          max_grid: 384,
          discontinuity_threshold: params.discontinuity_threshold ?? 0.08,
          smooth_iters: 2,
          isolate_foreground: Boolean(params.isolate_foreground),
          fast_portrait: Boolean(params.fast_portrait),
          oblique_synthesis: params.oblique_synthesis !== false,
          full_360: Boolean(params.full_360),
          auto_repair: params.auto_repair !== false,
          ternary_compress: params.ternary_compress !== false,
          ternary_ecc: Boolean(params.ternary_ecc),
        },
      };
      const res = await fetch("/api/v1/presets", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (res.ok) await syncCustomPresets();
    });
  }

  const sweepBtn = $("btn-run-sweep");
  if (sweepBtn) {
    sweepBtn.addEventListener("click", async () => {
      const src = window.ternaryStudio?.getSource ? window.ternaryStudio.getSource() : {};
      const file = src.file;
      if (!file) {
        window.alert("Select or drop an image file first to run a 3-point Edge Separation sweep.");
        return;
      }
      sweepBtn.disabled = true;
      sweepBtn.textContent = "Sweeping...";
      try {
        const base = window.ternaryStudio.gatherParams();
        const form = new FormData();
        form.append("file", file);
        form.append("base_request", JSON.stringify(base));
        form.append(
          "variants",
          JSON.stringify([
            { discontinuity_threshold: 0.04, quality: "fast" },
            { discontinuity_threshold: 0.08, quality: "fast" },
            { discontinuity_threshold: 0.14, quality: "fast" },
          ])
        );
        const res = await fetch("/api/v1/sweep", { method: "POST", body: form });
        if (res.ok && window.ternaryStudio?.refreshJobs) {
          const data = await res.json();
          await window.ternaryStudio.refreshJobs();
          if (Array.isArray(data.jobs) && data.jobs.length >= 2) {
            inspectorState.compareIds = [data.jobs[0].job_id, data.jobs[data.jobs.length - 1].job_id];
            renderJobsDiffPanel(data.jobs);
          }
        }
      } finally {
        sweepBtn.disabled = false;
        sweepBtn.textContent = "Edge Sweep (3×)";
      }
    });
  }

  syncCustomPresets();
}

window.ternaryInspector = {
  setThree(THREE) {
    inspectorState.THREE = THREE;
  },
  loadNormalMapUrl,
  buildOverlayFromRoot,
  toggleIntegrityOverlay,
  renderHealthBadge,
  renderExtendedTelemetry,
  toggleCompareJob,
  isJobCompared,
  renderJobsDiffPanel,
};

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", wireInspectorUI);
} else {
  wireInspectorUI();
}
