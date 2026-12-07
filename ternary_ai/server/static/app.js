// TernaryUnityAI v2 Studio — Frontend Controller + Three.js PBR Viewport

const state = {
  selectedFile: null,
  selectedSample: null,
  snipRegions: [],
  snipSmartSnap: true,
  quality: "balanced",
  scenePreset: "auto",
  currentJob: null,
  jobs: [],
  ws: null,
  three: {
    ready: false,
    scene: null,
    camera: null,
    renderer: null,
    controls: null,
    modelGroup: null,
    lights: [],
    autoRotate: true,
    wireframe: false,
    lightingMode: 0, // 0: Studio (Neutral), 1: Ternary Neon, 2: Daylight
    homeCameraPos: [0, 0, 2.35],
    homeFov: 58,
  },
};

const $ = (id) => document.getElementById(id);

// ── Three.js Lazy Loader with Graceful Offline Fallback ─────────────────────

async function initThreeViewport() {
  const container = $("three-container");
  try {
    const THREE = await import("three");
    const { OrbitControls } = await import("three/addons/controls/OrbitControls.js");
    const { GLTFLoader } = await import("three/addons/loaders/GLTFLoader.js");

    const width = container.clientWidth || 800;
    const height = container.clientHeight || 640;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(58, width / height, 0.05, 100);
    camera.position.set(0, 0, 2.35);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.NeutralToneMapping ?? THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    container.innerHTML = "";
    container.appendChild(renderer.domElement);
    window.ternaryInspector?.setThree(THREE);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.autoRotate = state.three.autoRotate;
    controls.autoRotateSpeed = 0.85;
    controls.target.set(0, 0, 0);

    // Subtle spatial reference grid
    const grid = new THREE.GridHelper(6, 24, 0x22d3ee, 0x1e293b);
    grid.position.y = -1.05;
    grid.material.opacity = 0.2;
    grid.material.transparent = true;
    scene.add(grid);

    // True-to-life neutral studio lighting (preserves natural photo albedo & skin tones)
    const ambient = new THREE.AmbientLight(0xffffff, 0.72);
    const hemi = new THREE.HemisphereLight(0xf8fafc, 0x94a3b8, 1.35);
    const key = new THREE.DirectionalLight(0xfffcf8, 0.92);
    key.position.set(2.2, 2.6, 4.2);
    const fill = new THREE.DirectionalLight(0xf1f5f9, 0.48);
    fill.position.set(-3.2, 1.2, 3.0);
    const rim = new THREE.DirectionalLight(0xffffff, 0.35);
    rim.position.set(0, 2.5, -3.8);
    scene.add(ambient, hemi, key, fill, rim);

    const modelGroup = new THREE.Group();
    scene.add(modelGroup);

    state.three = {
      ...state.three,
      ready: true,
      THREE,
      GLTFLoader,
      scene,
      camera,
      renderer,
      controls,
      modelGroup,
      lights: [hemi, key, fill, rim, ambient],
    };

    window.addEventListener("resize", () => {
      if (!container.clientWidth || !container.clientHeight) return;
      camera.aspect = container.clientWidth / container.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    });

    const animate = () => {
      requestAnimationFrame(animate);
      controls.autoRotate = state.three.autoRotate;
      controls.update();
      renderer.render(scene, camera);
    };
    animate();
  } catch (err) {
    console.warn("Three.js CDN unavailable, activating offline canvas fallback:", err);
    renderOfflineFallbackCanvas(container, null);
  }
}

function renderOfflineFallbackCanvas(container, albedoUrl) {
  container.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.style.cssText =
    "height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:12px;padding:24px;text-align:center;";
  if (albedoUrl) {
    const img = document.createElement("img");
    img.src = albedoUrl;
    img.style.cssText =
      "max-width:70%;max-height:420px;border-radius:12px;border:1px solid rgba(34,211,238,0.35);box-shadow:0 16px 40px rgba(0,0,0,0.6);";
    wrap.appendChild(img);
  }
  const note = document.createElement("div");
  note.style.cssText = "font-size:12px;color:#94a3b8;max-width:420px;";
  note.textContent =
    "Offline fallback preview active (Three.js CDN unreachable). Generated GLB/OBJ/PLY meshes are ready for download above.";
  wrap.appendChild(note);
  container.appendChild(wrap);
}

async function loadGLBIntoViewport(glbUrl, fallbackImgUrl, cameraMeta = null) {
  $("viewport-empty").style.display = "none";

  if (!state.three.ready) {
    renderOfflineFallbackCanvas($("three-container"), fallbackImgUrl);
    return;
  }

  const { THREE, GLTFLoader, modelGroup, camera, controls } = state.three;
  while (modelGroup.children.length > 0) {
    modelGroup.remove(modelGroup.children[0]);
  }

  const loader = new GLTFLoader();
  try {
    const gltf = await loader.loadAsync(glbUrl);
    const root = gltf.scene || gltf.scenes[0];

    // Check embedded pinhole camera metadata so front view aligns pixel-for-pixel with source photo
    let camZRaw = cameraMeta?.camera_z ?? null;
    let fovDeg = cameraMeta?.fov_deg ?? 55.0;
    root.traverse((obj) => {
      if (camZRaw == null && obj.userData && typeof obj.userData.camera_z === "number") {
        camZRaw = obj.userData.camera_z;
      }
      if (obj.userData && typeof obj.userData.fov_deg === "number") {
        fovDeg = obj.userData.fov_deg;
      }
      if (obj.isMesh && obj.material) {
        const maxAniso = state.three.renderer.capabilities.getMaxAnisotropy();
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => {
          m.wireframe = state.three.wireframe;
          // Respect GLB material doubleSided flag so 360° closed shells and single-sided
          // backgrounds cleanly back-face cull when orbiting behind the subject (90°–270°)!
          if (m.map) {
            m.map.anisotropy = maxAniso;
            m.map.needsUpdate = true;
          }
        });
      }
    });

    const box = new THREE.Box3().setFromObject(root);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const maxDim = Math.max(size.x, size.y, size.z, 0.001);
    const scale = 1.85 / maxDim;
    root.scale.setScalar(scale);

    // Keep optical-axis meshes centered around subject pivot (0, 0, 0) so original pinhole camera stays exact!
    if (typeof camZRaw === "number" && camZRaw > 0.05) {
      root.position.set(0, 0, 0);
      const camZScaled = camZRaw * scale;
      // Add subtle +6 deg FOV padding at the exact projection origin: zero parallax error + clean margin
      const viewFov = Math.min(75, Math.max(35, fovDeg + 6));
      camera.fov = viewFov;
      camera.updateProjectionMatrix();
      camera.position.set(0, 0, camZScaled);
      state.three.homeCameraPos = [0, 0, camZScaled];
      state.three.homeFov = viewFov;
    } else {
      root.position.sub(center.multiplyScalar(scale));
      camera.fov = 50;
      camera.updateProjectionMatrix();
      camera.position.set(0, 0.05, 2.35);
      state.three.homeCameraPos = [0, 0.05, 2.35];
      state.three.homeFov = 50;
    }

    modelGroup.add(root);
    window.ternaryInspector?.buildOverlayFromRoot(root);
    controls.target.set(0, 0, 0);
    controls.update();
  } catch (err) {
    console.error("Failed to load GLB:", err);
    showStatus(`Mesh built, but GLB preview failed: ${err.message}`, true);
  }
}

function applyWireframe(enabled) {
  state.three.wireframe = enabled;
  if (!state.three.ready) return;
  state.three.modelGroup.traverse((obj) => {
    if (obj.isMesh && obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      mats.forEach((m) => {
        m.wireframe = enabled;
      });
    }
  });
}

function cycleLighting() {
  if (!state.three.ready) return;
  state.three.lightingMode = (state.three.lightingMode + 1) % 3;
  const [hemi, key, fill, rim, ambient] = state.three.lights;
  const labels = ["Lighting: Studio", "Lighting: Atelier Rim", "Lighting: Daylight"];
  const lblEl = $("vp-lighting-label");
  if (lblEl) {
    lblEl.textContent = labels[state.three.lightingMode];
  } else {
    $("vp-lighting").textContent = labels[state.three.lightingMode];
  }

  if (state.three.lightingMode === 0) {
    // True-to-life neutral studio lighting
    if (ambient) ambient.intensity = 0.72;
    hemi.color.setHex(0xf8f6f2);
    hemi.groundColor.setHex(0x8a8478);
    hemi.intensity = 1.35;
    key.color.setHex(0xfffaf2);
    key.intensity = 0.94;
    fill.color.setHex(0xf3efe8);
    fill.intensity = 0.48;
    rim.color.setHex(0xfff5e4);
    rim.intensity = 0.36;
  } else if (state.three.lightingMode === 1) {
    // Dramatic Atelier Rim: warm optical brass key + studio sage counter-rim
    if (ambient) ambient.intensity = 0.24;
    hemi.color.setHex(0xefe6d5);
    hemi.groundColor.setHex(0x161614);
    hemi.intensity = 0.48;
    key.color.setHex(0xe8bc74);
    key.intensity = 2.15;
    fill.color.setHex(0x4ea87e);
    fill.intensity = 1.15;
    rim.color.setHex(0xf5d497);
    rim.intensity = 1.75;
  } else {
    if (ambient) ambient.intensity = 0.85;
    hemi.color.setHex(0xffffff);
    hemi.groundColor.setHex(0xc8c3b8);
    hemi.intensity = 1.45;
    key.color.setHex(0xfffbeb);
    key.intensity = 1.15;
    fill.color.setHex(0xf4f1ea);
    fill.intensity = 0.55;
    rim.color.setHex(0xfaf8f5);
    rim.intensity = 0.4;
  }
}

// ── Cluster Telemetry & WebSocket ───────────────────────────────────────────

function setStatusPill(pillEl, textEl, status, activeTask = null) {
  pillEl.classList.remove("pill-online", "pill-degraded", "pill-offline", "pill-muted", "pill-working");
  if (activeTask) {
    pillEl.classList.add("pill-working");
    textEl.textContent = activeTask;
    return;
  }
  if (status === "online") pillEl.classList.add("pill-online");
  else if (status === "degraded") pillEl.classList.add("pill-degraded");
  else pillEl.classList.add("pill-offline");
  textEl.textContent = status;
}

function renderClusterSnapshot(cluster) {
  if (!cluster || !Array.isArray(cluster.nodes)) return;

  const primary = cluster.nodes.find((n) => n.role === "primary") || cluster.nodes[0];
  const edge = cluster.nodes.find((n) => n.role === "edge");

  if (primary) {
    const m = primary.metrics || {};
    $("primary-name").textContent = primary.node_id;
    $("primary-hw").textContent = primary.hardware_label || m.gpu_name || "Primary Workstation";
    setStatusPill($("primary-status-pill"), $("primary-status-text"), primary.status, primary.active_task);
    const pCard = $("card-primary");
    if (pCard) pCard.classList.toggle("node-working", Boolean(primary.active_task));
    const pJobs = $("primary-jobs-badge");
    if (pJobs) {
      const jc = primary.jobs_completed || 0;
      const avg = primary.avg_inference_ms != null ? ` · ${Math.round(primary.avg_inference_ms)} ms` : "";
      pJobs.textContent = `${jc} job${jc === 1 ? "" : "s"}${avg}`;
    }

    const vramUsed = m.gpu_vram_used_mb || 0;
    const vramTotal = m.gpu_vram_total_mb || 0;
    const vramFree = Math.max(0, vramTotal - vramUsed);
    const vramPct = vramTotal > 0 ? Math.min(100, (vramUsed / vramTotal) * 100) : 0;
    const vramFull = vramTotal > 0
      ? `${(vramUsed / 1024).toFixed(1)} / ${(vramTotal / 1024).toFixed(1)} GB (${(vramFree / 1024).toFixed(1)} GB free)`
      : "No CUDA GPU";
    $("primary-vram-val").textContent = vramTotal > 0
      ? `${(vramUsed / 1024).toFixed(1)}/${(vramTotal / 1024).toFixed(0)}G · ${(vramFree / 1024).toFixed(1)}G free`
      : "No CUDA GPU";
    $("primary-vram-val").title = vramFull;
    const vramBar = $("primary-vram-bar");
    vramBar.style.width = `${vramPct.toFixed(0)}%`;
    vramBar.classList.remove("fill-emerald", "fill-violet", "fill-amber", "fill-rose");
    if (vramPct >= 92) vramBar.classList.add("fill-rose");
    else if (vramPct >= 85) vramBar.classList.add("fill-amber");
    else if (vramPct >= 70) vramBar.classList.add("fill-violet");
    else vramBar.classList.add("fill-emerald");

    const gpuUtil = m.gpu_utilization_percent;
    const gpuTemp = m.gpu_temperature_c;
    $("primary-gpu-val").textContent =
      gpuUtil != null
        ? `${gpuUtil.toFixed(0)}%${gpuTemp != null ? ` · ${gpuTemp.toFixed(0)}°C` : ""}`
        : m.gpu_available
          ? "CUDA Ready"
          : "CPU Mode";
    $("primary-gpu-bar").style.width = `${Math.min(100, gpuUtil || (m.gpu_available ? 12 : 0))}%`;

    const cpuPct = m.cpu_percent || 0;
    const ramUsed = m.ram_used_gb || 0;
    const ramTotal = m.ram_total_gb || 0;
    $("primary-cpu-val").textContent =
      ramTotal > 0
        ? `${cpuPct.toFixed(0)}% · ${ramUsed.toFixed(1)}/${ramTotal.toFixed(0)} GB`
        : `${cpuPct.toFixed(0)}%`;
    $("primary-cpu-bar").style.width = `${Math.min(100, cpuPct)}%`;
  }

  if (edge) {
    const m = edge.metrics || {};
    $("edge-name").textContent = edge.node_id;
    $("edge-hw").textContent = edge.hardware_label || "Beelink SER9 Edge NPU";
    setStatusPill($("edge-status-pill"), $("edge-status-text"), edge.status, edge.active_task);
    const eCard = $("card-edge");
    if (eCard) eCard.classList.toggle("node-working", Boolean(edge.active_task));
    const linkEl = $("mesh-link");
    if (linkEl) linkEl.classList.toggle("mesh-active", Boolean(edge.active_task));
    const eJobs = $("edge-jobs-badge");
    if (eJobs) {
      const jc = edge.jobs_completed || 0;
      const avg = edge.avg_inference_ms != null ? ` · ${Math.round(edge.avg_inference_ms)} ms` : "";
      eJobs.textContent = `${jc} offloaded${avg}`;
      eJobs.classList.toggle("has-work", jc > 0);
    }

    const cbBadge = $("edge-cb-badge");
    cbBadge.classList.remove("cb-healthy", "cb-open", "cb-half");
    if (edge.circuit_state === "OPEN") cbBadge.classList.add("cb-open");
    else if (edge.circuit_state === "HALF_OPEN") cbBadge.classList.add("cb-half");
    else cbBadge.classList.add("cb-healthy");
    cbBadge.textContent = `CIRCUIT: ${edge.circuit_state}`;

    $("edge-rtt-badge").textContent =
      edge.rtt_ms != null ? `RTT: ${edge.rtt_ms.toFixed(1)} ms` : "RTT: offline";
    $("edge-endpoint-text").textContent =
      edge.active_endpoint || (edge.endpoints && edge.endpoints[0]) || "microdesktop:8091";

    const prov = m.active_onnx_provider
      ? m.active_onnx_provider.replace("ExecutionProvider", "")
      : edge.status === "online"
        ? "ONNX"
        : "Offline";
    const provLabel = m.npu_profile ? `${prov} · ${m.npu_profile}` : prov;
    $("edge-provider-val").textContent = provLabel;
    $("edge-provider-bar").style.width = edge.status === "online" ? "100%" : "0%";

    const eCpu = m.cpu_percent || 0;
    $("edge-cpu-val").textContent = edge.status === "online" ? `${eCpu.toFixed(0)}%` : "—";
    $("edge-cpu-bar").style.width = edge.status === "online" ? `${Math.min(100, eCpu)}%` : "0%";

    const eRamU = m.ram_used_gb || 0;
    const eRamT = m.ram_total_gb || 0;
    const eRamPct = eRamT > 0 ? Math.min(100, (eRamU / eRamT) * 100) : 0;
    const eRamText = edge.status === "online" && eRamT > 0
      ? `${eRamU.toFixed(1)} / ${eRamT.toFixed(0)} GB`
      : "—";
    $("edge-ram-val").textContent = eRamText;
    $("edge-ram-val").title = eRamText;
    $("edge-ram-bar").style.width = edge.status === "online" ? `${eRamPct.toFixed(0)}%` : "0%";
  }
}

function connectTelemetryWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/telemetry`);
  state.ws = ws;

  ws.onopen = () => {
    setStatusPill($("ws-pill"), $("ws-pill-text"), "online");
    $("ws-pill-text").textContent = "WS Live";
  };

  ws.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.event === "cluster_snapshot" && msg.cluster) {
        renderClusterSnapshot(msg.cluster);
      } else if (msg.event === "job_stage" && msg.payload) {
        window.ternaryProgress?.onStage(msg.payload);
      } else if (msg.event === "job_completed" && msg.payload) {
        window.ternaryProgress?.finish();
        refreshJobsList();
      } else if (msg.event === "job_failed") {
        window.ternaryProgress?.stop();
      }
    } catch {
      // ignore malformed frames
    }
  };

  ws.onclose = () => {
    setStatusPill($("ws-pill"), $("ws-pill-text"), "degraded");
    $("ws-pill-text").textContent = "Reconnecting";
    setTimeout(connectTelemetryWS, 3000);
  };
}

// ── Samples & Jobs ──────────────────────────────────────────────────────────

async function loadSamples() {
  try {
    const res = await fetch("/api/v1/samples");
    const data = await res.json();
    const grid = $("sample-grid");
    grid.innerHTML = "";
    (data.samples || []).forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-card";
      btn.title = `${s.title} — ${s.subtitle}`;
      btn.innerHTML = `
        <img src="${s.preview_url}" alt="${s.title}" loading="lazy" />
        <div class="sample-card-title">${s.title}</div>
      `;
      btn.addEventListener("click", () => runSampleReconstruction(s));
      grid.appendChild(btn);
    });
  } catch (err) {
    $("sample-grid").innerHTML = `<div class="sample-skeleton">Samples unavailable</div>`;
  }
}

async function refreshJobsList() {
  try {
    const res = await fetch("/api/v1/jobs");
    const data = await res.json();
    state.jobs = data.jobs || [];
    $("jobs-count").textContent = `${state.jobs.length} job${state.jobs.length === 1 ? "" : "s"}`;

    const list = $("jobs-list");
    if (!state.jobs.length) {
      list.innerHTML = `<div class="empty-note">Run a sample or drop an image to generate your first 3D mesh.</div>`;
      return;
    }

    list.innerHTML = "";
    state.jobs.slice(0, 12).forEach((job) => {
      const div = document.createElement("div");
      div.className = `job-item${state.currentJob && state.currentJob.job_id === job.job_id ? " active" : ""}`;
      const cmpActive = window.ternaryInspector?.isJobCompared?.(job.job_id);
      div.innerHTML = `
        <div>
          <div class="job-item-title">${job.source_name}</div>
          <div class="job-item-meta">${job.quality} &bull; ${job.execution_mode} &bull; ${(job.nodes_used || []).join(" + ")}</div>
        </div>
        <div class="job-item-actions">
          <button type="button" class="job-cmp-btn${cmpActive ? " active" : ""}" data-cmp-id="${job.job_id}" title="Compare 2 jobs side by side">Diff</button>
          <div class="job-item-ms">${Math.round(job.total_ms || 0)} ms</div>
        </div>
      `;
      div.querySelector(".job-cmp-btn").addEventListener("click", (ev) => {
        ev.stopPropagation();
        window.ternaryInspector?.toggleCompareJob(job.job_id, state.jobs);
        refreshJobsList();
      });
      div.addEventListener("click", () => displayJobResult(job));
      list.appendChild(div);
    });
    window.ternaryInspector?.renderJobsDiffPanel(state.jobs);
  } catch {
    // ignore transient errors
  }
}

// ── Reconstruction Execution ────────────────────────────────────────────────

function gatherParams() {
  return {
    quality: state.quality,
    scene_preset: state.scenePreset || "auto",
    routing_policy: $("routing-select").value,
    depth_scale: parseFloat($("depth-scale").value),
    discontinuity_threshold: parseFloat($("disc-threshold").value),
    isolate_foreground: $("toggle-foreground").checked,
    fast_portrait: $("toggle-fast-portrait") ? $("toggle-fast-portrait").checked : false,
    oblique_synthesis: $("toggle-oblique") ? $("toggle-oblique").checked : true,
    full_360: $("toggle-full360") ? $("toggle-full360").checked : false,
    auto_repair: $("toggle-auto-repair") ? $("toggle-auto-repair").checked : true,
    snip_regions: state.snipRegions || [],
    snip_smart_snap: state.snipSmartSnap !== false,
    ternary_compress: $("toggle-ternary").checked,
    ternary_ecc: $("toggle-ecc").checked,
    // Interactive Studio renders GLB eagerly (~400ms) and generates OBJ/PLY on-demand when clicked
    export_formats: ["glb"],
  };
}

function setBusy(busy, label = "Generate 3D PBR Mesh") {
  $("btn-reconstruct").disabled = busy;
  $("btn-reconstruct-spinner").style.display = busy ? "inline-block" : "none";
  $("btn-reconstruct-label").textContent = busy ? "Reconstructing 3D Scene..." : label;
  if (busy) {
    window.ternaryProgress?.start(state.scenePreset, state.quality);
  } else {
    window.ternaryProgress?.stop();
  }
}

function showStatus(msg, isError = false) {
  const el = $("status-banner");
  el.textContent = msg;
  el.className = `status-banner ${isError ? "err" : "ok"}`;
  el.style.display = "block";
}

async function runSampleReconstruction(sample, preserveSnips = false) {
  const sameSample = state.selectedSample && state.selectedSample.name === sample.name;
  state.selectedSample = sample;
  state.selectedFile = null;
  if (!preserveSnips && !sameSample) {
    state.snipRegions = [];
    window.dispatchEvent(new CustomEvent("ternary:source-changed"));
  }
  const preview = $("input-preview");
  const previewWrap = $("input-preview-wrap");
  preview.src = sample.preview_url;
  preview.style.display = "block";
  if (previewWrap) previewWrap.style.display = "inline-block";
  $("drop-placeholder").style.display = "none";
  window.dispatchEvent(new CustomEvent("ternary:preview-ready", { detail: { src: sample.preview_url } }));

  setBusy(true);
  const snipNote = state.snipRegions.length ? ` (${state.snipRegions.length} snipped item${state.snipRegions.length === 1 ? "" : "s"})` : "";
  showStatus(`Running distributed reconstruction on ${sample.title}${snipNote}...`, false);
  try {
    const res = await fetch(`/api/v1/samples/${encodeURIComponent(sample.name)}/reconstruct`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(gatherParams()),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    displayJobResult(data);
    await refreshJobsList();
  } catch (err) {
    showStatus(`Reconstruction error: ${err.message}`, true);
  } finally {
    setBusy(false);
  }
}

async function runUploadReconstruction() {
  if (!state.selectedFile) {
    if (state.selectedSample) {
      return runSampleReconstruction(state.selectedSample, true);
    }
    showStatus("Select or drop an image, or click one of the built-in sample scenes.", true);
    return;
  }

  setBusy(true);
  const snipNote = state.snipRegions.length ? ` with ${state.snipRegions.length} snipped region${state.snipRegions.length === 1 ? "" : "s"}` : "";
  showStatus(`Uploading ${state.selectedFile.name}${snipNote} to distributed scheduler...`, false);
  try {
    const params = gatherParams();
    const form = new FormData();
    form.append("file", state.selectedFile);
    Object.entries(params).forEach(([k, v]) => {
      if (k === "snip_regions") {
        if (Array.isArray(v) && v.length > 0) {
          form.append("snip_regions", JSON.stringify(v));
        }
      } else if (k === "export_formats" && Array.isArray(v)) {
        form.append("export_formats", v.join(","));
      } else {
        form.append(k, String(v));
      }
    });

    const res = await fetch("/api/v1/reconstruct", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    displayJobResult(data);
    await refreshJobsList();
  } catch (err) {
    showStatus(`Reconstruction error: ${err.message}`, true);
  } finally {
    setBusy(false);
  }
}

function setInspectImage(imgId, phId, url) {
  const img = $(imgId);
  const ph = $(phId);
  if (url) {
    img.src = url;
    img.classList.add("loaded");
    ph.style.display = "none";
  } else {
    img.removeAttribute("src");
    img.classList.remove("loaded");
    ph.style.display = "grid";
  }
}

function setDownloadLink(elId, url, filename) {
  const el = $(elId);
  if (url) {
    el.href = url;
    el.setAttribute("download", filename || "");
    el.classList.remove("disabled");
  } else {
    el.href = "#";
    el.classList.add("disabled");
  }
}

function displayJobResult(job) {
  state.currentJob = job;
  const urls = job.urls || {};
  const files = job.files || {};

  const sceneTag = job.detected_scene ? ` • ${job.detected_scene}` : "";
  $("hud-job-badge").textContent = `${job.source_name} • ${job.execution_mode}${sceneTag} (${Math.round(job.total_ms)} ms)`;
  $("hud-mesh-stats").textContent =
    `Vertices: ${(job.vertex_count || 0).toLocaleString()} • Faces: ${(job.face_count || 0).toLocaleString()} • Culled: ${(job.culled_faces || 0).toLocaleString()}`;

  setDownloadLink("dl-glb", urls.glb, files.glb || `${job.job_id}.glb`);
  setDownloadLink("dl-obj", urls.obj, files.obj || `${job.job_id}.obj`);
  setDownloadLink("dl-ply", urls.ply, files.ply || `${job.job_id}.ply`);

  setInspectImage("img-albedo", "ph-albedo", urls.albedo);
  setInspectImage("img-depth", "ph-depth", urls.depth_colormap);
  setInspectImage("img-normal", "ph-normal", urls.normal_map);
  setInspectImage("img-ternary", "ph-ternary", urls.ternary_mask);
  window.ternaryInspector?.loadNormalMapUrl(urls.normal_map);
  window.ternaryInspector?.renderHealthBadge(job);

  if (urls.glb) {
    loadGLBIntoViewport(urls.glb, urls.albedo || urls.depth_colormap, {
      camera_z: job.camera_z,
      fov_deg: job.fov_deg,
    });
  }

  // Render Pipeline Telemetry
  const failoverText = job.failover_triggered
    ? ` • FAILOVER: ${job.failover_reason}`
    : "";
  const routeText = job.routing_reason ? ` — ${job.routing_reason}` : "";
  $("tele-summary").innerHTML = `
    <div>Job <strong>${job.job_id}</strong> completed in <strong>${job.total_ms.toFixed(1)} ms</strong> across [${(job.nodes_used || []).join(", ")}] via <code>${job.execution_mode}</code>${failoverText}</div>
    ${routeText ? `<div class="router-reason-pill">${job.detected_scene || "auto"} &rarr; ${job.depth_model || job.selected_engine || "auto"}${routeText}</div>` : ""}
  `;

  const stagesEl = $("tele-stages");
  stagesEl.innerHTML = "";
  const totalMs = Math.max(job.total_ms || 1, 1);
  (job.stages || []).forEach((st) => {
    const pct = Math.max(4, Math.min(100, (st.duration_ms / totalMs) * 100));
    const isEdge = st.node_id !== "cyberpowerpc";
    const row = document.createElement("div");
    row.className = "stage-row";
    row.innerHTML = `
      <div class="stage-row-top">
        <span>
          <strong>${st.stage}</strong>
          <span class="stage-node-pill ${isEdge ? "stage-node-edge" : "stage-node-primary"}">${st.node_id}</span>
          <small style="color:#94a3b8;margin-left:6px;">${st.backend}${st.detail ? ` (${st.detail})` : ""}</small>
        </span>
        <span style="font-weight:700;color:#22d3ee;">${st.duration_ms.toFixed(1)} ms</span>
      </div>
      <div class="meter-track">
        <div class="meter-fill ${isEdge ? "fill-cyan" : "fill-violet"}" style="width:${pct.toFixed(1)}%"></div>
      </div>
    `;
    stagesEl.appendChild(row);
  });
  window.ternaryInspector?.renderExtendedTelemetry(job);

  // Render Ternary Codec Stats
  const codecEl = $("codec-stats");
  const tc = job.ternary_codec;
  if (tc) {
    codecEl.innerHTML = `
      <div class="kv-box"><div class="kv-label">Compression Ratio</div><div class="kv-val">${tc.compression_ratio.toFixed(2)}x</div></div>
      <div class="kv-box"><div class="kv-label">Reconstruction PSNR</div><div class="kv-val">${tc.psnr_db.toFixed(2)} dB</div></div>
      <div class="kv-box"><div class="kv-label">Original -> Packed</div><div class="kv-val">${(tc.orig_bytes / 1024).toFixed(1)} KB &rarr; ${(tc.packed_bytes / 1024).toFixed(1)} KB</div></div>
      <div class="kv-box"><div class="kv-label">ECC / Edge Transport</div><div class="kv-val">${tc.ecc_enabled ? "SECDED ON" : "OFF"} / ${tc.transport_used ? "5-Trit Wire" : "Local"}</div></div>
    `;
  } else {
    codecEl.innerHTML = `<div class="empty-note">Ternary codec was disabled for this job.</div>`;
  }

  const failoverMsg = job.failover_triggered ? " (auto-failover active)" : "";
  showStatus(
    `Built ${job.face_count.toLocaleString()} faces in ${Math.round(job.total_ms)} ms on ${(job.nodes_used || []).join(" + ")}${failoverMsg}`,
    false
  );
}

// ── Live Ternary Benchmark & Node Probe ─────────────────────────────────────

async function runTernaryBenchmark() {
  // Switch to telemetry tab so user sees result immediately
  activateTab("telemetry");
  const box = $("benchmark-output");
  box.textContent = "Running TernaryCore ALU + 30-opcode VM + SECDED ECC + 5-trit/byte Codec benchmark...";
  try {
    const res = await fetch("/api/v1/ternary/benchmark");
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    box.textContent = JSON.stringify(data.benchmark, null, 2);
  } catch (err) {
    box.textContent = `Benchmark error: ${err.message}`;
  }
}

async function probeNodesNow() {
  const btn = $("btn-probe");
  btn.disabled = true;
  try {
    const res = await fetch("/api/v1/nodes/probe", { method: "POST" });
    const snap = await res.json();
    renderClusterSnapshot(snap);
  } finally {
    btn.disabled = false;
  }
}

// ── UI Event Wiring ─────────────────────────────────────────────────────────

function activateTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-pane").forEach((p) => {
    p.classList.toggle("active", p.id === `pane-${tabName}`);
  });
}

function wireUI() {
  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });

  // Scene Mode segmented control (Smart AI Router)
  document.querySelectorAll("#scene-segment .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#scene-segment .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.scenePreset = btn.dataset.value;
      window.dispatchEvent(new CustomEvent("ternary:segment-changed", { detail: { id: "scene-segment" } }));
    });
  });

  // Quality segmented control
  document.querySelectorAll("#quality-segment .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#quality-segment .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.quality = btn.dataset.value;
      window.dispatchEvent(new CustomEvent("ternary:segment-changed", { detail: { id: "quality-segment" } }));
    });
  });

  // Sliders
  $("depth-scale").addEventListener("input", (e) => {
    $("depth-scale-val").textContent = parseFloat(e.target.value).toFixed(2);
  });
  $("disc-threshold").addEventListener("input", (e) => {
    $("disc-threshold-val").textContent = parseFloat(e.target.value).toFixed(3);
  });

  // File Drop Zone
  const dropZone = $("drop-zone");
  const fileInput = $("file-input");

  const handleFile = (file) => {
    if (!file) return;
    state.selectedFile = file;
    state.selectedSample = null;
    state.snipRegions = [];
    window.dispatchEvent(new CustomEvent("ternary:source-changed"));
    const reader = new FileReader();
    reader.onload = (ev) => {
      const preview = $("input-preview");
      const previewWrap = $("input-preview-wrap");
      preview.src = ev.target.result;
      preview.style.display = "block";
      if (previewWrap) previewWrap.style.display = "inline-block";
      $("drop-placeholder").style.display = "none";
      window.dispatchEvent(new CustomEvent("ternary:preview-ready", { detail: { src: ev.target.result } }));
    };
    reader.readAsDataURL(file);
  };

  dropZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    handleFile(e.dataTransfer.files[0]);
  });

  // Primary Actions
  $("btn-reconstruct").addEventListener("click", runUploadReconstruction);
  $("btn-probe").addEventListener("click", probeNodesNow);
  $("btn-benchmark-top").addEventListener("click", runTernaryBenchmark);
  $("btn-benchmark-panel").addEventListener("click", runTernaryBenchmark);

  // Viewport Controls
  $("vp-rotate").addEventListener("click", (e) => {
    state.three.autoRotate = !state.three.autoRotate;
    e.currentTarget.classList.toggle("active", state.three.autoRotate);
  });
  $("vp-wireframe").addEventListener("click", (e) => {
    const next = !state.three.wireframe;
    applyWireframe(next);
    e.currentTarget.classList.toggle("active", next);
  });
  $("vp-lighting").addEventListener("click", cycleLighting);
  $("vp-reset").addEventListener("click", () => {
    if (!state.three.ready) return;
    const [hx, hy, hz] = state.three.homeCameraPos || [0, 0, 2.35];
    state.three.camera.fov = state.three.homeFov || 58;
    state.three.camera.updateProjectionMatrix();
    state.three.camera.position.set(hx, hy, hz);
    state.three.controls.target.set(0, 0, 0);
    state.three.controls.update();
  });
}

// ── Snipping Tool Bridge ────────────────────────────────────────────────────

window.ternaryStudio = {
  gatherParams,
  refreshJobs: refreshJobsList,
  getSource() {
    const preview = $("input-preview");
    return {
      file: state.selectedFile,
      sample: state.selectedSample,
      previewSrc: preview && preview.getAttribute("src") ? preview.src : null,
      snipRegions: state.snipRegions,
      snipSmartSnap: state.snipSmartSnap,
    };
  },
  setSnips(regions, smartSnap = true) {
    state.snipRegions = Array.isArray(regions) ? regions : [];
    state.snipSmartSnap = smartSnap !== false;
  },
  applyAndReconstruct(regions, smartSnap = true, autoIsolate = true) {
    state.snipRegions = Array.isArray(regions) ? regions : [];
    state.snipSmartSnap = smartSnap !== false;
    if (autoIsolate && state.snipRegions.length > 0) {
      const fgToggle = $("toggle-foreground");
      if (fgToggle && !fgToggle.checked) {
        fgToggle.checked = true;
        fgToggle.dispatchEvent(new Event("change", { bubbles: true }));
      }
    }
    return runUploadReconstruction();
  },
};

// ── Boot ────────────────────────────────────────────────────────────────────

async function boot() {
  wireUI();
  await initThreeViewport();
  try {
    const res = await fetch("/api/v1/nodes");
    if (res.ok) renderClusterSnapshot(await res.json());
  } catch {
    // WS will populate once connected
  }
  await Promise.all([loadSamples(), refreshJobsList()]);
  connectTelemetryWS();
}

boot();
