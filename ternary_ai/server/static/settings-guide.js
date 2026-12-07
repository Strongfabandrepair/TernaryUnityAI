// TernaryUnityAI v2 Studio — Plain-English Settings Guide, ? Help Popovers & Use-Case Presets
// Dedicated UI module; synchronizes with app.js exclusively via standard DOM events.

const $ = (id) => document.getElementById(id);

// ── One-Click Use-Case Presets ──────────────────────────────────────────────
// Keep synchronized with backend/mesh-engineer tuned defaults.

export const USE_CASE_PRESETS = {
  portrait: {
    id: "portrait",
    name: "Natural Portrait",
    badge: "Portrait",
    shortSummary: "Best for faces, headshots, and people — true-to-life 3D volume with seamless background.",
    statusHint: "Portrait mode: Apple Depth Pro + Beelink BiRefNet hair matting, calibrated 1.0× relief.",
    values: {
      scenePreset: "portrait",
      quality: "high",
      routing: "auto",
      depthScale: 1.0,
      discThreshold: 0.08,
      foreground: false,
      fastPortrait: false,
      obliqueSynthesis: true,
      full360: false,
      ternary: true,
      ecc: false,
    },
  },
  scene: {
    id: "scene",
    name: "Room / Landscape",
    badge: "Landscape",
    shortSummary: "Best for full rooms, architecture, and outdoor views — uses Microsoft MoGe-2 metric 3D + surface normals.",
    statusHint: "Room / Landscape mode: Microsoft MoGe-2 metric 3D + native normals + exact camera FOV.",
    values: {
      scenePreset: "landscape",
      quality: "high",
      routing: "auto",
      depthScale: 1.25,
      discThreshold: 0.14,
      foreground: false,
      fastPortrait: false,
      obliqueSynthesis: true,
      full360: false,
      ternary: true,
      ecc: false,
    },
  },
  prop: {
    id: "prop",
    name: "Isolated 3D Prop",
    badge: "360° Prop",
    shortSummary: "Best for products, sculptures, or snipped items — runs Hunyuan3D-2mini Turbo true watertight 360° mesh.",
    statusHint: "Isolated 360° Prop mode: BiRefNet cutout on microdesktop + Hunyuan3D-2mini Turbo 360° mesh on RTX 5070.",
    values: {
      scenePreset: "object_360",
      quality: "high",
      routing: "auto",
      depthScale: 1.05,
      discThreshold: 0.06,
      foreground: true,
      fastPortrait: false,
      obliqueSynthesis: true,
      full360: true,
      ternary: true,
      ecc: false,
    },
  },
  draft: {
    id: "draft",
    name: "Quick Draft",
    badge: "Fast Draft",
    shortSummary: "Best for rapid testing, camera framing, and instant previews (~0.5–1\u00a0s) offloaded to Beelink SER9.",
    statusHint: "Quick Draft mode: 100% offloaded to microdesktop DirectML so cyberpowerpc stays free.",
    values: {
      scenePreset: "auto",
      quality: "fast",
      routing: "auto",
      depthScale: 1.0,
      discThreshold: 0.10,
      foreground: false,
      fastPortrait: false,
      obliqueSynthesis: true,
      full360: false,
      ternary: true,
      ecc: false,
    },
  },
};

// ── Plain-English Help Content (Single Source of Truth) ─────────────────────

export const HELP_ENTRIES = {
  presets: {
    section: "workflow",
    tag: "Quick Start",
    title: "Quick Use-Case Presets",
    summary:
      "Not sure where to start? Pick the button that best matches your photo and Studio will automatically set Quality, Depth, Edge Separation, and Background Cutout for you.",
    cases: [
      "<strong>Natural Portrait:</strong> Selfies, headshots, and people — keeps faces realistic with smooth, hole-free geometry.",
      "<strong>Room / Landscape:</strong> Offices, interiors, streets, and mountains where you want the whole environment in 3D.",
      "<strong>Isolated 3D Prop:</strong> Products, statues, or VR objects where you want the background cut away completely.",
      "<strong>Quick Draft:</strong> Rapid rough previews when testing lots of photos quickly.",
    ],
    tip: "You can always tweak any individual slider after clicking a preset — the badge simply switches to Custom.",
  },
  scene_preset: {
    section: "mesh",
    tag: "Smart Router",
    title: "Scene Mode (Task-Aware SOTA Model Router)",
    summary:
      "Automatically matches each photo to the strongest AI engine across your RTX 5070 desktop and Beelink SER9 edge node — or lets you lock a specific specialty engine manually.",
    cases: [
      "<strong>Auto (Recommended):</strong> Analyzes framing, portrait skin cues, horizon/architecture lines, and 360° cutout flags to pick the best model automatically.",
      "<strong>Portrait (Apple Depth Pro):</strong> 1536×1536 metric depth + auto lens FOV + razor-sharp hair/glasses edges paired with parallel Beelink SER9 BiRefNet matting.",
      "<strong>Landscape (Microsoft MoGe-2):</strong> Predicts metric 3D point maps, direct neural surface normals, and exact camera intrinsics for rooms, streets, and outdoors.",
      "<strong>360° Prop (Hunyuan3D-2mini Turbo):</strong> Uses Beelink SER9 BiRefNet (or your Snipping Tool mask) to isolate the item, then synthesizes a true watertight 360° 3D mesh with full back-side geometry.",
    ],
    tip: "Leave on Auto with Balanced quality to offload everyday work to microdesktop, or switch to High/Ultra (or pick Landscape / 360° Prop) to unleash MoGe-2, Depth Pro, and Hunyuan3D-2mini.",
  },
  quality: {
    section: "mesh",
    tag: "Detail & Speed",
    title: "Quality Tier (Fast / Balanced / High)",
    summary:
      "Controls how smart the AI depth model is and how finely detailed the 3D triangle mesh is built. Higher tiers capture finer facial curves and textures, taking slightly longer.",
    cases: [
      "<strong>Fast (256-grid, ~0.5–1\u00a0s):</strong> 100% offloaded to your Beelink SER9 edge node when online so your desktop stays completely free.",
      "<strong>Balanced (384-grid, ~1\u00a0s):</strong> Multitask sweet spot — offloads AI depth &amp; BiRefNet matting to Beelink SER9 while keeping silky 384-grid CUDA geometry.",
      "<strong>High (512-grid, ~1.5–3\u00a0s):</strong> Depth-Anything-V2-Large on your RTX 5070 in parallel with BiRefNet matting on Beelink SER9.",
      "<strong>Ultra — Depth Pro (512-grid, SOTA):</strong> Runs Apple Depth Pro (metric depth + auto camera FOV + razor-sharp hair &amp; thin-object boundaries) on RTX 5070 alongside parallel Beelink SER9 matting.",
    ],
    tip: "Start with Balanced or Fast to verify framing, then click High when you are ready to export your final .GLB.",
  },
  routing: {
    section: "cluster",
    tag: "Hardware Cluster",
    title: "Distributed Routing Policy",
    summary:
      "Chooses how AI work is shared between your main RTX 5070 desktop (cyberpowerpc) and your quiet Beelink SER9 mini-PC (microdesktop) over LAN or Tailscale.",
    cases: [
      "<strong>Auto (Recommended):</strong> Smart traffic director — runs heavy High/Balanced AI on your RTX 5070 while offloading lightweight tasks or parallel background cutouts to the Beelink SER9 NPU. Instantly falls back to your desktop if the mini-PC is offline.",
      "<strong>Prefer Edge:</strong> Sends AI depth work to your low-power Beelink SER9 first, keeping your RTX 5070 free for Unity, Blender, or gaming (still auto-recovers on desktop if unreachable).",
      "<strong>Local GPU Only:</strong> Runs everything directly on your cyberpowerpc RTX 5070 with zero network hops — great for single-PC use or lowest possible latency.",
      "<strong>Local CPU Only:</strong> Runs strictly on the desktop CPU — useful for troubleshooting or when GPU memory is completely occupied by another app.",
    ],
    tip: "Watch the top cluster bar: green HEALTHY means both machines are cooperating seamlessly.",
  },
  depth_scale: {
    section: "mesh",
    tag: "3D Depth Pop",
    title: "Depth Relief Scale",
    summary:
      "Controls how strongly the 3D scene pops forward toward you versus staying gently contoured — like adjusting how deep a carved 3D sculpture is.",
    cases: [
      "<strong>0.30 – 0.80 (Subtle Relief):</strong> Gentle bas-relief effect for minimal parallax or subtle depth cards.",
      "<strong>0.85 – 1.35 (Natural / Calibrated 1.0):</strong> True-to-life proportions for portraits, faces, rooms, and products without stretching.",
      "<strong>1.40 – 3.50 (Dramatic Pop):</strong> Exaggerated depth for grand landscapes, sci-fi archways, and bold artistic 3D posters.",
    ],
    tip: "1.00 is the calibrated sweet spot for lifelike portraits and rooms — nudge lower if a close-up feels deep, or higher for dramatic scenes.",
  },
  discontinuity: {
    section: "mesh",
    tag: "Holes vs Edges",
    title: "Edge Separation (Discontinuity Culling)",
    summary:
      "Decides whether the 3D mesh stays one smooth, unbroken surface or slices apart sharp depth cliffs between a close subject and a distant background.",
    cases: [
      "<strong>Higher values (0.16 – 0.25) — Smooth &amp; Solid:</strong> Keeps the mesh fused together with zero holes or tears. Best for portraits, faces, hair, clothing, and indoor rooms.",
      "<strong>Medium values (0.09 – 0.15) — Balanced:</strong> Gently trims only the sharpest background cliffs while keeping subjects intact.",
      "<strong>Lower values (0.01 – 0.08) — Crisp Separation:</strong> Aggressively cuts edges between a foreground object and a far-away sky or background so stretched 'rubber-sheet' triangles disappear.",
    ],
    tip: "Seeing tiny holes or jagged rips around a face, beard, or jacket? Slide Edge Separation higher (right)!",
  },
  foreground: {
    section: "mesh",
    tag: "Background Cutout",
    title: "Foreground Isolation",
    summary:
      "Runs AI background segmentation to delete everything behind the main subject, turning your photo into a standalone floating 3D object.",
    cases: [
      "<strong>Turn ON:</strong> Product turntables, floating 3D props, VR/Quest 3 collectibles, avatars, or stickers you want to drop into an existing Unity scene.",
      "<strong>Keep OFF:</strong> Portraits with real studio scenery, indoor rooms, and outdoor landscapes where you want the full background preserved.",
    ],
    tip: "When your Beelink SER9 edge node is online in Auto mode, background removal runs in parallel so it adds almost zero wait time!",
  },
  snip_tool: {
    section: "workflow",
    tag: "Item Snip",
    title: "Snip Items to Isolate (Box / Lasso / Brush)",
    summary:
      "Lets you draw boxes, freeform lassos, or brush strokes directly on your photo to pick the exact person or item(s) you want isolated from the background—or cut out unwanted clutter like a chair or background pole.",
    cases: [
      "<strong>+ Keep Item (Box / Lasso / Brush):</strong> Select one or more specific items—even background objects that automatic cutout skips.",
      "<strong>&minus; Cut Out:</strong> Erase unwanted neighboring objects (such as a lawn chair behind an elbow or a second person) so they stay out of your 3D cutout.",
      "<strong>Smart AI Snap ON (Recommended):</strong> Automatically snaps your rough box or lasso tightly onto real hair, limb, and object edges using RMBG-1.4 + GrabCut.",
      "<strong>Preview Cutout:</strong> See a dimmed-background + cyan-outline preview of the exact isolated mask before generating the 3D mesh.",
    ],
    tip: "Press B (Box), L (Lasso), P (Brush), I (Keep), E (Cut Out), or Ctrl+Z (Undo) inside the Snipping Tool modal.",
  },
  oblique_synthesis: {
    section: "mesh",
    tag: "3DMM Unwrap",
    title: "3DMM Oblique Texture Synthesis",
    summary:
      "Prevents pixel stretching on turned-away cheeks, eyes, and oblique surfaces by equalizing 3D surface arc-length UVs and transferring illumination-matched detail across the fitted 3DMM head symmetry plane.",
    cases: [
      "<strong>Keep ON (Recommended):</strong> 3/4 portraits, turned subjects, and sculptures you plan to orbit ±45°–75°.",
      "<strong>Turn OFF:</strong> Strictly front-facing flat scenes or when comparing raw camera-projected UVs.",
    ],
    tip: "Preserves 100% original crisp photo pixels at 0° front view while eliminating smeared oblique streaks when orbiting sideways.",
  },
  full_360: {
    section: "mesh",
    tag: "360° Solid Mesh",
    title: "Full 360° Closed Volume Synthesis",
    summary:
      "Closes the open-back relief shell by synthesizing a manifold, seam-matched 360° rear volume (occiput, hair crown, rear shoulders, or object back) with coherent non-Janus back textures.",
    cases: [
      "<strong>Turn ON:</strong> Full 360° turntables, Quest 3 VR avatars/props you walk completely around, or 90°–180° side/rear inspection.",
      "<strong>Keep OFF:</strong> Standard Two-Layer 2.5D parallax scenes where you orbit within ±65°.",
    ],
    tip: "Combines cleanly with Foreground Isolation to export standalone watertight 360° GLB/OBJ/PLY assets.",
  },
  fast_portrait: {
    section: "mesh",
    tag: "Low VRAM",
    title: "Low-VRAM Fast Portrait (Depth-Anything-V2-Large)",
    summary:
      "Switches High-tier portrait depth from streamed Apple Depth Pro to compact Depth-Anything-V2-Large (~1.5 GB VRAM instead of Depth Pro peak) when other heavy GPU apps are running alongside Studio.",
    cases: [
      "<strong>Turn ON:</strong> While playing a GPU-heavy game, training models, or keeping Unity Editor + Blender open simultaneously on RTX 5070.",
      "<strong>Keep OFF (Default):</strong> Uses streamed Apple Depth Pro for maximum 1536px hair/eyeglass edge fidelity and automatic lens FOV estimation.",
    ],
    tip: "Even with this OFF, Studio automatically protects against out-of-memory errors whenever free CUDA VRAM dips below 2.6 GB.",
  },
  auto_repair: {
    section: "mesh",
    tag: "Watertight Guard",
    title: "Pre-Export Mesh Auto-Repair & Health Validator",
    summary:
      "Automatically scans every generated 3D mesh before export, closing small accidental interior tears, removing degenerate zero-area triangles, and lightly smoothing jagged boundary rims.",
    cases: [
      "<strong>Keep ON (Recommended):</strong> Guarantees manifold, tear-free GLB/OBJ/PLY exports for Unity, Blender, and Quest 3.",
      "<strong>Turn OFF:</strong> Inspect raw unmodified triangle connectivity and compare pre- vs post-repair boundary metrics.",
    ],
    tip: "Toggle Integrity in the 3D Viewport toolbar to highlight open boundaries (amber), non-manifold edges (crimson), and seams (cyan).",
  },
  ternary_codec: {
    section: "ternary",
    tag: "20x Compression",
    title: "Ternary 5-Trit/Byte Codec",
    summary:
      "Compresses 3D depth maps using Balanced Ternary math (-1, 0, +1 — packing 5 trits into every single byte), shrinking depth payloads by ~20× while keeping crisp ~30–45 dB quality.",
    cases: [
      "<strong>Turn ON (Recommended):</strong> Everyday use — speeds up sending 3D depth over Wi-Fi, Tailscale, or directly to a Meta Quest 3 headset, and populates live compression metrics in the Stats tab.",
      "<strong>Turn OFF:</strong> Only when benchmarking raw uncompressed 32-bit depth transfers or debugging edge transport.",
    ],
    tip: "5 trits hold 3^5 = 243 unique states, fitting cleanly inside a single 256-state byte with ~95% storage efficiency.",
  },
  ternary_ecc: {
    section: "ternary",
    tag: "Self-Healing",
    title: "Ternary SECDED ECC (Error Correction)",
    summary:
      "Wraps your ternary depth stream in Single-Error-Correction, Double-Error-Detection math — automatically spotting and repairing flipped trits in transit.",
    cases: [
      "<strong>Turn ON:</strong> Streaming over long-distance Tailscale/Wi-Fi links where packet integrity matters, or when experimenting with Ternary computing fault tolerance.",
      "<strong>Turn OFF (Default):</strong> Fast local renders where you want peak ~20× compression speed (ECC adds parity trits, trading ~20× down to ~16×).",
    ],
    tip: "Click 'Ternary Benchmark' in the top bar to watch SECDED ECC inject and repair errors live on your CPU!",
  },
  tabs: {
    section: "views",
    tag: "Inspection Views",
    title: "Viewport & Inspection Tabs",
    summary:
      "Switch between the interactive 3D preview and the behind-the-scenes maps the AI built to understand your photo.",
    cases: [
      "<strong>3D Mesh Viewport:</strong> Spin, pan, and zoom your live lit 3D model. Toggle Wireframe to check smoothness or cycle Studio / Neon / Daylight lighting.",
      "<strong>Depth Map:</strong> Distance heat-map — bright warm colors are near the camera; dark cool colors are far away.",
      "<strong>PBR Normal Map:</strong> Purple/blue surface-angle map that tells 3D engines how light bounces off bumps and contours.",
      "<strong>Ternary Mask (-1 / 0 / +1):</strong> Shows where the Balanced Ternary classifier kept solid surfaces (0) vs detected foreground/background cliffs (-1 and +1).",
      "<strong>Pipeline &amp; Ternary Stats:</strong> Exact millisecond timing per computer (RTX 5070 vs Beelink SER9), 20× codec compression ratio, and live Ternary ALU/VM benchmark.",
    ],
    tip: "If a 3D mesh looks odd, inspect the Depth Map and Ternary Mask tabs — they instantly show what the AI saw.",
  },
  exports: {
    section: "views",
    tag: "3D File Formats",
    title: "3D Export Formats (GLB / OBJ / PLY)",
    summary:
      "Download your generated 3D model in whichever industry format fits your next app — all three are built automatically on every run.",
    cases: [
      "<strong>.GLB (glTF 2.0) — Recommended:</strong> Single all-in-one file with 3D geometry, photo texture, and PBR normal/roughness maps baked in. Best for <strong>Unity, Meta Quest 3, VR/AR, PowerPoint, and Web viewers</strong>.",
      "<strong>.OBJ (Wavefront):</strong> Classic universal 3D modeling mesh format. Best for <strong>Blender, Maya, Cinema 4D, ZBrush, and 3D sculpting</strong>.",
      "<strong>.PLY (Polygon / Point Cloud):</strong> Lightweight mesh with per-vertex colors. Best for <strong>MeshLab, CloudCompare, Open3D, and photogrammetry/scanning tools</strong>.",
    ],
    tip: "Building for Unity or Quest 3? Always grab .GLB — it imports with textures and lighting ready out of the box.",
  },
};

const GUIDE_SECTIONS = [
  { id: "mesh", title: "3D Quality & Mesh Controls" },
  { id: "cluster", title: "Distributed Hardware Cluster" },
  { id: "ternary", title: "Balanced Ternary Engine (-1, 0, +1)" },
  { id: "views", title: "Viewport Tabs & 3D Exports" },
];

// ── Dynamic 1-Line Plain-English Subtitles ──────────────────────────────────

const SCENE_HINTS = {
  auto: "Auto-picks the best SOTA model per photo: MoGe-2 for landscapes, Depth Pro for portraits, Hunyuan3D-2mini for 360° props, or Beelink SER9 for Balanced multitasking.",
  portrait: "Portrait lock — runs Apple Depth Pro (1536px metric depth + auto FOV) on RTX 5070 alongside parallel BiRefNet matting on microdesktop.",
  landscape: "Landscape / Room lock — runs Microsoft MoGe-2 (metric 3D point maps + direct neural surface normals + exact camera FOV) on RTX 5070.",
  object_360: "360° Prop lock — cuts out subject with microdesktop BiRefNet (or your Snips), then runs Hunyuan3D-2mini Turbo for a true watertight 360° mesh.",
};

const QUALITY_HINTS = {
  fast: "Fastest preview (~0.5–1 s) — 100% offloaded to Beelink SER9 (Small ONNX) so cyberpowerpc stays free.",
  balanced: "Multitask sweet spot (~1.2 s) — offloads Base ONNX Depth & BiRefNet matting to Beelink SER9 so cyberpowerpc stays free.",
  high: "SOTA RTX 5070 depth (Depth Pro for portraits, MoGe-2 for landscapes, DA-V2-Large general) + parallel BiRefNet on Beelink SER9.",
  ultra: "Maximum fidelity — Apple Depth Pro / MoGe-2 / 8-step Hunyuan3D-2mini Turbo on RTX 5070 + parallel microdesktop matting.",
};

const ROUTING_HINTS = {
  auto: "Offloads Fast & Balanced AI to Beelink SER9 so you can multitask; pairs RTX 5070 + Edge BiRefNet in parallel for High / Ultra.",
  prefer_edge: "Offloads AI depth & matting to your quiet Beelink SER9 mini-PC first to keep your RTX 5070 free.",
  local_gpu: "Runs everything locally on your cyberpowerpc RTX 5070 with zero network hops.",
  local_cpu: "Runs purely on desktop CPU — useful if GPU memory is busy or for troubleshooting.",
};

function describeDepthScale(val) {
  if (val <= 0.8) {
    return {
      zone: "Subtle",
      hint: "Gentle bas-relief depth — minimal parallax for flat displays and subtle 3D cards.",
    };
  }
  if (val <= 1.35) {
    return {
      zone: "Natural",
      hint: "Calibrated lifelike 3D proportions — ideal for portraits, faces, rooms, and products.",
    };
  }
  return {
    zone: "Dramatic",
    hint: "Strong foreground pop — ideal for landscapes, architecture, and bold 3D art.",
  };
}

function describeDiscThreshold(val) {
  if (val <= 0.065) {
    return {
      zone: "Crisp Split",
      hint: "Cuts sharp foreground/background cliffs — ideal for isolating subjects from far skies.",
    };
  }
  if (val <= 0.145) {
    return {
      zone: "Balanced",
      hint: "Cleanly separates major depth cliffs while keeping foreground subjects connected.",
    };
  }
  return {
    zone: "Smooth / Solid",
    hint: "Keeps one continuous, hole-free surface — ideal for faces, portraits, and indoor rooms.",
  };
}

// ── Live Control Sync Helpers ───────────────────────────────────────────────

let activePresetId = null;
let suppressCustomReset = false;

function getCurrentQuality() {
  const activeBtn = document.querySelector("#quality-segment .seg-btn.active");
  return activeBtn ? activeBtn.dataset.value : "balanced";
}

function getCurrentScene() {
  const activeBtn = document.querySelector("#scene-segment .seg-btn.active");
  return activeBtn ? activeBtn.dataset.value : "auto";
}

function updateDynamicHints() {
  // Scene hint
  const s = getCurrentScene();
  const sHint = $("hint-scene");
  if (sHint) sHint.textContent = SCENE_HINTS[s] || SCENE_HINTS.auto;

  // Quality hint
  const q = getCurrentQuality();
  const qHint = $("hint-quality");
  if (qHint) qHint.textContent = QUALITY_HINTS[q] || QUALITY_HINTS.balanced;

  // Routing hint
  const routingEl = $("routing-select");
  const rHint = $("hint-routing");
  if (routingEl && rHint) {
    rHint.textContent = ROUTING_HINTS[routingEl.value] || ROUTING_HINTS.auto;
  }

  // Depth scale zone & hint
  const depthEl = $("depth-scale");
  if (depthEl) {
    const val = parseFloat(depthEl.value);
    const info = describeDepthScale(val);
    const zoneEl = $("depth-zone-tag");
    const hintEl = $("hint-depth-scale");
    if (zoneEl) zoneEl.textContent = info.zone;
    if (hintEl) hintEl.textContent = info.hint;
  }

  // Discontinuity threshold zone & hint
  const discEl = $("disc-threshold");
  if (discEl) {
    const val = parseFloat(discEl.value);
    const info = describeDiscThreshold(val);
    const zoneEl = $("disc-zone-tag");
    const hintEl = $("hint-disc-threshold");
    if (zoneEl) zoneEl.textContent = info.zone;
    if (hintEl) hintEl.textContent = info.hint;
  }
}

function setActivePresetUI(presetId) {
  activePresetId = presetId;
  const badge = $("preset-active-badge");
  const hint = $("preset-status-hint");

  document.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.classList.toggle("active", chip.dataset.preset === presetId);
  });

  if (presetId && USE_CASE_PRESETS[presetId]) {
    const p = USE_CASE_PRESETS[presetId];
    if (badge) {
      badge.textContent = p.badge;
      badge.classList.remove("is-custom");
    }
    if (hint) hint.textContent = p.statusHint;
  } else {
    if (badge) {
      badge.textContent = "Custom";
      badge.classList.add("is-custom");
    }
    if (hint) {
      hint.textContent = "Custom tuning active — click any preset above to jump back to a recommended profile.";
    }
  }
}

function detectMatchingPreset() {
  const q = getCurrentQuality();
  const routing = $("routing-select")?.value;
  const depth = parseFloat($("depth-scale")?.value ?? "1.5");
  const disc = parseFloat($("disc-threshold")?.value ?? "0.08");
  const fg = Boolean($("toggle-foreground")?.checked);
  const fp = Boolean($("toggle-fast-portrait")?.checked);
  const ternary = Boolean($("toggle-ternary")?.checked);
  const ecc = Boolean($("toggle-ecc")?.checked);

  for (const preset of Object.values(USE_CASE_PRESETS)) {
    const v = preset.values;
    const match =
      q === v.quality &&
      routing === v.routing &&
      Math.abs(depth - v.depthScale) < 0.01 &&
      Math.abs(disc - v.discThreshold) < 0.002 &&
      fg === v.foreground &&
      fp === Boolean(v.fastPortrait) &&
      ternary === v.ternary &&
      ecc === v.ecc;
    if (match) return preset.id;
  }
  return null;
}

function clampToRange(inputEl, value) {
  const min = inputEl.min !== "" ? parseFloat(inputEl.min) : -Infinity;
  const max = inputEl.max !== "" ? parseFloat(inputEl.max) : Infinity;
  return Math.min(max, Math.max(min, value));
}

export function applyPreset(presetId) {
  const preset = USE_CASE_PRESETS[presetId];
  if (!preset) return;

  suppressCustomReset = true;
  try {
    const v = preset.values;

    // 0. Scene Mode segmented button
    if (v.scenePreset) {
      const sceneBtn = document.querySelector(`#scene-segment .seg-btn[data-value="${v.scenePreset}"]`);
      if (sceneBtn) sceneBtn.click();
    }

    // 1. Quality segmented button — click it so app.js updates state.quality!
    const segBtn = document.querySelector(`#quality-segment .seg-btn[data-value="${v.quality}"]`);
    if (segBtn) segBtn.click();

    // 2. Routing select
    const routingEl = $("routing-select");
    if (routingEl) {
      routingEl.value = v.routing;
      routingEl.dispatchEvent(new Event("change", { bubbles: true }));
    }

    // 3. Depth Relief Scale slider
    const depthEl = $("depth-scale");
    if (depthEl) {
      depthEl.value = String(clampToRange(depthEl, v.depthScale));
      depthEl.dispatchEvent(new Event("input", { bubbles: true }));
      depthEl.dispatchEvent(new Event("change", { bubbles: true }));
    }

    // 4. Discontinuity / Edge Separation slider
    const discEl = $("disc-threshold");
    if (discEl) {
      discEl.value = String(clampToRange(discEl, v.discThreshold));
      discEl.dispatchEvent(new Event("input", { bubbles: true }));
      discEl.dispatchEvent(new Event("change", { bubbles: true }));
    }

    // 5. Toggles
    const setToggle = (id, checked) => {
      const el = $(id);
      if (el && el.checked !== checked) {
        el.checked = checked;
        el.dispatchEvent(new Event("change", { bubbles: true }));
      }
    };
    setToggle("toggle-foreground", v.foreground);
    if (typeof v.fastPortrait === "boolean") setToggle("toggle-fast-portrait", v.fastPortrait);
    if (typeof v.obliqueSynthesis === "boolean") setToggle("toggle-oblique", v.obliqueSynthesis);
    if (typeof v.full360 === "boolean") setToggle("toggle-full360", v.full360);
    setToggle("toggle-ternary", v.ternary);
    setToggle("toggle-ecc", v.ecc);

    updateDynamicHints();
    setActivePresetUI(presetId);
  } finally {
    suppressCustomReset = false;
  }
}

// ── Floating Contextual ? Help Popover ──────────────────────────────────────

let activeHelpKey = null;
let activeHelpAnchor = null;

function positionPopover(anchorEl) {
  const pop = $("help-popover");
  if (!pop || !anchorEl) return;

  const rect = anchorEl.getBoundingClientRect();
  const popRect = pop.getBoundingClientRect();
  const popW = pop.offsetWidth || popRect.width || 350;
  const popH = pop.offsetHeight || popRect.height || 260;
  const margin = 12;

  // If the ? button is inside the left control rail, float the popover cleanly
  // just to the right of the sidebar panel so the user can read it while adjusting sliders!
  const railPanel = anchorEl.closest(".control-rail .panel");
  let left;
  if (railPanel) {
    const panelRight = railPanel.getBoundingClientRect().right;
    if (panelRight + 12 + popW <= window.innerWidth - margin) {
      left = panelRight + 12;
    } else {
      left = rect.right + 10;
    }
  } else {
    left = rect.right + 10;
  }

  if (left + popW > window.innerWidth - margin) {
    left = rect.left - popW - 10;
  }
  if (left < margin) {
    left = Math.max(margin, Math.min(rect.left, window.innerWidth - popW - margin));
  }

  let top = rect.top - 18;
  if (top + popH > window.innerHeight - margin) {
    top = window.innerHeight - popH - margin;
  }
  if (top < margin) {
    top = margin;
  }

  pop.style.left = `${Math.round(left)}px`;
  pop.style.top = `${Math.round(top)}px`;
}

let popoverCloseTimer = null;
let popoverHoverOpenTimer = null;
let popoverHoverLeaveTimer = null;
let popoverPinned = false;

function closeHelpPopover() {
  clearTimeout(popoverHoverOpenTimer);
  clearTimeout(popoverHoverLeaveTimer);
  popoverPinned = false;
  const pop = $("help-popover");
  if (pop) {
    pop.classList.remove("is-open", "is-tilting");
    pop.style.setProperty("--rx", "0deg");
    pop.style.setProperty("--ry", "0deg");
    clearTimeout(popoverCloseTimer);
    popoverCloseTimer = setTimeout(() => {
      if (!pop.classList.contains("is-open")) pop.hidden = true;
    }, 280);
  }
  if (activeHelpAnchor) {
    activeHelpAnchor.classList.remove("active");
    activeHelpAnchor = null;
  }
  activeHelpKey = null;
}

function openHelpPopover(key, anchorEl, { pinned = false } = {}) {
  const entry = HELP_ENTRIES[key];
  const pop = $("help-popover");
  if (!entry || !pop) return;

  clearTimeout(popoverHoverLeaveTimer);

  // If clicking the same ? button while already pinned open, toggle closed.
  // If hovering then clicking the same ?, upgrade it to pinned open!
  if (activeHelpKey === key && !pop.hidden && pop.classList.contains("is-open")) {
    if (pinned && popoverPinned) {
      closeHelpPopover();
      return;
    }
    if (pinned) {
      popoverPinned = true;
    }
    return;
  }

  clearTimeout(popoverCloseTimer);
  if (activeHelpAnchor) activeHelpAnchor.classList.remove("active");
  activeHelpKey = key;
  activeHelpAnchor = anchorEl;
  popoverPinned = Boolean(pinned);
  anchorEl.classList.add("active");

  $("help-popover-badge").textContent = entry.tag;
  $("help-popover-title").textContent = entry.title;
  $("help-popover-summary").textContent = entry.summary;

  const list = $("help-popover-cases");
  list.innerHTML = entry.cases
    .map((c, idx) => `<li style="--item-i:${idx}">${c}</li>`)
    .join("");

  const tipEl = $("help-popover-tip");
  if (entry.tip) {
    tipEl.innerHTML = `<strong>Tip:</strong> ${entry.tip}`;
    tipEl.style.display = "block";
  } else {
    tipEl.style.display = "none";
  }

  pop.classList.remove("is-open", "is-tilting");
  pop.style.setProperty("--rx", "0deg");
  pop.style.setProperty("--ry", "0deg");
  pop.hidden = false;
  positionPopover(anchorEl);
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      pop.classList.add("is-open");
    });
  });
}

// ── Slide-Over Settings Guide Drawer ────────────────────────────────────────

function renderGuideDrawer(filterQuery = "") {
  const body = $("guide-drawer-body");
  if (!body) return;

  const q = filterQuery.trim().toLowerCase();
  const blocks = [];

  // 1. Quick-Start Preset Cheat Sheet
  const matchingPresets = Object.values(USE_CASE_PRESETS).filter((p) => {
    if (!q) return true;
    return (
      p.name.toLowerCase().includes(q) ||
      p.shortSummary.toLowerCase().includes(q) ||
      p.statusHint.toLowerCase().includes(q) ||
      "preset".includes(q)
    );
  });

  if (matchingPresets.length) {
    blocks.push(`
      <section class="guide-section" id="guide-sec-presets" data-guide-section="presets">
        <div class="guide-section-title">Quick Start: Which Preset Should I Pick?</div>
        <div class="guide-preset-list">
          ${matchingPresets
            .map(
              (p) => `
            <div class="guide-preset-item spotlight-surface">
              <div>
                <strong>${p.name}</strong>
                <span>${p.shortSummary}</span>
              </div>
              <button type="button" class="btn btn-sm btn-accent guide-apply-preset" data-preset="${p.id}">Apply</button>
            </div>
          `
            )
            .join("")}
        </div>
      </section>
    `);
  }

  // 2. Categorized Plain-English Setting Cards
  for (const sec of GUIDE_SECTIONS) {
    const entries = Object.entries(HELP_ENTRIES).filter(([key, item]) => {
      if (item.section !== sec.id) return false;
      if (!q) return true;
      const hay = [
        key,
        item.tag,
        item.title,
        item.summary,
        item.tip || "",
        ...item.cases,
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });

    if (!entries.length) continue;

    blocks.push(`
      <section class="guide-section" id="guide-sec-${sec.id}" data-guide-section="${sec.id}">
        <div class="guide-section-title">${sec.title}</div>
        <div class="guide-cards">
          ${entries
            .map(
              ([key, item], idx) => `
            <article class="guide-card spotlight-surface reveal-on-scroll" style="--reveal-delay:${Math.min(idx * 45, 220)}ms" id="guide-card-${key}">
              <div class="guide-card-head">
                <h3>${item.title}</h3>
                <span class="guide-tag">${item.tag}</span>
              </div>
              <p>${item.summary}</p>
              <ul class="guide-cases">
                ${item.cases.map((c) => `<li>${c}</li>`).join("")}
              </ul>
              ${item.tip ? `<div class="guide-tip"><strong>Tip:</strong> ${item.tip}</div>` : ""}
            </article>
          `
            )
            .join("")}
        </div>
      </section>
    `);
  }

  if (!blocks.length) {
    body.innerHTML = `<div class="guide-empty">No settings matched "<strong>${filterQuery.replace(/[<>&"]/g, "")}</strong>". Try searching for <em>MoGe-2</em>, <em>Depth Pro</em>, <em>360</em>, <em>NPU</em>, or <em>GLB</em>.</div>`;
    renderGuideNavPills([]);
    return;
  }

  body.innerHTML = blocks.join("");

  // Populate quick-jump nav pills & attach scroll-reveal / scroll-spy
  const presentSections = [];
  if (matchingPresets.length) presentSections.push({ id: "presets", label: "Presets" });
  GUIDE_SECTIONS.forEach((s) => {
    if ($(`guide-sec-${s.id}`)) {
      const short = s.id === "mesh" ? "Models & Mesh" : s.id === "cluster" ? "Cluster" : s.id === "ternary" ? "Ternary" : "Exports";
      presentSections.push({ id: s.id, label: short });
    }
  });
  renderGuideNavPills(presentSections);
  attachGuideScrollEffects();

  // Wire "Apply" buttons inside drawer
  body.querySelectorAll(".guide-apply-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyPreset(btn.dataset.preset);
      closeGuideDrawer();
    });
  });
}

let guideDrawerCloseTimer = null;
let guideRevealObserver = null;
let guideSpyObserver = null;

function renderGuideNavPills(sections) {
  const nav = $("guide-nav-pills");
  if (!nav) return;
  nav.innerHTML = sections
    .map(
      (s, i) =>
        `<button type="button" class="guide-nav-pill${i === 0 ? " active" : ""}" data-jump="${s.id}">${s.label}</button>`
    )
    .join("");
  nav.querySelectorAll(".guide-nav-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      const target = $(`guide-sec-${pill.dataset.jump}`);
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "start" });
        nav.querySelectorAll(".guide-nav-pill").forEach((p) => p.classList.toggle("active", p === pill));
      }
    });
  });
}

function attachGuideScrollEffects() {
  const body = $("guide-drawer-body");
  if (!body) return;

  if (guideRevealObserver) guideRevealObserver.disconnect();
  if (guideSpyObserver) guideSpyObserver.disconnect();

  const cards = body.querySelectorAll(".reveal-on-scroll");
  if ("IntersectionObserver" in window) {
    guideRevealObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((en) => {
          if (en.isIntersecting) {
            en.target.classList.add("is-visible");
            guideRevealObserver.unobserve(en.target);
          }
        });
      },
      { root: body, threshold: 0.08 }
    );
    cards.forEach((c) => guideRevealObserver.observe(c));

    const secs = body.querySelectorAll("section[data-guide-section]");
    guideSpyObserver = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length) {
          const secId = visible[0].target.dataset.guideSection;
          document.querySelectorAll("#guide-nav-pills .guide-nav-pill").forEach((p) => {
            p.classList.toggle("active", p.dataset.jump === secId);
          });
        }
      },
      { root: body, rootMargin: "-10% 0px -65% 0px", threshold: 0.05 }
    );
    secs.forEach((s) => guideSpyObserver.observe(s));
  } else {
    cards.forEach((c) => c.classList.add("is-visible"));
  }
}

function openGuideDrawer(focusKey = null) {
  closeHelpPopover();
  const drawer = $("guide-drawer");
  const backdrop = $("guide-backdrop");
  if (!drawer || !backdrop) return;

  clearTimeout(guideDrawerCloseTimer);
  const searchInput = $("guide-search");
  if (searchInput && focusKey) {
    searchInput.value = "";
    renderGuideDrawer("");
  }

  backdrop.hidden = false;
  drawer.hidden = false;
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      backdrop.classList.add("is-open");
      drawer.classList.add("is-open");
    });
  });

  if (focusKey) {
    const card = $(`guide-card-${focusKey}`);
    if (card) {
      card.classList.add("is-visible");
      setTimeout(() => {
        card.scrollIntoView({ behavior: "smooth", block: "center" });
        card.classList.add("highlight");
        setTimeout(() => card.classList.remove("highlight"), 2000);
      }, 140);
    }
  } else if (searchInput) {
    setTimeout(() => searchInput.focus(), 160);
  }
}

function closeGuideDrawer() {
  const drawer = $("guide-drawer");
  const backdrop = $("guide-backdrop");
  if (drawer) drawer.classList.remove("is-open");
  if (backdrop) backdrop.classList.remove("is-open");
  clearTimeout(guideDrawerCloseTimer);
  guideDrawerCloseTimer = setTimeout(() => {
    if (drawer && !drawer.classList.contains("is-open")) drawer.hidden = true;
    if (backdrop && !backdrop.classList.contains("is-open")) backdrop.hidden = true;
  }, 300);
}

// ── Boot & Event Wiring ─────────────────────────────────────────────────────

function wireSettingsGuide() {
  renderGuideDrawer("");

  // Sync live hints when user interacts with any control
  const onManualControlChange = () => {
    updateDynamicHints();
    if (!suppressCustomReset) {
      const matched = detectMatchingPreset();
      setActivePresetUI(matched);
    }
  };

  document.querySelectorAll("#scene-segment .seg-btn, #quality-segment .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      // Wait a microtask so app.js toggles .active first
      queueMicrotask(onManualControlChange);
    });
  });

  [
    "routing-select",
    "depth-scale",
    "disc-threshold",
    "toggle-foreground",
    "toggle-fast-portrait",
    "toggle-oblique",
    "toggle-full360",
    "toggle-ternary",
    "toggle-ecc",
  ].forEach(
    (id) => {
      const el = $(id);
      if (!el) return;
      el.addEventListener("input", onManualControlChange);
      el.addEventListener("change", onManualControlChange);
    }
  );

  // Quick Use-Case Preset buttons
  document.querySelectorAll("#preset-grid .preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  // Contextual ? help buttons — trigger custom 3D spatial rainbow popover on hover AND click
  const scheduleHoverLeaveClose = () => {
    if (popoverPinned) return;
    clearTimeout(popoverHoverOpenTimer);
    clearTimeout(popoverHoverLeaveTimer);
    popoverHoverLeaveTimer = setTimeout(() => {
      if (!popoverPinned) closeHelpPopover();
    }, 240);
  };

  document.querySelectorAll(".help-btn[data-help]").forEach((btn) => {
    // Suppress plain native browser tooltip so our custom 3D spatial rainbow popover shines cleanly
    if (btn.hasAttribute("title")) {
      btn.dataset.origTitle = btn.getAttribute("title") || "";
      btn.removeAttribute("title");
    }
    btn.addEventListener("pointerenter", () => {
      clearTimeout(popoverHoverLeaveTimer);
      clearTimeout(popoverHoverOpenTimer);
      popoverHoverOpenTimer = setTimeout(() => {
        openHelpPopover(btn.dataset.help, btn, { pinned: false });
      }, 85);
    });
    btn.addEventListener("pointerleave", scheduleHoverLeaveClose);
    btn.addEventListener("focus", () => {
      openHelpPopover(btn.dataset.help, btn, { pinned: false });
    });
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      clearTimeout(popoverHoverOpenTimer);
      openHelpPopover(btn.dataset.help, btn, { pinned: true });
    });
  });

  // Keep popover open while hovering inside it + drive live 3D spatial perspective tilt
  const helpPop = $("help-popover");
  if (helpPop) {
    helpPop.addEventListener("pointerenter", () => {
      clearTimeout(popoverHoverLeaveTimer);
    });
    helpPop.addEventListener(
      "pointermove",
      (e) => {
        if (!helpPop.classList.contains("is-open")) return;
        const rect = helpPop.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        const nx = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
        const ny = ((e.clientY - rect.top) / rect.height - 0.5) * 2;
        helpPop.classList.add("is-tilting");
        helpPop.style.setProperty("--rx", `${(-ny * 5.2).toFixed(2)}deg`);
        helpPop.style.setProperty("--ry", `${(nx * 5.2).toFixed(2)}deg`);
      },
      { passive: true }
    );
    helpPop.addEventListener("pointerleave", () => {
      helpPop.classList.remove("is-tilting");
      helpPop.style.setProperty("--rx", "0deg");
      helpPop.style.setProperty("--ry", "0deg");
      scheduleHoverLeaveClose();
    });
  }

  // Popover close & "Open full Settings Guide" link
  $("help-popover-close")?.addEventListener("click", closeHelpPopover);
  $("help-popover-more")?.addEventListener("click", () => {
    const targetKey = activeHelpKey;
    openGuideDrawer(targetKey);
  });

  // Settings Guide Drawer triggers
  $("btn-settings-guide")?.addEventListener("click", () => openGuideDrawer());
  $("btn-open-guide-inline")?.addEventListener("click", () => openGuideDrawer());
  $("guide-drawer-close")?.addEventListener("click", closeGuideDrawer);
  $("guide-backdrop")?.addEventListener("click", closeGuideDrawer);

  // Drawer search filter
  $("guide-search")?.addEventListener("input", (e) => {
    renderGuideDrawer(e.target.value);
  });

  // Dismiss popover on outside click / resize / scroll; Escape closes popover or drawer
  document.addEventListener("click", (e) => {
    const pop = $("help-popover");
    if (!pop || pop.hidden) return;
    if (pop.contains(e.target) || e.target.closest(".help-btn")) return;
    closeHelpPopover();
  });

  const repositionIfOpen = () => {
    if (activeHelpAnchor && !$("help-popover")?.hidden) {
      positionPopover(activeHelpAnchor);
    }
  };
  window.addEventListener("resize", repositionIfOpen);
  window.addEventListener("scroll", repositionIfOpen, { passive: true });

  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (!$("help-popover")?.hidden) {
      closeHelpPopover();
    } else if (!$("guide-drawer")?.hidden) {
      closeGuideDrawer();
    }
  });

  // Initial sync against current DOM defaults
  updateDynamicHints();
  const initialMatch = detectMatchingPreset();
  if (initialMatch) {
    setActivePresetUI(initialMatch);
  } else {
    const badge = $("preset-active-badge");
    if (badge) badge.textContent = "Default";
  }

  initProMotionAndScrollEffects();
}

// ── Pro Front-End Motion: Scroll Progress, Scroll-Reveal, Spotlight & Gliding Pills ──

function syncGlidePill(segEl) {
  if (!segEl) return;
  let glide = segEl.querySelector(".seg-glide");
  if (!glide) {
    glide = document.createElement("span");
    glide.className = "seg-glide";
    glide.setAttribute("aria-hidden", "true");
    segEl.prepend(glide);
    segEl.classList.add("has-glide");
  }
  const active = segEl.querySelector(".seg-btn.active");
  if (!active) return;
  const segRect = segEl.getBoundingClientRect();
  const btnRect = active.getBoundingClientRect();
  if (btnRect.width <= 0) return;
  glide.style.width = `${btnRect.width}px`;
  glide.style.transform = `translateX(${btnRect.left - segRect.left}px)`;
}

function initProMotionAndScrollEffects() {
  // 1. Page Scroll Progress Bar + Scrolled Sticky Topbar Elevation
  const pageBar = $("page-scroll-progress");
  const topbar = $("studio-topbar");
  const updatePageScroll = () => {
    const scrollTop = window.scrollY || document.documentElement.scrollTop || 0;
    const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    if (pageBar) pageBar.style.width = `${Math.min(100, (scrollTop / maxScroll) * 100).toFixed(1)}%`;
    if (topbar) topbar.classList.toggle("is-scrolled", scrollTop > 10);
  };
  window.addEventListener("scroll", updatePageScroll, { passive: true });
  updatePageScroll();

  // 2. Settings Guide Drawer Scroll Progress Bar
  const guideBody = $("guide-drawer-body");
  const guideBar = $("guide-scroll-progress");
  if (guideBody && guideBar) {
    guideBody.addEventListener(
      "scroll",
      () => {
        const max = Math.max(1, guideBody.scrollHeight - guideBody.clientHeight);
        guideBar.style.width = `${Math.min(100, (guideBody.scrollTop / max) * 100).toFixed(1)}%`;
      },
      { passive: true }
    );
  }

  // 3. Scroll-Reveal Motion on Workspace Panels & Topology Cards
  const revealTargets = document.querySelectorAll(".topology-bar > *, .control-rail .panel, .viewport-stage");
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            io.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.06 }
    );
    revealTargets.forEach((el, idx) => {
      el.classList.add("reveal-on-scroll");
      el.style.setProperty("--reveal-delay", `${Math.min(idx * 55, 240)}ms`);
      io.observe(el);
    });
  }

  // 4. Cursor-Tracked Specular Spotlight (--mx, --my) via Delegated Pointermove
  document.addEventListener(
    "pointermove",
    (e) => {
      const card = e.target.closest(".spotlight-surface, .node-card, .preset-chip, .guide-card");
      if (!card) return;
      const rect = card.getBoundingClientRect();
      card.style.setProperty("--mx", `${(e.clientX - rect.left).toFixed(1)}px`);
      card.style.setProperty("--my", `${(e.clientY - rect.top).toFixed(1)}px`);
    },
    { passive: true }
  );

  // 5. Gliding Segmented Indicator Pills (#scene-segment & #quality-segment)
  const syncAllGlides = () => {
    syncGlidePill($("scene-segment"));
    syncGlidePill($("quality-segment"));
  };
  requestAnimationFrame(syncAllGlides);
  window.addEventListener("resize", syncAllGlides);
  window.addEventListener("ternary:segment-changed", (ev) => {
    const id = ev?.detail?.id;
    if (id) syncGlidePill($(id));
    else syncAllGlides();
  });

  // 6. True 3D Spatial Tilt Hover Micro-Animations
  initSpatial3DHover();

  // 7. Custom 3D Balanced-Ternary Gyro-Prism Progress Overlay Controller
  initGenerationProgressController();
}

function initSpatial3DHover() {
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    return;
  }
  const TILT_SELECTOR = ".node-card, .preset-chip, .sample-card, .guide-card, .tele-card, .inspect-frame, .empty-stage-art";

  // Tag initial + dynamically inserted cards (like sample gallery tiles)
  const tagTargets = () => {
    document.querySelectorAll(TILT_SELECTOR).forEach((el) => el.classList.add("spatial-tilt"));
  };
  tagTargets();
  const mo = new MutationObserver(tagTargets);
  mo.observe(document.body, { childList: true, subtree: true });

  let activeCard = null;
  const resetCard = (card) => {
    if (!card) return;
    card.classList.remove("is-tilting");
    card.style.setProperty("--rx", "0deg");
    card.style.setProperty("--ry", "0deg");
    card.style.setProperty("--tz", "0px");
  };

  document.addEventListener(
    "pointermove",
    (e) => {
      const card = e.target.closest(TILT_SELECTOR);
      if (activeCard && activeCard !== card) {
        resetCard(activeCard);
        activeCard = null;
      }
      if (!card) return;
      activeCard = card;
      card.classList.add("spatial-tilt", "is-tilting");
      const rect = card.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const nx = ((e.clientX - rect.left) / rect.width - 0.5) * 2; // [-1, 1]
      const ny = ((e.clientY - rect.top) / rect.height - 0.5) * 2; // [-1, 1]
      const isCompact = card.matches(".preset-chip, .sample-card");
      const maxDeg = isCompact ? 7.5 : 4.2;
      const rx = (-ny * maxDeg).toFixed(2);
      const ry = (nx * maxDeg).toFixed(2);
      card.style.setProperty("--rx", `${rx}deg`);
      card.style.setProperty("--ry", `${ry}deg`);
      card.style.setProperty("--tz", isCompact ? "8px" : "6px");
    },
    { passive: true }
  );

  document.addEventListener("pointerleave", () => {
    if (activeCard) {
      resetCard(activeCard);
      activeCard = null;
    }
  });
}

function initGenerationProgressController() {
  const overlay = $("gen-progress-overlay");
  const fill = $("gen-progress-fill");
  const btnFill = $("btn-progress-fill");
  const pctEl = $("gen-pct");
  const elapsedEl = $("gen-elapsed");
  const titleEl = $("gen-stage-title");
  const nodeEl = $("gen-stage-node");
  const stepsEl = $("gen-steps");

  const STEP_ORDER = ["routing", "depth_estimation", "mesh_reconstruction", "completed"];
  let running = false;
  let startTs = 0;
  let currentPct = 0;
  let targetPct = 0;
  let rafId = null;
  let hideTimer = null;

  const setStepState = (stageName) => {
    if (!stepsEl) return;
    const idx = Math.max(0, STEP_ORDER.indexOf(stageName));
    stepsEl.querySelectorAll(".gen-step").forEach((el, i) => {
      el.classList.toggle("done", i < idx || stageName === "completed");
      el.classList.toggle("active", i === idx && stageName !== "completed");
    });
  };

  const renderPct = (val) => {
    const clamped = Math.max(0, Math.min(100, val));
    if (fill) fill.style.width = `${clamped.toFixed(1)}%`;
    if (btnFill) btnFill.style.width = `${clamped.toFixed(1)}%`;
    if (pctEl) pctEl.textContent = `${Math.round(clamped)}%`;
  };

  const tick = () => {
    if (!running) return;
    const elapsedSec = (performance.now() - startTs) / 1000;
    if (elapsedEl) elapsedEl.textContent = `${elapsedSec.toFixed(2)} s`;

    // Smooth asymptotic creep toward next stage ceiling so the bar stays visibly alive
    const ceiling = Math.min(94, Math.max(targetPct, 12 + 80 * (1 - Math.exp(-elapsedSec / 2.2))));
    currentPct += (ceiling - currentPct) * 0.14;
    renderPct(currentPct);
    rafId = requestAnimationFrame(tick);
  };

  window.ternaryProgress = {
    start(scenePreset = "auto", quality = "balanced") {
      clearTimeout(hideTimer);
      running = true;
      startTs = performance.now();
      currentPct = 6;
      targetPct = 18;
      if (nodeEl) nodeEl.textContent = quality === "fast" || quality === "balanced" ? "microdesktop • Edge DirectML" : "cyberpowerpc • RTX 5070";
      if (titleEl) titleEl.textContent = `Routing ${scenePreset === "auto" ? "Smart AI Scene" : scenePreset} (${quality})...`;
      setStepState("routing");
      renderPct(6);
      if (btnFill) btnFill.classList.add("is-active");
      if (overlay) {
        overlay.hidden = false;
        requestAnimationFrame(() => requestAnimationFrame(() => overlay.classList.add("is-open")));
      }
      cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(tick);
    },
    onStage(payload) {
      if (!running || !payload) return;
      if (typeof payload.percent === "number") {
        targetPct = Math.max(targetPct, payload.percent);
      }
      if (payload.label && titleEl) titleEl.textContent = payload.label;
      if (payload.node_id && nodeEl) {
        nodeEl.textContent =
          payload.node_id === "microdesktop"
            ? "microdesktop • Edge DirectML"
            : "cyberpowerpc • RTX 5070";
      }
      if (payload.stage) setStepState(payload.stage);
    },
    finish() {
      if (!running) return;
      running = false;
      cancelAnimationFrame(rafId);
      currentPct = 100;
      targetPct = 100;
      renderPct(100);
      setStepState("completed");
      if (titleEl) titleEl.textContent = "3D PBR Mesh Ready!";
      hideTimer = setTimeout(() => {
        if (overlay) overlay.classList.remove("is-open");
        if (btnFill) btnFill.classList.remove("is-active");
        setTimeout(() => {
          if (overlay && !overlay.classList.contains("is-open")) overlay.hidden = true;
        }, 280);
      }, 220);
    },
    stop() {
      running = false;
      cancelAnimationFrame(rafId);
      if (overlay) overlay.classList.remove("is-open");
      if (btnFill) btnFill.classList.remove("is-active");
      hideTimer = setTimeout(() => {
        if (overlay && !overlay.classList.contains("is-open")) overlay.hidden = true;
      }, 260);
    },
  };
}

wireSettingsGuide();
