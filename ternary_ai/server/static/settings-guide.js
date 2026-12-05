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
    statusHint: "Portrait mode: High quality, calibrated 1.0× depth relief, and seamless layered mesh.",
    values: {
      quality: "high",
      routing: "auto",
      depthScale: 1.0,
      discThreshold: 0.08,
      foreground: false,
      obliqueSynthesis: true,
      full360: false,
      ternary: true,
      ecc: false,
    },
  },
  scene: {
    id: "scene",
    name: "Room / Landscape",
    badge: "Scene",
    shortSummary: "Best for full rooms, architecture, and outdoor views with clear perspective depth.",
    statusHint: "Room / Landscape mode: Balanced detail with natural 1.25× scenery depth and smooth walls.",
    values: {
      quality: "balanced",
      routing: "auto",
      depthScale: 1.25,
      discThreshold: 0.14,
      foreground: false,
      obliqueSynthesis: true,
      full360: false,
      ternary: true,
      ecc: false,
    },
  },
  prop: {
    id: "prop",
    name: "Isolated 3D Prop",
    badge: "3D Prop",
    shortSummary: "Best for products, sculptures, or VR props — removes the background cleanly.",
    statusHint: "Isolated Prop mode: Cuts away the background so you get a standalone 3D cutout.",
    values: {
      quality: "balanced",
      routing: "auto",
      depthScale: 1.05,
      discThreshold: 0.06,
      foreground: true,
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
    shortSummary: "Best for rapid testing, camera framing, and instant previews (~0.5–1\u00a0s).",
    statusHint: "Quick Draft mode: Fastest lightweight depth + mesh pass for rapid experimenting.",
    values: {
      quality: "fast",
      routing: "auto",
      depthScale: 1.0,
      discThreshold: 0.10,
      foreground: false,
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

const QUALITY_HINTS = {
  fast: "Fastest preview (~0.5–1 s) — 100% offloaded to Beelink SER9 so cyberpowerpc stays free.",
  balanced: "Multitask sweet spot (~1 s) — offloads AI depth & BiRefNet matting to Beelink SER9 when online.",
  high: "Depth-Anything-V2-Large on RTX 5070 in parallel with BiRefNet matting on Beelink SER9.",
  ultra: "Apple Depth Pro (SOTA metric depth + auto camera FOV + sharp hair/edges) on RTX 5070 + parallel edge matting.",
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

function updateDynamicHints() {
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
  const margin = 12;

  // If the ? button is inside the left control rail, float the popover cleanly
  // just to the right of the sidebar panel so the user can read it while adjusting sliders!
  const railPanel = anchorEl.closest(".control-rail .panel");
  let left;
  if (railPanel) {
    const panelRight = railPanel.getBoundingClientRect().right;
    if (panelRight + 12 + popRect.width <= window.innerWidth - margin) {
      left = panelRight + 12;
    } else {
      left = rect.right + 10;
    }
  } else {
    left = rect.right + 10;
  }

  if (left + popRect.width > window.innerWidth - margin) {
    left = rect.left - popRect.width - 10;
  }
  if (left < margin) {
    left = Math.max(margin, Math.min(rect.left, window.innerWidth - popRect.width - margin));
  }

  let top = rect.top - 18;
  if (top + popRect.height > window.innerHeight - margin) {
    top = window.innerHeight - popRect.height - margin;
  }
  if (top < margin) {
    top = margin;
  }

  pop.style.left = `${Math.round(left)}px`;
  pop.style.top = `${Math.round(top)}px`;
}

function closeHelpPopover() {
  const pop = $("help-popover");
  if (pop) pop.hidden = true;
  if (activeHelpAnchor) {
    activeHelpAnchor.classList.remove("active");
    activeHelpAnchor = null;
  }
  activeHelpKey = null;
}

function openHelpPopover(key, anchorEl) {
  const entry = HELP_ENTRIES[key];
  const pop = $("help-popover");
  if (!entry || !pop) return;

  // Toggle closed if clicking the same ? button again
  if (activeHelpKey === key && !pop.hidden) {
    closeHelpPopover();
    return;
  }

  if (activeHelpAnchor) activeHelpAnchor.classList.remove("active");
  activeHelpKey = key;
  activeHelpAnchor = anchorEl;
  anchorEl.classList.add("active");

  $("help-popover-badge").textContent = entry.tag;
  $("help-popover-title").textContent = entry.title;
  $("help-popover-summary").textContent = entry.summary;

  const list = $("help-popover-cases");
  list.innerHTML = entry.cases.map((c) => `<li>${c}</li>`).join("");

  const tipEl = $("help-popover-tip");
  if (entry.tip) {
    tipEl.innerHTML = `<strong>Tip:</strong> ${entry.tip}`;
    tipEl.style.display = "block";
  } else {
    tipEl.style.display = "none";
  }

  pop.hidden = false;
  positionPopover(anchorEl);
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
      <section class="guide-section">
        <div class="guide-section-title">Quick Start: Which Preset Should I Pick?</div>
        <div class="guide-preset-list">
          ${matchingPresets
            .map(
              (p) => `
            <div class="guide-preset-item">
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
      <section class="guide-section">
        <div class="guide-section-title">${sec.title}</div>
        <div class="guide-cards">
          ${entries
            .map(
              ([key, item]) => `
            <article class="guide-card" id="guide-card-${key}">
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
    body.innerHTML = `<div class="guide-empty">No settings matched "<strong>${filterQuery.replace(/[<>&"]/g, "")}</strong>". Try searching for <em>portrait</em>, <em>holes</em>, <em>NPU</em>, or <em>GLB</em>.</div>`;
    return;
  }

  body.innerHTML = blocks.join("");

  // Wire "Apply" buttons inside drawer
  body.querySelectorAll(".guide-apply-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyPreset(btn.dataset.preset);
      closeGuideDrawer();
    });
  });
}

function openGuideDrawer(focusKey = null) {
  closeHelpPopover();
  const drawer = $("guide-drawer");
  const backdrop = $("guide-backdrop");
  if (!drawer || !backdrop) return;

  const searchInput = $("guide-search");
  if (searchInput && focusKey) {
    searchInput.value = "";
    renderGuideDrawer("");
  }

  backdrop.hidden = false;
  drawer.hidden = false;

  if (focusKey) {
    const card = $(`guide-card-${focusKey}`);
    if (card) {
      card.scrollIntoView({ behavior: "smooth", block: "center" });
      card.classList.add("highlight");
      setTimeout(() => card.classList.remove("highlight"), 1800);
    }
  } else if (searchInput) {
    searchInput.focus();
  }
}

function closeGuideDrawer() {
  const drawer = $("guide-drawer");
  const backdrop = $("guide-backdrop");
  if (drawer) drawer.hidden = true;
  if (backdrop) backdrop.hidden = true;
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

  document.querySelectorAll("#quality-segment .seg-btn").forEach((btn) => {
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

  // Contextual ? help buttons
  document.querySelectorAll(".help-btn[data-help]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      openHelpPopover(btn.dataset.help, btn);
    });
  });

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

  window.addEventListener("resize", () => {
    if (activeHelpAnchor && !$("help-popover")?.hidden) {
      positionPopover(activeHelpAnchor);
    }
  });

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
}

wireSettingsGuide();
