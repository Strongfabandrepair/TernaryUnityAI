// TernaryUnityAI v2 Studio — Interactive Photo Snipping & Item Isolation Tool
// Supports Rectangle Box Snip, Freeform Lasso, and Paint/Erase Brush in Keep (+Include)
// and Cut Out (-Exclude) modes, with live server-backed Smart AI Snap cutout preview.

const $ = (id) => document.getElementById(id);

const snipState = {
  open: false,
  tool: "rect", // "rect" | "lasso" | "brush"
  mode: "include", // "include" | "exclude"
  brushPx: 32,
  smartSnap: true,
  autoIsolate: true,
  regions: [], // Working copy inside modal
  committedRegions: [], // Applied regions synced with app.js
  drawing: false,
  startPt: null,
  livePoints: [],
  cursorPt: null,
  previewBlobUrl: null,
  previewBusy: false,
};

function clamp01(v) {
  return Math.max(0, Math.min(1, v));
}

function getNormalizedPoint(ev, canvas) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return [0, 0];
  return [
    clamp01((ev.clientX - rect.left) / rect.width),
    clamp01((ev.clientY - rect.top) / rect.height),
  ];
}

function normalizedBrushRadius(canvas) {
  const rect = canvas.getBoundingClientRect();
  const minDim = Math.max(80, Math.min(rect.width || 400, rect.height || 400));
  return Math.max(0.006, Math.min(0.24, (snipState.brushPx * 0.5) / minDim));
}

function clearPreviewOverlay() {
  const img = $("snip-preview-img");
  if (img) {
    img.hidden = true;
    img.removeAttribute("src");
  }
  if (snipState.previewBlobUrl) {
    URL.revokeObjectURL(snipState.previewBlobUrl);
    snipState.previewBlobUrl = null;
  }
}

// ── Vector Rendering (Modal Canvas + Sidebar Mini Overlay) ──────────────────

function drawRegionShape(ctx, r, w, h, isMini = false) {
  const isExclude = r.mode === "exclude";
  const strokeCol = isExclude ? "#dc625e" : "#e8bc74";
  const fillCol = isExclude ? "rgba(220, 98, 94, 0.24)" : "rgba(232, 188, 116, 0.20)";
  const lw = isMini ? 1.6 : 2.2;

  ctx.save();
  ctx.lineWidth = lw;
  ctx.strokeStyle = strokeCol;
  ctx.fillStyle = fillCol;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  if (isExclude) {
    ctx.setLineDash(isMini ? [4, 3] : [7, 5]);
  }

  if (r.kind === "rect" && Array.isArray(r.bbox) && r.bbox.length >= 4) {
    const [bx, by, bw, bh] = r.bbox;
    const x = bx * w;
    const y = by * h;
    const rw = bw * w;
    const rh = bh * h;
    ctx.fillRect(x, y, rw, rh);
    ctx.strokeRect(x, y, rw, rh);

    if (!isMini && Math.abs(rw) > 22 && Math.abs(rh) > 22) {
      ctx.setLineDash([]);
      // Corner reticle ticks
      const t = 8;
      ctx.lineWidth = 2.6;
      const x0 = Math.min(x, x + rw);
      const y0 = Math.min(y, y + rh);
      const x1 = Math.max(x, x + rw);
      const y1 = Math.max(y, y + rh);
      ctx.beginPath();
      ctx.moveTo(x0, y0 + t); ctx.lineTo(x0, y0); ctx.lineTo(x0 + t, y0);
      ctx.moveTo(x1 - t, y0); ctx.lineTo(x1, y0); ctx.lineTo(x1, y0 + t);
      ctx.moveTo(x0, y1 - t); ctx.lineTo(x0, y1); ctx.lineTo(x0 + t, y1);
      ctx.moveTo(x1 - t, y1); ctx.lineTo(x1, y1); ctx.lineTo(x1, y1 - t);
      ctx.stroke();
    }
  } else if (r.kind === "lasso" && Array.isArray(r.points) && r.points.length >= 2) {
    ctx.beginPath();
    ctx.moveTo(r.points[0][0] * w, r.points[0][1] * h);
    for (let i = 1; i < r.points.length; i++) {
      ctx.lineTo(r.points[i][0] * w, r.points[i][1] * h);
    }
    if (r.closed !== false) {
      ctx.closePath();
      ctx.fill();
    }
    ctx.stroke();
  } else if (r.kind === "brush" && Array.isArray(r.points) && r.points.length >= 1) {
    const rad = Math.max(2, (r.radius || 0.035) * Math.min(w, h));
    ctx.setLineDash([]);
    ctx.strokeStyle = isExclude ? "rgba(220, 98, 94, 0.55)" : "rgba(232, 188, 116, 0.48)";
    ctx.fillStyle = ctx.strokeStyle;
    ctx.lineWidth = rad * 2;
    if (r.points.length === 1) {
      ctx.beginPath();
      ctx.arc(r.points[0][0] * w, r.points[0][1] * h, rad, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.beginPath();
      ctx.moveTo(r.points[0][0] * w, r.points[0][1] * h);
      for (let i = 1; i < r.points.length; i++) {
        ctx.lineTo(r.points[i][0] * w, r.points[i][1] * h);
      }
      ctx.stroke();
    }
  }

  ctx.restore();
}

function drawRegionBadge(ctx, r, idx, w, h) {
  let bx = 0;
  let by = 0;
  if (r.kind === "rect" && r.bbox) {
    bx = Math.min(r.bbox[0], r.bbox[0] + r.bbox[2]) * w + 6;
    by = Math.min(r.bbox[1], r.bbox[1] + r.bbox[3]) * h + 6;
  } else if (Array.isArray(r.points) && r.points.length > 0) {
    bx = r.points[0][0] * w + 6;
    by = r.points[0][1] * h + 6;
  } else {
    return;
  }
  const label = r.mode === "exclude" ? `−${idx}` : `+${idx}`;
  ctx.save();
  ctx.font = "700 11px ui-sans-serif, system-ui, sans-serif";
  const tw = ctx.measureText(label).width + 10;
  const rx = Math.max(4, Math.min(w - tw - 4, bx));
  const ry = Math.max(4, Math.min(h - 20, by));
  ctx.fillStyle = r.mode === "exclude" ? "rgba(185, 58, 54, 0.94)" : "rgba(184, 134, 56, 0.95)";
  ctx.beginPath();
  ctx.roundRect(rx, ry, tw, 18, 5);
  ctx.fill();
  ctx.fillStyle = "#f8fafc";
  ctx.fillText(label, rx + 5, ry + 13);
  ctx.restore();
}

function resizeCanvasToImage(canvas, img) {
  if (!canvas || !img) return { w: 0, h: 0 };
  const rect = img.getBoundingClientRect();
  const w = Math.round(rect.width);
  const h = Math.round(rect.height);
  if (!w || !h) return { w: 0, h: 0 };
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w, h, ctx };
}

function renderModalCanvas() {
  const canvas = $("snip-canvas");
  const img = $("snip-source-img");
  if (!canvas || !img || !snipState.open) return;
  const { w, h, ctx } = resizeCanvasToImage(canvas, img);
  if (!w || !h || !ctx) return;

  ctx.clearRect(0, 0, w, h);

  // When no server preview is active and user has include regions, softly dim the background
  const previewVisible = $("snip-preview-img") && !$("snip-preview-img").hidden;
  if (!previewVisible) {
    snipState.regions.forEach((r, i) => {
      drawRegionShape(ctx, r, w, h, false);
      drawRegionBadge(ctx, r, i + 1, w, h);
    });
  }

  // Active in-progress stroke / box
  if (snipState.drawing) {
    if (snipState.tool === "rect" && snipState.startPt && snipState.cursorPt) {
      const x0 = Math.min(snipState.startPt[0], snipState.cursorPt[0]);
      const y0 = Math.min(snipState.startPt[1], snipState.cursorPt[1]);
      const bw = Math.abs(snipState.cursorPt[0] - snipState.startPt[0]);
      const bh = Math.abs(snipState.cursorPt[1] - snipState.startPt[1]);
      drawRegionShape(ctx, { kind: "rect", mode: snipState.mode, bbox: [x0, y0, bw, bh] }, w, h, false);
    } else if (snipState.tool === "lasso" && snipState.livePoints.length >= 2) {
      drawRegionShape(
        ctx,
        { kind: "lasso", mode: snipState.mode, points: snipState.livePoints, closed: false },
        w,
        h,
        false
      );
    } else if (snipState.tool === "brush" && snipState.livePoints.length >= 1) {
      drawRegionShape(
        ctx,
        {
          kind: "brush",
          mode: snipState.mode,
          points: snipState.livePoints,
          radius: normalizedBrushRadius(canvas),
        },
        w,
        h,
        false
      );
    }
  }

  // Brush cursor preview ring
  if (snipState.tool === "brush" && snipState.cursorPt) {
    const rad = normalizedBrushRadius(canvas) * Math.min(w, h);
    ctx.save();
    ctx.beginPath();
    ctx.arc(snipState.cursorPt[0] * w, snipState.cursorPt[1] * h, rad, 0, Math.PI * 2);
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = snipState.mode === "exclude" ? "#dc625e" : "#e8bc74";
    ctx.stroke();
    ctx.restore();
  }
}

function renderSidebarMiniOverlay() {
  const canvas = $("input-snip-mini-overlay");
  const img = $("input-preview");
  if (!canvas || !img || img.style.display === "none") return;
  const { w, h, ctx } = resizeCanvasToImage(canvas, img);
  if (!w || !h || !ctx) return;
  ctx.clearRect(0, 0, w, h);
  snipState.committedRegions.forEach((r) => drawRegionShape(ctx, r, w, h, true));
}

function updateModalStatus() {
  const statusEl = $("snip-status-text");
  const undoBtn = $("btn-snip-undo");
  const clearBtn = $("btn-snip-clear");
  const previewBtn = $("btn-snip-preview");
  const n = snipState.regions.length;
  const nInc = snipState.regions.filter((r) => r.mode !== "exclude").length;
  const nExc = n - nInc;

  if (undoBtn) undoBtn.disabled = n === 0;
  if (clearBtn) clearBtn.disabled = n === 0;
  if (previewBtn) previewBtn.disabled = n === 0 || snipState.previewBusy;

  if (!statusEl) return;
  if (n === 0) {
    statusEl.textContent = "Drag a box or draw a lasso around one or more items you want isolated in 3D.";
  } else {
    const parts = [];
    if (nInc > 0) parts.push(`${nInc} keep item${nInc === 1 ? "" : "s"}`);
    if (nExc > 0) parts.push(`${nExc} cut-out exclusion${nExc === 1 ? "" : "s"}`);
    const snapTag = snipState.smartSnap ? "Smart AI Snap ON" : "Exact Manual Cutout";
    statusEl.textContent = `Selected: ${parts.join(" • ")} (${snapTag}). Click Preview Cutout or Apply & Reconstruct 3D.`;
  }
}

function syncInlineLauncherUI() {
  const openBtn = $("btn-open-snip");
  const badge = $("snip-count-badge");
  const clearInline = $("btn-clear-snips-inline");
  const hint = $("snip-inline-hint");
  const src = window.ternaryStudio ? window.ternaryStudio.getSource() : null;
  const hasPhoto = Boolean(src && (src.file || src.sample || src.previewSrc));
  const count = snipState.committedRegions.length;

  if (openBtn) {
    openBtn.disabled = !hasPhoto;
    openBtn.classList.toggle("has-snips", count > 0);
  }
  if (badge) {
    badge.hidden = count === 0;
    badge.textContent = String(count);
  }
  if (clearInline) {
    clearInline.hidden = count === 0;
  }
  if (hint) {
    if (!hasPhoto) {
      hint.textContent = "Load a photo or sample, then snip specific items to isolate cleanly from the background.";
    } else if (count === 0) {
      hint.textContent = "Optional: Click Snip Items to Isolate to pick specific objects or erase background clutter.";
    } else {
      const snapLabel = snipState.smartSnap ? "Smart AI Snap" : "Exact Cutout";
      hint.textContent = `${count} snipped region${count === 1 ? "" : "s"} active (${snapLabel}) — will be isolated on next 3D build.`;
    }
  }
  renderSidebarMiniOverlay();
}

// ── Modal Open / Close / Preview / Apply ────────────────────────────────────

function openSnipModal() {
  const src = window.ternaryStudio ? window.ternaryStudio.getSource() : null;
  if (!src || !src.previewSrc) return;

  snipState.open = true;
  snipState.regions = snipState.committedRegions.map((r) => JSON.parse(JSON.stringify(r)));
  snipState.smartSnap = src.snipSmartSnap !== false;
  clearPreviewOverlay();

  const smartEl = $("snip-smart-snap");
  if (smartEl) smartEl.checked = snipState.smartSnap;
  const autoIsoEl = $("snip-auto-isolate");
  if (autoIsoEl) autoIsoEl.checked = snipState.autoIsolate;

  const backdrop = $("snip-modal-backdrop");
  const modal = $("snip-modal");
  if (backdrop) backdrop.hidden = false;
  if (modal) modal.hidden = false;

  const sourceImg = $("snip-source-img");
  if (sourceImg) {
    sourceImg.onload = () => {
      renderModalCanvas();
    };
    sourceImg.src = src.previewSrc;
    if (sourceImg.complete && sourceImg.naturalWidth > 0) {
      requestAnimationFrame(renderModalCanvas);
    }
  }
  updateModalStatus();
}

function closeSnipModal() {
  snipState.open = false;
  snipState.drawing = false;
  snipState.startPt = null;
  snipState.livePoints = [];
  clearPreviewOverlay();

  const backdrop = $("snip-modal-backdrop");
  const modal = $("snip-modal");
  if (backdrop) backdrop.hidden = true;
  if (modal) modal.hidden = true;
}

async function runSnipCutoutPreview() {
  if (!snipState.regions.length || snipState.previewBusy) return;
  const src = window.ternaryStudio ? window.ternaryStudio.getSource() : null;
  if (!src) return;

  snipState.previewBusy = true;
  const btn = $("btn-snip-preview");
  const statusEl = $("snip-status-text");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Snapping...";
  }
  if (statusEl) {
    statusEl.textContent = snipState.smartSnap
      ? "Running Smart AI Snap preview (RMBG-1.4 + GrabCut)..."
      : "Rendering manual cutout preview...";
  }

  try {
    let res;
    if (src.file) {
      const form = new FormData();
      form.append("file", src.file);
      form.append("snip_regions", JSON.stringify(snipState.regions));
      form.append("snip_smart_snap", String(snipState.smartSnap));
      res = await fetch("/api/v1/snip/preview", { method: "POST", body: form });
    } else if (src.sample) {
      res = await fetch(`/api/v1/samples/${encodeURIComponent(src.sample.name)}/snip/preview`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          snip_regions: snipState.regions,
          snip_smart_snap: snipState.smartSnap,
        }),
      });
    } else {
      return;
    }

    if (!res.ok) {
      const errText = await res.text();
      throw new Error(errText || `HTTP ${res.status}`);
    }

    const backend = res.headers.get("X-Snip-Backend") || "snip";
    const cov = parseFloat(res.headers.get("X-Snip-Coverage") || "0");
    const ms = res.headers.get("X-Snip-Ms") || "?";
    const blob = await res.blob();
    clearPreviewOverlay();
    snipState.previewBlobUrl = URL.createObjectURL(blob);

    const previewImg = $("snip-preview-img");
    if (previewImg) {
      previewImg.src = snipState.previewBlobUrl;
      previewImg.hidden = false;
    }
    renderModalCanvas();
    if (statusEl) {
      statusEl.textContent = `Preview ready (${backend}) • ${(cov * 100).toFixed(1)}% isolated in ${ms} ms — draw again to adjust or click Apply & Reconstruct 3D.`;
    }
  } catch (err) {
    if (statusEl) {
      statusEl.textContent = `Preview error: ${err.message}`;
    }
  } finally {
    snipState.previewBusy = false;
    if (btn) {
      btn.disabled = snipState.regions.length === 0;
      btn.textContent = "Preview Cutout";
    }
  }
}

function commitSnips(andReconstruct = false) {
  snipState.committedRegions = snipState.regions.map((r) => JSON.parse(JSON.stringify(r)));
  const autoIso = $("snip-auto-isolate") ? $("snip-auto-isolate").checked : true;
  snipState.autoIsolate = autoIso;

  if (window.ternaryStudio) {
    if (andReconstruct) {
      closeSnipModal();
      syncInlineLauncherUI();
      window.ternaryStudio.applyAndReconstruct(snipState.committedRegions, snipState.smartSnap, autoIso);
      return;
    }
    window.ternaryStudio.setSnips(snipState.committedRegions, snipState.smartSnap);
    if (autoIso && snipState.committedRegions.length > 0) {
      const fgToggle = $("toggle-foreground");
      if (fgToggle && !fgToggle.checked) {
        fgToggle.checked = true;
        fgToggle.dispatchEvent(new Event("change", { bubbles: true }));
      }
    }
  }
  closeSnipModal();
  syncInlineLauncherUI();
}

function setTool(tool) {
  snipState.tool = tool;
  document.querySelectorAll(".snip-tool-btn[data-snip-tool]").forEach((b) => {
    b.classList.toggle("active", b.dataset.snipTool === tool);
  });
  const brushWrap = $("snip-brush-wrap");
  if (brushWrap) brushWrap.hidden = tool !== "brush";
  renderModalCanvas();
}

function setMode(mode) {
  snipState.mode = mode;
  document.querySelectorAll(".snip-mode-btn[data-snip-mode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.snipMode === mode);
  });
  renderModalCanvas();
}

// ── Event Wiring ────────────────────────────────────────────────────────────

function wireSnipTool() {
  const openBtn = $("btn-open-snip");
  if (openBtn) openBtn.addEventListener("click", openSnipModal);

  const clearInline = $("btn-clear-snips-inline");
  if (clearInline) {
    clearInline.addEventListener("click", () => {
      snipState.committedRegions = [];
      snipState.regions = [];
      if (window.ternaryStudio) window.ternaryStudio.setSnips([], snipState.smartSnap);
      syncInlineLauncherUI();
    });
  }

  const closeBtn = $("btn-snip-close");
  const cancelBtn = $("btn-snip-cancel");
  const backdrop = $("snip-modal-backdrop");
  if (closeBtn) closeBtn.addEventListener("click", closeSnipModal);
  if (cancelBtn) cancelBtn.addEventListener("click", closeSnipModal);
  if (backdrop) backdrop.addEventListener("click", closeSnipModal);

  document.querySelectorAll(".snip-tool-btn[data-snip-tool]").forEach((btn) => {
    btn.addEventListener("click", () => setTool(btn.dataset.snipTool));
  });
  document.querySelectorAll(".snip-mode-btn[data-snip-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.snipMode));
  });

  const brushSlider = $("snip-brush-size");
  if (brushSlider) {
    brushSlider.addEventListener("input", (e) => {
      snipState.brushPx = parseInt(e.target.value, 10) || 32;
      renderModalCanvas();
    });
  }

  const smartEl = $("snip-smart-snap");
  if (smartEl) {
    smartEl.addEventListener("change", () => {
      snipState.smartSnap = smartEl.checked;
      clearPreviewOverlay();
      renderModalCanvas();
      updateModalStatus();
    });
  }

  const autoIsoEl = $("snip-auto-isolate");
  if (autoIsoEl) {
    autoIsoEl.addEventListener("change", () => {
      snipState.autoIsolate = autoIsoEl.checked;
    });
  }

  const undoBtn = $("btn-snip-undo");
  if (undoBtn) {
    undoBtn.addEventListener("click", () => {
      if (!snipState.regions.length) return;
      snipState.regions.pop();
      clearPreviewOverlay();
      renderModalCanvas();
      updateModalStatus();
    });
  }

  const clearBtn = $("btn-snip-clear");
  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      snipState.regions = [];
      clearPreviewOverlay();
      renderModalCanvas();
      updateModalStatus();
    });
  }

  const previewBtn = $("btn-snip-preview");
  if (previewBtn) previewBtn.addEventListener("click", runSnipCutoutPreview);

  const applyBtn = $("btn-snip-apply");
  if (applyBtn) applyBtn.addEventListener("click", () => commitSnips(false));

  const applyRunBtn = $("btn-snip-apply-run");
  if (applyRunBtn) applyRunBtn.addEventListener("click", () => commitSnips(true));

  // Interactive Pointer Drawing on Modal Canvas
  const canvas = $("snip-canvas");
  if (canvas) {
    canvas.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      ev.preventDefault();
      canvas.setPointerCapture(ev.pointerId);
      clearPreviewOverlay();
      const pt = getNormalizedPoint(ev, canvas);
      snipState.drawing = true;
      snipState.startPt = pt;
      snipState.cursorPt = pt;
      snipState.livePoints = [pt];
      renderModalCanvas();
    });

    canvas.addEventListener("pointermove", (ev) => {
      const pt = getNormalizedPoint(ev, canvas);
      snipState.cursorPt = pt;
      if (snipState.drawing) {
        if (snipState.tool === "lasso" || snipState.tool === "brush") {
          const prev = snipState.livePoints[snipState.livePoints.length - 1];
          const dist = prev ? Math.hypot(pt[0] - prev[0], pt[1] - prev[1]) : 1;
          if (dist >= 0.004) {
            snipState.livePoints.push(pt);
          }
        }
      }
      renderModalCanvas();
    });

    const finishStroke = (ev) => {
      if (!snipState.drawing) return;
      const pt = getNormalizedPoint(ev, canvas);
      snipState.drawing = false;

      if (snipState.tool === "rect" && snipState.startPt) {
        const x0 = Math.min(snipState.startPt[0], pt[0]);
        const y0 = Math.min(snipState.startPt[1], pt[1]);
        const bw = Math.abs(pt[0] - snipState.startPt[0]);
        const bh = Math.abs(pt[1] - snipState.startPt[1]);
        if (bw >= 0.015 && bh >= 0.015) {
          snipState.regions.push({
            kind: "rect",
            mode: snipState.mode,
            bbox: [Number(x0.toFixed(4)), Number(y0.toFixed(4)), Number(bw.toFixed(4)), Number(bh.toFixed(4))],
          });
        }
      } else if (snipState.tool === "lasso") {
        if (snipState.livePoints.length >= 3) {
          snipState.regions.push({
            kind: "lasso",
            mode: snipState.mode,
            points: snipState.livePoints.map(([x, y]) => [Number(x.toFixed(4)), Number(y.toFixed(4))]),
          });
        }
      } else if (snipState.tool === "brush") {
        if (snipState.livePoints.length >= 1) {
          snipState.regions.push({
            kind: "brush",
            mode: snipState.mode,
            points: snipState.livePoints.map(([x, y]) => [Number(x.toFixed(4)), Number(y.toFixed(4))]),
            radius: Number(normalizedBrushRadius(canvas).toFixed(4)),
          });
        }
      }

      snipState.startPt = null;
      snipState.livePoints = [];
      renderModalCanvas();
      updateModalStatus();
    };

    canvas.addEventListener("pointerup", finishStroke);
    canvas.addEventListener("pointercancel", finishStroke);
    canvas.addEventListener("pointerleave", () => {
      if (!snipState.drawing) {
        snipState.cursorPt = null;
        renderModalCanvas();
      }
    });
  }

  // Keyboard shortcuts while Snipping Modal is open
  document.addEventListener("keydown", (ev) => {
    if (!snipState.open) return;
    if (ev.key === "Escape") {
      closeSnipModal();
      return;
    }
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
      ev.preventDefault();
      if (snipState.regions.length > 0) {
        snipState.regions.pop();
        clearPreviewOverlay();
        renderModalCanvas();
        updateModalStatus();
      }
      return;
    }
    const k = ev.key.toLowerCase();
    if (k === "b") setTool("rect");
    else if (k === "l") setTool("lasso");
    else if (k === "p") setTool("brush");
    else if (k === "i") setMode("include");
    else if (k === "e") setMode("exclude");
  });

  // Re-sync when new image or sample is loaded in app.js
  window.addEventListener("ternary:source-changed", () => {
    snipState.committedRegions = [];
    snipState.regions = [];
    syncInlineLauncherUI();
  });
  window.addEventListener("ternary:preview-ready", () => {
    const preview = $("input-preview");
    if (preview) {
      preview.addEventListener("load", () => syncInlineLauncherUI(), { once: true });
    }
    requestAnimationFrame(syncInlineLauncherUI);
  });
  window.addEventListener("resize", () => {
    if (snipState.open) renderModalCanvas();
    renderSidebarMiniOverlay();
  });

  syncInlineLauncherUI();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", wireSnipTool);
} else {
  wireSnipTool();
}
