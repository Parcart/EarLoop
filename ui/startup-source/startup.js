(function () {
  const root = document.querySelector("[data-earloop-startup-root]");
  if (!root || root.dataset.startupInitialized === "true") return;
  root.dataset.startupInitialized = "true";

  const lavaCanvas = root.querySelector(".startup-lava-canvas");
  const waveCanvas = root.querySelector(".startup-wave-canvas");
  const statusEl = root.querySelector("[data-startup-status]");
  const detailEl = root.querySelector("[data-startup-detail]");
  const errorTitleEl = root.querySelector("[data-startup-error-title]");
  const errorCopyEl = root.querySelector("[data-startup-error-copy]");
  const technicalEl = root.querySelector("[data-startup-technical]");
  const retryButton = root.querySelector("[data-startup-retry]");
  const logsButton = root.querySelector("[data-startup-logs]");
  const exitButton = root.querySelector("[data-startup-exit]");
  const lctx = lavaCanvas?.getContext("2d");
  const wctx = waveCanvas?.getContext("2d");
  const reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ?? false;
  const query = new URLSearchParams(window.location.search);
  const visualDebug = window.earloopDesktop?.flags?.startupVisualDebug || query.get("startupVisualDebug") === "1";
  const showDebugPanel = query.get("startupDebugPanel") !== "0";
  const fixedStatusPhase = query.get("startupStatus");
  const fixedTimeValue = window.earloopDesktop?.flags?.startupFixedTime ?? query.get("startupFixedTime");
  const fixedTime = fixedTimeValue === null || fixedTimeValue === undefined ? null : Number(fixedTimeValue);
  const preset = window.EARLOOP_STARTUP_PRESET || {};
  const state = { ...preset, error: false };

  let width = 1;
  let height = 1;
  let dpr = 1;
  let frameId = 0;
  let destroyed = false;
  let lastWaveFrameAt = 0;
  let lastLavaFrameAt = 0;
  let latestSequence = -1;
  let latestRunId = null;
  let latestPhaseRank = -1;
  let lastStatus = null;
  let unsubscribeStartupStatus = null;
  let unsubscribeWindowInteraction = null;
  let windowInteraction = "idle";
  let xCoords = new Float32Array(0);
  let zCoords = new Float32Array(0);
  let projectedPoints = new Float32Array(0);
  let depthStyles = [];
  const metrics = {
    startedAt: performance.now(),
    waveFrames: 0,
    lavaFrames: 0,
    waveDrawTotalMs: 0,
    lavaDrawTotalMs: 0,
    maxFrameTimeMs: 0,
    lastFrameAt: 0,
  };
  const phaseRanks = {
    window_initializing: 0,
    backend_initializing: 1,
    ml_worker_starting: 2,
    ml_worker_waiting: 3,
    audio_worker_starting: 4,
    audio_worker_waiting: 5,
    audio_profile_syncing: 6,
    interface_loading: 7,
    interface_initializing: 8,
    audio_environment_checking: 9,
    audio_setup_required: 10,
    ready: 11,
    error: 12,
  };

  function recordDiagnostic(name, detail) {
    window.earloopStartupDiagnostics ??= [];
    window.earloopStartupDiagnostics.push({ name, at: performance.now(), detail });
  }

  function rgba(color, alpha) {
    return `rgba(${color[0]},${color[1]},${color[2]},${alpha})`;
  }

  function rebuildMeshCache() {
    const cols = Math.min(64, Math.round(state.waveDensity));
    const rows = Math.min(24, Math.round(state.waveLines));
    const spanX = Math.max(width * 1.25, 1100);
    xCoords = new Float32Array(cols);
    zCoords = new Float32Array(rows);
    projectedPoints = new Float32Array(rows * cols * 3);
    depthStyles = new Array(rows);
    for (let c = 0; c < cols; c += 1) {
      xCoords[c] = -spanX / 2 + (c / (cols - 1)) * spanX;
    }
    for (let r = 0; r < rows; r += 1) {
      const depthRatio = r / (rows - 1);
      zCoords[r] = -state.waveDepth / 2 + depthRatio * state.waveDepth;
      depthStyles[r] = {
        depthRatio,
        hue: 28 + depthRatio * 250,
        light: 66 + depthRatio * 12,
        lineWidth: 0.55 + depthRatio * 1.15,
      };
    }
  }

  function resize() {
    const rect = root.getBoundingClientRect();
    width = Math.max(1, Math.floor(rect.width));
    height = Math.max(1, Math.floor(rect.height));
    dpr = Math.min(window.devicePixelRatio || 1, 1.25);
    for (const canvas of [lavaCanvas, waveCanvas]) {
      if (!canvas) continue;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    }
    lctx?.setTransform(dpr, 0, 0, dpr, 0, 0);
    wctx?.setTransform(dpr, 0, 0, dpr, 0, 0);
    root.style.setProperty("--startup-title-size", `${state.titleSize}px`);
    root.style.setProperty("--startup-title-y", `${state.titleY}px`);
    root.style.setProperty("--startup-title-glow", String(state.titleGlow));
    root.style.setProperty("--startup-vignette", String(state.vignette));
    root.style.setProperty("--startup-grain", String(state.grain));
    rebuildMeshCache();
    draw(fixedTime ?? performance.now());
  }

  function drawLava(time) {
    if (!lctx) return;
    const startedAt = performance.now();
    lctx.clearRect(0, 0, width, height);
    const intensity = state.error ? state.lavaIntensity * 0.74 : state.lavaIntensity;
    if (intensity <= 0.001) return;
    const cx = width * (0.5 + state.lavaX);
    const cy = height * (0.46 + state.lavaY);
    const base = Math.min(width, height) * 0.32 * state.lavaScale;
    const speed = state.error ? state.lavaSpeed * 0.42 : state.lavaSpeed;
    const mix = state.lavaColorMix;
    const cyan = [0, 188, 255];
    const blue = [26, 104, 255];
    const purple = [159, 44, 230];
    const magenta = [255, 55, 164];
    const blobs = state.error
      ? [
          { ox: -0.1, oy: -0.08, r: 0.72, col: [255, 98, 118], phase: 0 },
          { ox: 0.04, oy: -0.18, r: 0.58, col: [95, 76, 255], phase: 1.4 },
          { ox: 0.16, oy: 0.02, r: 0.45, col: [198, 70, 160], phase: 2.2 },
          { ox: -0.15, oy: 0.18, r: 0.52, col: [255, 128, 132], phase: 3.1 },
          { ox: 0.03, oy: 0.24, r: 0.42, col: [120, 180, 255], phase: 4 },
        ]
      : [
          { ox: -0.1, oy: -0.08, r: 0.72, col: cyan, phase: 0 },
          { ox: 0.04, oy: -0.18, r: 0.58, col: blue, phase: 1.4 },
          { ox: 0.16, oy: 0.02, r: 0.45, col: magenta, phase: 2.2 },
          { ox: -0.15, oy: 0.18, r: 0.52, col: purple, phase: 3.1 },
          { ox: 0.03, oy: 0.24, r: 0.42, col: cyan, phase: 4 },
        ];

    lctx.save();
    lctx.globalCompositeOperation = "screen";
    lctx.filter = `blur(${state.lavaBlur}px)`;
    for (const blob of blobs) {
      const wobbleX = Math.sin(time * 0.0011 * speed + blob.phase) * base * 0.1;
      const wobbleY = Math.cos(time * 0.00086 * speed + blob.phase * 1.3) * base * 0.12;
      const x = cx + blob.ox * base * 2 + wobbleX;
      const y = cy + blob.oy * base * 2 * state.lavaStretch + wobbleY;
      const rx = base * blob.r * (1 + Math.sin(time * 0.00072 * speed + blob.phase) * 0.12);
      const ry = rx * state.lavaStretch * (1 + Math.cos(time * 0.00061 * speed + blob.phase) * 0.1);
      lctx.save();
      lctx.translate(x, y);
      lctx.scale(1, ry / rx);
      const gradient = lctx.createRadialGradient(0, 0, 0, 0, 0, rx);
      let color = blob.col;
      if (!state.error && (color === purple || color === magenta)) {
        color = [
          Math.round(color[0] * (0.75 + mix * 0.25)),
          Math.round(color[1] * (0.9 + mix * 0.1)),
          Math.round(color[2]),
        ];
      }
      gradient.addColorStop(0, rgba(color, 0.48 * intensity));
      gradient.addColorStop(0.45, rgba(color, 0.28 * intensity));
      gradient.addColorStop(1, rgba(color, 0));
      lctx.fillStyle = gradient;
      lctx.beginPath();
      lctx.arc(0, 0, rx, 0, Math.PI * 2);
      lctx.fill();
      lctx.restore();
    }
    lctx.filter = `blur(${Math.max(8, state.lavaBlur * 0.35)}px)`;
    const core = lctx.createRadialGradient(cx, cy, 0, cx, cy, base * 0.92);
    const coreColor = [Math.round(20 + 35 * (1 - mix)), Math.round(120 + 80 * (1 - mix)), 255];
    core.addColorStop(0, rgba(coreColor, 0.34 * intensity));
    core.addColorStop(0.55, rgba(coreColor, 0.14 * intensity));
    core.addColorStop(1, rgba(coreColor, 0));
    lctx.fillStyle = core;
    lctx.beginPath();
    lctx.arc(cx, cy, base * 0.92, 0, Math.PI * 2);
    lctx.fill();
    lctx.restore();
    metrics.lavaFrames += 1;
    metrics.lavaDrawTotalMs += performance.now() - startedAt;
  }

  function rotatePoint(x, y, z, tilt, yaw) {
    const ry = yaw * Math.PI / 180;
    const rx = tilt * Math.PI / 180;
    const x1 = x * Math.cos(ry) - z * Math.sin(ry);
    const z1 = x * Math.sin(ry) + z * Math.cos(ry);
    const y2 = y * Math.cos(rx) - z1 * Math.sin(rx);
    const z2 = y * Math.sin(rx) + z1 * Math.cos(rx);
    return [x1, y2, z2];
  }

  function project(x, y, z) {
    const camera = state.wavePerspective;
    const scale = camera / Math.max(80, z + camera);
    return [width / 2 + x * scale, height * state.waveY + y * scale, scale];
  }

  function waveHeightAt(x, z, time) {
    const amplitude = state.waveAmplitude;
    return (
      Math.sin(x * 0.008 + time * 0.0011) * amplitude * 0.46
      + Math.sin(z * 0.015 - time * 0.00145) * amplitude * 0.32
      + Math.cos((x + z) * 0.007 + time * 0.00082) * amplitude * 0.24
    );
  }

  function drawWaveMesh(time) {
    if (!wctx) return;
    const startedAt = performance.now();
    wctx.clearRect(0, 0, width, height);
    const opacity = state.error ? state.waveOpacity * 0.64 : state.waveOpacity;
    if (opacity <= 0.001) return;
    const cols = Math.min(64, Math.round(state.waveDensity));
    const rows = Math.min(24, Math.round(state.waveLines));
    const speedTime = time * (state.error ? state.waveSpeed * 0.38 : state.waveSpeed);

    for (let r = 0; r < rows; r += 1) {
      const z = zCoords[r];
      for (let c = 0; c < cols; c += 1) {
        const x = xCoords[c];
        const rotated = rotatePoint(x, waveHeightAt(x, z, speedTime), z, state.waveTilt, state.waveYaw);
        const point = project(rotated[0], rotated[1], rotated[2]);
        const offset = (r * cols + c) * 3;
        projectedPoints[offset] = point[0];
        projectedPoints[offset + 1] = point[1];
        projectedPoints[offset + 2] = point[2];
      }
    }

    wctx.save();
    wctx.globalCompositeOperation = "screen";
    wctx.lineCap = "round";
    wctx.lineJoin = "round";
    for (let r = 0; r < rows; r += 1) {
      const style = depthStyles[r];
      const alpha = opacity * (0.12 + style.depthRatio * 0.62);
      const hue = state.error ? 350 + style.depthRatio * 45 : style.hue;
      wctx.strokeStyle = `hsla(${hue}, 94%, ${style.light}%, ${alpha})`;
      wctx.lineWidth = style.lineWidth;
      wctx.shadowColor = `hsla(${hue}, 100%, 72%, ${Math.min(0.5, alpha * 0.5 * state.waveGlow)})`;
      wctx.shadowBlur = 12 * state.waveGlow;
      wctx.beginPath();
      for (let c = 0; c < cols; c += 1) {
        const offset = (r * cols + c) * 3;
        if (c === 0) wctx.moveTo(projectedPoints[offset], projectedPoints[offset + 1]);
        else wctx.lineTo(projectedPoints[offset], projectedPoints[offset + 1]);
      }
      wctx.stroke();
    }

    for (let c = 0; c < cols; c += 3) {
      const ratio = c / (cols - 1);
      wctx.strokeStyle = `rgba(199,154,255,${opacity * (0.06 + 0.12 * Math.sin(ratio * Math.PI))})`;
      wctx.lineWidth = 0.55;
      wctx.shadowBlur = 0;
      wctx.beginPath();
      for (let r = 0; r < rows; r += 1) {
        const offset = (r * cols + c) * 3;
        if (r === 0) wctx.moveTo(projectedPoints[offset], projectedPoints[offset + 1]);
        else wctx.lineTo(projectedPoints[offset], projectedPoints[offset + 1]);
      }
      wctx.stroke();
    }

    wctx.shadowBlur = 0;
    for (let r = 0; r < rows; r += 1) {
      const style = depthStyles[r];
      const hue = state.error ? 350 + style.depthRatio * 45 : 30 + style.depthRatio * 255;
      for (let c = r % 2; c < cols; c += 2) {
        const offset = (r * cols + c) * 3;
        const sx = projectedPoints[offset];
        const sy = projectedPoints[offset + 1];
        const scale = projectedPoints[offset + 2];
        if (sx < -20 || sx > width + 20 || sy < -20 || sy > height + 20) continue;
        const alpha = opacity * (0.1 + style.depthRatio * 0.52);
        const radius = Math.max(0.45, Math.min(2.2, 0.72 * scale + style.depthRatio * 0.8));
        wctx.fillStyle = `hsla(${hue}, 98%, 74%, ${alpha})`;
        wctx.beginPath();
        wctx.arc(sx, sy, radius, 0, Math.PI * 2);
        wctx.fill();
      }
    }

    const glow = wctx.createLinearGradient(0, height * state.waveY - 120, 0, height);
    glow.addColorStop(0, "rgba(160,87,255,0)");
    glow.addColorStop(0.32, `rgba(110,68,255,${0.07 * opacity})`);
    glow.addColorStop(0.7, `rgba(255,102,181,${0.045 * opacity})`);
    glow.addColorStop(1, "rgba(0,0,0,0)");
    wctx.fillStyle = glow;
    wctx.fillRect(0, height * 0.4, width, height * 0.6);
    wctx.restore();
    metrics.waveFrames += 1;
    metrics.waveDrawTotalMs += performance.now() - startedAt;
  }

  function draw(time) {
    drawLava(time);
    drawWaveMesh(time);
  }

  function animate(time) {
    if (destroyed) return;
    if (metrics.lastFrameAt) metrics.maxFrameTimeMs = Math.max(metrics.maxFrameTimeMs, time - metrics.lastFrameAt);
    metrics.lastFrameAt = time;
    if (!lastWaveFrameAt || time - lastWaveFrameAt >= 1000 / 24) {
      lastWaveFrameAt = time;
      drawWaveMesh(time);
    }
    if (!lastLavaFrameAt || time - lastLavaFrameAt >= 1000 / 12) {
      lastLavaFrameAt = time;
      drawLava(time);
    }
    if (metrics.waveFrames % 30 === 0) {
      root.dataset.waveFrameCount = String(metrics.waveFrames);
      root.dataset.lavaFrameCount = String(metrics.lavaFrames);
      root.dataset.averageWaveDrawMs = String(metrics.waveDrawTotalMs / Math.max(1, metrics.waveFrames));
      root.dataset.averageLavaDrawMs = String(metrics.lavaDrawTotalMs / Math.max(1, metrics.lavaFrames));
      root.dataset.maxFrameTimeMs = String(metrics.maxFrameTimeMs);
    }
    frameId = window.requestAnimationFrame(animate);
  }

  function setStatus(status) {
    if (!status || typeof status !== "object") return;
    if (visualDebug && fixedStatusPhase && status.phase !== fixedStatusPhase) return;
    const sequence = Number(status.sequence);
    if (status.runId && status.runId !== latestRunId) {
      latestRunId = status.runId;
      latestSequence = -1;
      latestPhaseRank = -1;
    }
    const phaseRank = phaseRanks[status.phase] ?? latestPhaseRank;
    if ((!status.runId || status.runId === latestRunId) && phaseRank < latestPhaseRank) return;
    if (Number.isFinite(sequence)) {
      if (sequence < latestSequence) return;
      latestSequence = sequence;
    }
    lastStatus = status;
    latestPhaseRank = Math.max(latestPhaseRank, phaseRank);
    const isError = status.phase === "error";
    state.error = isError;
    root.dataset.startupPhase = status.phase || "loading";
    if (Number.isFinite(sequence)) root.dataset.startupSequence = String(sequence);
    document.body.dataset.startupState = isError ? "error" : "loading";
    if (statusEl) statusEl.textContent = status.title || (isError ? "Не удалось запустить EarLoop" : "Запускаем EarLoop…");
    if (detailEl) detailEl.textContent = status.detail || "";
    if (errorTitleEl) errorTitleEl.textContent = status.title || "Не удалось запустить EarLoop";
    if (errorCopyEl) errorCopyEl.textContent = status.detail || "Повторите запуск или откройте логи для диагностики.";
    if (technicalEl) {
      technicalEl.textContent = [
        `phase: ${status.failedPhase || status.phase || "-"}`,
        `errorCode: ${status.errorCode || "-"}`,
        `message: ${status.technicalDetails || status.detail || "-"}`,
        `logsDir: ${status.logsDir || "-"}`,
      ].join("\n");
    }
    window.dispatchEvent(new CustomEvent("earloop:app-startup-status", { detail: status }));
  }

  function getDiagnostics() {
    const elapsedSeconds = Math.max(0.001, (performance.now() - metrics.startedAt) / 1000);
    return {
      active: !destroyed,
      width,
      height,
      dpr,
      canvasInstances: [lavaCanvas, waveCanvas].filter(Boolean).length,
      waveFps: metrics.waveFrames / elapsedSeconds,
      lavaFps: metrics.lavaFrames / elapsedSeconds,
      averageWaveDrawMs: metrics.waveFrames ? metrics.waveDrawTotalMs / metrics.waveFrames : 0,
      averageLavaDrawMs: metrics.lavaFrames ? metrics.lavaDrawTotalMs / metrics.lavaFrames : 0,
      maxFrameTimeMs: metrics.maxFrameTimeMs,
      preset: { ...preset },
      status: lastStatus,
      fixedTime: Number.isFinite(fixedTime) ? fixedTime : null,
    };
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    if (frameId) window.cancelAnimationFrame(frameId);
    window.removeEventListener("resize", resize);
    document.removeEventListener("visibilitychange", handleVisibilityChange);
    unsubscribeStartupStatus?.();
    unsubscribeStartupStatus = null;
    unsubscribeWindowInteraction?.();
    unsubscribeWindowInteraction = null;
    root.dataset.startupInitialized = "false";
  }

  function handleVisibilityChange() {
    if (document.visibilityState === "hidden" || windowInteraction !== "idle") {
      if (frameId) window.cancelAnimationFrame(frameId);
      frameId = 0;
      return;
    }
    if (!destroyed && !frameId && !reducedMotion && !Number.isFinite(fixedTime)) {
      metrics.lastFrameAt = 0;
      lastWaveFrameAt = 0;
      lastLavaFrameAt = 0;
      frameId = window.requestAnimationFrame(animate);
    }
  }

  function handleWindowInteractionChange(state) {
    windowInteraction = state === "moving" || state === "resizing" ? state : "idle";
    root.dataset.windowInteraction = windowInteraction;
    handleVisibilityChange();
  }

  retryButton?.addEventListener("click", async () => {
    retryButton.disabled = true;
    try {
      await window.earloopDesktop?.startup?.retryAppStartup?.();
    } finally {
      retryButton.disabled = false;
    }
  });
  logsButton?.addEventListener("click", () => window.earloopDesktop?.startup?.openStartupLogs?.());
  exitButton?.addEventListener("click", () => window.earloopDesktop?.startup?.exitApplication?.());

  window.addEventListener("resize", resize);
  document.addEventListener("visibilitychange", handleVisibilityChange);
  unsubscribeStartupStatus = window.earloopDesktop?.startup?.onAppStartupStatus?.(setStatus) ?? null;
  unsubscribeWindowInteraction = window.earloopDesktop?.windowControls?.onInteractionChange?.(handleWindowInteractionChange) ?? null;
  void (window.earloopDesktop?.startup?.getAppStartupStatus?.()
    ?? window.earloopDesktop?.startup?.getCurrentStatus?.())?.then((status) => {
      if (status) setStatus(status);
    });
  resize();
  recordDiagnostic("startup_animation_started", { fixedTime: Number.isFinite(fixedTime) ? fixedTime : null });

  if (visualDebug) {
    root.dataset.startupVisualDebug = "true";
  }
  if (visualDebug && showDebugPanel) {
    const panel = document.createElement("pre");
    panel.className = "startup-debug-panel";
    panel.textContent = JSON.stringify(preset, null, 2);
    root.appendChild(panel);
  }
  if (!reducedMotion && !Number.isFinite(fixedTime)) {
    frameId = window.requestAnimationFrame(animate);
  }

  window.earloopStartupSplash = {
    setStatus,
    getStatus: () => lastStatus,
    getDiagnostics,
    destroy,
    fadeOutAndRemove(delayMs = 260) {
      if (visualDebug) return;
      root.classList.add("startup-fadeout");
      window.setTimeout(() => {
        destroy();
        root.remove();
      }, delayMs);
    },
  };
})();
