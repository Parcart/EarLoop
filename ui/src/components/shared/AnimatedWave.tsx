import { useEffect, useRef } from "react";

import type { WaveGlowMode, WavePreset, WaveQualityPreset, WaveRenderProfile } from "@/lib/types/ui";

type AnimatedWaveProps = {
  enabled: boolean;
  isPlaying: boolean;
  preset: WavePreset;
  running: boolean;
  glowMode: WaveGlowMode;
  qualityPreset: WaveQualityPreset;
  renderProfile: WaveRenderProfile;
};

let waveMountCount = 0;

const scenePreset = {
  lavaIntensity: 0.63,
  lavaScale: 1.48,
  lavaBlur: 18,
  lavaSpeed: 0.77,
  lavaStretch: 0.55,
  lavaColorMix: 1,
  lavaX: 0,
  lavaY: 0.02,
  waveOpacity: 1.15,
  waveAmplitude: 132,
  waveDepth: 595,
  wavePerspective: 817,
  waveTilt: -18,
  waveYaw: 0,
  waveDensity: 80,
  waveLines: 31,
  waveSpeed: 0.64,
  waveGlow: 1.81,
  waveY: 0.66,
} as const;

function rgba(color: readonly number[], alpha: number) {
  return `rgba(${color[0]},${color[1]},${color[2]},${alpha})`;
}

function resizeCanvas(
  canvas: HTMLCanvasElement,
  context: CanvasRenderingContext2D,
  width: number,
  height: number,
  targetDpr: number,
) {
  const dpr = Math.min(window.devicePixelRatio || 1, targetDpr);
  canvas.width = Math.max(1, Math.floor(width * dpr));
  canvas.height = Math.max(1, Math.floor(height * dpr));
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
}

export function AnimatedWave({ enabled, isPlaying, preset, running, glowMode, qualityPreset, renderProfile }: AnimatedWaveProps) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const lavaRef = useRef<HTMLCanvasElement | null>(null);
  const waveRef = useRef<HTMLCanvasElement | null>(null);
  const enabledRef = useRef(enabled);
  const playingRef = useRef(isPlaying);
  const runningRef = useRef(running);
  const glowModeRef = useRef(glowMode);
  const qualityPresetRef = useRef(qualityPreset);
  const renderProfileRef = useRef(renderProfile);
  const resumeRef = useRef<(() => void) | null>(null);
  const pauseRef = useRef<(() => void) | null>(null);
  const renderRef = useRef<(() => void) | null>(null);
  const processingRef = useRef({ mix: enabled ? 1 : 0, target: enabled ? 1 : 0 });
  const phaseRef = useRef({ lava: 0, wave: 0, last: 0, lastLavaPaint: 0, lastWavePaint: 0 });

  useEffect(() => {
    enabledRef.current = enabled;
    playingRef.current = isPlaying;
    processingRef.current.target = enabled ? 1 : 0;
    glowModeRef.current = glowMode;
    qualityPresetRef.current = qualityPreset;
    renderProfileRef.current = renderProfile;
    if (runningRef.current) renderRef.current?.();
  }, [enabled, glowMode, isPlaying, qualityPreset, renderProfile]);

  useEffect(() => {
    const stage = stageRef.current;
    const lavaCanvas = lavaRef.current;
    const waveCanvas = waveRef.current;
    if (!stage || !lavaCanvas || !waveCanvas) return;

    const lavaContext = lavaCanvas.getContext("2d");
    const waveContext = waveCanvas.getContext("2d");
    if (!lavaContext || !waveContext) return;

    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    const qualityForProfile = (profile: WaveRenderProfile) => profile === "home"
      ? qualityPresetRef.current === "legacy"
        ? {
            waveFps: 45,
            lavaFps: 24,
            waveDpr: 1.5,
            lavaDpr: 1,
            cols: Math.round(scenePreset.waveDensity),
            rows: Math.round(scenePreset.waveLines),
            pointStep: 1,
            drawLava: true,
          }
        : {
            waveFps: 30,
            lavaFps: 12,
            waveDpr: 1.25,
            lavaDpr: 1,
            cols: 64,
            rows: 24,
            pointStep: 2,
            drawLava: true,
          }
      : {
      waveFps: 22,
      lavaFps: 0,
      waveDpr: 1.25,
      lavaDpr: 1,
      cols: 44,
      rows: 18,
      pointStep: 3,
      drawLava: false,
    };

    let width = 1;
    let height = 1;
    let xCoords = new Float32Array(0);
    let zCoords = new Float32Array(0);
    let projectedPoints = new Float32Array(0);
    let depthStyles: Array<{ depthRatio: number; hue: number; light: number; lineWidth: number }> = [];
    let animationFrame: number | null = null;
    let resizeFrame: number | null = null;
    let resizeCount = 0;
    let sizeDirty = false;
    let lastPerformanceCheck = performance.now();
    let frameCostTotal = 0;
    let frameCostSamples = 0;
    let paintedWaveFrames = 0;
    let paintedLavaFrames = 0;
    let diagnosticsStartedAt = performance.now();
    let lastDiagnosticsAt = 0;
    let cachedProfile = renderProfileRef.current;
    let cachedQualityPreset = qualityPresetRef.current;

    waveMountCount += 1;

    const updateDiagnostics = (force = false) => {
      const now = performance.now();
      if (!force && now - lastDiagnosticsAt < 1000) return;
      lastDiagnosticsAt = now;
      stage.dataset.rafActive = String(animationFrame !== null);
      stage.dataset.resizeCount = String(resizeCount);
      stage.dataset.mountCount = String(waveMountCount);
      stage.dataset.phaseWave = String(phaseRef.current.wave);
      if (!import.meta.env.DEV) return;
      const diagnosticWindow = window as Window & { __earloopWaveDiagnostics?: Record<string, unknown> };
      const quality = qualityForProfile(renderProfileRef.current);
      const elapsedSeconds = Math.max(0.001, (now - diagnosticsStartedAt) / 1000);
      diagnosticWindow.__earloopWaveDiagnostics = {
        ...(diagnosticWindow.__earloopWaveDiagnostics ?? {}),
        screen: renderProfileRef.current === "home" ? "home" : "non-home",
        renderProfile: renderProfileRef.current,
        backgroundMode: runningRef.current ? "dynamic" : "paused",
        glowMode: renderProfileRef.current === "home" ? glowModeRef.current : "off",
        qualityPreset: qualityPresetRef.current,
        activeRafCount: animationFrame !== null ? 1 : 0,
        waveFps: Number((paintedWaveFrames / elapsedSeconds).toFixed(1)),
        lavaFps: Number((paintedLavaFrames / elapsedSeconds).toFixed(1)),
        glowFps: renderProfileRef.current === "home" && glowModeRef.current === "cheap"
          ? Number((paintedWaveFrames / elapsedSeconds).toFixed(1))
          : 0,
        canvasCount: stage.querySelectorAll("canvas").length,
        canvasCssSize: { width, height },
        canvasBackingSize: { width: waveCanvas.width, height: waveCanvas.height },
        dpr: Math.min(window.devicePixelRatio || 1, quality.waveDpr),
        resizeCount,
        averageFrameMs: frameCostSamples ? Number((frameCostTotal / frameCostSamples).toFixed(2)) : 0,
        mountCount: waveMountCount,
      };
    };

    const rebuildCache = () => {
      const quality = qualityForProfile(renderProfileRef.current);
      const cols = quality.cols;
      const rows = quality.rows;
      const spanX = Math.max(width * 1.25, 1100);
      if (xCoords.length !== cols) xCoords = new Float32Array(cols);
      if (zCoords.length !== rows) zCoords = new Float32Array(rows);
      if (projectedPoints.length !== rows * cols * 3) projectedPoints = new Float32Array(rows * cols * 3);
      if (depthStyles.length !== rows) depthStyles = new Array(rows);

      for (let column = 0; column < cols; column += 1) {
        xCoords[column] = -spanX / 2 + (column / Math.max(1, cols - 1)) * spanX;
      }

      for (let row = 0; row < rows; row += 1) {
        const depthRatio = row / Math.max(1, rows - 1);
        zCoords[row] = -scenePreset.waveDepth / 2 + depthRatio * scenePreset.waveDepth;
        depthStyles[row] = {
          depthRatio,
          hue: 28 + depthRatio * 250,
          light: 66 + depthRatio * 12,
          lineWidth: 0.55 + depthRatio * 1.15,
        };
      }
    };

    const updateSize = (force = false) => {
      const rect = stage.getBoundingClientRect();
      const nextWidth = Math.max(1, Math.floor(rect.width));
      const nextHeight = Math.max(1, Math.floor(rect.height));
      if (!force && Math.abs(width - nextWidth) < 2 && Math.abs(height - nextHeight) < 2) {
        sizeDirty = false;
        return false;
      }
      width = nextWidth;
      height = nextHeight;
      const quality = qualityForProfile(renderProfileRef.current);
      resizeCanvas(waveCanvas, waveContext, width, height, quality.waveDpr);
      resizeCanvas(lavaCanvas, lavaContext, width, height, quality.lavaDpr);
      rebuildCache();
      resizeCount += 1;
      sizeDirty = false;
      updateDiagnostics();
      return true;
    };

    const drawLava = (phaseTime: number) => {
      lavaContext.clearRect(0, 0, width, height);
      if (!qualityForProfile(renderProfileRef.current).drawLava) return;

      const intensity = scenePreset.lavaIntensity * (0.28 + processingRef.current.mix * 0.72);
      if (intensity <= 0.001) return;

      const centerX = width * (0.5 + scenePreset.lavaX);
      const centerY = height * (0.46 + scenePreset.lavaY);
      const base = Math.min(width, height) * 0.32 * scenePreset.lavaScale;
      const mix = scenePreset.lavaColorMix;
      const cyan = [0, 188, 255] as const;
      const blue = [26, 104, 255] as const;
      const purple = [159, 44, 230] as const;
      const magenta = [255, 55, 164] as const;
      const blobs = [
        { ox: -0.10, oy: -0.08, radius: 0.72, color: cyan, phase: 0 },
        { ox: 0.04, oy: -0.18, radius: 0.58, color: blue, phase: 1.4 },
        { ox: 0.16, oy: 0.02, radius: 0.45, color: magenta, phase: 2.2 },
        { ox: -0.15, oy: 0.18, radius: 0.52, color: purple, phase: 3.1 },
        { ox: 0.03, oy: 0.24, radius: 0.42, color: cyan, phase: 4 },
      ];

      lavaContext.save();
      lavaContext.globalCompositeOperation = "screen";
      lavaContext.filter = `blur(${scenePreset.lavaBlur}px)`;

      for (const blob of blobs) {
        const wobbleX = Math.sin(phaseTime * 0.0011 + blob.phase) * base * 0.10;
        const wobbleY = Math.cos(phaseTime * 0.00086 + blob.phase * 1.3) * base * 0.12;
        const x = centerX + blob.ox * base * 2 + wobbleX;
        const y = centerY + blob.oy * base * 2 * scenePreset.lavaStretch + wobbleY;
        const radiusX = base * blob.radius * (1 + Math.sin(phaseTime * 0.00072 + blob.phase) * 0.12);
        const radiusY = radiusX * scenePreset.lavaStretch * (1 + Math.cos(phaseTime * 0.00061 + blob.phase) * 0.10);

        lavaContext.save();
        lavaContext.translate(x, y);
        lavaContext.scale(1, radiusY / radiusX);
        const gradient = lavaContext.createRadialGradient(0, 0, 0, 0, 0, radiusX);
        let color: readonly number[] = blob.color;
        if (blob.color === purple || blob.color === magenta) {
          color = [
            Math.round(blob.color[0] * (0.75 + mix * 0.25)),
            Math.round(blob.color[1] * (0.9 + mix * 0.1)),
            Math.round(blob.color[2]),
          ];
        }
        gradient.addColorStop(0, rgba(color, 0.48 * intensity));
        gradient.addColorStop(0.45, rgba(color, 0.28 * intensity));
        gradient.addColorStop(1, rgba(color, 0));
        lavaContext.fillStyle = gradient;
        lavaContext.beginPath();
        lavaContext.arc(0, 0, radiusX, 0, Math.PI * 2);
        lavaContext.fill();
        lavaContext.restore();
      }

      lavaContext.filter = `blur(${Math.max(8, scenePreset.lavaBlur * 0.35)}px)`;
      const core = lavaContext.createRadialGradient(centerX, centerY, 0, centerX, centerY, base * 0.92);
      const coreColor = [Math.round(20 + 35 * (1 - mix)), Math.round(120 + 80 * (1 - mix)), 255];
      core.addColorStop(0, rgba(coreColor, 0.34 * intensity));
      core.addColorStop(0.55, rgba(coreColor, 0.14 * intensity));
      core.addColorStop(1, rgba(coreColor, 0));
      lavaContext.fillStyle = core;
      lavaContext.beginPath();
      lavaContext.arc(centerX, centerY, base * 0.92, 0, Math.PI * 2);
      lavaContext.fill();
      lavaContext.restore();
    };

    const rotatePoint = (x: number, y: number, z: number) => {
      const yaw = scenePreset.waveYaw * Math.PI / 180;
      const tilt = scenePreset.waveTilt * Math.PI / 180;
      const rotatedX = x * Math.cos(yaw) - z * Math.sin(yaw);
      const rotatedZ = x * Math.sin(yaw) + z * Math.cos(yaw);
      const rotatedY = y * Math.cos(tilt) - rotatedZ * Math.sin(tilt);
      const depth = y * Math.sin(tilt) + rotatedZ * Math.cos(tilt);
      return [rotatedX, rotatedY, depth] as const;
    };

    const project = (x: number, y: number, z: number) => {
      const scale = scenePreset.wavePerspective / Math.max(80, z + scenePreset.wavePerspective);
      return [width / 2 + x * scale, height * scenePreset.waveY + y * scale, scale] as const;
    };

    const waveHeightAt = (x: number, z: number, time: number) => {
      const amplitude = scenePreset.waveAmplitude * (0.68 + processingRef.current.mix * 0.32);
      return (
        Math.sin(x * 0.008 + time * 0.0011) * amplitude * 0.46
        + Math.sin(z * 0.015 - time * 0.00145) * amplitude * 0.32
        + Math.cos((x + z) * 0.007 + time * 0.00082) * amplitude * 0.24
      );
    };

    const drawWaveMesh = (phaseTime: number) => {
      const startedAt = performance.now();
      waveContext.clearRect(0, 0, width, height);
      const opacity = scenePreset.waveOpacity * (0.48 + processingRef.current.mix * 0.52);
      const quality = qualityForProfile(renderProfileRef.current);
      const cols = quality.cols;
      const rows = quality.rows;

      for (let row = 0; row < rows; row += 1) {
        const z = zCoords[row];
        for (let column = 0; column < cols; column += 1) {
          const x = xCoords[column];
          const rotated = rotatePoint(x, waveHeightAt(x, z, phaseTime), z);
          const point = project(rotated[0], rotated[1], rotated[2]);
          const offset = (row * cols + column) * 3;
          projectedPoints[offset] = point[0];
          projectedPoints[offset + 1] = point[1];
          projectedPoints[offset + 2] = point[2];
        }
      }

      waveContext.save();
      waveContext.globalCompositeOperation = "screen";
      waveContext.lineCap = "round";
      waveContext.lineJoin = "round";

      const traceRow = (row: number) => {
        waveContext.beginPath();
        for (let column = 0; column < cols; column += 1) {
          const offset = (row * cols + column) * 3;
          if (column === 0) waveContext.moveTo(projectedPoints[offset], projectedPoints[offset + 1]);
          else waveContext.lineTo(projectedPoints[offset], projectedPoints[offset + 1]);
        }
      };

      for (let row = 0; row < rows; row += 1) {
        const style = depthStyles[row];
        const alpha = opacity * (0.12 + style.depthRatio * 0.62);
        if (renderProfileRef.current === "home" && glowModeRef.current === "cheap" && processingRef.current.mix > 0.02) {
          waveContext.shadowBlur = 0;
          waveContext.strokeStyle = `hsla(${style.hue},100%,72%,${alpha * 0.13 * processingRef.current.mix * scenePreset.waveGlow})`;
          waveContext.lineWidth = style.lineWidth + 1.6;
          traceRow(row);
          waveContext.stroke();
        }
        waveContext.strokeStyle = `hsla(${style.hue},94%,${style.light}%,${alpha})`;
        waveContext.lineWidth = style.lineWidth;
        traceRow(row);
        waveContext.stroke();
      }

      for (let column = 0; column < cols; column += 2) {
        const ratio = column / Math.max(1, cols - 1);
        waveContext.strokeStyle = `rgba(199,154,255,${opacity * (0.06 + 0.12 * Math.sin(ratio * Math.PI))})`;
        waveContext.lineWidth = 0.55;
        waveContext.beginPath();
        for (let row = 0; row < rows; row += 1) {
          const offset = (row * cols + column) * 3;
          if (row === 0) waveContext.moveTo(projectedPoints[offset], projectedPoints[offset + 1]);
          else waveContext.lineTo(projectedPoints[offset], projectedPoints[offset + 1]);
        }
        waveContext.stroke();
      }

      for (let row = 0; row < rows; row += 1) {
        const style = depthStyles[row];
        const hue = 30 + style.depthRatio * 255;
        for (let column = row % quality.pointStep; column < cols; column += quality.pointStep) {
          const offset = (row * cols + column) * 3;
          const screenX = projectedPoints[offset];
          const screenY = projectedPoints[offset + 1];
          const scale = projectedPoints[offset + 2];
          if (screenX < -20 || screenX > width + 20 || screenY < -20 || screenY > height + 20) continue;
          const alpha = opacity * (0.10 + style.depthRatio * 0.52);
          const radius = Math.max(0.45, Math.min(2.2, 0.72 * scale + style.depthRatio * 0.8));
          waveContext.fillStyle = `hsla(${hue},98%,74%,${alpha})`;
          waveContext.beginPath();
          waveContext.arc(screenX, screenY, radius, 0, Math.PI * 2);
          waveContext.fill();
        }
      }

      if (renderProfileRef.current === "home" && glowModeRef.current === "cheap") {
        const glow = waveContext.createLinearGradient(0, height * scenePreset.waveY - 120, 0, height);
        glow.addColorStop(0, "rgba(160,87,255,0)");
        glow.addColorStop(0.32, `rgba(110,68,255,${0.07 * opacity})`);
        glow.addColorStop(0.7, `rgba(255,102,181,${0.045 * opacity})`);
        glow.addColorStop(1, "rgba(0,0,0,0)");
        waveContext.fillStyle = glow;
        waveContext.fillRect(0, height * 0.4, width, height * 0.6);
      }
      waveContext.restore();

      frameCostTotal += performance.now() - startedAt;
      frameCostSamples += 1;
      paintedWaveFrames += 1;
    };

    const updateAdaptiveQuality = (now: number) => {
      if (now - lastPerformanceCheck < 3000 || frameCostSamples < 20) return;
      const averageCost = frameCostTotal / frameCostSamples;
      lastPerformanceCheck = now;
      frameCostTotal = 0;
      frameCostSamples = 0;
      void averageCost;
    };

    const renderStaticFrame = () => {
      const profileChanged = cachedProfile !== renderProfileRef.current;
      const qualityChanged = cachedQualityPreset !== qualityPresetRef.current;
      if (profileChanged || qualityChanged) {
        cachedProfile = renderProfileRef.current;
        cachedQualityPreset = qualityPresetRef.current;
        updateSize(true);
        phaseRef.current.lastWavePaint = 0;
        phaseRef.current.lastLavaPaint = 0;
        paintedWaveFrames = 0;
        paintedLavaFrames = 0;
        diagnosticsStartedAt = performance.now();
      }
      drawLava(phaseRef.current.lava);
      drawWaveMesh(phaseRef.current.wave);
      updateDiagnostics();
    };

    const tick = (now: number) => {
      animationFrame = null;
      if (!runningRef.current) {
        updateDiagnostics();
        return;
      }
      const phase = phaseRef.current;
      const quality = qualityForProfile(renderProfileRef.current);
      const deltaMs = phase.last ? Math.min(50, Math.max(0, now - phase.last)) : 0;
      phase.last = now;
      const smoothing = 1 - Math.exp(-(deltaMs / 1000) * 3.6);
      processingRef.current.mix += (processingRef.current.target - processingRef.current.mix) * smoothing;
      if (Math.abs(processingRef.current.target - processingRef.current.mix) < 0.001) {
        processingRef.current.mix = processingRef.current.target;
      }

      const playbackFactor = playingRef.current ? 1 : 0.35;
      const waveSpeedFactor = scenePreset.waveSpeed * (0.52 + processingRef.current.mix * 0.48) * playbackFactor;
      const lavaSpeedFactor = scenePreset.lavaSpeed * (0.52 + processingRef.current.mix * 0.48) * playbackFactor;
      phase.wave += deltaMs * waveSpeedFactor;
      phase.lava += deltaMs * lavaSpeedFactor;

      if (!phase.lastWavePaint || now - phase.lastWavePaint >= 1000 / quality.waveFps) {
        phase.lastWavePaint = now;
        drawWaveMesh(phase.wave);
      }
      if (quality.drawLava && (!phase.lastLavaPaint || now - phase.lastLavaPaint >= 1000 / quality.lavaFps)) {
        phase.lastLavaPaint = now;
        drawLava(phase.lava);
        paintedLavaFrames += 1;
      }
      updateAdaptiveQuality(now);
      if (runningRef.current) animationFrame = window.requestAnimationFrame(tick);
      updateDiagnostics();
    };

    const pauseAnimation = () => {
      if (animationFrame !== null) {
        window.cancelAnimationFrame(animationFrame);
        animationFrame = null;
      }
      phaseRef.current.last = 0;
      updateDiagnostics();
    };

    const resumeAnimation = () => {
      if (animationFrame !== null || !runningRef.current || motionQuery.matches) return;
      phaseRef.current.last = 0;
      if (sizeDirty) updateSize();
      renderStaticFrame();
      animationFrame = window.requestAnimationFrame(tick);
      updateDiagnostics();
    };

    updateSize(true);
    renderStaticFrame();
    const observer = new ResizeObserver(() => {
      sizeDirty = true;
      if (!runningRef.current || resizeFrame !== null) return;
      resizeFrame = window.requestAnimationFrame(() => {
        resizeFrame = null;
        updateSize();
      });
    });
    observer.observe(stage);
    resumeRef.current = resumeAnimation;
    pauseRef.current = pauseAnimation;
    renderRef.current = renderStaticFrame;
    if (runningRef.current) resumeAnimation();

    return () => {
      observer.disconnect();
      pauseAnimation();
      if (resizeFrame !== null) window.cancelAnimationFrame(resizeFrame);
      resumeRef.current = null;
      pauseRef.current = null;
      renderRef.current = null;
    };
  }, []);

  useEffect(() => {
    runningRef.current = running;
    if (running) resumeRef.current?.();
    else pauseRef.current?.();
  }, [running]);

  return (
    <div
      ref={stageRef}
      className="earloop-scene"
      data-wave-preset={preset}
      data-wave-running={running}
      data-wave-glow-mode={glowMode}
      data-wave-quality-preset={qualityPreset}
      data-wave-render-profile={renderProfile}
      aria-hidden="true"
    >
      <canvas ref={lavaRef} className="earloop-scene__lava" />
      <canvas ref={waveRef} className="earloop-scene__wave" />
      <div className="earloop-scene__vignette" />
      <div className="earloop-scene__grain" />
    </div>
  );
}
