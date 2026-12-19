import { useEffect, useRef, useState } from "react";

import { AnimatedWave } from "@/components/shared/AnimatedWave";

import type { AppVisibility, WavePreset, WaveRenderProfile, WaveSettings, WindowInteraction } from "@/lib/types/ui";

type EarloopBackgroundProps = {
  appVisibility: AppVisibility;
  documentVisible: boolean;
  windowInteraction: WindowInteraction;
  enabled: boolean;
  isPlaying: boolean;
  preset: WavePreset;
  renderProfile: WaveRenderProfile;
  settings: WaveSettings;
};

type WaveLoopVideoProps = {
  active: boolean;
  shouldPlay: boolean;
};

const VIDEO_SRC = "/assets/wave-loop.webm";
const VIDEO_POSTER = "/assets/wave-loop-poster.svg";

function WaveLoopVideo({ active, shouldPlay }: WaveLoopVideoProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [playable, setPlayable] = useState(false);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    if (!shouldPlay) {
      video.pause();
      return;
    }
    void video.play().catch(() => setFailed(true));
  }, [shouldPlay]);

  return (
    <div
      className={`pointer-events-none absolute inset-0 transition-opacity duration-150 ease-out motion-reduce:duration-0 ${active ? "opacity-100" : "opacity-0"}`}
      data-testid="wave-video-layer"
      data-video-fallback={failed ? "static" : "video"}
      aria-hidden="true"
    >
      <img src={VIDEO_POSTER} alt="" className="absolute inset-0 h-full w-full object-cover" />
      <video
        ref={videoRef}
        src={VIDEO_SRC}
        poster={VIDEO_POSTER}
        muted
        loop
        playsInline
        preload="auto"
        tabIndex={-1}
        aria-hidden="true"
        className={`absolute inset-0 h-full w-full object-cover transition-opacity duration-150 ease-out motion-reduce:duration-0 ${active && playable && !failed ? "opacity-100" : "opacity-0"}`}
        onCanPlay={() => setPlayable(true)}
        onPlaying={() => setPlayable(true)}
        onError={() => setFailed(true)}
      />
    </div>
  );
}

export function EarloopBackground({
  appVisibility,
  documentVisible,
  windowInteraction,
  enabled,
  isPlaying,
  preset,
  renderProfile,
  settings,
}: EarloopBackgroundProps) {
  const dynamicMode = settings.backgroundMode === "dynamic";
  const appVisible = appVisibility === "visible" && documentVisible && windowInteraction === "idle";
  const effectiveRenderProfile: WaveRenderProfile = appVisible ? renderProfile : "paused";
  const shouldRenderWave = dynamicMode && effectiveRenderProfile !== "paused";
  const shouldPlayVideo = appVisible && !dynamicMode && effectiveRenderProfile === "home";

  useEffect(() => {
    if (!import.meta.env.DEV) return;
    const diagnosticWindow = window as Window & { __earloopWaveDiagnostics?: Record<string, unknown> };
    diagnosticWindow.__earloopWaveDiagnostics = {
      ...(diagnosticWindow.__earloopWaveDiagnostics ?? {}),
      backgroundMode: settings.backgroundMode,
      glowMode: settings.glowMode,
      qualityPreset: settings.qualityPreset,
      renderProfile: effectiveRenderProfile,
      appVisibility,
      documentVisibility: documentVisible ? "visible" : "hidden",
      windowInteraction,
    };
  }, [appVisibility, documentVisible, effectiveRenderProfile, settings.backgroundMode, settings.glowMode, settings.qualityPreset, windowInteraction]);

  return (
    <div className="pointer-events-none absolute inset-0 overflow-hidden bg-[#020307]" data-testid="earloop-background">
      <WaveLoopVideo active={!dynamicMode} shouldPlay={shouldPlayVideo} />
      <div className={`absolute inset-0 transition-opacity duration-150 ease-out motion-reduce:duration-0 ${dynamicMode ? "opacity-100" : "opacity-0"}`}>
        <AnimatedWave
          enabled={enabled}
          isPlaying={isPlaying}
          preset={preset}
          running={shouldRenderWave}
          glowMode={settings.glowMode}
          qualityPreset={settings.qualityPreset}
          renderProfile={effectiveRenderProfile}
        />
      </div>
    </div>
  );
}
