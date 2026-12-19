import "./App.css";
import { useCallback, useEffect, useRef, useState } from "react";
import type { ComponentType } from "react";
import { loadEngineBootstrap, retryEngineBootstrap } from "@/lib/api/engine";
import type { EngineBootstrapData } from "@/lib/api/engine.types";
import { recordStartupDiagnostic } from "@/lib/startup-diagnostics";

type EarloopScreen = ComponentType<{ bootstrap: EngineBootstrapData }>;
let screenImportPromise: Promise<EarloopScreen> | null = null;

const checkingStatus = {
  phase: "audio_environment_checking",
  title: "Проверяем аудиоустройства…",
  detail: "Ждёмс…",
};

const audioDevicesErrorStatus = {
  phase: "error",
  title: "Не удалось получить список аудиоустройств",
  detail: "Windows не смогла получить доступ к аудиоустройствам. Это может произойти после установки или удаления аудиодрайвера.",
  recoverable: true,
  errorCode: "AUDIO_DEVICE_ENUMERATION_FAILED",
};

function publishStartupStatus(status: typeof checkingStatus | typeof audioDevicesErrorStatus) {
  window.earloopStartupSplash?.setStatus(status);
  const publication = window.earloopDesktop?.startup?.publishAppStartupStatus?.(status);
  if (publication) {
    void publication.catch((error) => {
      console.warn("[startup] failed to publish startup status", error);
    });
  }
}

export default function App() {
  const [bootstrap, setBootstrap] = useState<EngineBootstrapData | null>(null);
  const [Screen, setScreen] = useState<EarloopScreen | null>(null);
  const [hasAudioDevicesError, setHasAudioDevicesError] = useState(false);
  const [isRetrying, setIsRetrying] = useState(false);
  const bootstrapRunRef = useRef(0);

  const evaluateAudioEnvironment = useCallback(async (forceRetry: boolean) => {
    const run = bootstrapRunRef.current + 1;
    bootstrapRunRef.current = run;
    setIsRetrying(forceRetry);
    publishStartupStatus(checkingStatus);
    recordStartupDiagnostic(forceRetry ? "frontend_bootstrap_retry_started" : "frontend_bootstrap_started");

    try {
      screenImportPromise ??= import("@/screens/EarloopUiPrototype").then((module) => module.default);
      const bootstrapRequest = forceRetry ? retryEngineBootstrap() : loadEngineBootstrap();
      const [data, component] = await Promise.all([bootstrapRequest, screenImportPromise]);
      if (bootstrapRunRef.current !== run) return;
      recordStartupDiagnostic("frontend_bootstrap_completed");
      setHasAudioDevicesError(false);
      setBootstrap(data);
      setScreen(() => component);
    } catch (error) {
      if (bootstrapRunRef.current !== run) return;
      console.error("[startup] audio environment bootstrap failed", error);
      recordStartupDiagnostic("frontend_bootstrap_audio_devices_error");
      setHasAudioDevicesError(true);
      publishStartupStatus(audioDevicesErrorStatus);
      window.earloopStartupSplash?.fadeOutAndRemove();
    } finally {
      if (bootstrapRunRef.current === run) {
        setIsRetrying(false);
      }
    }
  }, []);

  useEffect(() => {
    void evaluateAudioEnvironment(false);
    return () => {
      bootstrapRunRef.current += 1;
    };
  }, [evaluateAudioEnvironment]);

  const handleOpenSoundSettings = useCallback(async () => {
    try {
      const platformTools = window.earloopDesktop?.platformTools;
      if (platformTools) {
        const result = await platformTools.openSoundSettings();
        if (!result.ok) console.warn("[startup] failed to open Windows sound settings", result.error);
        return;
      }
      window.location.href = "ms-settings:sound";
    } catch (error) {
      console.warn("[startup] failed to open Windows sound settings", error);
    }
  }, []);

  if (hasAudioDevicesError) {
    return (
      <main className="bootstrap-audio-error" role="alert" aria-live="assertive">
        <section className="bootstrap-audio-error__card">
          <div className="bootstrap-audio-error__icon" aria-hidden="true">!</div>
          <h1>Не удалось получить список аудиоустройств</h1>
          <p>
            Windows не смогла получить доступ к аудиоустройствам. Это может произойти после установки или удаления аудиодрайвера.
          </p>
          <div className="bootstrap-audio-error__actions">
            <button
              className="bootstrap-audio-error__retry"
              type="button"
              disabled={isRetrying}
              onClick={() => void evaluateAudioEnvironment(true)}
            >
              {isRetrying ? "Пробуем снова…" : "Попробовать снова"}
            </button>
            <button
              className="bootstrap-audio-error__settings"
              type="button"
              onClick={() => void handleOpenSoundSettings()}
            >
              Открыть настройки звука
            </button>
          </div>
        </section>
      </main>
    );
  }

  return bootstrap && Screen ? <Screen bootstrap={bootstrap} /> : null;
}
