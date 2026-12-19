import { mockEngineApi } from "@/lib/api/engine.mock";

import type {
  AudioDevicesCatalog,
  CreateSessionInput,
  ContinueSessionInput,
  DeleteProfileInput,
  EngineApi,
  EngineBootstrapData,
  EngineBridgeTransport,
  EngineConfig,
  EngineDomainState,
  EngineStatus,
  EngineTransportCommand,
  EngineTransportRequest,
  EngineTransportResponse,
  GenerateNextPairInput,
  MainRuntimeState,
  MapProfileParamsInput,
  MapperCurveResult,
  PreparedHistoricalResult,
  PrepareHistoricalResultInput,
  PrepareSessionPreviewsInput,
  PrepareSessionPreviewsResult,
  PreviewSessionTargetInput,
  SaveProfileInput,
  SaveProfileFromSessionInput,
  SaveProfileResult,
  SetActiveProfileInput,
  SetProcessingEnabledInput,
  SessionPreviewStatus,
  SessionSnapshot,
  UpdateEngineConfigInput,
  UpdateProfileInput,
} from "@/lib/api/engine.types";
import type { SavedProfile } from "@/lib/types/ui";

const AUDIO_DEVICE_ENUMERATION_ATTEMPTS = 3;
const AUDIO_DEVICE_ENUMERATION_RETRY_DELAY_MS = 400;

function resolveDesktopController() {
  return window.earloopDesktop?.controller ?? null;
}

type SyncBridgeTransport = EngineBridgeTransport & {
  requestSync: <TCommand extends EngineTransportCommand>(
    message: EngineTransportRequest<TCommand>,
  ) => EngineTransportResponse<TCommand>;
};

function isDesktopBridgeMode(): boolean {
  return Boolean(window.earloopDesktop?.isDesktop && resolveDesktopController()?.isAvailable);
}

function resolveHttpBridgeBaseUrl(): string | null {
  if (typeof window === "undefined" || !window.location) {
    return null;
  }
  return window.location.origin;
}

function reportTransportIssue(command: EngineTransportCommand, error: string, fallbackUsed: boolean) {
  const detail = {
    command,
    error,
    fallbackUsed,
    isDesktop: isDesktopBridgeMode(),
    timestampUtc: new Date().toISOString(),
  };
  console.error(`[engine-adapter] ${command}: ${error}`);
  window.dispatchEvent(new CustomEvent("earloop:transport-error", { detail }));
}

function isMockFallbackExplicitlyEnabled(): boolean {
  const viteEnv = (import.meta as ImportMeta & { env?: Record<string, string | undefined> }).env;
  return viteEnv?.VITE_ENGINE_ALLOW_MOCK_FALLBACK === "1"
    || Boolean(window.earloopDesktop?.flags?.startupVisualDebug);
}

function createDesktopControllerTransport(): SyncBridgeTransport {
  return {
    async request<TCommand extends EngineTransportCommand>(message: EngineTransportRequest<TCommand>) {
      const controller = resolveDesktopController();
      if (!controller) {
        return {
          ok: false,
          error: "Desktop controller is not connected",
        };
      }
      return controller.sendCommand(message.command, message.payload) as Promise<EngineTransportResponse<TCommand>>;
    },
    requestSync<TCommand extends EngineTransportCommand>(message: EngineTransportRequest<TCommand>) {
      const controller = resolveDesktopController();
      if (!controller) {
        return {
          ok: false,
          error: "Desktop controller is not connected",
        };
      }
      return controller.sendCommandSync(message.command, message.payload) as EngineTransportResponse<TCommand>;
    },
  };
}

function createHttpBridgeTransport(): SyncBridgeTransport {
  return {
    async request<TCommand extends EngineTransportCommand>(message: EngineTransportRequest<TCommand>) {
      const baseUrl = resolveHttpBridgeBaseUrl();
      if (!baseUrl) {
        return {
          ok: false,
          error: "HTTP engine bridge is unavailable",
        };
      }
      const response = await fetch(`${baseUrl}/__engine/command`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          command: message.command,
          payload: message.payload,
        }),
      });
      if (!response.ok) {
        return {
          ok: false,
          error: `HTTP engine bridge error: ${response.status}`,
        };
      }
      return await response.json() as EngineTransportResponse<TCommand>;
    },
    requestSync<TCommand extends EngineTransportCommand>(message: EngineTransportRequest<TCommand>) {
      const baseUrl = resolveHttpBridgeBaseUrl();
      if (!baseUrl) {
        return {
          ok: false,
          error: "HTTP engine bridge is unavailable",
        };
      }
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${baseUrl}/__engine/command`, false);
      xhr.setRequestHeader("Content-Type", "application/json");
      xhr.send(JSON.stringify({
        command: message.command,
        payload: message.payload,
      }));
      if (xhr.status < 200 || xhr.status >= 300) {
        return {
          ok: false,
          error: `HTTP engine bridge error: ${xhr.status}`,
        };
      }
      return JSON.parse(xhr.responseText) as EngineTransportResponse<TCommand>;
    },
  };
}

function createDefaultTransport(): SyncBridgeTransport {
  if (isDesktopBridgeMode()) {
    return createDesktopControllerTransport();
  }
  return createHttpBridgeTransport();
}

function createStubEngineTransport(): SyncBridgeTransport {
  return {
    requestSync() {
      return {
        ok: false,
        error: "Local engine bridge is not connected",
      };
    },
    async request() {
      return {
        ok: false,
        error: "Local engine bridge is not connected",
      };
    },
  };
}

async function requestWithFallback<TResponse>(
  runTransport: () => Promise<TResponse>,
  runFallback: () => TResponse,
): Promise<TResponse> {
  try {
    return await runTransport();
  } catch {
    return runFallback();
  }
}

function callTransportSync<TResponse>(
  transport: SyncBridgeTransport,
  message: EngineTransportRequest,
  runFallback: () => TResponse,
): TResponse {
  const response = transport.requestSync(message as never) as EngineTransportResponse;
  if (!response.ok || response.data === undefined) {
    const error = response.error ?? "Unknown bridge error";
    const fallbackUsed = isMockFallbackExplicitlyEnabled();
    reportTransportIssue(message.command, error, fallbackUsed);
    if (fallbackUsed) return runFallback();
    throw new Error(`Engine bridge error (${message.command}): ${error}`);
  }
  return response.data as TResponse;
}

async function callTransport<TCommand extends EngineTransportCommand>(
  transport: EngineBridgeTransport,
  message: EngineTransportRequest<TCommand>,
  runFallback: () => EngineTransportResponse<TCommand>["data"],
): Promise<NonNullable<EngineTransportResponse<TCommand>["data"]>> {
  try {
    const response = await transport.request(message);
    if (response.ok && response.data !== undefined) {
      return response.data as NonNullable<EngineTransportResponse<TCommand>["data"]>;
    }
    const error = response.error ?? "Unknown bridge error";
    const fallbackUsed = isMockFallbackExplicitlyEnabled();
    reportTransportIssue(message.command, error, fallbackUsed);
    if (!fallbackUsed) throw new Error(`Engine bridge error (${message.command}): ${error}`);
  } catch (error) {
    if (!isMockFallbackExplicitlyEnabled()) throw error;
    reportTransportIssue(message.command, error instanceof Error ? error.message : String(error), true);
  }
  return runFallback() as NonNullable<EngineTransportResponse<TCommand>["data"]>;
}

function normalizeEngineStatus(status: EngineStatus | (EngineStatus & { startupSteps?: readonly string[] })): EngineStatus {
  const legacyStartupSteps = "startupSteps" in status ? status.startupSteps : undefined;
  return {
    ...status,
    sessionStartupSteps: status.sessionStartupSteps ?? legacyStartupSteps ?? [],
  };
}

export function createEngineAdapter(
  transport: SyncBridgeTransport = createDefaultTransport(),
  fallback: EngineApi = mockEngineApi,
): EngineApi {
  return {
    getMainState(): MainRuntimeState {
      return callTransportSync(transport, { command: "getMainState", payload: undefined }, () => fallback.getMainState());
    },
    getEngineStatus(): EngineStatus {
      return normalizeEngineStatus(callTransportSync(transport, { command: "getEngineStatus", payload: undefined }, () => fallback.getEngineStatus()));
    },
    listAudioDevices(): AudioDevicesCatalog {
      return callTransportSync(transport, { command: "listAudioDevices", payload: undefined }, () => fallback.listAudioDevices());
    },
    getDefaultRenderEndpoint() {
      return callTransportSync(
        transport,
        { command: "getDefaultRenderEndpoint", payload: undefined },
        () => fallback.getDefaultRenderEndpoint(),
      );
    },
    getDomainState(): EngineDomainState {
      return callTransportSync(transport, { command: "getDomainState", payload: undefined }, () => fallback.getDomainState());
    },
    getEngineConfig(): EngineConfig {
      return callTransportSync(transport, { command: "getEngineConfig", payload: undefined }, () => fallback.getEngineConfig());
    },
    updateEngineConfig(input: UpdateEngineConfigInput): EngineConfig {
      return callTransportSync(transport, { command: "updateEngineConfig", payload: input }, () => fallback.updateEngineConfig(input));
    },
    listProfiles(): SavedProfile[] {
      return callTransportSync(transport, { command: "listProfiles", payload: undefined }, () => fallback.listProfiles());
    },
    prepareHistoricalResult(input: PrepareHistoricalResultInput): PreparedHistoricalResult {
      return callTransportSync(transport, { command: "prepareHistoricalResult", payload: input }, () => fallback.prepareHistoricalResult(input));
    },
    prepareSessionPreviews(input: PrepareSessionPreviewsInput): PrepareSessionPreviewsResult {
      return callTransportSync(transport, { command: "prepareSessionPreviews", payload: input }, () => fallback.prepareSessionPreviews(input));
    },
    previewSessionTarget(input: PreviewSessionTargetInput): SessionPreviewStatus {
      const response = transport.requestSync({ command: "previewSessionTarget", payload: input });
      if (!response.ok || response.data === undefined) {
        const error = response.error ?? "Unknown bridge error";
        reportTransportIssue("previewSessionTarget", error, !isDesktopBridgeMode());
        if (isDesktopBridgeMode()) {
          return {
            sessionId: input.sessionId,
            target: input.target,
            label: null,
            processorMode: "passthrough",
            eqCurveReady: false,
            eqBandCount: null,
            preampDb: null,
            appliedToAudio: false,
            applyStatus: "failed",
            lastError: `Desktop bridge error: ${error}`,
            diagnostics: {
              transportError: error,
              fallbackUsed: false,
            },
          };
        }
        if (isMockFallbackExplicitlyEnabled()) return fallback.previewSessionTarget(input);
        throw new Error(`Engine bridge error (previewSessionTarget): ${error}`);
      }
      return response.data;
    },
    setActiveProfile(input: SetActiveProfileInput): MainRuntimeState {
      return callTransportSync(transport, { command: "setActiveProfile", payload: input }, () => fallback.setActiveProfile(input));
    },
    setProcessingEnabled(input: SetProcessingEnabledInput): MainRuntimeState {
      return callTransportSync(transport, { command: "setProcessingEnabled", payload: input }, () => fallback.setProcessingEnabled(input));
    },
    updateProfile(input: UpdateProfileInput): SavedProfile[] {
      return callTransportSync(transport, { command: "updateProfile", payload: input }, () => fallback.updateProfile(input));
    },
    mapProfileParams(input: MapProfileParamsInput): MapperCurveResult {
      return callTransportSync(transport, { command: "mapProfileParams", payload: input }, () => fallback.mapProfileParams(input));
    },
    deleteProfile(input: DeleteProfileInput): SavedProfile[] {
      return callTransportSync(transport, { command: "deleteProfile", payload: input }, () => fallback.deleteProfile(input));
    },
    createSession(input: CreateSessionInput): SessionSnapshot {
      return callTransportSync(transport, { command: "createSession", payload: input }, () => fallback.createSession(input));
    },
    startSession(input: CreateSessionInput): SessionSnapshot {
      return callTransportSync(transport, { command: "startSession", payload: input }, () => fallback.startSession(input));
    },
    generateNextPair(input: GenerateNextPairInput): SessionSnapshot {
      return callTransportSync(transport, { command: "generateNextPair", payload: input }, () => fallback.generateNextPair(input));
    },
    continueSession(input: ContinueSessionInput): SessionSnapshot {
      return callTransportSync(transport, { command: "continueSession", payload: input }, () => fallback.continueSession(input));
    },
    saveProfile(input: SaveProfileInput): SaveProfileResult {
      return callTransportSync(transport, { command: "saveProfile", payload: input }, () => fallback.saveProfile(input));
    },
    saveProfileFromSession(input: SaveProfileFromSessionInput): SaveProfileResult {
      return callTransportSync(transport, { command: "saveProfileFromSession", payload: input }, () => fallback.saveProfileFromSession(input));
    },
  };
}

export const engineAdapterTransport = createDefaultTransport();
export const adapterEngineApi = createEngineAdapter(engineAdapterTransport);

export async function requestAdapterCommand<TCommand extends EngineTransportCommand>(
  command: TCommand,
  payload: EngineTransportRequest<TCommand>["payload"],
): Promise<NonNullable<EngineTransportResponse<TCommand>["data"]>> {
  return callTransport(
    engineAdapterTransport,
    { command, payload },
    () => mockEngineApi[command](payload as never) as EngineTransportResponse<TCommand>["data"],
  );
}

function waitForAudioDeviceEnumerationRetry(attempt: number): Promise<void> {
  return new Promise((resolve) => {
    window.setTimeout(resolve, AUDIO_DEVICE_ENUMERATION_RETRY_DELAY_MS * attempt);
  });
}

async function listAudioDevicesForBootstrap(): Promise<AudioDevicesCatalog> {
  let lastError: unknown = null;

  for (let attempt = 1; attempt <= AUDIO_DEVICE_ENUMERATION_ATTEMPTS; attempt += 1) {
    try {
      return await requestAdapterCommand("listAudioDevices", undefined);
    } catch (error) {
      lastError = error;
      console.warn(
        `[engine-adapter] bootstrap audio-device enumeration attempt ${attempt}/${AUDIO_DEVICE_ENUMERATION_ATTEMPTS} failed`,
        error,
      );
      if (attempt < AUDIO_DEVICE_ENUMERATION_ATTEMPTS) {
        await waitForAudioDeviceEnumerationRetry(attempt);
      }
    }
  }

  console.error("[engine-adapter] bootstrap audio-device enumeration failed", lastError);
  throw new Error("Audio-device enumeration failed during bootstrap");
}

export async function loadAdapterBootstrap(): Promise<EngineBootstrapData> {
  const engineStatus = normalizeEngineStatus(await requestAdapterCommand("getEngineStatus", undefined));
  const mainState = await requestAdapterCommand("getMainState", undefined);
  const audioDevicesCatalog = await listAudioDevicesForBootstrap();
  const engineConfig = await requestAdapterCommand("getEngineConfig", undefined);
  const profiles = await requestAdapterCommand("listProfiles", undefined);
  const sessionSnapshot = await requestAdapterCommand("createSession", {
    profiles,
    pipelineConfig: engineStatus.defaultPipelineConfig,
    sessionBaseProfileId: engineStatus.sessionDefaultProfileId,
    resumeExisting: true,
  });
  return { engineStatus, mainState, audioDevicesCatalog, engineConfig, profiles, sessionSnapshot };
}

export async function probeEngineAdapter(): Promise<boolean> {
  const controller = resolveDesktopController();
  if (!controller) {
    return false;
  }
  const result = await requestWithFallback(
    () => controller.probe(),
    () => false,
  );

  return result;
}

export { createStubEngineTransport };
