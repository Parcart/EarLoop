import { adapterEngineApi, loadAdapterBootstrap, requestAdapterCommand } from "@/lib/api/engine.adapter";
import { mockEngineApi } from "@/lib/api/engine.mock";

export type {
  AudioDevicesCatalog,
  CreateSessionInput,
  ContinueSessionInput,
  CompletionReason,
  DeleteProfileInput,
  DefaultRenderEndpoint,
  EngineApi,
  EngineBridgeTransport,
  EngineBootstrapData,
  EngineConfig,
  EngineDomainState,
  EngineProviderName,
  EngineStatus,
  EngineTransportCommand,
  EngineTransportPayloadMap,
  EngineTransportRequest,
  EngineTransportResponse,
  EngineTransportResponseMap,
  GenerateNextPairInput,
  MainRuntimeState,
  MapProfileParamsInput,
  MapperCurveResult,
  PreviewSessionTargetInput,
  PrepareSessionPreviewsInput,
  PrepareSessionPreviewsResult,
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

import type { EngineApi, EngineBootstrapData, EngineProviderName, EngineTransportCommand, EngineTransportRequest, EngineTransportResponse } from "@/lib/api/engine.types";

type EngineProviderResolution = {
  provider: EngineProviderName;
  reason: string;
};

function resolveEngineProvider(): EngineProviderResolution {
  const viteEnv = (import.meta as ImportMeta & { env?: Record<string, string | undefined> }).env;
  const hasDesktopController = Boolean(
    window.earloopDesktop?.isDesktop
    && window.earloopDesktop.controller?.isAvailable
    && !window.earloopDesktop.flags?.startupVisualDebug,
  );
  if (viteEnv?.VITE_ENGINE_PROVIDER === "adapter") {
    if (hasDesktopController) {
      return { provider: "adapter", reason: "VITE_ENGINE_PROVIDER=adapter and desktop controller is available" };
    }
    return { provider: "adapter", reason: "VITE_ENGINE_PROVIDER=adapter and HTTP/Vite bridge is expected" };
  }
  if (viteEnv?.VITE_ENGINE_PROVIDER === "mock") {
    return { provider: "mock", reason: "VITE_ENGINE_PROVIDER=mock" };
  }
  if (hasDesktopController) {
    return { provider: "adapter", reason: "desktop controller is available" };
  }
  if (window.earloopDesktop?.isDesktop) {
    return { provider: "mock", reason: "window.earloopDesktop exists but controller is unavailable" };
  }
  return { provider: "mock", reason: "desktop shell is unavailable" };
}

const providers: Record<EngineProviderName, EngineApi> = {
  mock: mockEngineApi,
  adapter: adapterEngineApi,
};

const engineProviderResolution = resolveEngineProvider();
export const engineProviderName = engineProviderResolution.provider;
export const engineApi = providers[engineProviderName];
let bootstrapPromise: Promise<EngineBootstrapData> | null = null;

if (typeof window !== "undefined") {
  const payload = {
    provider: engineProviderName,
    reason: engineProviderResolution.reason,
    isDesktop: Boolean(window.earloopDesktop?.isDesktop),
    hasController: Boolean(window.earloopDesktop?.controller),
    controllerAvailable: Boolean(window.earloopDesktop?.controller?.isAvailable),
  };
  if (engineProviderName === "mock") {
    console.warn("[engine] mock runtime active", payload);
  } else {
    console.info("[engine] adapter runtime active", payload);
  }
}

export const {
  createSession,
  continueSession,
  deleteProfile,
  generateNextPair,
  getDomainState,
  getEngineConfig,
  getMainState,
  getEngineStatus,
  getDefaultRenderEndpoint,
  listAudioDevices,
  listProfiles,
  prepareHistoricalResult,
  prepareSessionPreviews,
  previewSessionTarget,
  saveProfile,
  saveProfileFromSession,
  setActiveProfile,
  setProcessingEnabled,
  startSession,
  updateEngineConfig,
  updateProfile,
  mapProfileParams,
} = engineApi;

export function requestEngineCommand<TCommand extends EngineTransportCommand>(
  command: TCommand,
  payload: EngineTransportRequest<TCommand>["payload"],
): Promise<NonNullable<EngineTransportResponse<TCommand>["data"]>> {
  if (engineProviderName === "adapter") {
    return requestAdapterCommand(command, payload);
  }
  return Promise.resolve(mockEngineApi[command](payload as never) as NonNullable<EngineTransportResponse<TCommand>["data"]>);
}

export function loadEngineBootstrap(): Promise<EngineBootstrapData> {
  if (!bootstrapPromise) {
    bootstrapPromise = engineProviderName === "adapter"
      ? loadAdapterBootstrap()
      : Promise.resolve().then(() => {
        const engineStatus = mockEngineApi.getEngineStatus();
        const mainState = mockEngineApi.getMainState();
        const audioDevicesCatalog = mockEngineApi.listAudioDevices();
        const engineConfig = mockEngineApi.getEngineConfig();
        const profiles = mockEngineApi.listProfiles();
        const sessionSnapshot = mockEngineApi.createSession({
          profiles,
          pipelineConfig: engineStatus.defaultPipelineConfig,
          sessionBaseProfileId: engineStatus.sessionDefaultProfileId,
        });
        return { engineStatus, mainState, audioDevicesCatalog, engineConfig, profiles, sessionSnapshot };
      });
  }
  return bootstrapPromise;
}

export function retryEngineBootstrap(): Promise<EngineBootstrapData> {
  bootstrapPromise = null;
  return loadEngineBootstrap();
}
