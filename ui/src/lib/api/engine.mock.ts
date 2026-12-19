import {
  DEFAULT_PROFILE_NAME,
  INITIAL_ITERATION,
  INITIAL_PROGRESS,
  SESSION_DEFAULT_PROFILE_ID,
  defaultPipelineConfig,
  defaultProfileParams,
  eqBands,
  pipelineCatalog,
} from "@/lib/mock/profiles";
import { loadEngineDomainState, saveEngineDomainState } from "@/lib/storage/engine-storage";
import { buildPair, curveFromProfileParams } from "@/lib/session/helpers";

import type {
  AudioDevicesCatalog,
  CreateSessionInput,
  DeleteProfileInput,
  EngineApi,
  EngineConfig,
  EngineDomainState,
  EngineStatus,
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
import type { PerceptualParams, SavedProfile } from "@/lib/types/ui";

const sessionStartupSteps = ["Инициализация аудиомоста", "Подключение модели персонализации", "Генерация первых вариантов"] as const;
let engineDomainState = loadEngineDomainState();
let currentSessionSnapshot: SessionSnapshot | null = null;
const mockFinalizationResults = new Map<string, SaveProfileResult>();
let mockAudioStatus: NonNullable<EngineStatus["audioStatus"]> = {
  status: "idle",
  activeConfig: null,
  desiredConfig: null,
  lastError: null,
  lastAppliedAt: null,
};
const mockAudioDevices: AudioDevicesCatalog = {
  status: "mock",
  error: null,
  inputs: [
    {
      deviceId: "mock-input-cable",
      label: "CABLE Output (VB-Audio Virtual Cable)",
      kind: "input",
      isDefault: true,
      hostapi: "Windows WASAPI",
      maxInputChannels: 2,
      maxOutputChannels: 0,
      defaultSampleRate: "48000",
      compatibleDeviceIds: ["mock-output-razer", "mock-output-realtek"],
      compatibleSampleRates: ["48000", "44100"],
    },
    {
      deviceId: "mock-input-blackhole",
      label: "Microphone (Razer Barracuda X 2.4)",
      kind: "input",
      isDefault: false,
      hostapi: "Windows WASAPI",
      maxInputChannels: 2,
      maxOutputChannels: 0,
      defaultSampleRate: "48000",
      compatibleDeviceIds: ["mock-output-razer", "mock-output-realtek"],
      compatibleSampleRates: ["48000", "44100"],
    },
  ],
  outputs: [
    {
      deviceId: "mock-output-razer",
      label: "Динамики (Razer Barracuda X 2.4)",
      kind: "output",
      isDefault: true,
      hostapi: "Windows WASAPI",
      maxInputChannels: 0,
      maxOutputChannels: 2,
      defaultSampleRate: "48000",
      compatibleDeviceIds: ["mock-input-cable", "mock-input-blackhole"],
      compatibleSampleRates: ["48000", "44100"],
      supportsLoopback: false,
      loopbackInputDeviceId: null,
      loopbackEndpointId: null,
    },
    {
      deviceId: "mock-output-realtek",
      label: "Наушники (Realtek)",
      kind: "output",
      isDefault: false,
      hostapi: "Windows WASAPI",
      maxInputChannels: 0,
      maxOutputChannels: 2,
      defaultSampleRate: "48000",
      compatibleDeviceIds: ["mock-input-cable", "mock-input-blackhole"],
      compatibleSampleRates: ["48000", "44100"],
      supportsLoopback: false,
      loopbackInputDeviceId: null,
      loopbackEndpointId: null,
    },
    {
      deviceId: "mock-output-cable",
      label: "CABLE Input (VB-Audio Virtual Cable)",
      kind: "output",
      isDefault: false,
      hostapi: "Windows WASAPI",
      maxInputChannels: 0,
      maxOutputChannels: 2,
      defaultSampleRate: "48000",
      compatibleDeviceIds: ["mock-input-cable"],
      compatibleSampleRates: ["48000", "44100"],
      supportsLoopback: true,
      loopbackInputDeviceId: "mock-input-cable",
      loopbackEndpointId: "mock-endpoint-cable",
    },
  ],
};

function cloneProfile(profile: SavedProfile): SavedProfile {
  return {
    ...profile,
    params: { ...profile.params },
    pipelineConfig: { ...profile.pipelineConfig },
  };
}

function cloneProfiles(profiles: SavedProfile[]): SavedProfile[] {
  return profiles.map(cloneProfile);
}

function cloneEngineConfig(config: EngineConfig): EngineConfig {
  return {
    audio: {
      ...config.audio,
      captureSourceType: config.audio.captureSourceType ?? "input",
      captureDeviceId: config.audio.captureDeviceId ?? config.audio.inputDeviceId,
      inputDeviceId: config.audio.captureDeviceId ?? config.audio.inputDeviceId,
    },
    defaults: { ...config.defaults },
    runtime: {
      processingEnabled: config.runtime?.processingEnabled ?? true,
    },
  };
}

function cloneDomainState(): EngineDomainState {
  return {
    profiles: cloneProfiles(engineDomainState.profiles),
    config: cloneEngineConfig(engineDomainState.config),
  };
}

function persistDomainState(nextState: EngineDomainState): EngineDomainState {
  engineDomainState = saveEngineDomainState(nextState);
  return cloneDomainState();
}

function resolveProfiles(profiles?: SavedProfile[]): SavedProfile[] {
  return profiles ? cloneProfiles(profiles) : cloneProfiles(engineDomainState.profiles);
}

function resolveSessionBaseProfile(profiles: SavedProfile[], sessionBaseProfileId: string) {
  return profiles.find((profile) => profile.id === sessionBaseProfileId) ?? null;
}

function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

function blendParams(base: PerceptualParams, target: PerceptualParams, ratio: number): PerceptualParams {
  return {
    bass: Number(clamp(base.bass + (target.bass - base.bass) * ratio, -1, 1).toFixed(2)),
    tilt: Number(clamp(base.tilt + (target.tilt - base.tilt) * ratio, -1, 1).toFixed(2)),
    presence: Number(clamp(base.presence + (target.presence - base.presence) * ratio, -1, 1).toFixed(2)),
    air: Number(clamp(base.air + (target.air - base.air) * ratio, -1, 1).toFixed(2)),
    lowmid: Number(clamp(base.lowmid + (target.lowmid - base.lowmid) * ratio, -1, 1).toFixed(2)),
    sparkle: Number(clamp(base.sparkle + (target.sparkle - base.sparkle) * ratio, -1, 1).toFixed(2)),
  };
}

function applyFeedback(params: PerceptualParams, feedback: string): PerceptualParams {
  switch (feedback) {
    case "more_bass":
      return {
        ...params,
        bass: Number(clamp(params.bass + 0.14, -1, 1).toFixed(2)),
        tilt: Number(clamp(params.tilt - 0.03, -1, 1).toFixed(2)),
        lowmid: Number(clamp(params.lowmid + 0.04, -1, 1).toFixed(2)),
      };
    case "less_harsh":
      return {
        ...params,
        tilt: Number(clamp(params.tilt - 0.06, -1, 1).toFixed(2)),
        presence: Number(clamp(params.presence - 0.10, -1, 1).toFixed(2)),
        air: Number(clamp(params.air - 0.02, -1, 1).toFixed(2)),
        lowmid: Number(clamp(params.lowmid + 0.05, -1, 1).toFixed(2)),
        sparkle: Number(clamp(params.sparkle - 0.06, -1, 1).toFixed(2)),
      };
    case "more_air":
      return {
        ...params,
        tilt: Number(clamp(params.tilt + 0.04, -1, 1).toFixed(2)),
        presence: Number(clamp(params.presence - 0.06, -1, 1).toFixed(2)),
        air: Number(clamp(params.air + 0.12, -1, 1).toFixed(2)),
        lowmid: Number(clamp(params.lowmid - 0.03, -1, 1).toFixed(2)),
        sparkle: Number(clamp(params.sparkle + 0.08, -1, 1).toFixed(2)),
      };
    case "warmer":
      return {
        ...params,
        bass: Number(clamp(params.bass + 0.06, -1, 1).toFixed(2)),
        tilt: Number(clamp(params.tilt - 0.06, -1, 1).toFixed(2)),
        presence: Number(clamp(params.presence - 0.07, -1, 1).toFixed(2)),
        air: Number(clamp(params.air - 0.05, -1, 1).toFixed(2)),
        lowmid: Number(clamp(params.lowmid + 0.1, -1, 1).toFixed(2)),
        sparkle: Number(clamp(params.sparkle - 0.04, -1, 1).toFixed(2)),
      };
    default:
      return { ...params };
  }
}

function buildSessionSnapshot({
  profiles,
  pipelineConfig,
  sessionBaseProfileId,
  sessionBaseParams,
  sessionBaseLabel,
  iteration = INITIAL_ITERATION,
  progress = INITIAL_PROGRESS,
  pairVersion = 0,
  selectedTarget = "base",
  feedback = "none",
}: CreateSessionInput & { selectedTarget?: "base" | "A" | "B"; feedback?: string }): SessionSnapshot {
  const resolvedProfiles = resolveProfiles(profiles);
  const sessionBaseProfile = resolveSessionBaseProfile(resolvedProfiles, sessionBaseProfileId);
  const resolvedSessionBaseParams = sessionBaseParams ?? sessionBaseProfile?.params ?? defaultProfileParams;
  const resolvedSessionBaseLabel = sessionBaseLabel ?? sessionBaseProfile?.name ?? "С нуля";
  const sessionPipelineConfig = pipelineConfig ?? sessionBaseProfile?.pipelineConfig ?? defaultPipelineConfig;
  const seed = pairVersion + 1;

  const pairA = buildPair(seed, "A", resolvedSessionBaseParams);
  const pairB = buildPair(seed, "B", resolvedSessionBaseParams);
  const baseEqDb = curveFromProfileParams(resolvedSessionBaseParams, seed);
  const snapshot: SessionSnapshot = {
    sessionId: "mock-session",
    status: "started",
    sessionBaseProfile,
    sessionBaseParams: { ...resolvedSessionBaseParams },
    sessionBaseLabel: resolvedSessionBaseLabel,
    sessionPipelineConfig: { ...sessionPipelineConfig },
    iteration,
    progress,
    pairVersion,
    lastFeedback: feedback,
    lastSelectedTarget: selectedTarget,
    pairA,
    pairB,
    sessionBaseFrequencies: [...eqBands],
    sessionBaseEqDb: baseEqDb,
  };
  snapshot.iterationHistory = [{
    sessionId: snapshot.sessionId,
    iteration: (snapshot.completedSteps ?? 0) + 1,
    pairVersion,
    base: { target: "base", params: { ...resolvedSessionBaseParams }, frequencies: [...eqBands], eqDb: [...baseEqDb], label: "Опорный вариант" },
    A: { target: "A", params: { ...pairA.params }, frequencies: pairA.frequencies, eqDb: pairA.eqDb, score: pairA.score, label: "Вариант A" },
    B: { target: "B", params: { ...pairB.params }, frequencies: pairB.frequencies, eqDb: pairB.eqDb, score: pairB.score, label: "Вариант B" },
    createdAt: new Date().toISOString(),
    isCurrent: true,
  }];
  return snapshot;
}

function getEngineStatus(): EngineStatus {
  return {
    defaultProfileName: DEFAULT_PROFILE_NAME,
    defaultPipelineConfig: { ...defaultPipelineConfig },
    defaultProfileParams: { ...defaultProfileParams },
    initialIteration: INITIAL_ITERATION,
    initialProgress: INITIAL_PROGRESS,
    pipelineCatalog: {
      models: pipelineCatalog.models.map((option) => ({ ...option })),
      eqs: pipelineCatalog.eqs.map((option) => ({ ...option })),
      mappers: pipelineCatalog.mappers.map((option) => ({ ...option })),
      generators: pipelineCatalog.generators.map((option) => ({ ...option })),
      strategies: pipelineCatalog.strategies.map((option) => ({ ...option })),
    },
    sessionDefaultProfileId: SESSION_DEFAULT_PROFILE_ID,
    sessionStartupSteps,
    backendMode: "mock",
    audioStatus: {
      ...mockAudioStatus,
      activeConfig: mockAudioStatus.activeConfig ? { ...mockAudioStatus.activeConfig } : null,
      desiredConfig: mockAudioStatus.desiredConfig ? { ...mockAudioStatus.desiredConfig } : cloneEngineConfig(engineDomainState.config).audio,
    },
    runtimeProfileStatus: {
      activeProfileId: engineDomainState.config.defaults.activeProfileId,
      activeProfileName: engineDomainState.profiles.find((profile) => profile.id === engineDomainState.config.defaults.activeProfileId)?.name ?? null,
      processorMode: engineDomainState.config.runtime?.processingEnabled === false ? "passthrough" : "eq",
      eqCurveReady: true,
      eqBandCount: 12,
      preampDb: -2.5,
      appliedToAudio: false,
      applyStatus: engineDomainState.config.runtime?.processingEnabled === false ? "bypass" : "ready",
      lastError: null,
    },
  };
}

function getMainState(): MainRuntimeState {
  const activeProfile = engineDomainState.profiles.find((profile) => profile.id === engineDomainState.config.defaults.activeProfileId) ?? null;
  const engineStatus = getEngineStatus();
  return {
    processingEnabled: engineDomainState.config.runtime?.processingEnabled ?? true,
    activeProfileId: activeProfile?.id ?? null,
    activeProfileName: activeProfile?.name ?? null,
    audioStatus: engineStatus.audioStatus,
    runtimeProfileStatus: engineStatus.runtimeProfileStatus,
  };
}

function previewSessionTarget({ sessionId, target, iteration, pairVersion }: PreviewSessionTargetInput): SessionPreviewStatus {
  const snapshot = currentSessionSnapshot;
  if (!snapshot || snapshot.sessionId !== sessionId) {
    return {
      sessionId,
      target,
      label: null,
      processorMode: "passthrough",
      eqCurveReady: false,
      eqBandCount: null,
      preampDb: null,
      appliedToAudio: false,
      applyStatus: "failed",
      lastError: "No active session preview is available",
    };
  }
  if (iteration !== undefined) {
    const historical = snapshot.iterationHistory?.find((item) => item.iteration === iteration && (pairVersion === undefined || item.pairVersion === pairVersion));
    if (!historical || !historical[target]) {
      return { sessionId, target, label: null, processorMode: "passthrough", eqCurveReady: false, eqBandCount: null, preampDb: null, appliedToAudio: false, applyStatus: "failed", lastError: "Historical session snapshot is unavailable" };
    }
  }

  return {
    sessionId,
    target,
    label: target === "A" ? "Вариант A" : target === "B" ? "Вариант B" : snapshot.sessionBaseLabel,
    processorMode: "eq",
    eqCurveReady: true,
    eqBandCount: 23,
    preampDb: -2.1,
    appliedToAudio: true,
    applyStatus: "applied",
    lastError: null,
  };
}

function prepareSessionPreviews({ sessionId, iteration, pairVersion, targets }: PrepareSessionPreviewsInput): PrepareSessionPreviewsResult {
  const snapshot = currentSessionSnapshot;
  const history = snapshot?.iterationHistory ?? [];
  const currentPair = history.find((item) => item.isCurrent) ?? history[history.length - 1];
  if (!snapshot
    || snapshot.sessionId !== sessionId
    || currentPair?.iteration !== iteration
    || currentPair.pairVersion !== pairVersion) {
    throw new Error("Active personalization pair is unavailable");
  }
  return {
    sessionId,
    iteration,
    pairVersion,
    preparedTargets: [...targets],
    errors: [],
  };
}

function prepareHistoricalResult({ sessionId, iteration, pairVersion, target }: PrepareHistoricalResultInput): PreparedHistoricalResult {
  const snapshot = currentSessionSnapshot;
  if (!snapshot || snapshot.sessionId !== sessionId || snapshot.finalized) {
    throw new Error("Active personalization session is unavailable");
  }
  const historical = snapshot.iterationHistory?.find((item) => (
    item.iteration === iteration && item.pairVersion === pairVersion
  ));
  const candidate = historical?.[target];
  if (!historical || !candidate) {
    throw new Error("Historical session snapshot is unavailable");
  }
  return {
    ...candidate,
    params: { ...candidate.params },
    frequencies: candidate.frequencies ? [...candidate.frequencies] : undefined,
    eqDb: candidate.eqDb ? [...candidate.eqDb] : undefined,
    zContract: candidate.zContract ? [...candidate.zContract] : undefined,
    sessionId,
    iteration: historical.iteration,
    pairVersion: historical.pairVersion ?? pairVersion,
    target,
    label: candidate.label ?? (target === "base" ? "Опорный вариант" : `Вариант ${target}`),
    curveSource: "session_history_23_band",
  };
}

function listAudioDevices(): AudioDevicesCatalog {
  return {
    status: mockAudioDevices.status,
    error: mockAudioDevices.error,
    inputs: mockAudioDevices.inputs.map((device) => ({ ...device })),
    outputs: mockAudioDevices.outputs.map((device) => ({ ...device })),
  };
}

function getDefaultRenderEndpoint() {
  const emulateCableDefault = typeof window !== "undefined"
    && new URLSearchParams(window.location.search).get("mockDefaultRender") === "cable";
  const current = emulateCableDefault
    ? mockAudioDevices.outputs.find((device) => device.deviceId === "mock-output-cable") ?? null
    : mockAudioDevices.outputs.find((device) => device.isDefault) ?? null;
  return {
    endpointId: current?.loopbackEndpointId ?? null,
    deviceId: current?.deviceId ?? null,
    label: current?.label ?? null,
    available: Boolean(current),
    source: "mock" as const,
    error: null,
  };
}

function getDomainState(): EngineDomainState {
  return cloneDomainState();
}

function getEngineConfig(): EngineConfig {
  return cloneEngineConfig(engineDomainState.config);
}

function updateEngineConfig({ config }: UpdateEngineConfigInput): EngineConfig {
  const nextConfig: EngineConfig = {
    audio: {
      ...engineDomainState.config.audio,
      ...config.audio,
      captureSourceType: config.audio?.captureSourceType ?? engineDomainState.config.audio.captureSourceType ?? "input",
      captureDeviceId: config.audio?.captureDeviceId ?? config.audio?.inputDeviceId ?? engineDomainState.config.audio.captureDeviceId ?? engineDomainState.config.audio.inputDeviceId,
      inputDeviceId: config.audio?.captureDeviceId ?? config.audio?.inputDeviceId ?? engineDomainState.config.audio.captureDeviceId ?? engineDomainState.config.audio.inputDeviceId,
    },
    defaults: {
      ...engineDomainState.config.defaults,
      ...config.defaults,
    },
    runtime: {
      processingEnabled: config.runtime?.processingEnabled ?? engineDomainState.config.runtime?.processingEnabled ?? true,
    },
  };

  if (!engineDomainState.profiles.some((profile) => profile.id === nextConfig.defaults.activeProfileId)) {
    nextConfig.defaults.activeProfileId = engineDomainState.profiles[0]?.id ?? SESSION_DEFAULT_PROFILE_ID;
  }

  persistDomainState({
    ...engineDomainState,
    config: nextConfig,
  });

  mockAudioStatus = {
    status: "applied",
    activeConfig: { ...nextConfig.audio },
    desiredConfig: { ...nextConfig.audio },
    lastError: null,
    lastAppliedAt: new Date().toISOString(),
  };

  return cloneEngineConfig(nextConfig);
}

function setActiveProfile({ profileId }: SetActiveProfileInput): MainRuntimeState {
  const nextActiveProfileId = engineDomainState.profiles.some((profile) => profile.id === profileId)
    ? profileId
    : engineDomainState.profiles[0]?.id ?? SESSION_DEFAULT_PROFILE_ID;
  persistDomainState({
    ...engineDomainState,
    config: {
      ...engineDomainState.config,
      defaults: {
        ...engineDomainState.config.defaults,
        activeProfileId: nextActiveProfileId,
      },
    },
  });
  return getMainState();
}

function setProcessingEnabled({ enabled }: SetProcessingEnabledInput): MainRuntimeState {
  persistDomainState({
    ...engineDomainState,
    config: {
      ...engineDomainState.config,
      runtime: {
        processingEnabled: enabled,
      },
    },
  });
  return getMainState();
}

function listProfiles(): SavedProfile[] {
  return cloneProfiles(engineDomainState.profiles);
}

function updateProfile({ profileId, name, params, zContract, frequencies, eqDb, preampDb, preampAutoLocked, updateKind = "legacy", pipelineConfig, metadata }: UpdateProfileInput): SavedProfile[] {
  const hasExactCurve = frequencies !== undefined && eqDb !== undefined && preampDb !== undefined;
  const preservesCurve = updateKind === "rename" || updateKind === "preamp" || updateKind === "lock";
  const mapped = hasExactCurve || preservesCurve ? null : mapProfileParams({ params, zContract });
  const nextParams = mapped?.params ?? params;
  const nextProfiles = engineDomainState.profiles.map((profile) => (
    profile.id === profileId
      ? {
          ...profile,
          name: name ?? profile.name,
          params: { ...(nextParams ?? profile.params) },
          pipelineConfig: pipelineConfig ? { ...pipelineConfig } : { ...profile.pipelineConfig },
          frequencies: hasExactCurve ? [...frequencies] : mapped?.frequencies ?? profile.frequencies,
          eqDb: hasExactCurve ? [...eqDb] : mapped?.eqDb ?? profile.eqDb,
          preampDb: preampDb === undefined ? mapped?.preampDb ?? profile.preampDb : Math.max(-16, Math.min(6, preampDb)),
          preampAutoLocked: preampAutoLocked ?? profile.preampAutoLocked ?? false,
          zContract: hasExactCurve ? [...(zContract ?? [])] : mapped?.zContract ?? profile.zContract,
          metadata: metadata ? { ...metadata } : profile.metadata ? { ...profile.metadata } : undefined,
        }
      : cloneProfile(profile)
  ));

  persistDomainState({
    ...engineDomainState,
    profiles: nextProfiles,
  });

  return cloneProfiles(nextProfiles);
}

function mapProfileParams({ params, zContract }: MapProfileParamsInput): MapperCurveResult {
  const resolvedZ = zContract?.length === 8
    ? zContract.map((value) => Math.max(-2, Math.min(2, value)))
    : params
      ? [params.bass / 0.64, params.bass / 0.64, params.lowmid / 0.48, params.lowmid / 0.48, params.presence / 0.42, params.presence / 0.42, params.air / 0.42, params.sparkle / 0.38]
      : null;
  if (!resolvedZ) throw new Error("params or zContract is required");
  const resolvedParams = params ?? {
    bass: Number(Math.max(-1, Math.min(1, (resolvedZ[0] + resolvedZ[1]) * 0.32)).toFixed(2)),
    tilt: Number(Math.max(-1, Math.min(1, (resolvedZ[6] + resolvedZ[7] - resolvedZ[0] - resolvedZ[1]) * 0.18)).toFixed(2)),
    presence: Number(Math.max(-1, Math.min(1, resolvedZ[4] * 0.42)).toFixed(2)),
    air: Number(Math.max(-1, Math.min(1, resolvedZ[6] * 0.42)).toFixed(2)),
    lowmid: Number(Math.max(-1, Math.min(1, (resolvedZ[2] + resolvedZ[3]) * 0.24)).toFixed(2)),
    sparkle: Number(Math.max(-1, Math.min(1, resolvedZ[7] * 0.38)).toFixed(2)),
  };
  const eqDb = curveFromProfileParams(resolvedParams, 0);
  return {
    params: resolvedParams,
    frequencies: [...eqBands],
    eqDb,
    preampDb: -Math.max(0, ...eqDb) - 0.2,
    zContract: [...resolvedZ],
    mapperVersion: "browser-mock",
    curveSource: "mock",
  };
}

function deleteProfile({ profileId }: DeleteProfileInput): SavedProfile[] {
  const nextProfiles = engineDomainState.profiles.filter((profile) => profile.id !== profileId).map(cloneProfile);
  const nextActiveProfileId = engineDomainState.config.defaults.activeProfileId === profileId
    ? (nextProfiles[0]?.id ?? SESSION_DEFAULT_PROFILE_ID)
    : engineDomainState.config.defaults.activeProfileId;

  persistDomainState({
    profiles: nextProfiles,
    config: {
      ...engineDomainState.config,
      defaults: {
        ...engineDomainState.config.defaults,
        activeProfileId: nextActiveProfileId,
      },
    },
  });

  return cloneProfiles(nextProfiles);
}

function createSession(input: CreateSessionInput): SessionSnapshot {
  currentSessionSnapshot = buildSessionSnapshot(input);
  return currentSessionSnapshot;
}

function startSession(input: CreateSessionInput): SessionSnapshot {
  currentSessionSnapshot = buildSessionSnapshot(input);
  return currentSessionSnapshot;
}

function generateNextPair({
  profiles,
  pipelineConfig,
  sessionBaseProfileId,
  sessionBaseParams,
  sessionBaseLabel,
  iteration,
  progress,
  pairVersion,
  selectedTarget,
  feedback,
}: GenerateNextPairInput): SessionSnapshot {
  const previousSessionSnapshot = currentSessionSnapshot;
  if (previousSessionSnapshot?.stabilityPromptPending) {
    throw new Error("Resolve the pending stability prompt before submitting another vote");
  }
  const completedSteps = (previousSessionSnapshot?.completedSteps ?? 0) + (selectedTarget === "A" || selectedTarget === "B" ? 1 : 0);
  const nextEligible = previousSessionSnapshot?.nextStabilityPromptEligibleAtStep ?? 12;
  const isStable = completedSteps >= 12;
  const promptPending = isStable && completedSteps >= nextEligible;
  const currentSnapshot = buildSessionSnapshot({
    profiles,
    pipelineConfig,
    sessionBaseProfileId,
    sessionBaseParams,
    sessionBaseLabel,
    iteration,
    progress,
    pairVersion,
    selectedTarget: "base",
    feedback: "none",
  });
  const selectedParams = selectedTarget === "A"
    ? currentSnapshot.pairA.params
    : selectedTarget === "B"
      ? currentSnapshot.pairB.params
      : currentSnapshot.sessionBaseParams;
  const selectedLabel = selectedTarget === "A"
    ? "вариант A"
    : selectedTarget === "B"
      ? "вариант B"
      : currentSnapshot.sessionBaseLabel;
  const nextBaseParams = applyFeedback(
    selectedTarget === "base"
      ? { ...selectedParams }
      : blendParams(currentSnapshot.sessionBaseParams, selectedParams, 0.72),
    feedback,
  );
  currentSessionSnapshot = buildSessionSnapshot({
    profiles,
    pipelineConfig,
    sessionBaseProfileId,
    sessionBaseParams: nextBaseParams,
    sessionBaseLabel: selectedLabel,
    iteration: iteration + 1,
    progress: Math.min(100, progress + 5),
    pairVersion: pairVersion + 1,
    selectedTarget,
    feedback,
  });
  currentSessionSnapshot = {
    ...currentSessionSnapshot,
    completedSteps,
    isStable,
    stabilityReason: isStable ? "stop-marker" : null,
    stabilityPromptPending: promptPending,
    firstStabilityDetectedAtStep: previousSessionSnapshot?.firstStabilityDetectedAtStep ?? (isStable ? completedSteps : null),
    lastStabilityDetectedAtStep: isStable ? completedSteps : previousSessionSnapshot?.lastStabilityDetectedAtStep,
    lastStabilityPromptedAtStep: promptPending ? completedSteps : previousSessionSnapshot?.lastStabilityPromptedAtStep,
    nextStabilityPromptEligibleAtStep: nextEligible,
    iterationHistory: [
      ...(previousSessionSnapshot?.iterationHistory ?? []).filter((item) => !item.isCurrent),
      ...((previousSessionSnapshot?.iterationHistory?.slice(-1) ?? []).map((item) => ({ ...item, selectedTarget: selectedTarget === "A" || selectedTarget === "B" ? selectedTarget : null, isCurrent: false }))),
      ...((currentSessionSnapshot.iterationHistory ?? []).map((item) => ({ ...item, iteration: completedSteps + 1, isCurrent: true }))),
    ],
  };
  return currentSessionSnapshot;
}

function continueSession(): SessionSnapshot {
  if (!currentSessionSnapshot) throw new Error("No active session");
  currentSessionSnapshot = {
    ...currentSessionSnapshot,
    stabilityPromptPending: false,
    lastStabilityDecision: "continue",
    nextStabilityPromptEligibleAtStep: (currentSessionSnapshot.completedSteps ?? 0) + 4,
  };
  return currentSessionSnapshot;
}

function saveProfile({
  name,
  finalChoice,
  pairA,
  pairB,
  pipelineConfig,
  sessionBaseParams,
  metadata,
}: SaveProfileInput): SaveProfileResult {
  const profileId = `${name.toLowerCase().split(" ").filter(Boolean).join("-")}-${Date.now()}`;
  const selectedPair = finalChoice === "A" ? pairA : finalChoice === "B" ? pairB : null;
  const params = selectedPair?.params ?? sessionBaseParams;
  const hasExactCurve = selectedPair?.frequencies?.length === 23 && selectedPair.eqDb?.length === 23;
  if (hasExactCurve && selectedPair?.preampDb === undefined) {
    throw new Error("preampDb is required when saving an exact EQ curve");
  }
  const mapped = hasExactCurve ? null : mapProfileParams({ params });
  const savedProfile = {
    id: profileId,
    name,
    params: { ...params },
    pipelineConfig: { ...pipelineConfig },
    frequencies: hasExactCurve ? [...selectedPair!.frequencies!] : mapped!.frequencies,
    eqDb: hasExactCurve ? [...selectedPair!.eqDb!] : mapped!.eqDb,
    preampDb: hasExactCurve ? selectedPair!.preampDb : mapped!.preampDb,
    preampAutoLocked: selectedPair?.preampAutoLocked ?? false,
    zContract: hasExactCurve ? [...(selectedPair!.zContract ?? [])] : mapped!.zContract,
    metadata: metadata ? { ...metadata } : undefined,
  };

  const nextProfiles = [...cloneProfiles(engineDomainState.profiles), savedProfile];
  persistDomainState({
    profiles: nextProfiles,
    config: {
      ...engineDomainState.config,
      defaults: {
        ...engineDomainState.config.defaults,
        activeProfileId: profileId,
      },
    },
  });

  return {
    profileId,
    savedProfile,
    profiles: cloneProfiles(nextProfiles),
  };
}

function saveProfileFromSession({
  name,
  finalChoice,
  completionReason,
  finalizationKey,
  selectionSource,
  sourceIteration,
  sourcePairVersion,
  sourceTarget,
  preampDb,
  preampAutoLocked,
}: SaveProfileFromSessionInput): SaveProfileResult {
  if (finalizationKey && mockFinalizationResults.has(finalizationKey)) {
    return mockFinalizationResults.get(finalizationKey)!;
  }
  const snapshot = currentSessionSnapshot;
  if (!snapshot) {
    throw new Error("No active session to save from");
  }
  const historical = selectionSource === "history"
    ? snapshot.iterationHistory?.find((item) => item.iteration === sourceIteration && (sourcePairVersion === undefined || item.pairVersion === sourcePairVersion))
    : undefined;
  const selected = historical?.[sourceTarget ?? finalChoice];
  if (selectionSource === "history" && !selected) throw new Error("Historical session snapshot is unavailable");
  const params = selected?.params ?? (finalChoice === "A"
    ? snapshot.pairA.params
    : finalChoice === "B"
      ? snapshot.pairB.params
      : snapshot.sessionBaseParams);
  const profileId = `${name.toLowerCase().split(" ").filter(Boolean).join("-")}-${Date.now()}`;
  const savedProfile = {
    id: profileId,
    name,
    params: { ...params },
    pipelineConfig: { ...snapshot.sessionPipelineConfig },
    frequencies: selected?.frequencies,
    eqDb: selected?.eqDb,
    preampDb: preampDb ?? 0,
    preampAutoLocked: preampAutoLocked ?? false,
    metadata: selectionSource === "history" ? { createdFrom: "personalization-session", completionReason: "history-selection", selectionSource: "history", sourceIteration, sourceTarget, sourceSessionId: snapshot.sessionId, completedSteps: snapshot.completedSteps ?? 0 } : undefined,
  };
  const nextProfiles = [...cloneProfiles(engineDomainState.profiles), savedProfile];
  persistDomainState({
    profiles: nextProfiles,
    config: {
      ...engineDomainState.config,
      defaults: {
        ...engineDomainState.config.defaults,
        activeProfileId: profileId,
      },
    },
  });
  const result = {
    profileId,
    savedProfile,
    profiles: cloneProfiles(nextProfiles),
  };
  currentSessionSnapshot = {
    ...snapshot,
    finalized: true,
    completionReason: completionReason ?? (selectionSource === "history" ? "history-selection" : "manual"),
  };
  if (finalizationKey) mockFinalizationResults.set(finalizationKey, result);
  return result;
}

export const mockEngineApi: EngineApi = {
  getMainState,
  getEngineStatus,
  listAudioDevices,
  getDefaultRenderEndpoint,
  getDomainState,
  getEngineConfig,
  updateEngineConfig,
  listProfiles,
  prepareHistoricalResult,
  prepareSessionPreviews,
  previewSessionTarget,
  setActiveProfile,
  setProcessingEnabled,
  updateProfile,
  mapProfileParams,
  deleteProfile,
  createSession,
  startSession,
  generateNextPair,
  continueSession,
  saveProfile,
  saveProfileFromSession,
};

export {
  createSession,
  deleteProfile,
  generateNextPair,
  continueSession,
  getDomainState,
  getEngineConfig,
  getEngineStatus,
  listAudioDevices,
  getDefaultRenderEndpoint,
  listProfiles,
  prepareHistoricalResult,
  prepareSessionPreviews,
  saveProfile,
  saveProfileFromSession,
  startSession,
  updateEngineConfig,
  updateProfile,
  mapProfileParams,
};
