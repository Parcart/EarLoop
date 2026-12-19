import type { ListeningTarget, PairData, PerceptualParams, PipelineCatalog, PipelineConfig, SavedProfile } from "@/lib/types/ui";
import type { EngineConfig, EngineDomainState } from "@/lib/storage/engine-storage";

export type EngineStatus = {
  defaultProfileName: string;
  defaultProfileParams: PerceptualParams;
  defaultPipelineConfig: PipelineConfig;
  initialIteration: number;
  initialProgress: number;
  pipelineCatalog: PipelineCatalog;
  sessionDefaultProfileId: string;
  sessionStartupSteps: readonly string[];
  backendMode?: "real" | "mock" | "unknown" | string;
  audioStatus?: {
    status: "idle" | "applied" | "failed" | "pending_restart" | "device_unavailable" | string;
    activeConfig: EngineConfig["audio"] | null;
    desiredConfig: EngineConfig["audio"] | null;
    lastError: string | null;
    lastAppliedAt: string | null;
  } | null;
  runtimeProfileStatus?: {
    activeProfileId: string | null;
    activeProfileName: string | null;
    processorMode: string;
    eqCurveReady: boolean;
    eqBandCount: number | null;
    preampDb: number | null;
    appliedToAudio: boolean;
    applyStatus: string;
    lastError: string | null;
    diagnostics?: Record<string, unknown>;
  } | null;
  domainWorkerStatus?: Record<string, unknown>;
  mlDomainWorkerStatus?: Record<string, unknown>;
  audioBridgeWorkerStatus?: Record<string, unknown>;
  logPaths?: Record<string, string>;
};

export type { EngineConfig, EngineDomainState } from "@/lib/storage/engine-storage";

export type MainRuntimeState = {
  processingEnabled: boolean;
  activeProfileId: string | null;
  activeProfileName: string | null;
  audioStatus?: EngineStatus["audioStatus"];
  runtimeProfileStatus?: EngineStatus["runtimeProfileStatus"];
  domainWorkerStatus?: Record<string, unknown>;
  mlDomainWorkerStatus?: Record<string, unknown>;
  audioBridgeWorkerStatus?: Record<string, unknown>;
};

export type SessionPreviewStatus = {
  sessionId: string | null;
  target: ListeningTarget | null;
  label: string | null;
  processorMode: string;
  eqCurveReady: boolean;
  eqBandCount: number | null;
  preampDb: number | null;
  appliedToAudio: boolean;
  applyStatus: string;
  lastError: string | null;
  diagnostics?: Record<string, unknown>;
};

export type AudioDeviceOption = {
  deviceId: string;
  endpointId?: string | null;
  label: string;
  kind: "input" | "output";
  isDefault: boolean;
  hostapi: string | null;
  maxInputChannels: number | null;
  maxOutputChannels: number | null;
  defaultSampleRate: string | null;
  compatibleDeviceIds?: string[];
  compatibleSampleRates?: string[];
  supportsLoopback?: boolean | null;
  loopbackInputDeviceId?: string | null;
  loopbackEndpointId?: string | null;
};

export type AudioDevicesCatalog = {
  inputs: AudioDeviceOption[];
  outputs: AudioDeviceOption[];
  status: string;
  error: string | null;
};

export type DefaultRenderEndpoint = {
  endpointId: string | null;
  deviceId: string | null;
  label: string | null;
  available: boolean;
  source: "windows_core_audio_multimedia" | "system_default_render" | "mock" | "unavailable" | string;
  error: string | null;
};

export type EngineBootstrapData = {
  engineStatus: EngineStatus;
  mainState: MainRuntimeState;
  audioDevicesCatalog: AudioDevicesCatalog;
  engineConfig: EngineConfig;
  profiles: SavedProfile[];
  sessionSnapshot: SessionSnapshot;
};

export type CreateSessionInput = {
  profiles?: SavedProfile[];
  pipelineConfig?: PipelineConfig;
  sessionBaseProfileId: string;
  sessionBaseParams?: PerceptualParams;
  sessionBaseLabel?: string;
  iteration?: number;
  progress?: number;
  pairVersion?: number;
  resumeExisting?: boolean;
};

export type SessionSnapshot = {
  sessionId: string;
  status: string;
  sessionBaseProfile: SavedProfile | null;
  sessionBaseParams: PerceptualParams;
  sessionBaseLabel: string;
  sessionPipelineConfig: PipelineConfig;
  iteration: number;
  progress: number;
  pairVersion: number;
  lastFeedback: string;
  lastSelectedTarget: ListeningTarget;
  pairA: PairData;
  pairB: PairData;
  sessionBaseFrequencies?: number[];
  sessionBaseEqDb?: number[];
  softStop?: boolean;
  softStopTriggered?: boolean;
  readyMarkerSet?: boolean;
  readyStep?: number | null;
  feedbackCount?: number;
  stepsCount?: number;
  completedSteps?: number;
  isStable?: boolean;
  stabilityReason?: "stop-marker" | string | null;
  stabilityPromptPending?: boolean;
  firstStabilityDetectedAtStep?: number | null;
  lastStabilityDetectedAtStep?: number | null;
  lastStabilityPromptedAtStep?: number | null;
  lastStabilityDecision?: "continue" | "finish" | null;
  nextStabilityPromptEligibleAtStep?: number | null;
  finalized?: boolean;
  completionReason?: CompletionReason | null;
  mapperVersion?: string | null;
  strategy?: string | null;
  pairSource?: string | null;
  iterationHistory?: SessionIterationSnapshot[];
  debug?: Record<string, unknown>;
};

export type SessionCandidateSnapshot = {
  target: ListeningTarget;
  params: PerceptualParams;
  frequencies?: number[];
  eqDb?: number[];
  zContract?: number[];
  score?: number | null;
  label?: string;
};

export type SessionIterationSnapshot = {
  sessionId: string;
  iteration: number;
  pairVersion?: number;
  base: SessionCandidateSnapshot;
  A: SessionCandidateSnapshot;
  B: SessionCandidateSnapshot;
  selectedTarget?: "A" | "B" | null;
  createdAt: string;
  isCurrent?: boolean;
};

export type UpdateProfileInput = {
  profileId: string;
  name?: string;
  params?: PerceptualParams;
  zContract?: number[];
  frequencies?: number[];
  eqDb?: number[];
  preampDb?: number;
  preampAutoLocked?: boolean;
  updateKind?: "legacy" | "rename" | "perceptual" | "preamp" | "lock" | "exact";
  revision?: number;
  preservePreamp?: boolean;
  pipelineConfig?: PipelineConfig;
  metadata?: Record<string, unknown>;
  syncRuntime?: boolean;
};

export type MapProfileParamsInput = {
  params?: PerceptualParams;
  zContract?: number[];
};

export type MapperCurveResult = {
  params?: PerceptualParams;
  frequencies: number[];
  eqDb: number[];
  preampDb: number;
  zContract: number[];
  mapperVersion: string;
  curveSource: string;
};

export type DeleteProfileInput = {
  profileId: string;
};

export type GenerateNextPairInput = {
  profiles?: SavedProfile[];
  pipelineConfig: PipelineConfig;
  sessionBaseProfileId: string;
  sessionBaseParams?: PerceptualParams;
  sessionBaseLabel?: string;
  iteration: number;
  progress: number;
  pairVersion: number;
  selectedTarget: ListeningTarget;
  feedback: string;
  voteId?: string;
};

export type ContinueSessionInput = {
  decisionId: string;
};

export type CompletionReason = "manual" | "stable-profile" | "history-selection";

export type SaveProfileInput = {
  name: string;
  finalChoice: ListeningTarget;
  pairA: PairData;
  pairB: PairData;
  pipelineConfig: PipelineConfig;
  sessionBaseParams: PerceptualParams;
  metadata?: Record<string, unknown>;
};

export type SaveProfileFromSessionInput = {
  sessionId?: string;
  name: string;
  finalChoice: ListeningTarget;
  completionReason?: CompletionReason;
  finalizationKey?: string;
  selectionSource?: "current" | "history";
  sourceIteration?: number;
  sourcePairVersion?: number;
  sourceTarget?: ListeningTarget;
  preampDb?: number;
  preampAutoLocked?: boolean;
};

export type SaveProfileResult = {
  profileId: string;
  profiles: SavedProfile[];
  savedProfile: SavedProfile;
};

export type UpdateEngineConfigInput = {
  config: Partial<EngineConfig>;
};

export type SetActiveProfileInput = {
  profileId: string;
};

export type SetProcessingEnabledInput = {
  enabled: boolean;
};

export type PreviewSessionTargetInput = {
  sessionId: string;
  target: ListeningTarget;
  iteration?: number;
  pairVersion?: number;
};

export type PrepareSessionPreviewsInput = {
  sessionId: string;
  iteration: number;
  pairVersion: number;
  targets: Array<"A" | "B">;
};

export type PrepareSessionPreviewsResult = {
  sessionId: string;
  iteration: number;
  pairVersion: number;
  preparedTargets: Array<"A" | "B">;
  errors: Array<{ target: "A" | "B"; error: string }>;
};

export type PendingSessionFinalSelection = {
  sessionId: string;
  iteration: number;
  pairVersion?: number;
  target: ListeningTarget;
  source: "history";
  label: string;
};

export type PrepareHistoricalResultInput = {
  sessionId: string;
  iteration: number;
  pairVersion: number;
  target: ListeningTarget;
};

export type PreparedHistoricalResult = SessionCandidateSnapshot & {
  sessionId: string;
  iteration: number;
  pairVersion: number;
  preampDb?: number;
  curveSource?: string;
};

export type EngineApi = {
  getMainState: () => MainRuntimeState;
  getEngineStatus: () => EngineStatus;
  listAudioDevices: () => AudioDevicesCatalog;
  getDefaultRenderEndpoint: () => DefaultRenderEndpoint;
  getDomainState: () => EngineDomainState;
  getEngineConfig: () => EngineConfig;
  updateEngineConfig: (input: UpdateEngineConfigInput) => EngineConfig;
  listProfiles: () => SavedProfile[];
  prepareHistoricalResult: (input: PrepareHistoricalResultInput) => PreparedHistoricalResult;
  prepareSessionPreviews: (input: PrepareSessionPreviewsInput) => PrepareSessionPreviewsResult;
  previewSessionTarget: (input: PreviewSessionTargetInput) => SessionPreviewStatus;
  setActiveProfile: (input: SetActiveProfileInput) => MainRuntimeState;
  setProcessingEnabled: (input: SetProcessingEnabledInput) => MainRuntimeState;
  updateProfile: (input: UpdateProfileInput) => SavedProfile[];
  mapProfileParams: (input: MapProfileParamsInput) => MapperCurveResult;
  deleteProfile: (input: DeleteProfileInput) => SavedProfile[];
  createSession: (input: CreateSessionInput) => SessionSnapshot;
  startSession: (input: CreateSessionInput) => SessionSnapshot;
  generateNextPair: (input: GenerateNextPairInput) => SessionSnapshot;
  continueSession: (input: ContinueSessionInput) => SessionSnapshot;
  saveProfile: (input: SaveProfileInput) => SaveProfileResult;
  saveProfileFromSession: (input: SaveProfileFromSessionInput) => SaveProfileResult;
};

export type EngineProviderName = "mock" | "adapter";

export type EngineTransportCommand =
  | "getMainState"
  | "getEngineStatus"
  | "listAudioDevices"
  | "getDefaultRenderEndpoint"
  | "getDomainState"
  | "getEngineConfig"
  | "updateEngineConfig"
  | "listProfiles"
  | "prepareHistoricalResult"
  | "prepareSessionPreviews"
  | "previewSessionTarget"
  | "setActiveProfile"
  | "setProcessingEnabled"
  | "updateProfile"
  | "mapProfileParams"
  | "deleteProfile"
  | "createSession"
  | "startSession"
  | "generateNextPair"
  | "continueSession"
  | "saveProfile"
  | "saveProfileFromSession";

export type EngineTransportPayloadMap = {
  getMainState: undefined;
  getEngineStatus: undefined;
  listAudioDevices: undefined;
  getDefaultRenderEndpoint: undefined;
  getDomainState: undefined;
  getEngineConfig: undefined;
  updateEngineConfig: UpdateEngineConfigInput;
  listProfiles: undefined;
  prepareHistoricalResult: PrepareHistoricalResultInput;
  prepareSessionPreviews: PrepareSessionPreviewsInput;
  previewSessionTarget: PreviewSessionTargetInput;
  setActiveProfile: SetActiveProfileInput;
  setProcessingEnabled: SetProcessingEnabledInput;
  updateProfile: UpdateProfileInput;
  mapProfileParams: MapProfileParamsInput;
  deleteProfile: DeleteProfileInput;
  createSession: CreateSessionInput;
  startSession: CreateSessionInput;
  generateNextPair: GenerateNextPairInput;
  continueSession: ContinueSessionInput;
  saveProfile: SaveProfileInput;
  saveProfileFromSession: SaveProfileFromSessionInput;
};

export type EngineTransportResponseMap = {
  getMainState: MainRuntimeState;
  getEngineStatus: EngineStatus;
  listAudioDevices: AudioDevicesCatalog;
  getDefaultRenderEndpoint: DefaultRenderEndpoint;
  getDomainState: EngineDomainState;
  getEngineConfig: EngineConfig;
  updateEngineConfig: EngineConfig;
  listProfiles: SavedProfile[];
  prepareHistoricalResult: PreparedHistoricalResult;
  prepareSessionPreviews: PrepareSessionPreviewsResult;
  previewSessionTarget: SessionPreviewStatus;
  setActiveProfile: MainRuntimeState;
  setProcessingEnabled: MainRuntimeState;
  updateProfile: SavedProfile[];
  mapProfileParams: MapperCurveResult;
  deleteProfile: SavedProfile[];
  createSession: SessionSnapshot;
  startSession: SessionSnapshot;
  generateNextPair: SessionSnapshot;
  continueSession: SessionSnapshot;
  saveProfile: SaveProfileResult;
  saveProfileFromSession: SaveProfileResult;
};

export type EngineTransportRequest<TCommand extends EngineTransportCommand = EngineTransportCommand> = {
  command: TCommand;
  payload: EngineTransportPayloadMap[TCommand];
};

export type EngineTransportResponse<TCommand extends EngineTransportCommand = EngineTransportCommand> = {
  ok: boolean;
  data?: EngineTransportResponseMap[TCommand];
  error?: string;
};

export type EngineBridgeTransport = {
  request: <TCommand extends EngineTransportCommand>(
    message: EngineTransportRequest<TCommand>,
  ) => Promise<EngineTransportResponse<TCommand>>;
};
