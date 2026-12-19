import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties } from "react";
import { ChevronDown, Copy, Minus, Square, X } from "lucide-react";

import { Sidebar } from "@/components/layout/Sidebar";
import { EarloopBackground } from "@/components/shared/EarloopBackground";
import { AudioSetupPanel } from "@/features/audio/AudioSetupPanel";
import { APP_ONBOARDING_VERSION } from "@/features/onboarding/app-onboarding";
import { FirstRunOnboarding } from "@/features/onboarding/FirstRunOnboarding";
import { OnboardingOverlay } from "@/features/onboarding/OnboardingOverlay";
import { AppOnboardingProvider, useAppOnboarding } from "@/features/onboarding/useAppOnboarding";
import { HomeScreen } from "@/features/home/HomeScreen";
import type { ProfileSaveStatus } from "@/features/profiles/ProfilesScreen";
import type { PreampValueOrigin } from "@/features/profiles/PreampMaster";
import { SettingsScreen } from "@/features/settings/SettingsScreen";
import { SessionCompareScreen } from "@/features/session/SessionCompareScreen";
import { SessionErrorBoundary, SessionFlowError } from "@/features/session/SessionErrorBoundary";
import { SessionResultScreen } from "@/features/session/SessionResultScreen";
import type { ResultSaveState } from "@/features/session/SessionResultScreen";
import { SessionStartScreen } from "@/features/session/SessionStartScreen";
import { SessionStabilityDialog } from "@/features/session/SessionStabilityDialog";
import {
  requestEngineCommand,
} from "@/lib/api/engine";
import {
  evaluateAudioSetupEnvironment,
  describeAudioDeviceSelection,
  formatAudioDeviceRecoveryError,
  isAudioRouteDeviceConflict,
  resolveAudioPairWithAutoOutput,
  resolveCaptureSourceOptions,
  resolveOnboardingCaptureOptions,
  resolvePreferredOutputId,
  resolveSavedAudioRoute,
  resolveWasapiOutputs,
} from "@/lib/audio/setup";
import type { AudioDevicesCatalog, CreateSessionInput, EngineBootstrapData, EngineConfig, EngineStatus, MainRuntimeState, MapperCurveResult, PendingSessionFinalSelection, PreparedHistoricalResult, PrepareSessionPreviewsResult, SessionIterationSnapshot, SessionPreviewStatus, SessionSnapshot } from "@/lib/api/engine.types";
import { loadUiSettings, saveUiSettings } from "@/lib/storage/ui-settings";
import { curveFromProfileParams } from "@/lib/session/helpers";
import { editorParamsFromProfile, editorParamsFromZContract, editorParamsToZContract, legacyParamsFromEditor } from "@/lib/profile-editor";
import { recordStartupDiagnostic } from "@/lib/startup-diagnostics";

import type {
  AudioDevices,
  AppVisibility,
  ListeningTarget,
  PairKey,
  ProfileEditorParams,
  PipelineConfig,
  RouteApplyStatus,
  SavedProfile,
  Screen,
  SessionPhase,
  ThemeMode,
  WavePreset,
  WaveSettings,
  WindowInteraction,
} from "@/lib/types/ui";

type AppStartupPhase =
  | "window_initializing"
  | "backend_initializing"
  | "ml_worker_starting"
  | "ml_worker_waiting"
  | "audio_worker_starting"
  | "audio_worker_waiting"
  | "audio_profile_syncing"
  | "interface_loading"
  | "interface_initializing"
  | "audio_environment_checking"
  | "audio_setup_required"
  | "ready"
  | "error";

type AppStartupStatus = {
  phase: AppStartupPhase;
  title: string;
  detail?: string;
  recoverable?: boolean;
  errorCode?: string;
  technicalDetails?: string;
};

const SESSION_START_MINIMUM_MS = 2300;
const NEXT_PAIR_MINIMUM_MS = 850;

function waitForMs(durationMs: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, durationMs));
}

function waitForVisiblePreparationFrame(): Promise<void> {
  return new Promise((resolve) => {
    window.requestAnimationFrame(() => window.requestAnimationFrame(() => resolve()));
  });
}

function currentSessionPairIdentity(snapshot: SessionSnapshot): { iteration: number; pairVersion: number } {
  const history = snapshot.iterationHistory ?? [];
  const currentPair = [...history].reverse().find((item) => item.isCurrent) ?? history[history.length - 1];
  if (!currentPair || currentPair.pairVersion === undefined) {
    throw new Error("SessionSnapshot does not contain current A/B pair identity");
  }
  return {
    iteration: currentPair.iteration,
    pairVersion: currentPair.pairVersion,
  };
}

type DesktopAppRegionStyle = CSSProperties & {
  WebkitAppRegion?: "drag" | "no-drag";
};

function cloneSavedProfileSnapshot(profile: SavedProfile): SavedProfile {
  return {
    ...profile,
    params: { ...profile.params },
    pipelineConfig: { ...profile.pipelineConfig },
    frequencies: profile.frequencies ? [...profile.frequencies] : undefined,
    eqDb: profile.eqDb ? [...profile.eqDb] : undefined,
    zContract: profile.zContract ? [...profile.zContract] : undefined,
    metadata: profile.metadata ? { ...profile.metadata } : undefined,
  };
}

function isCompleteSessionSnapshot(snapshot: SessionSnapshot | null | undefined): snapshot is SessionSnapshot {
  return Boolean(snapshot?.sessionId && snapshot.pairA && snapshot.pairB);
}

export default function EarloopUIPrototype({ bootstrap }: { bootstrap: EngineBootstrapData }) {
  const desktopBridge = typeof window !== "undefined" ? window.earloopDesktop : undefined;
  const isDesktopShell = Boolean(desktopBridge?.isDesktop && desktopBridge.windowControls);
  const viteEnv = (import.meta as ImportMeta & { env?: Record<string, string | undefined> }).env;
  const forceFirstRunOnboardingFromVite = viteEnv?.VITE_FORCE_AUDIO_SETUP_SCREEN === "1";
  const forceAudioSetupScreen = Boolean(
    desktopBridge?.flags?.forceAudioSetupScreen
    || new URLSearchParams(window.location.search).get("forceAudioSetup") === "1",
  );
  const startupVisualDebug = Boolean(
    desktopBridge?.flags?.startupVisualDebug
    || new URLSearchParams(window.location.search).get("startupVisualDebug") === "1",
  );
  const initialEngineStatus = bootstrap.engineStatus;
  const initialMainState = bootstrap.mainState;
  const initialAudioDevicesCatalog = bootstrap.audioDevicesCatalog;
  const initialOnboardingCaptureOptions = useMemo(
    () => resolveOnboardingCaptureOptions(initialAudioDevicesCatalog),
    [initialAudioDevicesCatalog],
  );
  const initialWasapiOutputs = useMemo(() => resolveWasapiOutputs(initialAudioDevicesCatalog), [initialAudioDevicesCatalog]);
  const initialUiSettings = useMemo(() => loadUiSettings(), []);
  const initialEngineConfig = bootstrap.engineConfig;
  const initialProfiles = bootstrap.profiles;
  const savedPendingHistoricalResult = initialUiSettings.pendingHistoricalResult;
  const initialPendingSnapshot = savedPendingHistoricalResult
    && !bootstrap.sessionSnapshot.finalized
    && savedPendingHistoricalResult.selection.sessionId === bootstrap.sessionSnapshot.sessionId
    ? bootstrap.sessionSnapshot.iterationHistory?.find((item) => (
        item.iteration === savedPendingHistoricalResult.selection.iteration
        && item.pairVersion === savedPendingHistoricalResult.selection.pairVersion
      ))
    : undefined;
  const initialPendingSelection: PendingSessionFinalSelection | null = initialPendingSnapshot
    ? {
        ...savedPendingHistoricalResult!.selection,
        label: savedPendingHistoricalResult!.selection.target === "base"
          ? "Опорный вариант"
          : `Вариант ${savedPendingHistoricalResult!.selection.target}`,
      }
    : null;
  const initialPreparedHistoricalResult: PreparedHistoricalResult | null = initialPendingSelection && initialPendingSnapshot
    ? {
        ...initialPendingSnapshot[initialPendingSelection.target],
        sessionId: initialPendingSelection.sessionId,
        iteration: initialPendingSelection.iteration,
        pairVersion: initialPendingSelection.pairVersion!,
        target: initialPendingSelection.target,
        label: initialPendingSelection.label,
        curveSource: "session_history_23_band",
      }
    : null;
  const initialSelectedProfile = initialProfiles.some((profile) => profile.id === initialMainState.activeProfileId)
    ? (initialMainState.activeProfileId ?? "")
    : initialProfiles.some((profile) => profile.id === initialUiSettings.lastSelectedProfileId)
      ? initialUiSettings.lastSelectedProfileId
      : initialProfiles.some((profile) => profile.id === initialEngineConfig.defaults.activeProfileId)
        ? initialEngineConfig.defaults.activeProfileId
        : initialProfiles[0]?.id ?? "";
  const initialEditorProfile = initialProfiles.find((profile) => profile.id === initialSelectedProfile) ?? initialProfiles[0];

  const [screen, setScreen] = useState<Screen>(initialUiSettings.lastSelectedScreen);
  const [sidebarExpanded, setSidebarExpanded] = useState(initialUiSettings.sidebarExpanded);
  const [showIntroHint, setShowIntroHint] = useState(true);
  const [wasDisabledOnce, setWasDisabledOnce] = useState(false);
  const [listeningTarget, setListeningTarget] = useState<ListeningTarget>(
    initialUiSettings.sessionHistoryView?.sessionId === bootstrap.sessionSnapshot.sessionId
      ? initialUiSettings.sessionHistoryView.target
      : "base",
  );

  const applyMainRuntimeState = useCallback((nextMainState: MainRuntimeState) => {
  setMainStateSnapshot(nextMainState);

  setEngineStatusSnapshot((current) => ({
    ...current,
    audioStatus: nextMainState.audioStatus ?? current.audioStatus,
    runtimeProfileStatus:
      nextMainState.runtimeProfileStatus ?? current.runtimeProfileStatus,
    domainWorkerStatus:
      nextMainState.domainWorkerStatus ?? current.domainWorkerStatus,
    mlDomainWorkerStatus:
      nextMainState.mlDomainWorkerStatus ?? current.mlDomainWorkerStatus,
    audioBridgeWorkerStatus:
      nextMainState.audioBridgeWorkerStatus ?? current.audioBridgeWorkerStatus,
    }));
  }, []);

  const profileSwitchInFlightRef = useRef(false);
  const processingToggleInFlightRef = useRef(false);

  const [themeMode, setThemeMode] = useState<ThemeMode>(initialUiSettings.theme);
  const [waveSettings, setWaveSettings] = useState<WaveSettings>(initialUiSettings.waveSettings);
  const [closeBehavior, setCloseBehavior] = useState<"tray" | "quit">(
    desktopBridge?.preferences?.getCloseBehavior?.() ?? "tray",
  );
  const [launchAtLogin, setLaunchAtLogin] = useState(
    desktopBridge?.preferences?.getLaunchAtLogin?.().desired ?? true,
  );
  const [appVisibility, setAppVisibility] = useState<AppVisibility>("visible");
  const [windowInteraction, setWindowInteraction] = useState<WindowInteraction>("idle");
  const [documentVisible, setDocumentVisible] = useState(() => document.visibilityState === "visible");
  const [prefersDarkTheme, setPrefersDarkTheme] = useState(true);
  const [finalChoice, setFinalChoice] = useState<ListeningTarget | null>(bootstrap.sessionSnapshot.finalized ? "base" : initialPendingSelection?.target ?? null);
  const [savedProfiles, setSavedProfiles] = useState(initialProfiles);
  const [selectedProfile, setSelectedProfile] = useState(initialSelectedProfile);
  const [engineStatusSnapshot, setEngineStatusSnapshot] = useState<EngineStatus>(initialEngineStatus);
  const [mainStateSnapshot, setMainStateSnapshot] = useState<MainRuntimeState>(initialMainState);
  const [sessionBaseProfileId, setSessionBaseProfileId] = useState(initialEngineStatus.sessionDefaultProfileId);
  const [profileDraftName, setProfileDraftName] = useState(initialPendingSelection ? savedPendingHistoricalResult!.profileDraftName : initialEngineStatus.defaultProfileName);
  const [saveNotice, setSaveNotice] = useState<string | null>(null);
  const [audioDevicesCatalog, setAudioDevicesCatalog] = useState<AudioDevicesCatalog>(initialAudioDevicesCatalog);
  const initialActiveAudioConfig = initialEngineStatus.audioStatus?.status === "applied"
    ? initialEngineStatus.audioStatus.activeConfig
    : null;
  const persistedDesiredAudioConfig = initialEngineStatus.audioStatus?.desiredConfig ?? initialEngineConfig.audio;
  const initialFallbackCaptureDevice = initialUiSettings.lastSelectedInputDevice ?? (
    initialUiSettings.lastSelectedInputDeviceId && !/^\d+$/.test(initialUiSettings.lastSelectedInputDeviceId)
      ? {
          endpointId: initialUiSettings.lastSelectedInputDeviceId,
          name: initialUiSettings.lastSelectedInputDeviceId,
          direction: persistedDesiredAudioConfig.captureSourceType === "input" ? "input" as const : "output" as const,
          hostapi: null,
        }
      : null
  );
  const initialFallbackOutputDevice = initialUiSettings.lastSelectedOutputDevice ?? (
    initialUiSettings.lastSelectedOutputDeviceId && !/^\d+$/.test(initialUiSettings.lastSelectedOutputDeviceId)
      ? {
          endpointId: initialUiSettings.lastSelectedOutputDeviceId,
          name: initialUiSettings.lastSelectedOutputDeviceId,
          direction: "output" as const,
          hostapi: null,
        }
      : null
  );
  const initialSavedAudioRoute = resolveSavedAudioRoute({
    config: persistedDesiredAudioConfig,
    catalog: initialAudioDevicesCatalog,
    fallbackCapture: initialFallbackCaptureDevice,
    fallbackOutput: initialFallbackOutputDevice,
  });
  const initialResolvedCapture = initialSavedAudioRoute.capture.device;
  const initialInputDeviceId = initialUiSettings.hasCompletedInitialAudioSetup
    ? initialResolvedCapture
      ? persistedDesiredAudioConfig.captureSourceType === "render_loopback"
        ? (initialResolvedCapture.loopbackEndpointId ?? initialResolvedCapture.endpointId ?? initialResolvedCapture.deviceId)
        : initialResolvedCapture.deviceId
      : ""
    : initialOnboardingCaptureOptions.find((option) => option.recommended)?.deviceId
      ?? initialOnboardingCaptureOptions[0]?.deviceId
      ?? "";
  const initialOutputDeviceId = initialUiSettings.hasCompletedInitialAudioSetup
    ? (initialSavedAudioRoute.output.device?.deviceId ?? "")
    : resolvePreferredOutputId(
      initialUiSettings.lastSelectedOutputDeviceId,
      initialEngineConfig.audio.outputDeviceId,
      initialWasapiOutputs,
    );
  const initialCompatiblePair = initialUiSettings.hasCompletedInitialAudioSetup
    ? {
        input: initialInputDeviceId,
        output: initialOutputDeviceId,
        sampleRate: persistedDesiredAudioConfig.sampleRate,
      }
    : resolveAudioPairWithAutoOutput({
        captureDeviceId: initialInputDeviceId,
        outputDeviceId: initialOutputDeviceId,
        preferredOutputId: initialUiSettings.lastSelectedOutputDeviceId,
        fallbackOutputId: initialEngineConfig.audio.outputDeviceId,
        catalog: initialAudioDevicesCatalog,
      });
  const [devices, setDevices] = useState<AudioDevices>({
    input: initialCompatiblePair.input,
    output: initialCompatiblePair.output,
    sampleRate: initialCompatiblePair.sampleRate || initialEngineConfig.audio.sampleRate,
    channels: initialEngineConfig.audio.channels,
  });
  const [appliedDevices, setAppliedDevices] = useState<AudioDevices | null>(() => initialActiveAudioConfig ? {
    input: initialActiveAudioConfig.captureDeviceId ?? initialActiveAudioConfig.inputDeviceId,
    output: initialActiveAudioConfig.outputDeviceId,
    sampleRate: initialActiveAudioConfig.sampleRate,
    channels: initialActiveAudioConfig.channels,
  } : null);
  const [routeApplyStatus, setRouteApplyStatus] = useState<RouteApplyStatus>(initialActiveAudioConfig ? "applied" : "idle");
  const [routeApplyError, setRouteApplyError] = useState<string | null>(null);
  const [audioDeviceRecoveryMessage, setAudioDeviceRecoveryMessage] = useState<string | null>(
    initialUiSettings.hasCompletedInitialAudioSetup ? initialSavedAudioRoute.message : null,
  );
  const [feedback, setFeedback] = useState("none");
  const [showFeedbackJump, setShowFeedbackJump] = useState(false);
  const [showSessionPipelineConfig, setShowSessionPipelineConfig] = useState(false);
  const [paramsModalFor, setParamsModalFor] = useState<PairKey | null>(null);
  const [hasSeenAppOnboarding, setHasSeenAppOnboarding] = useState(initialUiSettings.hasSeenAppOnboarding);
  const [appOnboardingVersion, setAppOnboardingVersion] = useState<number | null>(initialUiSettings.appOnboardingVersion);
  const [firstRunOnboardingStep, setFirstRunOnboardingStep] = useState(initialUiSettings.firstRunOnboardingStep);
  const [firstRunWaveActive, setFirstRunWaveActive] = useState(initialUiSettings.firstRunOnboardingStep < 5);
  const [firstRunLaunching, setFirstRunLaunching] = useState(false);
  const [forceFirstRunOnboarding, setForceFirstRunOnboarding] = useState(forceFirstRunOnboardingFromVite);
  const [hasCompletedInitialAudioSetup, setHasCompletedInitialAudioSetup] = useState(initialUiSettings.hasCompletedInitialAudioSetup);
  const [comparisonSessionPhase, setComparisonSessionPhase] = useState<SessionPhase>(bootstrap.sessionSnapshot.status === "started" || bootstrap.sessionSnapshot.finalized ? "ready" : "idle");
  const [sessionPreviewStatus, setSessionPreviewStatus] = useState<SessionPreviewStatus | null>(null);
  const [sessionFlowError, setSessionFlowError] = useState<Error | null>(null);
  const [startupOverlayLeaving, setStartupOverlayLeaving] = useState(false);
  const [homeContentVisible, setHomeContentVisible] = useState(false);
  const [settingsPrewarmed, setSettingsPrewarmed] = useState(false);
  const [interactiveTutorialActive, setInteractiveTutorialActive] = useState(false);
  const [sessionStartupStep, setSessionStartupStep] = useState(0);
  const [isGeneratingPair, setIsGeneratingPair] = useState(false);
  const pairRequestInFlightRef = useRef(false);
  const pairPreparationRequestRef = useRef(0);
  const sessionPreparationRequestRef = useRef(0);
  const sessionPreparationInFlightRef = useRef(false);
  const sessionResetRequestRef = useRef(0);
  const sessionResetInFlightRef = useRef(false);
  const pendingSessionStartRef = useRef<{ requestId: number; input: CreateSessionInput } | null>(null);
  const [isStabilityDecisionPending, setIsStabilityDecisionPending] = useState(false);
  const stabilityDecisionInFlightRef = useRef(false);
  const [resultSaveState, setResultSaveState] = useState<ResultSaveState>(bootstrap.sessionSnapshot.finalized ? "saved" : "pending");
  const [homeWavePreset, setHomeWavePreset] = useState<WavePreset>("default");
  const [isShellMaximized, setIsShellMaximized] = useState(false);
  const [profileEditorName, setProfileEditorName] = useState(initialEditorProfile?.name ?? "");
  const [profileEditorParams, setProfileEditorParams] = useState<ProfileEditorParams>(initialEditorProfile ? editorParamsFromProfile(initialEditorProfile) : editorParamsFromZContract());
  const [profileEditorCurve, setProfileEditorCurve] = useState<MapperCurveResult>({
    frequencies: initialEditorProfile?.frequencies ?? [],
    eqDb: initialEditorProfile?.eqDb ?? [],
    preampDb: initialEditorProfile?.preampDb ?? 0,
    zContract: initialEditorProfile?.zContract ?? [],
    mapperVersion: initialEditorProfile?.pipelineConfig.mapperId ?? "",
    curveSource: "saved_profile",
  });
  const [profileEditorCurvePending, setProfileEditorCurvePending] = useState(false);
  const [profileEditorPreampAutoLocked, setProfileEditorPreampAutoLocked] = useState(initialEditorProfile?.preampAutoLocked ?? false);
  const [profileEditorPreampOrigin, setProfileEditorPreampOrigin] = useState<PreampValueOrigin>("stored");
  const [profileEditorDirty, setProfileEditorDirty] = useState(false);
  const [profileSaveStatus, setProfileSaveStatus] = useState<ProfileSaveStatus>("saved");
  const [profileSaveError, setProfileSaveError] = useState<string | null>(null);
  const profileSaveRequestRef = useRef(0);
  const profileMutationRef = useRef({ sequence: 0, saved: 0, name: 0, perceptual: 0, preamp: 0, lock: 0 });
  const profileEditorBaselineRef = useRef(initialEditorProfile ? {
    id: initialEditorProfile.id,
    name: initialEditorProfile.name,
    params: editorParamsFromProfile(initialEditorProfile),
    curve: {
      frequencies: initialEditorProfile.frequencies ?? [],
      eqDb: initialEditorProfile.eqDb ?? [],
      preampDb: initialEditorProfile.preampDb ?? 0,
      zContract: initialEditorProfile.zContract ?? [],
      mapperVersion: initialEditorProfile.pipelineConfig.mapperId,
      curveSource: "saved_profile",
    } satisfies MapperCurveResult,
    snapshot: cloneSavedProfileSnapshot(initialEditorProfile),
    preampAutoLocked: initialEditorProfile.preampAutoLocked ?? false,
  } : null);
  const [sessionPipelineConfig, setSessionPipelineConfig] = useState<PipelineConfig>(initialEngineStatus.defaultPipelineConfig);
  const [transportIssue, setTransportIssue] = useState<string | null>(null);
  const [appStartupStatus, setAppStartupStatus] = useState<AppStartupStatus>({
    phase: "interface_initializing",
    title: "Подготавливаем интерфейс…",
  });
  const appStartupPhase = appStartupStatus.phase;
  const [sessionSnapshot, setSessionSnapshot] = useState(bootstrap.sessionSnapshot);
  const [viewedIterationIndex, setViewedIterationIndex] = useState(() => {
    const history = bootstrap.sessionSnapshot.iterationHistory ?? [];
    const savedView = initialUiSettings.sessionHistoryView;
    const savedIndex = savedView?.sessionId === bootstrap.sessionSnapshot.sessionId
      ? history.findIndex((item) => item.iteration === savedView.iteration)
      : -1;
    return savedIndex >= 0 ? savedIndex : Math.max(0, history.length - 1);
  });
  const [historyFinalSelection, setHistoryFinalSelection] = useState<PendingSessionFinalSelection | null>(initialPendingSelection);
  const [preparedHistoricalResult, setPreparedHistoricalResult] = useState<PreparedHistoricalResult | null>(initialPreparedHistoricalResult);
  const [isPreparingHistoricalResult, setIsPreparingHistoricalResult] = useState(false);
  const historicalPrepareRequestRef = useRef(0);
  const historicalPrepareInFlightRef = useRef(false);
  const historicalSaveInFlightRef = useRef(false);
  const historicalFinalizationKeyRef = useRef(savedPendingHistoricalResult?.finalizationKey ?? crypto.randomUUID());
  const pendingRestorationValidatedRef = useRef(!initialPendingSelection);
  const previewRequestVersionRef = useRef(0);
  const lastAudioRecoveryRef = useRef<string | null>(null);
  const currentPreviewTargetBeforeHistoryRef = useRef<ListeningTarget>("base");
  const [audioEvaluationCompleted, setAudioEvaluationCompleted] = useState(false);
  const [audioEvaluationFatalError, setAudioEvaluationFatalError] = useState<string | null>(null);
  const audioEvaluationCompletedRef = useRef(false);

  const refreshRuntimeSnapshots = async () => {
    try {
      const [nextMainState, nextEngineStatus] = await Promise.all([
        requestEngineCommand("getMainState", undefined),
        requestEngineCommand("getEngineStatus", undefined),
      ]);

      setMainStateSnapshot(nextMainState);
      setEngineStatusSnapshot(nextEngineStatus);
    } catch (error) {
      setTransportIssue(
        `runtime refresh: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
    }
  };

  const refreshAudioEnvironment = async () => {
    try {
      const [nextCatalog, nextMainState, nextEngineStatus] =
        await Promise.all([
          requestEngineCommand("listAudioDevices", undefined),
          requestEngineCommand("getMainState", undefined),
          requestEngineCommand("getEngineStatus", undefined),
        ]);

      reconcileAudioDeviceSelection(nextCatalog);
      setMainStateSnapshot(nextMainState);
      setEngineStatusSnapshot(nextEngineStatus);

      const activeConfig = nextEngineStatus.audioStatus?.activeConfig;

      if (
        nextEngineStatus.audioStatus?.status === "applied" &&
        activeConfig
      ) {
        appliedCaptureSourceTypeRef.current =
          activeConfig.captureSourceType ?? "input";

        setAppliedDevices({
          input:
            activeConfig.captureDeviceId ??
            activeConfig.inputDeviceId,
          output: activeConfig.outputDeviceId,
          sampleRate: activeConfig.sampleRate,
          channels: activeConfig.channels,
        });
      }
      return nextCatalog;
    } catch (error) {
      setTransportIssue(
        `audio refresh: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
      return null;
    }
  };

  const refreshAudioDeviceCatalog = async () => {
    try {
      const nextCatalog = await requestEngineCommand("listAudioDevices", undefined);
      const currentCatalog = audioDevicesCatalogRef.current;
      if (
        routeApplyStatusRef.current !== "applying"
        && JSON.stringify(nextCatalog) !== JSON.stringify(currentCatalog)
      ) {
        reconcileAudioDeviceSelection(nextCatalog, {
          skipApplyWhenIdentityUnchanged: true,
          preserveSelectionOnFailure: true,
        });
      }
      return nextCatalog;
    } catch (error) {
      setTransportIssue(
        `audio device rescan: ${error instanceof Error ? error.message : String(error)}`,
      );
      return null;
    }
  };

  const feedbackAnchorRef = useRef<HTMLDivElement | null>(null);
  const feedbackSectionRef = useRef<HTMLDivElement | null>(null);
  const mainScrollRef = useRef<HTMLDivElement | null>(null);
  const previousScreenRef = useRef<Screen>(screen);
  const startupGateResolvedRef = useRef(false);
  const audioConfigRequestRef = useRef<{ key: string; promise: Promise<EngineConfig> } | null>(null);
  const routeRequestVersionRef = useRef(0);
  const skipAudioApplyKeyRef = useRef<string | null>(null);
  const skipCatalogOnlyAudioApplyKeyRef = useRef<string | null>(null);
  const appliedDevicesRef = useRef<AudioDevices | null>(appliedDevices);
  const appliedCaptureSourceTypeRef = useRef(initialActiveAudioConfig?.captureSourceType ?? "input");
  const audioDevicesCatalogRef = useRef(audioDevicesCatalog);
  const selectedDevicesRef = useRef(devices);
  const routeApplyStatusRef = useRef(routeApplyStatus);
  audioDevicesCatalogRef.current = audioDevicesCatalog;
  selectedDevicesRef.current = devices;
  routeApplyStatusRef.current = routeApplyStatus;

  function reconcileAudioDeviceSelection(
    nextCatalog: AudioDevicesCatalog,
    {
      skipApplyWhenIdentityUnchanged = false,
      preserveSelectionOnFailure = false,
    }: {
      skipApplyWhenIdentityUnchanged?: boolean;
      preserveSelectionOnFailure?: boolean;
    } = {},
  ) {
    const currentCatalog = audioDevicesCatalogRef.current;
    const currentDevices = selectedDevicesRef.current;
    const currentCaptureSource = resolveCaptureSourceOptions(currentCatalog)
      .find((option) => option.deviceId === currentDevices.input);
    const captureSourceType = currentCaptureSource?.sourceType
      ?? (currentCatalog.outputs.some((option) => (
        option.deviceId === currentDevices.input
        || option.endpointId === currentDevices.input
        || option.loopbackEndpointId === currentDevices.input
      )) ? "render_loopback" : initialEngineConfig.audio.captureSourceType);
    const captureDirection = captureSourceType === "input" ? "input" : "output";
    const savedCapture = describeAudioDeviceSelection({
      catalog: currentCatalog,
      deviceId: currentDevices.input,
      direction: captureDirection,
    }) ?? initialFallbackCaptureDevice;
    const savedOutput = describeAudioDeviceSelection({
      catalog: currentCatalog,
      deviceId: currentDevices.output,
      direction: "output",
    }) ?? initialFallbackOutputDevice;
    const resolution = resolveSavedAudioRoute({
      config: {
        ...initialEngineConfig.audio,
        captureSourceType,
        captureDeviceId: currentDevices.input,
        inputDeviceId: currentDevices.input,
        outputDeviceId: currentDevices.output,
        captureDeviceName: savedCapture?.name ?? null,
        captureDeviceHostapi: savedCapture?.hostapi ?? null,
        outputDeviceName: savedOutput?.name ?? null,
        outputDeviceHostapi: savedOutput?.hostapi ?? null,
      },
      catalog: nextCatalog,
      fallbackCapture: savedCapture,
      fallbackOutput: savedOutput,
    });
    let nextDevices = currentDevices;
    if (resolution.state === "resolved" && resolution.capture.device && resolution.output.device) {
      const nextInput = captureSourceType === "render_loopback"
        ? (resolution.capture.device.loopbackEndpointId ?? resolution.capture.device.endpointId ?? resolution.capture.device.deviceId)
        : resolution.capture.device.deviceId;
      nextDevices = {
        ...currentDevices,
        input: nextInput,
        output: resolution.output.device.deviceId,
      };
      setAudioDeviceRecoveryMessage(null);
      if (
        skipApplyWhenIdentityUnchanged
        && nextDevices.input === currentDevices.input
        && nextDevices.output === currentDevices.output
      ) {
        skipCatalogOnlyAudioApplyKeyRef.current = JSON.stringify([
          captureSourceType,
          nextDevices.input,
          nextDevices.output,
          nextDevices.sampleRate,
          nextDevices.channels,
        ]);
      }
    } else if (preserveSelectionOnFailure) {
      skipCatalogOnlyAudioApplyKeyRef.current = JSON.stringify([
        captureSourceType,
        currentDevices.input,
        currentDevices.output,
        currentDevices.sampleRate,
        currentDevices.channels,
      ]);
    } else {
      nextDevices = {
        ...currentDevices,
        input: resolution.capture.state === "resolved" && resolution.capture.device
          ? (captureSourceType === "render_loopback"
            ? (resolution.capture.device.loopbackEndpointId ?? resolution.capture.device.endpointId ?? resolution.capture.device.deviceId)
            : resolution.capture.device.deviceId)
          : "",
        output: resolution.output.state === "resolved" && resolution.output.device
          ? resolution.output.device.deviceId
          : "",
      };
      setAudioDeviceRecoveryMessage(resolution.message);
      setRouteApplyStatus("failed");
      setRouteApplyError(resolution.message);
    }
    audioDevicesCatalogRef.current = nextCatalog;
    selectedDevicesRef.current = nextDevices;
    setAudioDevicesCatalog(nextCatalog);
    if (nextDevices.input !== currentDevices.input || nextDevices.output !== currentDevices.output) {
      setDevices(nextDevices);
    }
  }
  const isPlaying = true;
  const shouldShowAppOnboarding = !hasSeenAppOnboarding || appOnboardingVersion !== APP_ONBOARDING_VERSION;
  const publishAppStartupStatus = useCallback((status: AppStartupStatus) => {
    window.earloopStartupSplash?.setStatus(status);
    void window.earloopDesktop?.startup?.publishAppStartupStatus?.(status);
  }, []);
  const updateAppStartupStatus = useCallback((status: AppStartupStatus) => {
    setAppStartupStatus(status);
    publishAppStartupStatus(status);
  }, [publishAppStartupStatus]);

  useEffect(() => {
    if (!import.meta.env.DEV) return;

    const showHomeNotice = (message: string) => {
      setScreen("home");
      setSaveNotice(message);
    };
    const publishDebugStartupError = () => publishAppStartupStatus({
      phase: "error",
      title: "Debug: ошибка запуска EarLoop",
      detail: "Тестовое startup-уведомление из window.earloopDebug.",
      recoverable: true,
      errorCode: "DEBUG_STARTUP_ERROR",
      technicalDetails: "This status was published by the dev-only debug API.",
    });
    const debugApi: NonNullable<Window["earloopDebug"]> = {
      systemNotifications: {
        test: async () => {
          if (!window.earloopDesktop?.isDesktop || !("Notification" in window)) return false;
          const permission = Notification.permission === "default"
            ? await Notification.requestPermission()
            : Notification.permission;
          if (permission !== "granted") return false;
          new Notification("EarLoop", {
            body: "Тестовое системное уведомление EarLoop.",
          });
          return true;
        },
      },
      toasts: {
        info: () => showHomeNotice("Debug · Информационное уведомление EarLoop"),
        success: () => showHomeNotice("Debug · Операция успешно завершена"),
        warning: () => showHomeNotice("Debug · Предупреждение EarLoop"),
        error: () => setTransportIssue("debug: тестовое in-app уведомление об ошибке"),
        clear: () => {
          setSaveNotice(null);
          setTransportIssue(null);
        },
      },
      startup: {
        error: publishDebugStartupError,
        ready: () => publishAppStartupStatus({ phase: "ready", title: "EarLoop готов" }),
      },
    };

    window.earloopDebug = debugApi;
    return () => {
      if (window.earloopDebug === debugApi) delete window.earloopDebug;
    };
  }, [publishAppStartupStatus]);
  const appOnboarding = useAppOnboarding({
    // The onboarding controls its own requested screen. Tying `enabled` to the
    // current screen makes the intro bounce settings -> home -> intro because
    // returning to home re-enables the hook and resets it to step zero.
    enabled: interactiveTutorialActive,
    onComplete: () => {
      setInteractiveTutorialActive(false);
    },
  });
  const handleRestartFirstRunOnboarding = () => {
    setInteractiveTutorialActive(false);
    setFirstRunOnboardingStep(0);
    setFirstRunWaveActive(true);
    setFirstRunLaunching(false);
    setForceFirstRunOnboarding(true);
    setScreen("home");
  };

  const handleStartInteractiveTutorial = () => {
    setScreen("settings");
    setInteractiveTutorialActive(true);
    appOnboarding.restart();
  };

  const selectedSessionBaseProfile = savedProfiles.find((profile) => profile.id === sessionBaseProfileId) ?? null;
  const sessionBaseParams = sessionSnapshot.sessionBaseParams;
  const sessionBaseLabel = sessionSnapshot.sessionBaseLabel;
  const pairA = sessionSnapshot.pairA;
  const pairB = sessionSnapshot.pairB;
  const iteration = sessionSnapshot.iteration;
  const progress = sessionSnapshot.progress;
  const pairVersion = sessionSnapshot.pairVersion;
  const iterationHistory = sessionSnapshot.iterationHistory?.length ? sessionSnapshot.iterationHistory : [];
  const currentIterationIndex = Math.max(0, iterationHistory.length - 1);
  const isHistoryMode = iterationHistory.length > 0 && viewedIterationIndex !== currentIterationIndex;
  const viewedIterationSnapshot = iterationHistory[viewedIterationIndex] ?? iterationHistory[currentIterationIndex];
  const modalParams = paramsModalFor === "A" ? pairA.params : paramsModalFor === "B" ? pairB.params : null;
  const managedProfile = useMemo(() => savedProfiles.find((profile) => profile.id === selectedProfile) ?? savedProfiles[0] ?? null, [savedProfiles, selectedProfile]);
  const audioSetupEvaluation = useMemo(
    () => evaluateAudioSetupEnvironment(audioDevicesCatalog, devices, engineStatusSnapshot),
    [audioDevicesCatalog, devices, engineStatusSnapshot],
  );
  const sessionStartupSteps = engineStatusSnapshot.sessionStartupSteps;
  const handleDeviceChange = (field: keyof AudioDevices, value: string) => {
    if (routeApplyStatus === "applying") return;
    if (field === "output" && isAudioRouteDeviceConflict({
      catalog: audioDevicesCatalog,
      captureDeviceId: devices.input,
      outputDeviceId: value,
      captureSourceType: audioSetupEvaluation.selectedCaptureSourceType,
    })) {
      setRouteApplyStatus("failed");
      setRouteApplyError("Устройство ввода и вывода не могут совпадать. Выберите другой физический выход.");
      return;
    }
    setDevices((current) => {
      if (field === "output") {
        if (isAudioRouteDeviceConflict({
          catalog: audioDevicesCatalog,
          captureDeviceId: current.input,
          outputDeviceId: value,
          captureSourceType: audioSetupEvaluation.selectedCaptureSourceType,
        })) return current;
        const nextPair = resolveAudioPairWithAutoOutput({
          captureDeviceId: current.input,
          outputDeviceId: value,
          preferredOutputId: value,
          fallbackOutputId: initialEngineConfig.audio.outputDeviceId,
          catalog: audioDevicesCatalog,
        });
        return {
          ...current,
          input: nextPair.input,
          output: nextPair.output,
          sampleRate: nextPair.sampleRate,
        };
      }
      if (field === "input") {
        const nextPair = resolveAudioPairWithAutoOutput({
          captureDeviceId: value,
          outputDeviceId: current.output,
          preferredOutputId: current.output,
          fallbackOutputId: initialEngineConfig.audio.outputDeviceId,
          catalog: audioDevicesCatalog,
        });
        return {
          ...current,
          input: nextPair.input,
          output: nextPair.output,
          sampleRate: nextPair.sampleRate,
        };
      }
      return {
        ...current,
        [field]: value,
      };
    });
  };

  const handleCloseBehaviorChange = (value: "tray" | "quit") => {
    const persistedValue = desktopBridge?.preferences?.saveCloseBehavior?.(value) ?? value;
    setCloseBehavior(persistedValue);
  };

  const handleLaunchAtLoginChange = async (value: boolean) => {
    setLaunchAtLogin(value);
    const result = await desktopBridge?.preferences?.saveLaunchAtLogin?.(value);
    if (result?.error) {
      setTransportIssue(`autostart: ${result.error}`);
    } else {
      setTransportIssue((current) => current?.startsWith("autostart:") ? null : current);
    }
  };

  const markProfileMutation = (kind: "name" | "perceptual" | "preamp" | "lock") => {
    const next = ++profileMutationRef.current.sequence;
    profileMutationRef.current[kind] = next;
    setProfileEditorDirty(true);
    setProfileSaveStatus("idle");
    setProfileSaveError(null);
  };

  const handleResetManagedProfile = async () => {
    const baseline = profileEditorBaselineRef.current;
    if (!managedProfile || !baseline || baseline.id !== managedProfile.id) return;
    const requestId = ++profileSaveRequestRef.current;
    const resetRevision = ++profileMutationRef.current.sequence;
    setProfileSaveStatus("saving");
    setProfileSaveError(null);
    try {
      const original = baseline.snapshot;
      const nextProfiles = await requestEngineCommand("updateProfile", {
        profileId: original.id,
        updateKind: "exact",
        name: original.name,
        params: original.params,
        zContract: original.zContract,
        frequencies: original.frequencies,
        eqDb: original.eqDb,
        preampDb: original.preampDb,
        preampAutoLocked: original.preampAutoLocked ?? false,
        pipelineConfig: original.pipelineConfig,
        metadata: original.metadata,
      });
      if (requestId !== profileSaveRequestRef.current) return;
      setSavedProfiles(nextProfiles);
      profileMutationRef.current = { sequence: resetRevision, saved: resetRevision, name: resetRevision, perceptual: resetRevision, preamp: resetRevision, lock: resetRevision };
      setProfileEditorName(baseline.name);
      setProfileEditorParams(baseline.params);
      setProfileEditorCurve(baseline.curve);
      setProfileEditorPreampAutoLocked(baseline.preampAutoLocked);
      setProfileEditorPreampOrigin("stored");
      setProfileEditorDirty(false);
      setProfileSaveStatus("saved");
      void refreshRuntimeSnapshots();
    } catch (error) {
      if (requestId !== profileSaveRequestRef.current) return;
      setProfileSaveStatus("error");
      setProfileSaveError(error instanceof Error ? error.message : "Не удалось восстановить профиль");
    }
  };

  const updateManagedProfileParam = (key: keyof ProfileEditorParams, nextValue: number) => {
    setProfileEditorParams((current) => ({ ...current, [key]: Number(nextValue.toFixed(2)) }));
    markProfileMutation("perceptual");
  };

  const updateManagedProfileName = (nextName: string) => {
    setProfileEditorName(nextName);
    markProfileMutation("name");
    setProfileSaveStatus(nextName.trim() ? "idle" : "error");
    setProfileSaveError(nextName.trim() ? null : "Название не может быть пустым");
  };

  const updateManagedProfilePreamp = (nextValue: number) => {
    const clamped = Math.max(-16, Math.min(6, Number(nextValue.toFixed(1))));
    setProfileEditorCurve((current) => ({ ...current, preampDb: clamped }));
    setProfileEditorPreampOrigin(profileEditorPreampAutoLocked ? "locked" : "manual");
    markProfileMutation("preamp");
  };

  const toggleManagedProfilePreampLock = () => {
    const nextLocked = !profileEditorPreampAutoLocked;
    setProfileEditorPreampAutoLocked(nextLocked);
    setProfileEditorPreampOrigin(nextLocked ? "locked" : "manual");
    markProfileMutation("lock");
  };

  const handleDeleteManagedProfile = async () => {
    if (!managedProfile || savedProfiles.length <= 1) return;
    setProfileSaveStatus("saving");
    try {
      const remainingProfiles = await requestEngineCommand("deleteProfile", { profileId: managedProfile.id });
      setSavedProfiles(remainingProfiles);
      const [nextMainState, nextEngineStatus] = await Promise.all([
        requestEngineCommand("getMainState", undefined),
        requestEngineCommand("getEngineStatus", undefined),
      ]);

      setMainStateSnapshot(nextMainState);
      setEngineStatusSnapshot(nextEngineStatus);
      setSelectedProfile(nextMainState.activeProfileId ?? remainingProfiles[0]?.id ?? "");
      setProfileSaveStatus("saved");
      setProfileSaveError(null);
    } catch (error) {
      setProfileSaveStatus("error");
      setProfileSaveError(error instanceof Error ? error.message : "Не удалось удалить профиль");
    }
  };

  const handleSaveManagedProfileAsNew = async () => {
    if (!managedProfile || !profileEditorName.trim()) return;
    const baseline = profileEditorBaselineRef.current;
    if (!baseline || baseline.id !== managedProfile.id) return;

    const sourceProfileId = managedProfile.id;
    const baseName = profileEditorName.trim();
    const names = new Set(
      savedProfiles
        .filter((profile) => profile.id !== sourceProfileId)
        .map((profile) => profile.name.trim().toLocaleLowerCase()),
    );
    names.add(baseline.snapshot.name.trim().toLocaleLowerCase());
    let nextName = baseName;
    if (names.has(nextName.toLocaleLowerCase())) {
      nextName = `${baseName} — копия`;
      let suffix = 2;
      while (names.has(nextName.toLocaleLowerCase())) nextName = `${baseName} — копия ${suffix++}`;
    }

    ++profileSaveRequestRef.current;
    setProfileSaveStatus("saving");
    setProfileSaveError(null);

    let result: { profileId: string; profiles: SavedProfile[]; savedProfile: SavedProfile };
    try {
      const params = legacyParamsFromEditor(profileEditorParams);
      const candidate = {
        id: "A" as const,
        params,
        score: 0,
        frequencies: [...profileEditorCurve.frequencies],
        eqDb: [...profileEditorCurve.eqDb],
        preampDb: profileEditorCurve.preampDb,
        preampAutoLocked: profileEditorPreampAutoLocked,
        zContract: [...profileEditorCurve.zContract],
      };
      result = await requestEngineCommand("saveProfile", {
        name: nextName,
        finalChoice: "A",
        pairA: candidate,
        pairB: { ...candidate, id: "B" },
        pipelineConfig: managedProfile.pipelineConfig,
        sessionBaseParams: params,
        metadata: {
          ...(managedProfile.metadata ?? {}),
          createdFrom: "profile-editor",
          sourceProfileId,
        },
      });
    } catch (error) {
      setProfileSaveStatus("error");
      setProfileSaveError(error instanceof Error ? error.message : "Не удалось создать копию профиля");
      return;
    }

    const savedProfile = result.savedProfile;
    const savedEditorParams = editorParamsFromProfile(savedProfile);
    const savedCurve = {
      frequencies: savedProfile.frequencies ?? [...profileEditorCurve.frequencies],
      eqDb: savedProfile.eqDb ?? [...profileEditorCurve.eqDb],
      preampDb: savedProfile.preampDb ?? profileEditorCurve.preampDb,
      zContract: savedProfile.zContract ?? [...profileEditorCurve.zContract],
      mapperVersion: savedProfile.pipelineConfig.mapperId,
      curveSource: "saved_profile",
    } satisfies MapperCurveResult;

    setSavedProfiles(result.profiles);
    setSelectedProfile(result.profileId);
    setProfileEditorName(savedProfile.name);
    setProfileEditorParams(savedEditorParams);
    setProfileEditorCurve(savedCurve);
    setProfileEditorPreampAutoLocked(savedProfile.preampAutoLocked ?? false);
    setProfileEditorPreampOrigin("stored");
    setProfileEditorDirty(false);
    profileEditorBaselineRef.current = {
      id: savedProfile.id,
      name: savedProfile.name,
      params: savedEditorParams,
      curve: savedCurve,
      snapshot: cloneSavedProfileSnapshot(savedProfile),
      preampAutoLocked: savedProfile.preampAutoLocked ?? false,
    };
    setMainStateSnapshot((current) => ({
      ...current,
      activeProfileId: savedProfile.id,
      activeProfileName: savedProfile.name,
    }));

    const savedRevision = ++profileMutationRef.current.sequence;
    profileMutationRef.current = { sequence: savedRevision, saved: savedRevision, name: savedRevision, perceptual: savedRevision, preamp: savedRevision, lock: savedRevision };
    setProfileSaveStatus("saved");
    setProfileSaveError(null);
  };

  const resetSessionFlow = async () => {
    const resetRequestId = ++sessionResetRequestRef.current;
    sessionResetInFlightRef.current = true;

    // Сразу инвалидируем всю старую session activity.
    sessionPreparationRequestRef.current += 1;
    sessionPreparationInFlightRef.current = false;
    pendingSessionStartRef.current = null;

    pairPreparationRequestRef.current += 1;
    pairRequestInFlightRef.current = false;

    previewRequestVersionRef.current += 1;

    historicalPrepareRequestRef.current += 1;
    historicalPrepareInFlightRef.current = false;
    historicalSaveInFlightRef.current = false;

    stabilityDecisionInFlightRef.current = false;

    // UI очищаем СРАЗУ, до backend request.
    setListeningTarget("base");
    setFeedback("none");
    setParamsModalFor(null);
    setFinalChoice(null);
    setComparisonSessionPhase("idle");
    setSessionPreviewStatus(null);
    setSessionFlowError(null);
    setSessionStartupStep(0);

    setProfileDraftName(engineStatusSnapshot.defaultProfileName);

    setHistoryFinalSelection(null);
    setPreparedHistoricalResult(null);
    setIsPreparingHistoricalResult(false);

    historicalFinalizationKeyRef.current = crypto.randomUUID();

    setShowSessionPipelineConfig(false);
    setSaveNotice(null);
    setShowFeedbackJump(false);
    setIsGeneratingPair(false);
    setIsStabilityDecisionPending(false);
    setResultSaveState("pending");

    try {
      const resetSnapshot = await requestEngineCommand("createSession", {
        profiles: savedProfiles,
        pipelineConfig: sessionPipelineConfig,
        sessionBaseProfileId,
      });

      // Если за это время случился ещё один reset —
      // старый ответ ничего не должен менять.
      if (resetRequestId !== sessionResetRequestRef.current) {
        return;
      }

      setSessionSnapshot(resetSnapshot);

      setViewedIterationIndex(
        Math.max(
          0,
          (resetSnapshot.iterationHistory?.length ?? 1) - 1,
        ),
      );

      setSessionPipelineConfig(resetSnapshot.sessionPipelineConfig);

      setTransportIssue((current) =>
        current?.startsWith("createSession:")
          ? null
          : current,
      );
    } catch (error) {
      if (resetRequestId !== sessionResetRequestRef.current) {
        return;
      }

      const resetError =
        error instanceof Error
          ? error
          : new Error(String(error));

      setSessionFlowError(resetError);
      setTransportIssue(`createSession: ${resetError.message}`);
    } finally {
      if (resetRequestId === sessionResetRequestRef.current) {
        sessionResetInFlightRef.current = false;
      }
    }
  };

  const handleHomeToggle = async () => {
    if (processingToggleInFlightRef.current) return;

    const nextEnabled = !mainStateSnapshot.processingEnabled;
    processingToggleInFlightRef.current = true;

    try {
      const nextMainState =
        await requestEngineCommand("setProcessingEnabled", {
          enabled: nextEnabled,
        });

      applyMainRuntimeState(nextMainState);

      if (!nextEnabled) {
        setWasDisabledOnce(true);
        return;
      }

      if (wasDisabledOnce) {
        setShowIntroHint(false);
      }
    } catch (error) {
      setTransportIssue(
        `processing: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
    } finally {
      processingToggleInFlightRef.current = false;
    }
  };

  const handleFirstRunEnsureBypass = () => {
    if (!mainStateSnapshot.processingEnabled) return;

    void requestEngineCommand("setProcessingEnabled", {
      enabled: false,
    })
      .then(applyMainRuntimeState)
      .catch((error) => {
        setTransportIssue(
          `processing: ${
            error instanceof Error ? error.message : String(error)
          }`,
        );
      });
  };

  const handleReadDefaultRenderEndpoint = useCallback(
    () => requestEngineCommand("getDefaultRenderEndpoint", undefined),
    [],
  );

  const completeFirstRun = () => {
    const captureDirection = audioSetupEvaluation.selectedCaptureSourceType === "input" ? "input" : "output";
    const selectedInputDevice = describeAudioDeviceSelection({ catalog: audioDevicesCatalog, deviceId: devices.input, direction: captureDirection });
    const selectedOutputDevice = describeAudioDeviceSelection({ catalog: audioDevicesCatalog, deviceId: devices.output, direction: "output" });
    saveUiSettings({
      ...loadUiSettings(),
      hasSeenAppOnboarding: true,
      appOnboardingVersion: APP_ONBOARDING_VERSION,
      firstRunOnboardingStep: 0,
      hasCompletedInitialAudioSetup: true,
      lastSelectedProfileId: selectedProfile,
      lastSelectedInputDeviceId: devices.input,
      lastSelectedOutputDeviceId: devices.output,
      lastSelectedInputDevice: selectedInputDevice,
      lastSelectedOutputDevice: selectedOutputDevice,
    });
    setHasSeenAppOnboarding(true);
    setAppOnboardingVersion(APP_ONBOARDING_VERSION);
    setFirstRunOnboardingStep(0);
    setHasCompletedInitialAudioSetup(true);
    setForceFirstRunOnboarding(false);
    setScreen("home");
    updateAppStartupStatus({ phase: "ready", title: "EarLoop готов" });
    window.earloopStartupSplash?.fadeOutAndRemove();
  };

  const handleFirstRunStepChange = (nextStep: number) => {
    setFirstRunOnboardingStep(nextStep);
    setFirstRunWaveActive(nextStep < 5);
  };

  const handleFirstRunBehaviorSave = async (settings: { launchAtLogin: boolean; closeBehavior: "tray" | "quit" }) => {
    const persistedCloseBehavior = desktopBridge?.preferences?.saveCloseBehavior?.(settings.closeBehavior) ?? settings.closeBehavior;
    setCloseBehavior(persistedCloseBehavior);
    setLaunchAtLogin(settings.launchAtLogin);
    try {
      const result = await desktopBridge?.preferences?.saveLaunchAtLogin?.(settings.launchAtLogin);
      if (result?.error) {
        setTransportIssue(`autostart: ${result.error}`);
        return { ok: false, error: result.error };
      }
      return { ok: true };
    } catch (error) {
      return { ok: false, error: error instanceof Error ? error.message : String(error) };
    }
  };

  const handleFirstRunProfileSelection = (profileId: string) => {
    if (firstRunLaunching) return;
    setSelectedProfile(profileId);
  };

  const handleFirstRunLaunch = async () => {
    if (firstRunLaunching) return;
    setFirstRunLaunching(true);
    setFirstRunWaveActive(false);
    try {
      const selectedState =
        await requestEngineCommand("setActiveProfile", {
          profileId: selectedProfile,
        });

      applyMainRuntimeState(selectedState);

      let enabledState =
        await requestEngineCommand("setProcessingEnabled", {
          enabled: true,
        });

      applyMainRuntimeState(enabledState);

      for (let attempt = 0; attempt < 40; attempt += 1) {
        const runtimeStatus = enabledState.runtimeProfileStatus;
        if (runtimeStatus?.applyStatus === "failed" || runtimeStatus?.lastError) {
          throw new Error(runtimeStatus.lastError ?? "Не удалось применить выбранный профиль");
        }
        if (enabledState.processingEnabled && runtimeStatus?.appliedToAudio) break;
        await new Promise<void>((resolve) => window.setTimeout(resolve, 50));
        enabledState = await requestEngineCommand("getMainState", undefined);
        applyMainRuntimeState(enabledState);
      }

      if (!enabledState.processingEnabled || !enabledState.runtimeProfileStatus?.appliedToAudio) {
        throw new Error("Аудиопроцессор не подтвердил запуск");
      }

      setFirstRunWaveActive(true);
      await new Promise<void>((resolve) => window.setTimeout(resolve, 700));
      completeFirstRun();
    } catch (error) {
      try {
        const bypassState =
          await requestEngineCommand("setProcessingEnabled", {
            enabled: false,
          });

      applyMainRuntimeState(bypassState);
      } catch {
        // Preserve the original launch error; the UI remains visually inactive.
      }
      setFirstRunWaveActive(false);
      throw error;
    } finally {
      setFirstRunLaunching(false);
    }
  };

  const handleActiveProfileChange = async (profileId: string) => {
    if (profileSwitchInFlightRef.current) return;
    if (profileId === mainStateSnapshot.activeProfileId) {
      setSelectedProfile(profileId);
      return;
    }

    const previousProfileId = selectedProfile;

    profileSwitchInFlightRef.current = true;

    try {
      const nextMainState = await requestEngineCommand("setActiveProfile", {
        profileId,
      });

      applyMainRuntimeState(nextMainState);
      setSelectedProfile(nextMainState.activeProfileId ?? profileId);

      setTransportIssue((current) =>
        current?.startsWith("profile:") ? null : current
      );
    } catch (error) {
      setSelectedProfile(previousProfileId);

      const message =
        error instanceof Error ? error.message : String(error);

      setTransportIssue(`profile: ${message}`);
    } finally {
      profileSwitchInFlightRef.current = false;
    }
  };

  const restoreActiveRuntimeProfile = async (): Promise<MainRuntimeState> => {
    const activeProfileId =
      mainStateSnapshot.activeProfileId ?? selectedProfile;

    const nextMainState = activeProfileId
      ? await requestEngineCommand("setActiveProfile", {
          profileId: activeProfileId,
        })
      : await requestEngineCommand("setProcessingEnabled", {
          enabled: mainStateSnapshot.processingEnabled,
        });

    setSelectedProfile(
      nextMainState.activeProfileId ?? activeProfileId ?? ""
    );

    applyMainRuntimeState(nextMainState);

    return nextMainState;
  };

const handlePreviewTarget = async (
  target: ListeningTarget,
  snapshot = sessionSnapshot,
  historical?: SessionIterationSnapshot,
): Promise<SessionPreviewStatus> => {
  const requestVersion = ++previewRequestVersionRef.current;

  try {
    const previewStatus = await requestEngineCommand("previewSessionTarget", {
      sessionId: snapshot.sessionId,
      target,
      iteration: historical?.iteration,
      pairVersion: historical?.pairVersion,
    });

    if (requestVersion !== previewRequestVersionRef.current) {
      return previewStatus;
    }

    setSessionPreviewStatus(previewStatus);

    if (previewStatus.applyStatus !== "failed") {
      setListeningTarget(target);
    }

    return previewStatus;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);

    const failedStatus: SessionPreviewStatus = {
      sessionId: snapshot.sessionId,
      target,
      label: null,
      processorMode: "passthrough",
      eqCurveReady: false,
      eqBandCount: null,
      preampDb: null,
      appliedToAudio: false,
      applyStatus: "failed",
      lastError: message,
      diagnostics: {
        transportError: message,
      },
    };

    if (requestVersion === previewRequestVersionRef.current) {
      setSessionPreviewStatus(failedStatus);
    }

    return failedStatus;
  }
};
  const sessionPreviewHandlerRef = useRef(handlePreviewTarget);
  sessionPreviewHandlerRef.current = handlePreviewTarget;

  const handleViewIteration = (index: number) => {
    historicalPrepareRequestRef.current += 1;
    historicalPrepareInFlightRef.current = false;
    setIsPreparingHistoricalResult(false);
    const bounded = Math.max(0, Math.min(currentIterationIndex, index));
    if (!isHistoryMode && bounded !== currentIterationIndex) currentPreviewTargetBeforeHistoryRef.current = listeningTarget;
    setViewedIterationIndex(bounded);
    const targetSnapshot = iterationHistory[bounded];
    if (targetSnapshot && bounded !== currentIterationIndex) {
      const target = (targetSnapshot.selectedTarget ?? "base") as ListeningTarget;
      void handlePreviewTarget(target, sessionSnapshot, targetSnapshot);
    }
  };

  const handleReturnToCurrentIteration = () => {
    historicalPrepareRequestRef.current += 1;
    historicalPrepareInFlightRef.current = false;
    setIsPreparingHistoricalResult(false);
    setHistoryFinalSelection(null);
    setPreparedHistoricalResult(null);
    historicalFinalizationKeyRef.current = crypto.randomUUID();
    setViewedIterationIndex(currentIterationIndex);
    void handlePreviewTarget(currentPreviewTargetBeforeHistoryRef.current, sessionSnapshot);
  };

  const handleHistoryPreview = (target: ListeningTarget) => {
  if (isHistoryMode && viewedIterationSnapshot) {
    void handlePreviewTarget(target, sessionSnapshot, viewedIterationSnapshot);
    return;
  }

  void handlePreviewTarget(target);
};

  const handleRequestHistoricalFinish = async () => {
    if (!isHistoryMode || !viewedIterationSnapshot || historicalPrepareInFlightRef.current) return;
    const pairVersion = viewedIterationSnapshot.pairVersion;
    if (typeof pairVersion !== "number") {
      setSessionFlowError(new Error("Исторический снимок не содержит версию пары"));
      return;
    }
    const selection: PendingSessionFinalSelection = {
      sessionId: sessionSnapshot.sessionId,
      iteration: viewedIterationSnapshot.iteration,
      pairVersion,
      target: listeningTarget,
      source: "history",
      label: listeningTarget === "base" ? "Опорный вариант" : `Вариант ${listeningTarget}`,
    };
    const requestVersion = ++historicalPrepareRequestRef.current;
    historicalPrepareInFlightRef.current = true;
    setIsPreparingHistoricalResult(true);
    try {
      const prepared =
      await requestEngineCommand("prepareHistoricalResult", {
        sessionId: selection.sessionId,
        iteration: selection.iteration,
        pairVersion,
        target: selection.target,
      });
      if (requestVersion !== historicalPrepareRequestRef.current) return;
      if (prepared.sessionId !== selection.sessionId
        || prepared.iteration !== selection.iteration
        || prepared.pairVersion !== pairVersion
        || prepared.target !== selection.target) {
        throw new Error("Backend вернул другой исторический снимок");
      }
      const samePendingSelection = historyFinalSelection
        && historyFinalSelection.sessionId === selection.sessionId
        && historyFinalSelection.iteration === selection.iteration
        && historyFinalSelection.pairVersion === selection.pairVersion
        && historyFinalSelection.target === selection.target;
      setHistoryFinalSelection(selection);
      setPreparedHistoricalResult(prepared);
      if (!samePendingSelection) {
        setProfileDraftName(`Профиль EarLoop ${new Date().toLocaleDateString("ru-RU")}`);
        historicalFinalizationKeyRef.current = crypto.randomUUID();
      }
      setFinalChoice(selection.target);
      setResultSaveState("pending");
      setSaveNotice(null);
    } catch (error) {
      setSessionFlowError(error instanceof Error ? error : new Error(String(error)));
    } finally {
      if (requestVersion === historicalPrepareRequestRef.current) {
        historicalPrepareInFlightRef.current = false;
        setIsPreparingHistoricalResult(false);
      }
    }
  };

  const startNextPairGeneration = (target?: ListeningTarget) => {
    if (pairRequestInFlightRef.current || sessionSnapshot.stabilityPromptPending) return;
    const selectedTarget = target ?? listeningTarget;
    const nextFeedback = target ? "none" : feedback;
    setIsGeneratingPair(true);
    pairRequestInFlightRef.current = true;
    const requestId = ++pairPreparationRequestRef.current;
    const isCurrentRequest = () => pairPreparationRequestRef.current === requestId;
    const requestPairVersion = pairVersion;
    const minimumAnimationDuration = waitForMs(NEXT_PAIR_MINIMUM_MS);
    void (async () => {
      try {
        await waitForVisiblePreparationFrame();
        if (!isCurrentRequest()) return;
        if (target) {
          await handlePreviewTarget(target);
          if (!isCurrentRequest()) return;
        }
        const nextSession = await requestEngineCommand("generateNextPair", {
          profiles: savedProfiles,
          pipelineConfig: sessionPipelineConfig,
          sessionBaseProfileId,
          sessionBaseParams: sessionSnapshot.sessionBaseParams,
          sessionBaseLabel: sessionSnapshot.sessionBaseLabel,
          iteration,
          progress,
          pairVersion,
          selectedTarget,
          feedback: nextFeedback,
          voteId: crypto.randomUUID(),
        });
        if (!isCompleteSessionSnapshot(nextSession)) {
          throw new Error("generateNextPair returned incomplete SessionSnapshot");
        }
        if (!isCurrentRequest()) return;

        setSessionSnapshot((current) =>
          current.pairVersion > requestPairVersion ? current : nextSession
        );

        setViewedIterationIndex(
          Math.max(0, (nextSession.iterationHistory?.length ?? 1) - 1),
        );

        const nextPreviewStatus = await handlePreviewTarget("base", nextSession);

        if (nextPreviewStatus.applyStatus === "failed") {
          setListeningTarget("base");
        } else {
          setListeningTarget(nextPreviewStatus.target ?? "base");
        }

        const pairIdentity = currentSessionPairIdentity(nextSession);
        const [preparationResult] = await Promise.all([
          requestEngineCommand("prepareSessionPreviews", {
            sessionId: nextSession.sessionId,
            iteration: pairIdentity.iteration,
            pairVersion: pairIdentity.pairVersion,
            targets: ["A", "B"],
          }).catch((error): PrepareSessionPreviewsResult => {
            const message = error instanceof Error ? error.message : String(error);
            return {
              sessionId: nextSession.sessionId,
              iteration: pairIdentity.iteration,
              pairVersion: pairIdentity.pairVersion,
              preparedTargets: [],
              errors: [
                { target: "A", error: message },
                { target: "B", error: message },
              ],
            };
          }),
          minimumAnimationDuration,
        ]);
        if (!isCurrentRequest()) return;
        if (preparationResult.sessionId !== nextSession.sessionId
          || preparationResult.iteration !== pairIdentity.iteration
          || preparationResult.pairVersion !== pairIdentity.pairVersion) {
          throw new Error("prepareSessionPreviews returned a stale pair");
        }
        if (preparationResult.errors.length > 0) {
          const detail = preparationResult.errors.map(({ target: failedTarget, error }) => `${failedTarget}: ${error}`).join("; ");
          console.error("[session] next pair prefit failed; on-demand preview remains available", preparationResult);
          setTransportIssue(`prepareSessionPreviews: ${detail}`);
        } else {
          setTransportIssue((current) => current?.startsWith("prepareSessionPreviews:") ? null : current);
        }

        setFeedback("none");
      } catch (error) {
        if (isCurrentRequest()) {
          setSessionFlowError(
            error instanceof Error ? error : new Error(String(error)),
          );
        }
      } finally {
        if (isCurrentRequest()) {
          pairRequestInFlightRef.current = false;
          setIsGeneratingPair(false);
        }
      }
    })();
  };

  const handleContinueStableSession = async () => {
    if (stabilityDecisionInFlightRef.current) return;

    stabilityDecisionInFlightRef.current = true;
    setIsStabilityDecisionPending(true);

    try {
      const nextSession = await requestEngineCommand("continueSession", {
        decisionId: crypto.randomUUID(),
      });

      setSessionSnapshot(nextSession);
      setViewedIterationIndex(
        Math.max(0, (nextSession.iterationHistory?.length ?? 1) - 1),
      );
    } catch (error) {
      setSessionFlowError(
        error instanceof Error ? error : new Error(String(error)),
      );
    } finally {
      stabilityDecisionInFlightRef.current = false;
      setIsStabilityDecisionPending(false);
    }
  };

  const handleFinishStableSession = async () => {
    if (stabilityDecisionInFlightRef.current) return;
    stabilityDecisionInFlightRef.current = true;
    setIsStabilityDecisionPending(true);
    const stableName = `Профиль EarLoop ${new Date().toLocaleDateString("ru-RU")}`;
    try {
      const result = await requestEngineCommand(
      "saveProfileFromSession",
      {
        sessionId: sessionSnapshot.sessionId,
        name: stableName,
        finalChoice: "base",
        completionReason: "stable-profile",
        finalizationKey: crypto.randomUUID(),
      },
    );
      setSavedProfiles(result.profiles);
      setProfileDraftName(stableName);
      setFinalChoice("base");
      setResultSaveState("saved");
      setSaveNotice(`Профиль «${stableName}» сохранён`);
      const [nextMainState, nextEngineStatus] = await Promise.all([
        requestEngineCommand("getMainState", undefined),
        requestEngineCommand("getEngineStatus", undefined),
      ]);

      setMainStateSnapshot(nextMainState);
      setEngineStatusSnapshot(nextEngineStatus);
    } catch (error) {
      setSessionFlowError(error instanceof Error ? error : new Error(String(error)));
      stabilityDecisionInFlightRef.current = false;
      setIsStabilityDecisionPending(false);
    } finally {
      stabilityDecisionInFlightRef.current = false;
      setIsStabilityDecisionPending(false);
    }
  };

  const handleReject = () => {
    startNextPairGeneration();
  };

  const handleCardDoubleClick = (target: PairKey) => {
    if (isGeneratingPair) return;
    setFeedback("none");
    startNextPairGeneration(target);
  };

  const handleFinish = () => {
    setHistoryFinalSelection(null);
    setPreparedHistoricalResult(null);
    historicalFinalizationKeyRef.current = crypto.randomUUID();
    const suggestedName = listeningTarget === "base" ? "Базовый профиль" : `Профиль ${listeningTarget}`;
    setProfileDraftName(suggestedName);
    setSaveNotice(null);
    setResultSaveState("pending");
    setFinalChoice(listeningTarget);
  };

  const handleSaveProfile = async () => {
    if (historicalSaveInFlightRef.current || resultSaveState === "saving") return;
    const trimmedName = profileDraftName.trim();
    if (!trimmedName) {
      setSaveNotice("Укажи название профиля");
      return;
    }
    if (trimmedName.length > 80) {
      setSaveNotice("Название профиля должно быть не длиннее 80 символов");
      return;
    }

    historicalSaveInFlightRef.current = true;
    setResultSaveState("saving");
    setSaveNotice(null);
    await new Promise<void>((resolve) => window.requestAnimationFrame(() => resolve()));
    try {
      const historicalSelection = historyFinalSelection && preparedHistoricalResult
        ? historyFinalSelection
        : null;
      const result =
      await requestEngineCommand(
        "saveProfileFromSession",
        historicalSelection
          ? {
              sessionId: sessionSnapshot.sessionId,
              name: trimmedName,
              finalChoice: historicalSelection.target,
              completionReason: "history-selection",
              finalizationKey: historicalFinalizationKeyRef.current,
              selectionSource: "history",
              sourceIteration: historicalSelection.iteration,
              sourcePairVersion: historicalSelection.pairVersion,
              sourceTarget: historicalSelection.target,
            }
          : {
              sessionId: sessionSnapshot.sessionId,
              name: trimmedName,
              finalChoice: finalChoice ?? "base",
              completionReason: "manual",
              finalizationKey: crypto.randomUUID(),
            },
      );
      setSavedProfiles(result.profiles);
      const [nextMainState, nextEngineStatus] = await Promise.all([
        requestEngineCommand("getMainState", undefined),
        requestEngineCommand("getEngineStatus", undefined),
      ]);

      setMainStateSnapshot(nextMainState);
      setEngineStatusSnapshot(nextEngineStatus);
      setSelectedProfile(nextMainState.activeProfileId ?? result.profileId);
      if (historicalSelection) {
        setProfileDraftName(trimmedName);
        setSessionSnapshot((current) => ({ ...current, finalized: true, completionReason: "history-selection" }));
        setResultSaveState("saved");
        setSaveNotice(`Профиль «${trimmedName}» сохранён`);
      } else {
        setScreen("home");
        void resetSessionFlow();
        setSaveNotice(`Профиль «${trimmedName}» сохранён`);
      }
    } catch (error) {
      setResultSaveState("pending");
      setSaveNotice(error instanceof Error ? `Не удалось сохранить профиль: ${error.message}` : "Не удалось сохранить профиль");
    } finally {
      historicalSaveInFlightRef.current = false;
    }
  };

  const handleCancelSession = () => {
    void restoreActiveRuntimeProfile().catch((error) => {
      setTransportIssue(
        `profile restore: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
    });

    setScreen("home");
    void resetSessionFlow();
  };

  useEffect(() => {
    if (managedProfile) {
      setProfileEditorName(managedProfile.name);
      const editorParams = editorParamsFromProfile(managedProfile);
      const curve = {
        frequencies: managedProfile.frequencies ?? [],
        eqDb: managedProfile.eqDb ?? [],
        preampDb: managedProfile.preampDb ?? 0,
        zContract: managedProfile.zContract ?? [],
        mapperVersion: managedProfile.pipelineConfig.mapperId,
        curveSource: "saved_profile",
      } satisfies MapperCurveResult;
      setProfileEditorParams(editorParams);
      setProfileEditorCurve(curve);
      setProfileEditorPreampAutoLocked(managedProfile.preampAutoLocked ?? false);
      setProfileEditorPreampOrigin("stored");
      profileEditorBaselineRef.current = {
        id: managedProfile.id,
        name: managedProfile.name,
        params: editorParams,
        curve,
        snapshot: cloneSavedProfileSnapshot(managedProfile),
        preampAutoLocked: managedProfile.preampAutoLocked ?? false,
      };
      profileMutationRef.current = { sequence: 0, saved: 0, name: 0, perceptual: 0, preamp: 0, lock: 0 };
      setProfileEditorDirty(false);
      setProfileSaveStatus("saved");
      setProfileSaveError(null);
    }
    // Deliberately initialize the edit baseline only when selection changes.
    // Autosave replaces the profile object, but Reset must keep the pre-edit baseline.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [managedProfile?.id]);

  useEffect(() => {
    if (!profileEditorDirty || profileMutationRef.current.perceptual <= profileMutationRef.current.saved) return;
    let cancelled = false;
    const previewRevision = profileMutationRef.current.perceptual;
    setProfileEditorCurvePending(true);
    const timer = window.setTimeout(() => {
      void requestEngineCommand("mapProfileParams", { zContract: editorParamsToZContract(profileEditorParams) })
        .then((mapped) => {
          if (!cancelled && previewRevision === profileMutationRef.current.perceptual) {
            setProfileEditorCurve((current) => ({ ...mapped, preampDb: current.preampDb }));
          }
        })
        .finally(() => {
          if (!cancelled) setProfileEditorCurvePending(false);
        });
    }, 120);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [profileEditorDirty, profileEditorParams]);

  useEffect(() => {
    if (!profileEditorDirty || !managedProfile) return;
    const trimmedName = profileEditorName.trim();
    if (!trimmedName) {
      setProfileSaveStatus("error");
      setProfileSaveError("Название не может быть пустым");
      return;
    }
    const requestId = ++profileSaveRequestRef.current;
    const captured = { ...profileMutationRef.current };
    const latestKind = captured.perceptual > captured.saved
      ? "perceptual"
      : captured.preamp > captured.saved
        ? "preamp"
        : captured.lock > captured.saved
          ? "lock"
          : "name";
    const timer = window.setTimeout(() => {
      if (requestId !== profileSaveRequestRef.current) return;
      setProfileSaveStatus("saving");
      setProfileSaveError(null);
      const updatePayload = latestKind === "perceptual" ? {
        profileId: managedProfile.id,
        name: trimmedName,
        zContract: editorParamsToZContract(profileEditorParams),
        preampDb: profileEditorCurve.preampDb,
        preampAutoLocked: profileEditorPreampAutoLocked,
        preservePreamp: captured.preamp > captured.perceptual,
        updateKind: "perceptual" as const,
      } : latestKind === "preamp" ? {
        profileId: managedProfile.id,
        name: trimmedName,
        preampDb: profileEditorCurve.preampDb,
        preampAutoLocked: profileEditorPreampAutoLocked,
        updateKind: "preamp" as const,
      } : latestKind === "lock" ? {
        profileId: managedProfile.id,
        name: trimmedName,
        preampAutoLocked: profileEditorPreampAutoLocked,
        updateKind: "lock" as const,
      } : {
        profileId: managedProfile.id,
        name: trimmedName,
        updateKind: "rename" as const,
      };
      void requestEngineCommand("updateProfile", updatePayload).then((nextProfiles) => {
        if (requestId !== profileSaveRequestRef.current) return;
        setSavedProfiles(nextProfiles);
        const updatedProfile = nextProfiles.find((profile) => profile.id === managedProfile.id);
        if (updatedProfile) {
          setProfileEditorCurve({
            frequencies: updatedProfile.frequencies ?? [],
            eqDb: updatedProfile.eqDb ?? [],
            preampDb: updatedProfile.preampDb ?? 0,
            zContract: updatedProfile.zContract ?? [],
            mapperVersion: updatedProfile.pipelineConfig.mapperId,
            curveSource: "saved_profile",
          });
          setProfileEditorPreampAutoLocked(updatedProfile.preampAutoLocked ?? false);
          if (latestKind === "perceptual") {
            setProfileEditorPreampOrigin((updatedProfile.preampAutoLocked ?? false) ? "locked" : (updatePayload.preservePreamp ? "manual" : "auto"));
          } else if (latestKind === "preamp") {
            setProfileEditorPreampOrigin((updatedProfile.preampAutoLocked ?? false) ? "locked" : "manual");
          } else if (latestKind === "lock") {
            setProfileEditorPreampOrigin((updatedProfile.preampAutoLocked ?? false) ? "locked" : "manual");
          }
        }
        profileMutationRef.current.saved = Math.max(profileMutationRef.current.saved, captured.sequence);
        setProfileEditorDirty(profileMutationRef.current.sequence > captured.sequence);
        setProfileSaveStatus("saved");
        void refreshRuntimeSnapshots();
      }).catch((error) => {
        if (requestId !== profileSaveRequestRef.current) return;
        setProfileSaveStatus("error");
        setProfileSaveError(error instanceof Error ? error.message : "Не удалось сохранить профиль");
      });
    }, 520);
    return () => window.clearTimeout(timer);
  }, [managedProfile, profileEditorDirty, profileEditorName, profileEditorParams, profileEditorCurve.preampDb, profileEditorPreampAutoLocked]);

  useEffect(() => {
    if (!mainStateSnapshot.activeProfileId) return;
    if (mainStateSnapshot.activeProfileId === selectedProfile) return;
    if (!savedProfiles.some((profile) => profile.id === mainStateSnapshot.activeProfileId)) return;
    setSelectedProfile(mainStateSnapshot.activeProfileId);
  }, [mainStateSnapshot.activeProfileId, savedProfiles, selectedProfile]);

  useEffect(() => {
    if (sessionBaseProfileId !== engineStatusSnapshot.sessionDefaultProfileId && !savedProfiles.some((profile) => profile.id === sessionBaseProfileId)) {
      setSessionBaseProfileId(engineStatusSnapshot.sessionDefaultProfileId);
    }
  }, [engineStatusSnapshot.sessionDefaultProfileId, savedProfiles, sessionBaseProfileId]);

  useEffect(() => {
    if (comparisonSessionPhase !== "ready" || !isHistoryMode || !viewedIterationSnapshot) return;
    void handlePreviewTarget(listeningTarget, sessionSnapshot, viewedIterationSnapshot);
    // The stable snapshot reference is the trigger; preview status must not retrigger playback.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [comparisonSessionPhase, isHistoryMode, listeningTarget, sessionSnapshot.sessionId, viewedIterationSnapshot?.iteration, viewedIterationSnapshot?.pairVersion]);

  useEffect(() => {
    if (pendingRestorationValidatedRef.current || !historyFinalSelection) return;
    pendingRestorationValidatedRef.current = true;
    let active = true;
    const requestVersion = ++historicalPrepareRequestRef.current;
    void requestEngineCommand("prepareHistoricalResult", {
      sessionId: historyFinalSelection.sessionId,
      iteration: historyFinalSelection.iteration,
      pairVersion: historyFinalSelection.pairVersion!,
      target: historyFinalSelection.target,
    })
      .then((prepared) => {
        if (
          !active ||
          requestVersion !== historicalPrepareRequestRef.current
        ) {
          return;
        }

        setPreparedHistoricalResult(prepared);
      })
      .catch((error: unknown) => {
        if (
          !active ||
          requestVersion !== historicalPrepareRequestRef.current
        ) {
          return;
        }

        setHistoryFinalSelection(null);
        setPreparedHistoricalResult(null);
        setFinalChoice(null);
        setResultSaveState("pending");

        setSaveNotice(
          error instanceof Error
            ? `Не удалось восстановить выбранный вариант: ${error.message}`
            : "Не удалось восстановить выбранный вариант",
        );
      });
    return () => {
      active = false;
    };
  }, [historyFinalSelection]);

  useEffect(() => {
    const persistedSettings = loadUiSettings();
    const captureDirection = audioSetupEvaluation.selectedCaptureSourceType === "input" ? "input" : "output";
    const selectedInputDevice = describeAudioDeviceSelection({ catalog: audioDevicesCatalog, deviceId: devices.input, direction: captureDirection })
      ?? persistedSettings.lastSelectedInputDevice;
    const selectedOutputDevice = describeAudioDeviceSelection({ catalog: audioDevicesCatalog, deviceId: devices.output, direction: "output" })
      ?? persistedSettings.lastSelectedOutputDevice;
    saveUiSettings({
      theme: themeMode,
      sidebarExpanded,
      hasSeenSessionIntro: initialUiSettings.hasSeenSessionIntro,
      hasSeenAppOnboarding,
      appOnboardingVersion,
      firstRunOnboardingStep,
      hasCompletedInitialAudioSetup,
      lastSelectedScreen: screen,
      lastSelectedProfileId: selectedProfile,
      lastSelectedInputDeviceId: devices.input,
      lastSelectedOutputDeviceId: devices.output,
      lastSelectedInputDevice: selectedInputDevice,
      lastSelectedOutputDevice: selectedOutputDevice,
      waveSettings,
      sessionHistoryView: isHistoryMode && viewedIterationSnapshot
        ? { sessionId: sessionSnapshot.sessionId, iteration: viewedIterationSnapshot.iteration, target: listeningTarget }
        : null,
      pendingHistoricalResult: historyFinalSelection && resultSaveState !== "saved"
        ? {
            selection: historyFinalSelection,
            profileDraftName,
            finalizationKey: historicalFinalizationKeyRef.current,
          }
        : null,
    });
  }, [appOnboardingVersion, audioDevicesCatalog, audioSetupEvaluation.selectedCaptureSourceType, devices.input, devices.output, firstRunOnboardingStep, hasCompletedInitialAudioSetup, hasSeenAppOnboarding, historyFinalSelection, initialUiSettings.hasSeenSessionIntro, isHistoryMode, listeningTarget, profileDraftName, resultSaveState, screen, selectedProfile, sessionSnapshot.sessionId, sidebarExpanded, themeMode, viewedIterationSnapshot, waveSettings]);

  useEffect(() => {
    appliedDevicesRef.current = appliedDevices;
  }, [appliedDevices]);

  useEffect(() => {
    let active = true;
    const version = ++routeRequestVersionRef.current;
    const rollbackDevices = appliedDevicesRef.current;
    const completeAudioEvaluation = (fatalError: string | null = null) => {
      if (!audioEvaluationCompletedRef.current) {
        audioEvaluationCompletedRef.current = true;
        recordStartupDiagnostic("audio_evaluation_completed");
      }
      setAudioEvaluationFatalError(fatalError);
      setAudioEvaluationCompleted(true);
    };
    recordStartupDiagnostic("audio_evaluation_started");
    const hasRouteDeviceConflict = isAudioRouteDeviceConflict({
      catalog: audioDevicesCatalog,
      captureDeviceId: devices.input,
      outputDeviceId: devices.output,
      captureSourceType: audioSetupEvaluation.selectedCaptureSourceType,
    });
    if (audioDevicesCatalog.status !== "ok") {
      setRouteApplyStatus("failed");
      setRouteApplyError("Не удалось получить свежий список аудиоустройств.");
      completeAudioEvaluation("Не удалось получить свежий список аудиоустройств.");
      return () => {
        active = false;
      };
    }
    if (!devices.input || !devices.output || hasRouteDeviceConflict) {
      setRouteApplyStatus("failed");
      setRouteApplyError(
        hasRouteDeviceConflict
          ? "Устройство ввода и вывода не могут совпадать. Выберите другой физический выход."
          : audioDeviceRecoveryMessage ?? "Выберите отдельные устройства ввода и физического вывода.",
      );
      completeAudioEvaluation();
      return () => {
        active = false;
      };
    }
    const requestKey = JSON.stringify([
      audioSetupEvaluation.selectedCaptureSourceType,
      devices.input,
      devices.output,
      devices.sampleRate,
      devices.channels,
    ]);
    if (skipCatalogOnlyAudioApplyKeyRef.current === requestKey) {
      skipCatalogOnlyAudioApplyKeyRef.current = null;
      completeAudioEvaluation();
      return () => {
        active = false;
      };
    }
    skipCatalogOnlyAudioApplyKeyRef.current = null;
    if (skipAudioApplyKeyRef.current === requestKey) {
      skipAudioApplyKeyRef.current = null;
      completeAudioEvaluation();
      return () => {
        active = false;
      };
    }
    if (audioConfigRequestRef.current?.key !== requestKey) {
      console.debug("[audio-route] apply", {
        captureDeviceId: devices.input,
        outputDeviceId: devices.output,
        captureMode: audioSetupEvaluation.selectedCaptureSourceType ?? "input",
      });
      audioConfigRequestRef.current = {
        key: requestKey,
        promise: requestEngineCommand("updateEngineConfig", {
      config: {
        audio: {
          captureSourceType: audioSetupEvaluation.selectedCaptureSourceType ?? "input",
          captureDeviceId: devices.input,
          inputDeviceId: devices.input,
          outputDeviceId: devices.output,
          sampleRate: devices.sampleRate,
          channels: devices.channels,
          captureDeviceName: describeAudioDeviceSelection({
            catalog: audioDevicesCatalog,
            deviceId: devices.input,
            direction: audioSetupEvaluation.selectedCaptureSourceType === "input" ? "input" : "output",
          })?.name ?? null,
          captureDeviceHostapi: describeAudioDeviceSelection({
            catalog: audioDevicesCatalog,
            deviceId: devices.input,
            direction: audioSetupEvaluation.selectedCaptureSourceType === "input" ? "input" : "output",
          })?.hostapi ?? null,
          outputDeviceName: describeAudioDeviceSelection({
            catalog: audioDevicesCatalog,
            deviceId: devices.output,
            direction: "output",
          })?.name ?? null,
          outputDeviceHostapi: describeAudioDeviceSelection({
            catalog: audioDevicesCatalog,
            deviceId: devices.output,
            direction: "output",
          })?.hostapi ?? null,
        },
      },
        }),
      };
    }
    setRouteApplyStatus("applying");
    setRouteApplyError(null);
    void audioConfigRequestRef.current.promise.then(async () => {
      const [nextMainState, nextEngineStatus] = await Promise.all([
        requestEngineCommand("getMainState", undefined),
        requestEngineCommand("getEngineStatus", undefined),
      ]);
      if (!active || version !== routeRequestVersionRef.current) return;
      const activeConfig = nextEngineStatus.audioStatus?.activeConfig;
      const appliedCaptureId = activeConfig?.captureDeviceId ?? activeConfig?.inputDeviceId;
      if (
        nextEngineStatus.audioStatus?.status !== "applied"
        || !activeConfig
        || appliedCaptureId !== devices.input
        || activeConfig.outputDeviceId !== devices.output
      ) {
        throw new Error(nextEngineStatus.audioStatus?.lastError ?? "Аудиодвижок не подтвердил выбранный маршрут");
      }
      setMainStateSnapshot(nextMainState);
      setEngineStatusSnapshot(nextEngineStatus);
      setAppliedDevices({
        input: appliedCaptureId,
        output: activeConfig.outputDeviceId,
        sampleRate: activeConfig.sampleRate,
        channels: activeConfig.channels,
      });
      appliedCaptureSourceTypeRef.current = activeConfig.captureSourceType ?? "input";
      setRouteApplyStatus("applied");
      completeAudioEvaluation();
    }).catch(async (error: unknown) => {
      if (!active || version !== routeRequestVersionRef.current) return;
      const technicalMessage = error instanceof Error ? error.message : String(error);
      const message = formatAudioDeviceRecoveryError(technicalMessage) ?? technicalMessage;
      const expectedRecoveryFailure = /ambiguous|device(?:_| )unavailable|device is unavailable|несколько устройств|устройство сейчас недоступно/i.test(technicalMessage);
      console.warn("[audio-route] apply failed", { error: technicalMessage });
      if (message !== technicalMessage) setAudioDeviceRecoveryMessage(message);
      if (rollbackDevices) {
        skipAudioApplyKeyRef.current = JSON.stringify([
          appliedCaptureSourceTypeRef.current,
          rollbackDevices.input,
          rollbackDevices.output,
          rollbackDevices.sampleRate,
          rollbackDevices.channels,
        ]);
        setDevices(rollbackDevices);
      }
      setRouteApplyStatus("failed");
      setRouteApplyError(message);
      completeAudioEvaluation(expectedRecoveryFailure ? null : message);
      try {
        const [nextMainState, nextEngineStatus] = await Promise.all([
          requestEngineCommand("getMainState", undefined),
          requestEngineCommand("getEngineStatus", undefined),
        ]);
        if (!active || version !== routeRequestVersionRef.current) return;
        setMainStateSnapshot(nextMainState);
        setEngineStatusSnapshot(nextEngineStatus);
      } catch {
        // Preserve the original route-apply error if status refresh also fails.
      }
    });
    return () => {
      active = false;
    };
  }, [audioDeviceRecoveryMessage, audioDevicesCatalog, audioSetupEvaluation.selectedCaptureSourceType, devices.channels, devices.input, devices.output, devices.sampleRate]);

  useEffect(() => {
    const mediaDevices = navigator.mediaDevices;
    if (!mediaDevices?.addEventListener) return;
    const handleDeviceChange = () => refreshAudioEnvironment();
    mediaDevices.addEventListener("devicechange", handleDeviceChange);
    return () => mediaDevices.removeEventListener("devicechange", handleDeviceChange);
  }, []);

  useEffect(() => {
    const subscribe = desktopBridge?.controller?.onStatusChange;
    if (!subscribe) return;
    return subscribe((status) => {
      const recovery = status.audioRecovery;
      if (!recovery) return;
      if (recovery.state === "needs_selection" && recovery.lastError) {
        setRouteApplyStatus("failed");
        setRouteApplyError(recovery.lastError);
        setAudioDeviceRecoveryMessage(recovery.lastError);
        return;
      }
      if (recovery.state === "retrying" && recovery.lastError) {
        setTransportIssue("Аудиоустройства временно недоступны · автоматическое восстановление…");
        return;
      }
      if (recovery.state !== "healthy") return;
      setTransportIssue(null);
      if (!recovery.lastRecoveredAt || recovery.lastRecoveredAt === lastAudioRecoveryRef.current) return;
      lastAudioRecoveryRef.current = recovery.lastRecoveredAt;
      void refreshAudioEnvironment();
    });
  }, [desktopBridge]);

  useEffect(() => {
    if (startupGateResolvedRef.current) return;
    if (!isDesktopShell) {
      startupGateResolvedRef.current = true;
      const nextStatus: AppStartupStatus = forceAudioSetupScreen || !hasCompletedInitialAudioSetup
        ? { phase: "audio_setup_required", title: "Требуется настройка аудио" }
        : { phase: "ready", title: "EarLoop готов" };
      updateAppStartupStatus(nextStatus);
      if (!forceAudioSetupScreen && hasCompletedInitialAudioSetup) {
        if (!startupVisualDebug) window.earloopStartupSplash?.fadeOutAndRemove();
      }
      return;
    }
    if (!audioEvaluationCompleted || !audioSetupEvaluation.isEvaluationReady) {
      updateAppStartupStatus({
        phase: "audio_environment_checking",
        title: "Проверяем аудиоустройства…",
        detail: "Проверяем доступные устройства ввода и вывода.",
      });
      return;
    }
    if (audioEvaluationFatalError) {
      startupGateResolvedRef.current = true;
      recordStartupDiagnostic("audio_evaluation_error_reached");
      updateAppStartupStatus({
        phase: "error",
        title: "Не удалось проверить аудиоустройства",
        detail: "Повторите запуск EarLoop. Если ошибка сохранится, откройте диагностику.",
        recoverable: true,
        technicalDetails: audioEvaluationFatalError,
      });
      return;
    }
    startupGateResolvedRef.current = true;
    if (forceAudioSetupScreen || !hasCompletedInitialAudioSetup || !audioSetupEvaluation.isRouteValid) {
      recordStartupDiagnostic("audio_setup_required_reached");
      updateAppStartupStatus({
        phase: "audio_setup_required",
        title: "Требуется настройка аудио",
      });
    } else {
      recordStartupDiagnostic("ready_reached");
      updateAppStartupStatus({
        phase: "ready",
        title: "EarLoop готов",
      });
      setScreen("home");
      if (!startupVisualDebug) window.earloopStartupSplash?.fadeOutAndRemove();
    }
  }, [audioEvaluationCompleted, audioEvaluationFatalError, audioSetupEvaluation.isEvaluationReady, audioSetupEvaluation.isRouteValid, forceAudioSetupScreen, hasCompletedInitialAudioSetup, isDesktopShell, startupVisualDebug, updateAppStartupStatus]);

  useEffect(() => {
    const nextPipelineConfig = selectedSessionBaseProfile?.pipelineConfig ?? engineStatusSnapshot.defaultPipelineConfig;
    setSessionPipelineConfig(nextPipelineConfig);
  }, [engineStatusSnapshot.defaultPipelineConfig, selectedSessionBaseProfile?.pipelineConfig]);

  useEffect(() => {
    if (!appOnboarding.active) return;
    if (!appOnboarding.requestedScreen) return;
    if (screen === appOnboarding.requestedScreen) return;
    setScreen(appOnboarding.requestedScreen);
  }, [appOnboarding.active, appOnboarding.requestedScreen, screen]);

  useEffect(() => {
    const previousScreen = previousScreenRef.current;
    if (previousScreen === "session" && screen !== "session" && (comparisonSessionPhase !== "idle" || finalChoice !== null || sessionPreviewStatus !== null)) {
      void restoreActiveRuntimeProfile().catch((error) => {
        console.warn("[session] failed to restore runtime profile", error);
      });
    }
    if (previousScreen !== "session" && screen === "session" && comparisonSessionPhase === "ready" && (sessionPreviewStatus !== null || finalChoice !== null)) {
      const previewTarget = finalChoice ?? listeningTarget;
      void handlePreviewTarget(previewTarget, sessionSnapshot);
    }
    previousScreenRef.current = screen;
  }, [finalChoice, listeningTarget, mainStateSnapshot.activeProfileId, mainStateSnapshot.processingEnabled, screen, selectedProfile, comparisonSessionPhase, sessionPreviewStatus, sessionSnapshot]);

  useEffect(() => {
    if (screen !== "session" || comparisonSessionPhase !== "starting") return;
    const pendingStart = pendingSessionStartRef.current;
    if (!pendingStart || sessionPreparationInFlightRef.current) return;
    const { requestId, input } = pendingStart;
    const isCurrentRequest = () => sessionPreparationRequestRef.current === requestId;
    sessionPreparationInFlightRef.current = true;
    setSessionStartupStep(1);
    const minimumAnimationDuration = waitForMs(SESSION_START_MINIMUM_MS);
    void waitForMs(700).then(() => { if (isCurrentRequest()) setSessionStartupStep(2); });
    void waitForMs(1500).then(() => { if (isCurrentRequest()) setSessionStartupStep(3); });

    void (async () => {
      try {
        await waitForVisiblePreparationFrame();
        if (!isCurrentRequest()) return;
        const nextSession = await requestEngineCommand("startSession", input);
        if (!isCompleteSessionSnapshot(nextSession)) {
          throw new Error("startSession returned incomplete SessionSnapshot");
        }
        if (!isCurrentRequest()) return;

        setSessionSnapshot(nextSession);
        setViewedIterationIndex(Math.max(0, (nextSession.iterationHistory?.length ?? 1) - 1));
        setSessionPipelineConfig(nextSession.sessionPipelineConfig);
        await sessionPreviewHandlerRef.current("base", nextSession);
        if (!isCurrentRequest()) return;

        const pairIdentity = currentSessionPairIdentity(nextSession);
        const [preparationResult] = await Promise.all([
          requestEngineCommand("prepareSessionPreviews", {
            sessionId: nextSession.sessionId,
            iteration: pairIdentity.iteration,
            pairVersion: pairIdentity.pairVersion,
            targets: ["A", "B"],
          }).catch((error): PrepareSessionPreviewsResult => {
            const message = error instanceof Error ? error.message : String(error);
            return {
              sessionId: nextSession.sessionId,
              iteration: pairIdentity.iteration,
              pairVersion: pairIdentity.pairVersion,
              preparedTargets: [],
              errors: [
                { target: "A", error: message },
                { target: "B", error: message },
              ],
            };
          }),
          minimumAnimationDuration,
        ]);
        if (!isCurrentRequest()) return;
        if (preparationResult.sessionId !== nextSession.sessionId
          || preparationResult.iteration !== pairIdentity.iteration
          || preparationResult.pairVersion !== pairIdentity.pairVersion) {
          throw new Error("prepareSessionPreviews returned a stale pair");
        }
        if (preparationResult.errors.length > 0) {
          const detail = preparationResult.errors.map(({ target, error }) => `${target}: ${error}`).join("; ");
          console.error("[session] initial pair prefit failed; on-demand preview remains available", preparationResult);
          setTransportIssue(`prepareSessionPreviews: ${detail}`);
        } else {
          setTransportIssue((current) => current?.startsWith("prepareSessionPreviews:") ? null : current);
        }
        setComparisonSessionPhase("ready");
      } catch (error) {
        if (isCurrentRequest()) {
          setSessionFlowError(error instanceof Error ? error : new Error(String(error)));
        }
      } finally {
        if (isCurrentRequest()) {
          sessionPreparationInFlightRef.current = false;
          pendingSessionStartRef.current = null;
        }
      }
    })();
  }, [screen, comparisonSessionPhase]);

  useEffect(() => {
    if (screen !== "session") return;
    mainScrollRef.current?.scrollTo({ top: 0, left: 0, behavior: "auto" });
  }, [screen, comparisonSessionPhase, finalChoice, pairVersion]);

  useEffect(() => {
    if (screen !== "session" || comparisonSessionPhase !== "ready" || finalChoice !== null) {
      setShowFeedbackJump(false);
      return;
    }
    const target = feedbackSectionRef.current;
    if (!target) return;
    const observer = new IntersectionObserver(([entry]) => setShowFeedbackJump(!entry.isIntersecting), { threshold: 0.35 });
    observer.observe(target);
    return () => observer.disconnect();
  }, [screen, comparisonSessionPhase, finalChoice]);

  useEffect(() => {
    if (!saveNotice || screen !== "home") return;
    const timer = window.setTimeout(() => setSaveNotice(null), 5000);
    return () => window.clearTimeout(timer);
  }, [saveNotice, screen]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const updateWavePreset = () => {
      const height = window.innerHeight;
      const ratio = window.innerWidth / Math.max(window.innerHeight, 1);
      if (height < 760 || ratio < 1.45) return setHomeWavePreset("compact");
      if (height > 980 && ratio > 1.75) return setHomeWavePreset("expanded");
      setHomeWavePreset("default");
    };
    updateWavePreset();
    window.addEventListener("resize", updateWavePreset);
    return () => window.removeEventListener("resize", updateWavePreset);
  }, []);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");
    const applyPreference = (matches: boolean) => setPrefersDarkTheme(matches);
    applyPreference(mediaQuery.matches);
    const handleChange = (event: MediaQueryListEvent) => applyPreference(event.matches);
    if (typeof mediaQuery.addEventListener === "function") {
      mediaQuery.addEventListener("change", handleChange);
      return () => mediaQuery.removeEventListener("change", handleChange);
    }
    mediaQuery.addListener(handleChange);
    return () => mediaQuery.removeListener(handleChange);
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const handleTransportIssue = (event: Event) => {
      const customEvent = event as CustomEvent<{ command?: string; error?: string }>;
      const command = customEvent.detail?.command ?? "unknown";
      const error = customEvent.detail?.error ?? "Transport error";
      setTransportIssue(`${command}: ${error}`);
    };
    window.addEventListener("earloop:transport-error", handleTransportIssue as EventListener);
    return () => window.removeEventListener("earloop:transport-error", handleTransportIssue as EventListener);
  }, []);

  useEffect(() => {
    if (!desktopBridge?.windowControls) return;
    let isMounted = true;
    desktopBridge.windowControls.getState().then((state) => {
      if (!isMounted) return;
      setIsShellMaximized(Boolean(state.isMaximized));
      if (state.visibility) setAppVisibility(state.visibility);
      if (state.interaction) setWindowInteraction(state.interaction);
    }).catch(() => {});
    const unsubscribe = desktopBridge.windowControls.onStateChange((state) => {
      setIsShellMaximized(Boolean(state.isMaximized));
    });
    const unsubscribeVisibility = desktopBridge.windowControls.onVisibilityChange?.((state) => {
      setAppVisibility(state);
    }) ?? (() => {});
    const unsubscribeInteraction = desktopBridge.windowControls.onInteractionChange?.((state) => {
      setWindowInteraction(state);
    }) ?? (() => {});
    return () => {
      isMounted = false;
      unsubscribe();
      unsubscribeVisibility();
      unsubscribeInteraction();
    };
  }, [desktopBridge]);

  useEffect(() => {
    const subscribe = desktopBridge?.preferences?.onTrayStateChange;
    if (!subscribe) return;
    return subscribe((state) => {
      const activeAudio = state.engineStatus.audioStatus?.activeConfig ?? state.config.audio;
      const captureDeviceId = activeAudio.captureDeviceId ?? activeAudio.inputDeviceId;
      const nextDevices = {
        input: captureDeviceId,
        output: activeAudio.outputDeviceId,
        sampleRate: activeAudio.sampleRate,
        channels: activeAudio.channels,
      };
      const captureSourceType = activeAudio.captureSourceType ?? "input";
      skipAudioApplyKeyRef.current = JSON.stringify([
        captureSourceType,
        nextDevices.input,
        nextDevices.output,
        nextDevices.sampleRate,
        nextDevices.channels,
      ]);
      appliedCaptureSourceTypeRef.current = captureSourceType;
      appliedDevicesRef.current = nextDevices;
      setDevices(nextDevices);
      setAppliedDevices(nextDevices);
      setAudioDevicesCatalog(state.audioDevices);
      setSavedProfiles(state.profiles);
      setMainStateSnapshot(state.mainState);
      setEngineStatusSnapshot(state.engineStatus);
      setSelectedProfile(state.mainState.activeProfileId ?? state.config.defaults.activeProfileId ?? state.profiles[0]?.id ?? "");
      setRouteApplyStatus(state.engineStatus.audioStatus?.status === "applied" ? "applied" : "idle");
      setRouteApplyError(state.engineStatus.audioStatus?.lastError ?? null);
    });
  }, [desktopBridge]);

  useEffect(() => {
    const handleVisibilityChange = () => setDocumentVisible(document.visibilityState === "visible");
    document.addEventListener("visibilitychange", handleVisibilityChange);
    return () => document.removeEventListener("visibilitychange", handleVisibilityChange);
  }, []);

  const isLightTheme = themeMode === "light" ? true : themeMode === "dark" ? false : !prefersDarkTheme;
  const shellStyle: CSSProperties = { filter: isLightTheme ? "invert(1) hue-rotate(180deg)" : "none", transition: "filter 260ms ease, background-color 260ms ease" };
  const dragRegionStyle: DesktopAppRegionStyle | undefined = isDesktopShell ? { WebkitAppRegion: "drag" } : undefined;
  const noDragRegionStyle: DesktopAppRegionStyle | undefined = isDesktopShell ? { WebkitAppRegion: "no-drag" } : undefined;
  const historicalResultCandidate = preparedHistoricalResult;
  const resultProfileLabel = historyFinalSelection
    ? historyFinalSelection.label
    : finalChoice === "A" ? "Вариант A" : finalChoice === "B" ? "Вариант B" : sessionBaseLabel;
  const resultProfileParams = historicalResultCandidate?.params ?? (finalChoice === "A" ? pairA.params : finalChoice === "B" ? pairB.params : sessionBaseParams);
  const resultPair = historyFinalSelection ? null : finalChoice === "A" ? pairA : finalChoice === "B" ? pairB : null;
  const resultPairEqDb = resultPair?.eqDb ?? resultPair?.eq_db;
  const exactPairCurve = Array.isArray(resultPairEqDb) && resultPairEqDb.length > 0 ? resultPairEqDb : null;
  const exactBaseCurve = Array.isArray(sessionSnapshot.sessionBaseEqDb) && sessionSnapshot.sessionBaseEqDb.length > 0
    ? sessionSnapshot.sessionBaseEqDb
    : null;
  const resultCurveValues = historicalResultCandidate?.eqDb
    ?? exactPairCurve
    ?? (finalChoice === "base" ? exactBaseCurve : null)
    ?? curveFromProfileParams(resultProfileParams, pairVersion + 1);
  const resultCurveFrequencies = historicalResultCandidate?.frequencies
    ?? (exactPairCurve
    ? resultPair?.frequencies
    : finalChoice === "base" && exactBaseCurve
      ? sessionSnapshot.sessionBaseFrequencies
      : undefined);
  const resultIteration = historyFinalSelection?.iteration ?? iteration;
  const resultPairVersion = historyFinalSelection?.pairVersion ?? pairVersion;
  const routeInputLabel = audioDevicesCatalog.inputs.find((device) => device.deviceId === devices.input)?.label ?? devices.input;
  const routeOutputLabel = audioDevicesCatalog.outputs.find((device) => device.deviceId === devices.output)?.label ?? devices.output;
  const sessionAudioRouteLabel = `${routeInputLabel} → ${routeOutputLabel}`;
  const showFirstRunOnboarding = (shouldShowAppOnboarding || forceFirstRunOnboarding)
    && (appStartupPhase === "ready" || appStartupPhase === "audio_setup_required");
  const waveProcessingEnabled = showFirstRunOnboarding
    ? firstRunOnboardingStep < 5 || firstRunWaveActive
    : mainStateSnapshot.processingEnabled;
  const showStartupAudioSetup = appStartupPhase === "audio_setup_required" && !showFirstRunOnboarding;
  const isBootingAudioSetup = appStartupPhase !== "ready" && appStartupPhase !== "audio_setup_required";

  useEffect(() => {
    if (!showFirstRunOnboarding || startupVisualDebug) return;
    window.earloopStartupSplash?.fadeOutAndRemove();
  }, [showFirstRunOnboarding, startupVisualDebug]);

  useEffect(() => {
    if (screen !== "home" || appStartupPhase !== "ready") {
      setHomeContentVisible(false);
      return;
    }
    const frame = window.requestAnimationFrame(() => setHomeContentVisible(true));
    return () => window.cancelAnimationFrame(frame);
  }, [appStartupPhase, screen]);

  useEffect(() => {
    if (
      settingsPrewarmed ||
      appStartupPhase !== "ready" ||
      screen !== "home" ||
      !homeContentVisible ||
      showFirstRunOnboarding
    ) {
      return;
    }

    const idleId = window.requestIdleCallback(
      () => {
        setSettingsPrewarmed(true);
      },
      { timeout: 2000 },
    );

    return () => window.cancelIdleCallback(idleId);
  }, [
    settingsPrewarmed,
    appStartupPhase,
    screen,
    homeContentVisible,
    showFirstRunOnboarding,
  ]);

  return (
    <AppOnboardingProvider value={appOnboarding}>
      <div className={`h-screen overflow-hidden text-white ${isLightTheme ? "bg-[#05060a]" : "bg-[#05060a]"}`}>
        {transportIssue && (
          <div className="pointer-events-none absolute inset-x-0 top-10 z-50 flex justify-center px-4">
            <div className="pointer-events-auto max-w-[820px] rounded-2xl border border-red-400/25 bg-red-500/12 px-4 py-2 text-sm text-red-100 shadow-[0_12px_40px_rgba(0,0,0,0.35)] backdrop-blur-md">
              Desktop transport error: {transportIssue}
            </div>
          </div>
        )}
        {(showStartupAudioSetup || startupOverlayLeaving) && (
          <div
            className={`startup-audio-setup-overlay fixed inset-0 z-[10000] overflow-y-auto bg-black/58 px-3 py-4 transition-opacity duration-150 ease-out motion-reduce:duration-0 md:px-6 md:py-6 ${showStartupAudioSetup ? "opacity-100" : "pointer-events-none opacity-0"}`}
            data-testid="startup-audio-setup-overlay"
            onTransitionEnd={(event) => {
              if (event.target === event.currentTarget && !showStartupAudioSetup) {
                setStartupOverlayLeaving(false);
              }
            }}
          >
            <div className="mx-auto flex min-h-full w-full max-w-[1120px] items-center justify-center">
              <AudioSetupPanel
                variant="startup"
                title="Добро пожаловать в EarLoop"
                description="Перед первым входом настройте аудиопоток: проверьте источник перехвата, устройство вывода и выбранный маршрут."
                devices={devices}
                appliedDevices={appliedDevices}
                audioDevicesCatalog={audioDevicesCatalog}
                engineStatus={engineStatusSnapshot}
                routeApplyStatus={routeApplyStatus}
                routeApplyError={routeApplyError}
                forceVisible={forceAudioSetupScreen}
                continueLabel="Продолжить в EarLoop"
                onDeviceChange={handleDeviceChange}
                onRecheck={refreshAudioEnvironment}
                onContinue={() => {
                  if (!audioSetupEvaluation.isRouteValid) return;
                  saveUiSettings({
                    ...loadUiSettings(),
                    hasCompletedInitialAudioSetup: true,
                  });
                  setHasCompletedInitialAudioSetup(true);
                  setStartupOverlayLeaving(true);
                  updateAppStartupStatus({
                    phase: "ready",
                    title: "EarLoop готов",
                  });
                  recordStartupDiagnostic("audio_setup_ready_reached");
                  setScreen("home");
                  window.earloopStartupSplash?.fadeOutAndRemove();
                }}
              />
            </div>
          </div>
        )}
        <div className="flex h-full w-full flex-col overflow-hidden border border-white/8 bg-[#020307] shadow-2xl shadow-black/35 md:rounded-[10px]" style={shellStyle}>
          <div
            className="flex h-[38px] shrink-0 select-none items-center justify-between border-b border-white/[.055] bg-[#020307]/88 pl-3 transition-opacity duration-200"
            style={dragRegionStyle}
            onDoubleClick={() => {
              if (!desktopBridge?.windowControls) return;
              void desktopBridge.windowControls.toggleMaximize();
            }}
          >
            <div className="text-[11px] font-medium tracking-[0.16em] text-white/62">EarLoop</div>
            <div className="flex h-full items-stretch">
              {[
                {
                  label: "Свернуть окно",
                  icon: Minus,
                  hoverClassName: "hover:bg-white/10",
                  onClick: () => {
                    if (!desktopBridge?.windowControls) return;
                    void desktopBridge.windowControls.minimize();
                  },
                },
                {
                  label: isShellMaximized ? "Восстановить окно" : "Развернуть окно",
                  icon: isShellMaximized ? Copy : Square,
                  hoverClassName: "hover:bg-white/10",
                  onClick: () => {
                    if (!desktopBridge?.windowControls) return;
                    void desktopBridge.windowControls.toggleMaximize();
                  },
                },
                {
                  label: "Закрыть окно",
                  icon: X,
                  hoverClassName: "hover:bg-red-500/80",
                  onClick: () => {
                    if (!desktopBridge?.windowControls) return;
                    void desktopBridge.windowControls.close();
                  },
                },
              ].map((item) => {
                const Icon = item.icon;
                return (
                  <button
                    key={item.label}
                    type="button"
                    aria-label={item.label}
                    className={`flex h-full w-10 items-center justify-center rounded-none text-white/58 transition-colors ${item.hoverClassName} hover:text-white`}
                    onClick={item.onClick}
                    style={noDragRegionStyle}
                  >
                    <Icon className={`${item.label === "Свернуть окно" || item.label === "Закрыть окно" ? "h-3 w-3" : "h-2.5 w-2.5"}`} />
                  </button>
                );
              })}
            </div>
          </div>

          <div className="relative isolate flex min-h-0 flex-1 overflow-hidden bg-[#020307]">
            <div className="pointer-events-none absolute inset-0 z-0">
              <EarloopBackground
                appVisibility={appVisibility}
                documentVisible={documentVisible}
                windowInteraction={windowInteraction}
                enabled={waveProcessingEnabled}
                isPlaying={isPlaying}
                preset={homeWavePreset}
                renderProfile={showStartupAudioSetup || screen !== "home" ? "reduced" : "home"}
                settings={waveSettings}
              />
            </div>
            {showFirstRunOnboarding && (
              <FirstRunOnboarding
                initialStep={firstRunOnboardingStep}
                devices={devices}
                catalog={audioDevicesCatalog}
                routeApplyStatus={routeApplyStatus}
                routeApplyError={routeApplyError}
                activeCaptureDeviceId={engineStatusSnapshot.audioStatus?.activeConfig?.captureDeviceId ?? engineStatusSnapshot.audioStatus?.activeConfig?.inputDeviceId ?? null}
                activeOutputDeviceId={engineStatusSnapshot.audioStatus?.activeConfig?.outputDeviceId ?? null}
                activationActive={firstRunWaveActive && firstRunOnboardingStep === 5}
                launchAtLogin={launchAtLogin}
                closeBehavior={closeBehavior}
                selectedProfile={selectedProfile}
                profiles={savedProfiles}
                onStepChange={handleFirstRunStepChange}
                onDeviceChange={handleDeviceChange}
                onRecheck={refreshAudioEnvironment}
                onRescanAudioDevices={refreshAudioDeviceCatalog}
                onReadDefaultRenderEndpoint={handleReadDefaultRenderEndpoint}
                onEnsureBypass={handleFirstRunEnsureBypass}
                onSelectProfile={handleFirstRunProfileSelection}
                onSaveBehavior={handleFirstRunBehaviorSave}
                onLaunch={handleFirstRunLaunch}
              />
            )}
            {!showStartupAudioSetup && !showFirstRunOnboarding && (
              <div className="relative z-20 transition-opacity duration-200">
                <Sidebar screen={screen} sidebarExpanded={sidebarExpanded} onToggleSidebar={() => setSidebarExpanded((value) => !value)} onSelectScreen={setScreen} />
              </div>
            )}

            <div className="relative z-10 flex min-w-0 flex-1 flex-col">
              <div
                ref={mainScrollRef}
                className={`relative flex-1 ${
                  screen === "home" ? "p-0" : screen === "session" ? "p-0" : "px-2 py-2 md:px-3 md:py-3"
                } ${
                  showStartupAudioSetup || showFirstRunOnboarding ? "overflow-hidden" : screen === "home" ? "overflow-hidden" : "overflow-auto"
                }`}
              >
                {isBootingAudioSetup ? (
                  <div className="flex h-full items-center justify-center">
                    <div className="rounded-[28px] border border-white/10 bg-[#0b0c11] px-6 py-5 text-sm text-white/70">
                      Проверяем аудиоокружение...
                    </div>
                  </div>
                ) : !showFirstRunOnboarding && screen === "home" && (
                  <div className={`h-full transition-[opacity,transform] duration-150 ease-out motion-reduce:translate-y-0 motion-reduce:duration-0 ${homeContentVisible ? "translate-y-0 opacity-100" : "translate-y-1 opacity-0"}`}>
                    <HomeScreen
                    isEnabled={mainStateSnapshot.processingEnabled}
                    isPlaying={isPlaying}
                    homeWavePreset={homeWavePreset}
                    saveNotice={saveNotice}
                    activeProfileName={mainStateSnapshot.activeProfileName}
                    selectedProfile={selectedProfile}
                    savedProfiles={savedProfiles}
                    showIntroHint={showIntroHint}
                    processingStatus={mainStateSnapshot.runtimeProfileStatus?.applyStatus ?? mainStateSnapshot.audioStatus?.status ?? null}
                    processingError={mainStateSnapshot.runtimeProfileStatus?.lastError ?? mainStateSnapshot.audioStatus?.lastError ?? null}
                    onSelectProfile={handleActiveProfileChange}
                    onToggleHome={handleHomeToggle}
                    />
                  </div>
                )}

                {!showStartupAudioSetup && !showFirstRunOnboarding && !isBootingAudioSetup && screen === "settings" && (
                  <SettingsScreen
                    devices={devices}
                    appliedDevices={appliedDevices}
                    routeApplyStatus={routeApplyStatus}
                    routeApplyError={routeApplyError}
                    themeMode={themeMode}
                    waveSettings={waveSettings}
                    closeBehavior={closeBehavior}
                    launchAtLogin={launchAtLogin}
                    audioDevicesCatalog={audioDevicesCatalog}
                    engineStatusSnapshot={engineStatusSnapshot}
                    savedProfiles={savedProfiles}
                    selectedProfile={selectedProfile}
                    managedProfile={managedProfile}
                    profileEditorName={profileEditorName}
                    profileEditorParams={profileEditorParams}
                    profileEditorCurveValues={profileEditorCurve.eqDb}
                    profileEditorCurveFrequencies={profileEditorCurve.frequencies}
                    profileEditorPreampDb={profileEditorCurve.preampDb}
                    profileEditorPreampAutoLocked={profileEditorPreampAutoLocked}
                    profileEditorPreampOrigin={profileEditorPreampOrigin}
                    profileEditorCurvePending={profileEditorCurvePending}
                    profileEditorDirty={profileEditorDirty}
                    profileSaveStatus={profileSaveStatus}
                    profileSaveError={profileSaveError}
                    pipelineCatalog={engineStatusSnapshot.pipelineCatalog}
                    onDeviceChange={handleDeviceChange}
                    onThemeModeChange={setThemeMode}
                    onWaveSettingsChange={setWaveSettings}
                    onCloseBehaviorChange={handleCloseBehaviorChange}
                    onLaunchAtLoginChange={(value) => void handleLaunchAtLoginChange(value)}
                    onRestartFirstRunOnboarding={handleRestartFirstRunOnboarding}
                    onStartInteractiveTutorial={handleStartInteractiveTutorial}
                    onRefreshAudioEnvironment={refreshAudioEnvironment}
                    onOpenLogs={() => { void window.earloopDesktop?.startup?.openStartupLogs?.(); }}
                    onSelectProfile={handleActiveProfileChange}
                    onProfileEditorNameChange={updateManagedProfileName}
                    onProfileParamChange={updateManagedProfileParam}
                    onPreampChange={updateManagedProfilePreamp}
                    onPreampLockToggle={toggleManagedProfilePreampLock}
                    onDeleteProfile={() => { void handleDeleteManagedProfile(); }}
                    onResetProfile={() => { void handleResetManagedProfile(); }}
                    onSaveAsNew={() => { void handleSaveManagedProfileAsNew(); }}
                  />
                )}

                {!showStartupAudioSetup && !showFirstRunOnboarding && !isBootingAudioSetup && screen === "session" && (
                  <SessionErrorBoundary onReset={handleCancelSession}>
                  {sessionFlowError && <SessionFlowError error={sessionFlowError} />}
                  <div className="flex min-h-full flex-1 flex-col gap-4">
                    {finalChoice !== null ? (
                      <SessionResultScreen
                        finalChoice={finalChoice}
                        profileDraftName={profileDraftName}
                        saveNotice={saveNotice}
                        resultProfileLabel={resultProfileLabel}
                        resultCurveValues={resultCurveValues}
                        resultCurveFrequencies={resultCurveFrequencies}
                        pairVersion={resultPairVersion}
                        iteration={resultIteration}
                        progress={progress}
                        sourceDescription={historyFinalSelection ? `История сессии · Итерация ${historyFinalSelection.iteration} · ${historyFinalSelection.label}` : undefined}
                        onProfileDraftNameChange={(value) => {
                          setProfileDraftName(value);
                          if (saveNotice) setSaveNotice(null);
                        }}
                        onSaveProfile={handleSaveProfile}
                        onReturnToSession={() => {
                          historicalPrepareRequestRef.current += 1;
                          historicalPrepareInFlightRef.current = false;
                          setIsPreparingHistoricalResult(false);
                          setFinalChoice(null);
                          setSaveNotice(null);
                          setResultSaveState("pending");
                          if (historyFinalSelection) {
                            const restoredIndex = iterationHistory.findIndex((item) => (
                              item.iteration === historyFinalSelection.iteration
                              && item.pairVersion === historyFinalSelection.pairVersion
                            ));
                            if (restoredIndex >= 0) {
                              setViewedIterationIndex(restoredIndex);
                              void handlePreviewTarget(
                                historyFinalSelection.target,
                                sessionSnapshot,
                                iterationHistory[restoredIndex],
                              );
                            } else {
                              setSessionFlowError(new Error("Исторический снимок больше недоступен"));
                            }
                          } else {
                            setProfileDraftName(engineStatusSnapshot.defaultProfileName);
                          }
                        }}
                        onCancelSession={handleCancelSession}
                        saveState={resultSaveState}
                        onGoHome={() => {
                        setScreen("home");
                        void resetSessionFlow();
                      }}
                      />
                    ) : comparisonSessionPhase !== "ready" ? (
                      <SessionStartScreen
                        pipelineCatalog={engineStatusSnapshot.pipelineCatalog}
                        sessionPipelineConfig={sessionPipelineConfig}
                        comparisonSessionPhase={comparisonSessionPhase}
                        sessionBaseProfileId={sessionBaseProfileId}
                        savedProfiles={savedProfiles}
                        showAdvancedConfig={showSessionPipelineConfig}
                        sessionStartupStep={sessionStartupStep}
                        sessionStartupSteps={sessionStartupSteps}
                        audioRouteLabel={sessionAudioRouteLabel}
                        onPipelineConfigChange={(key, value) => setSessionPipelineConfig((current) => ({ ...current, [key]: value }))}
                        onSelectSessionBaseProfileId={setSessionBaseProfileId}
                        onStart={() => {
                          if (
                                sessionResetInFlightRef.current ||
                                sessionPreparationInFlightRef.current ||
                                pendingSessionStartRef.current
                              ) {
                                return;
                              }
                          setComparisonSessionPhase("starting");
                          const requestId = ++sessionPreparationRequestRef.current;
                          pendingSessionStartRef.current = {
                            requestId,
                            input: {
                              profiles: savedProfiles,
                              pipelineConfig: sessionPipelineConfig,
                              sessionBaseProfileId,
                              iteration,
                              progress,
                              pairVersion,
                            },
                          };
                          setSessionFlowError(null);
                          setSaveNotice(null);
                          setSessionStartupStep(0);
                        }}
                        onToggleAdvancedConfig={() => setShowSessionPipelineConfig((current) => !current)}
                      />
                    ) : (
                      <SessionCompareScreen
                        iteration={iteration}
                        sessionBaseLabel={sessionBaseLabel}
                        listeningTarget={listeningTarget}
                        isGeneratingPair={isGeneratingPair}
                        pairVersion={pairVersion}
                        pairA={pairA}
                        pairB={pairB}
                        sessionBaseParams={sessionBaseParams}
                        paramsModalFor={paramsModalFor}
                        modalParams={modalParams}
                        feedback={feedback}
                        previewApplyStatus={sessionPreviewStatus?.applyStatus ?? null}
                        previewError={sessionPreviewStatus?.lastError ?? null}
                        feedbackAnchorRef={feedbackAnchorRef}
                        feedbackSectionRef={feedbackSectionRef}
                        onSelectListeningTarget={handleHistoryPreview}
                        onCardDoubleClick={handleCardDoubleClick}
                        onOpenParamsModal={setParamsModalFor}
                        onCloseParamsModal={() => setParamsModalFor(null)}
                        onFinish={handleFinish}
                        onReject={handleReject}
                        onFeedbackChange={setFeedback}
                        iterationHistory={iterationHistory}
                        viewedIterationIndex={viewedIterationIndex}
                        onViewIteration={handleViewIteration}
                        onReturnToCurrent={handleReturnToCurrentIteration}
                        onFinishHistorical={handleRequestHistoricalFinish}
                        historicalResultPending={isPreparingHistoricalResult}
                      />
                    )}

                    {comparisonSessionPhase === "ready" && finalChoice === null && showFeedbackJump && (
                      <div className="pointer-events-none sticky bottom-10 z-20 -mt-14 h-0">
                        <div className="flex justify-end pr-1 md:pr-2">
                          <button
                            type="button"
                            aria-label="Перейти к дополнительной обратной связи"
                            className="pointer-events-auto flex h-10 w-10 items-center justify-center rounded-full border border-white/10 bg-black/68 text-white/78 shadow-md backdrop-blur-md transition hover:bg-white/10 hover:text-white"
                            onClick={() => feedbackAnchorRef.current?.scrollIntoView({ behavior: "smooth", block: "start" })}
                          >
                            <ChevronDown className="h-4.5 w-4.5" />
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                  </SessionErrorBoundary>
                )}
              </div>

              <SessionStabilityDialog
                open={Boolean(comparisonSessionPhase === "ready" && finalChoice === null && !isHistoryMode && sessionSnapshot.stabilityPromptPending)}
                completedSteps={sessionSnapshot.completedSteps ?? 0}
                busy={isStabilityDecisionPending}
                onContinue={handleContinueStableSession}
                onFinish={handleFinishStableSession}
              />
            </div>
          </div>
        </div>

        <OnboardingOverlay />
      </div>
    </AppOnboardingProvider>
  );
}
