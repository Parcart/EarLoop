import type { AudioDevicesCatalog, EngineStatus } from "@/lib/api/engine.types";
import type { AudioDeviceOption, AudioDevices } from "@/lib/types/ui";
import type { EngineAudioConfig } from "@/lib/storage/engine-storage";
import type { PersistedAudioDeviceDescriptor } from "@/lib/storage/ui-settings";

export type BackendMode = "real" | "mock" | "unknown";
export type CaptureSourceType = "input" | "render_loopback";
export type CaptureSourceSupportState = "supported" | "unsupported";
export type SavedDeviceResolutionState = "resolved" | "ambiguous" | "unavailable";
const WASAPI_FALLBACK_HOSTAPI = "Windows WASAPI";
const LOOPBACK_SUPPORT_REASON = "WASAPI loopback пока не поддерживается текущим runtime EarLoop";

export type RouteValidation = {
  valid: boolean;
  reason: string;
};

export type CaptureSourceOption = {
  deviceId: string;
  label: string;
  displayLabel: string;
  sourceType: CaptureSourceType;
  supportState: CaptureSourceSupportState;
  isAvailable: boolean;
  isSupported: boolean;
  supportReason: string | null;
  hostapi: string | null;
  device: AudioDeviceOption;
};

export type OnboardingCaptureOption = {
  deviceId: string;
  label: string;
  captureSourceType: CaptureSourceType;
  transport: "WASAPI" | "MME";
  recommended: boolean;
  supportsLoopback: boolean;
  legacy: boolean;
  device: AudioDeviceOption;
};

export type AudioSetupEvaluation = {
  captureCandidates: AudioDeviceOption[];
  captureSourceOptions: CaptureSourceOption[];
  availableInputSources: CaptureSourceOption[];
  availableLoopbackSources: CaptureSourceOption[];
  wasapiInputs: AudioDeviceOption[];
  wasapiOutputs: AudioDeviceOption[];
  selectedCaptureCandidate: AudioDeviceOption | null;
  selectedCaptureSource: CaptureSourceOption | null;
  selectedCaptureSourceType: CaptureSourceType | null;
  activeCaptureSourceType: CaptureSourceType | null;
  selectedCaptureSourceTypeLabel: string | null;
  activeCaptureSourceTypeLabel: string | null;
  selectedCaptureStrategyLabel: string | null;
  activeCaptureStrategyLabel: string | null;
  selectedInput: AudioDeviceOption | null;
  selectedOutput: AudioDeviceOption | null;
  selectedCaptureLabel: string | null;
  activeInputLabel: string | null;
  activeOutputLabel: string | null;
  selectedLoopbackEndpointId: string | null;
  activeLoopbackEndpointId: string | null;
  isActiveRouteDifferentFromAttempted: boolean;
  shouldExplainFallbackActiveRoute: boolean;
  resolvedCaptureOptions: CaptureSourceOption[];
  resolvedOutputOptions: AudioDeviceOption[];
  hasVirtualCable: boolean;
  hasCompatibleInputSource: boolean;
  hasSupportedSystemAudioSource: boolean;
  shouldRecommendVBCable: boolean;
  shouldOfferVBCableInstall: boolean;
  sourceAssistTitle: string;
  sourceAssistDescription: string;
  sourceAssistStatusText: string;
  sourceAssistTone: "success" | "warning" | "error";
  routeValidation: RouteValidation;
  isRouteValid: boolean;
  isEvaluationReady: boolean;
  routeError: string | null;
  statusLabel: string;
  statusToneClassName: string;
  runtimeState: "ok" | "error";
  backendMode: BackendMode;
  logsPath: string;
  routeModeHint: string | null;
};

export type AudioDiagnosticsPayload = {
  catalog: AudioDevicesCatalog;
  devices: AudioDevices;
  engineStatus?: EngineStatus;
  forceAudioSetupScreen?: boolean;
};

export type SavedDeviceResolution = {
  state: SavedDeviceResolutionState;
  device: AudioDeviceOption | null;
};

export type SavedAudioRouteResolution = {
  state: SavedDeviceResolutionState;
  capture: SavedDeviceResolution;
  output: SavedDeviceResolution;
  message: string | null;
};

export function normalizeAudioDeviceName(value: string | null | undefined) {
  return String(value ?? "").trim().replace(/\s+/g, " ").toLocaleLowerCase("ru-RU");
}

export function formatAudioDeviceRecoveryError(error: string | null | undefined) {
  const normalized = String(error ?? "").toLocaleLowerCase("ru-RU");
  if (normalized.includes("ambiguous") || normalized.includes("несколько устройств")) {
    return "Найдено несколько устройств с таким именем. Выберите нужное устройство.";
  }
  if (
    normalized.includes("device is unavailable")
    || normalized.includes("device_unavailable")
    || normalized.includes("устройство сейчас недоступно")
  ) {
    return "Ранее выбранное устройство сейчас недоступно.";
  }
  return error ?? null;
}

function resolveStableEndpointId(device: AudioDeviceOption) {
  return device.endpointId ?? device.loopbackEndpointId ?? null;
}

export function describeAudioDeviceSelection({
  catalog,
  deviceId,
  direction,
}: {
  catalog: AudioDevicesCatalog;
  deviceId: string | null | undefined;
  direction: "input" | "output";
}): PersistedAudioDeviceDescriptor | null {
  const options = direction === "input" ? catalog.inputs : catalog.outputs;
  const device = options.find((option) => (
    option.deviceId === deviceId
    || option.endpointId === deviceId
    || option.loopbackEndpointId === deviceId
  ));
  if (!device) return null;
  return {
    endpointId: resolveStableEndpointId(device),
    name: device.label,
    direction,
    hostapi: device.hostapi,
  };
}

export function resolveSavedDevice(
  savedDevice: PersistedAudioDeviceDescriptor | null | undefined,
  currentDevices: AudioDeviceOption[],
): SavedDeviceResolution {
  if (!savedDevice) return { state: "unavailable", device: null };
  const candidates = currentDevices.filter((device) => device.kind === savedDevice.direction);
  const endpointKey = normalizeAudioDeviceName(savedDevice.endpointId);
  if (endpointKey) {
    const endpointMatches = candidates.filter((device) => [
      device.endpointId,
      device.loopbackEndpointId,
      device.deviceId,
    ].some((identity) => normalizeAudioDeviceName(identity) === endpointKey));
    if (endpointMatches.length === 1) return { state: "resolved", device: endpointMatches[0] };
    if (endpointMatches.length > 1) return { state: "ambiguous", device: null };
  }

  const nameKey = normalizeAudioDeviceName(savedDevice.name);
  const hostapiKey = normalizeAudioDeviceName(savedDevice.hostapi);
  const nameMatches = candidates.filter((device) => (
    nameKey
    && normalizeAudioDeviceName(device.label) === nameKey
    && (!hostapiKey || normalizeAudioDeviceName(device.hostapi) === hostapiKey)
  ));
  if (nameMatches.length === 1) return { state: "resolved", device: nameMatches[0] };
  if (nameMatches.length > 1) return { state: "ambiguous", device: null };
  return { state: "unavailable", device: null };
}

function descriptorFromConfig(
  config: EngineAudioConfig,
  role: "capture" | "output",
  fallback?: PersistedAudioDeviceDescriptor | null,
): PersistedAudioDeviceDescriptor | null {
  const isCapture = role === "capture";
  const endpointId = isCapture
    ? (config.captureDeviceId ?? config.inputDeviceId)
    : config.outputDeviceId;
  const name = isCapture ? config.captureDeviceName : config.outputDeviceName;
  const hostapi = isCapture ? config.captureDeviceHostapi : config.outputDeviceHostapi;
  const direction = isCapture && config.captureSourceType === "input" ? "input" : "output";
  if (name) return { endpointId, name, direction, hostapi: hostapi ?? null };
  if (fallback?.direction === direction) return fallback;
  if (!endpointId || /^\d+$/.test(endpointId)) return null;
  return { endpointId, name: endpointId, direction, hostapi: hostapi ?? null };
}

export function resolveSavedAudioRoute({
  config,
  catalog,
  fallbackCapture,
  fallbackOutput,
}: {
  config: EngineAudioConfig;
  catalog: AudioDevicesCatalog;
  fallbackCapture?: PersistedAudioDeviceDescriptor | null;
  fallbackOutput?: PersistedAudioDeviceDescriptor | null;
}): SavedAudioRouteResolution {
  const captureDescriptor = descriptorFromConfig(config, "capture", fallbackCapture);
  const outputDescriptor = descriptorFromConfig(config, "output", fallbackOutput);
  const captureOptions = captureDescriptor?.direction === "input" ? catalog.inputs : catalog.outputs;
  const capture = resolveSavedDevice(captureDescriptor, captureOptions);
  const output = resolveSavedDevice(outputDescriptor, catalog.outputs);
  const states = [capture.state, output.state];
  const state: SavedDeviceResolutionState = states.includes("ambiguous")
    ? "ambiguous"
    : states.includes("unavailable")
      ? "unavailable"
      : "resolved";
  return {
    state,
    capture,
    output,
    message: state === "ambiguous"
      ? "Найдено несколько устройств с таким именем. Выберите нужное устройство."
      : state === "unavailable"
        ? "Ранее выбранное устройство сейчас недоступно."
        : null,
  };
}

function resolveConfigCaptureDeviceId(
  config: { captureDeviceId?: string | null; inputDeviceId?: string | null } | null | undefined,
) {
  return config?.captureDeviceId ?? config?.inputDeviceId ?? null;
}

function resolveConfigCaptureSourceType(
  catalog: AudioDevicesCatalog,
  config: { captureSourceType?: CaptureSourceType | null; captureDeviceId?: string | null; inputDeviceId?: string | null } | null | undefined,
): CaptureSourceType | null {
  if (config?.captureSourceType === "input" || config?.captureSourceType === "render_loopback") {
    return config.captureSourceType;
  }
  return resolveCaptureSourceType(catalog, resolveConfigCaptureDeviceId(config));
}

export function isWasapiDevice(device: AudioDeviceOption) {
  return device.hostapi?.includes("WASAPI") ?? false;
}

export function isVirtualCableInputDevice(device: AudioDeviceOption) {
  return device.kind === "input" && device.label.toLowerCase().includes("cable output");
}

export function isVirtualCableRenderDevice(device: AudioDeviceOption) {
  return device.kind === "output" && device.label.toLowerCase().includes("cable input");
}

export function isVirtualCableDevice(device: AudioDeviceOption) {
  const label = device.label.toLowerCase();
  return label.includes("vb-audio") || label.includes("cable ");
}

export function isPhysicalOutputDevice(device: AudioDeviceOption) {
  return device.kind === "output"
    && device.maxOutputChannels !== 0
    && !isVirtualCableDevice(device);
}

export function isSameCatalogDevice(
  inputDeviceId: string | null | undefined,
  outputDeviceId: string | null | undefined,
) {
  const input = String(inputDeviceId ?? "").trim();
  const output = String(outputDeviceId ?? "").trim();
  return Boolean(input && output && input === output);
}

function resolveCatalogOutput(
  catalog: AudioDevicesCatalog,
  value: string | null | undefined,
) {
  const normalized = String(value ?? "").trim().toLocaleLowerCase("ru-RU");
  if (!normalized) return null;
  return catalog.outputs.find((option) => (
    option.deviceId === value
    || option.label.trim().toLocaleLowerCase("ru-RU") === normalized
    || option.loopbackEndpointId?.trim().toLocaleLowerCase("ru-RU") === normalized
  )) ?? null;
}

export function isAudioRouteDeviceConflict({
  catalog,
  captureDeviceId,
  outputDeviceId,
  captureSourceType,
}: {
  catalog: AudioDevicesCatalog;
  captureDeviceId: string | null | undefined;
  outputDeviceId: string | null | undefined;
  captureSourceType?: CaptureSourceType | null;
}) {
  if (isSameCatalogDevice(captureDeviceId, outputDeviceId)) return true;
  const effectiveSourceType = captureSourceType ?? resolveCaptureSourceType(catalog, captureDeviceId);
  if (effectiveSourceType !== "render_loopback") return false;

  const captureRender = resolveCatalogOutput(catalog, captureDeviceId);
  const playbackRender = resolveCatalogOutput(catalog, outputDeviceId);
  if (!captureRender || !playbackRender) return false;
  return captureRender.deviceId === playbackRender.deviceId
    || Boolean(
      captureRender.loopbackEndpointId
      && playbackRender.loopbackEndpointId
      && captureRender.loopbackEndpointId === playbackRender.loopbackEndpointId,
    );
}

export function resolveOnboardingCaptureOptions(
  catalog: AudioDevicesCatalog,
): OnboardingCaptureOption[] {
  const renderOptions = resolveWasapiOutputs(catalog)
    .filter((device) => device.supportsLoopback === true)
    .map((device): OnboardingCaptureOption => ({
      deviceId: device.loopbackEndpointId ?? device.deviceId,
      label: device.label,
      captureSourceType: "render_loopback",
      transport: "WASAPI",
      recommended: isVirtualCableRenderDevice(device),
      supportsLoopback: true,
      legacy: false,
      device,
    }))
    .sort((left, right) => (
      Number(right.recommended) - Number(left.recommended)
      || left.label.localeCompare(right.label, "ru")
    ));
  const legacyCable = catalog.inputs.find((device) => (
    device.hostapi === "MME" && isVirtualCableInputDevice(device)
  ));
  if (!legacyCable) return renderOptions;
  return [
    ...renderOptions,
    {
      deviceId: legacyCable.deviceId,
      label: legacyCable.label,
      captureSourceType: "input",
      transport: "MME",
      recommended: false,
      supportsLoopback: false,
      legacy: true,
      device: legacyCable,
    },
  ];
}

export function resolveOnboardingVBCableCaptureOption(
  catalog: AudioDevicesCatalog,
): OnboardingCaptureOption | null {
  const options = resolveOnboardingCaptureOptions(catalog);
  return options.find((option) => (
    option.captureSourceType === "render_loopback"
    && isVirtualCableRenderDevice(option.device)
  )) ?? options.find((option) => (
    option.captureSourceType === "input"
    && isVirtualCableInputDevice(option.device)
  )) ?? null;
}

export function resolveOnboardingPhysicalOutputs(catalog: AudioDevicesCatalog) {
  return resolveWasapiOutputs(catalog)
    .filter(isPhysicalOutputDevice);
}

export function isMockDeviceId(deviceId: string | null | undefined) {
  return String(deviceId ?? "").trim().toLowerCase().startsWith("mock-");
}

export function resolveWasapiInputs(catalog: AudioDevicesCatalog) {
  return catalog.inputs.filter(isWasapiDevice);
}

export function resolveLegacyCaptureInputs(catalog: AudioDevicesCatalog) {
  return catalog.inputs.filter((device) => device.hostapi === "MME" && isVirtualCableInputDevice(device));
}

function resolveCaptureInputs(catalog: AudioDevicesCatalog) {
  return [...resolveWasapiInputs(catalog), ...resolveLegacyCaptureInputs(catalog)];
}

export function resolveWasapiOutputs(catalog: AudioDevicesCatalog) {
  return catalog.outputs.filter(isWasapiDevice);
}

function formatCaptureSourceDisplayLabel(device: AudioDeviceOption, sourceType: CaptureSourceType) {
  if (sourceType === "render_loopback") {
    return `${device.label} · Loopback`;
  }
  if (isVirtualCableDevice(device)) {
    return `${device.label} · Виртуальный вход`;
  }
  return device.label;
}

function buildCaptureSourceOption(device: AudioDeviceOption, sourceType: CaptureSourceType): CaptureSourceOption {
  const isSupported = sourceType === "input" || Boolean(device.supportsLoopback);
  return {
    deviceId: sourceType === "render_loopback"
      ? device.loopbackEndpointId ?? device.deviceId
      : device.deviceId,
    label: device.label,
    displayLabel: formatCaptureSourceDisplayLabel(device, sourceType),
    sourceType,
    supportState: isSupported ? "supported" : "unsupported",
    isAvailable: true,
    isSupported,
    supportReason: isSupported ? null : LOOPBACK_SUPPORT_REASON,
    hostapi: device.hostapi,
    device,
  };
}

function createMissingDeviceOption(
  deviceId: string,
  kind: "input" | "output",
): AudioDeviceOption {
  return {
    deviceId,
    label: `Недоступное устройство (${deviceId})`,
    kind,
    isDefault: false,
    hostapi: WASAPI_FALLBACK_HOSTAPI,
    maxInputChannels: kind === "input" ? 0 : null,
    maxOutputChannels: kind === "output" ? 0 : null,
    defaultSampleRate: null,
    compatibleDeviceIds: [],
    compatibleSampleRates: [],
  };
}

function ensureDeviceOption(
  options: AudioDeviceOption[],
  deviceId: string | null | undefined,
  kind: "input" | "output",
) {
  if (!deviceId) return options;
  if (options.some((option) => option.deviceId === deviceId)) return options;
  return [...options, createMissingDeviceOption(deviceId, kind)];
}

function ensureCaptureSourceOption(
  options: CaptureSourceOption[],
  catalog: AudioDevicesCatalog,
  deviceId: string | null | undefined,
) {
  if (!deviceId) return options;
  if (options.some((option) => option.deviceId === deviceId)) return options;
  const inputDevice = resolveCaptureInputs(catalog).find((option) => option.deviceId === deviceId);
  if (inputDevice) return [...options, buildCaptureSourceOption(inputDevice, "input")];
  const outputDevice = resolveWasapiOutputs(catalog).find((option) => (
    option.deviceId === deviceId || option.loopbackEndpointId === deviceId
  ));
  if (outputDevice) {
    return [
      ...options,
      { ...buildCaptureSourceOption(outputDevice, "render_loopback"), deviceId },
    ];
  }
  const missingOption: CaptureSourceOption = {
    deviceId,
    label: `Недоступное устройство (${deviceId})`,
    displayLabel: `Недоступное устройство (${deviceId})`,
    sourceType: "input",
    supportState: "supported",
    isAvailable: false,
    isSupported: true,
    supportReason: null,
    hostapi: WASAPI_FALLBACK_HOSTAPI,
    device: createMissingDeviceOption(deviceId, "input"),
  };
  return [...options, missingOption];
}

export function resolveWasapiCaptureCandidates(catalog: AudioDevicesCatalog) {
  const byId = new Map<string, AudioDeviceOption>();
  for (const device of resolveCaptureInputs(catalog)) {
    byId.set(device.deviceId, device);
  }
  for (const device of resolveWasapiOutputs(catalog)) {
    if (!byId.has(device.deviceId)) {
      byId.set(device.deviceId, device);
    }
    const captureDeviceId = device.loopbackEndpointId ?? device.deviceId;
    if (!byId.has(captureDeviceId)) {
      byId.set(captureDeviceId, { ...device, deviceId: captureDeviceId });
    }
  }
  return [...byId.values()];
}

export function resolveCaptureSourceOptions(catalog: AudioDevicesCatalog) {
  return [
    ...resolveWasapiInputs(catalog).map((device) => buildCaptureSourceOption(device, "input")),
    ...resolveWasapiOutputs(catalog)
      .filter((device) => !resolveWasapiInputs(catalog).some((input) => input.deviceId === device.deviceId))
      .map((device) => buildCaptureSourceOption(device, "render_loopback")),
    ...resolveLegacyCaptureInputs(catalog).map((device) => buildCaptureSourceOption(device, "input")),
  ];
}

export function resolvePreferredInputId(
  preferredId: string | null | undefined,
  fallbackId: string | null | undefined,
  options: AudioDeviceOption[],
  { preferVirtualCable = false }: { preferVirtualCable?: boolean } = {},
) {
  if (preferredId && options.some((option) => option.deviceId === preferredId)) return preferredId;
  if (preferredId) {
    const byLabel = options.find((option) => option.label === preferredId);
    if (byLabel) return byLabel.deviceId;
  }
  if (fallbackId && options.some((option) => option.deviceId === fallbackId)) return fallbackId;
  if (fallbackId) {
    const byLabel = options.find((option) => option.label === fallbackId);
    if (byLabel) return byLabel.deviceId;
  }
  if (preferVirtualCable) {
    const virtualCable = options.find(isVirtualCableInputDevice);
    if (virtualCable) return virtualCable.deviceId;
  }
  return options.find((option) => option.isDefault)?.deviceId ?? options[0]?.deviceId ?? "";
}

export function resolvePreferredOutputId(
  preferredId: string | null | undefined,
  fallbackId: string | null | undefined,
  options: AudioDeviceOption[],
) {
  if (preferredId && options.some((option) => option.deviceId === preferredId)) return preferredId;
  if (preferredId) {
    const byLabel = options.find((option) => option.label === preferredId);
    if (byLabel) return byLabel.deviceId;
  }
  if (fallbackId && options.some((option) => option.deviceId === fallbackId)) return fallbackId;
  if (fallbackId) {
    const byLabel = options.find((option) => option.label === fallbackId);
    if (byLabel) return byLabel.deviceId;
  }
  return options.find((option) => option.isDefault)?.deviceId ?? options[0]?.deviceId ?? "";
}

function resolveRequestedCaptureCandidate(
  captureDeviceId: string,
  candidates: AudioDeviceOption[],
) {
  return candidates.find((option) => option.deviceId === captureDeviceId) ?? candidates[0] ?? null;
}

function resolveRequestedCaptureSource(
  captureDeviceId: string,
  options: CaptureSourceOption[],
) {
  return options.find((option) => option.deviceId === captureDeviceId) ?? options[0] ?? null;
}

function resolveRequestedInput(
  captureSource: CaptureSourceOption | null,
  wasapiInputs: AudioDeviceOption[],
) {
  if (!captureSource || captureSource.sourceType !== "input") return null;
  return wasapiInputs.find((option) => option.deviceId === captureSource.deviceId) ?? null;
}

function resolveCaptureSourceType(catalog: AudioDevicesCatalog, deviceId: string | null | undefined): CaptureSourceType | null {
  if (!deviceId) return null;
  if (resolveCaptureInputs(catalog).some((device) => device.deviceId === deviceId)) return "input";
  if (resolveWasapiOutputs(catalog).some((device) => (
    device.deviceId === deviceId || device.loopbackEndpointId === deviceId
  ))) return "render_loopback";
  return null;
}

function resolveCompatibleOutputsForInput(
  input: AudioDeviceOption | null,
  wasapiOutputs: AudioDeviceOption[],
) {
  if (!input?.compatibleDeviceIds?.length) {
    return wasapiOutputs;
  }
  const compatibleOutputs = wasapiOutputs.filter((option) => input.compatibleDeviceIds?.includes(option.deviceId));
  return compatibleOutputs.length > 0 ? compatibleOutputs : wasapiOutputs;
}

function resolveSourceAssistMeta({
  hasSupportedSystemAudioSource,
  hasVirtualCable,
  hasLoopbackSources,
}: {
  hasSupportedSystemAudioSource: boolean;
  hasVirtualCable: boolean;
  hasLoopbackSources: boolean;
}) {
  if (hasSupportedSystemAudioSource) {
    return {
      title: "Источники системного звука",
      description: hasVirtualCable
        ? "Для захвата системного звука можно использовать VB-Cable, другие виртуальные входы или совместимые устройства вывода через WASAPI loopback. Если подходящий источник уже есть, установка VB-Cable не обязательна."
        : "Для захвата системного звука можно использовать совместимые виртуальные входы или устройства вывода через WASAPI loopback. Если подходящий источник уже есть, установка VB-Cable не обязательна.",
      statusText: "Доступные источники обнаружены",
      tone: "success" as const,
      shouldOfferVBCableInstall: false,
      shouldRecommendVBCable: false,
    };
  }

  if (hasLoopbackSources) {
    return {
      title: "Источники системного звука",
      description: "В системе видны устройства вывода для WASAPI loopback, но не все из них доступны для текущего режима захвата. Если нужный маршрут не проходит проверку, используйте VB-Cable или другой виртуальный вход.",
      statusText: "Нужен совместимый источник захвата",
      tone: "warning" as const,
      shouldOfferVBCableInstall: true,
      shouldRecommendVBCable: true,
    };
  }

  return {
    title: "Источники системного звука",
    description: "Если подходящих виртуальных входов и loopback-источников нет, установите VB-Cable. После установки он появится в списке Источник захвата и даст стабильный сценарий для системного звука.",
    statusText: "Совместимые источники не найдены",
    tone: "error" as const,
    shouldOfferVBCableInstall: true,
    shouldRecommendVBCable: true,
  };
}

export function pickAutoOutputIdForCapture({
  captureDeviceId,
  currentOutputId,
  preferredOutputId,
  fallbackOutputId,
  catalog,
}: {
  captureDeviceId: string;
  currentOutputId?: string | null;
  preferredOutputId?: string | null;
  fallbackOutputId?: string | null;
  catalog: AudioDevicesCatalog;
}) {
  const captureInputs = resolveCaptureInputs(catalog);
  const wasapiOutputs = resolveWasapiOutputs(catalog);
  const captureSources = resolveCaptureSourceOptions(catalog);
  const requestedCaptureSource = resolveRequestedCaptureSource(captureDeviceId, captureSources);
  const requestedInput = resolveRequestedInput(requestedCaptureSource, captureInputs);
  const compatibleOutputs = resolveCompatibleOutputsForInput(requestedInput, wasapiOutputs)
    .filter((option) => !isAudioRouteDeviceConflict({
      catalog,
      captureDeviceId,
      outputDeviceId: option.deviceId,
      captureSourceType: requestedCaptureSource?.sourceType,
    }));

  const findOutput = (deviceId: string | null | undefined) => {
    if (!deviceId) return null;
    return compatibleOutputs.find((option) => option.deviceId === deviceId)
      ?? compatibleOutputs.find((option) => option.label === deviceId)
      ?? null;
  };

  const requestedCurrentOutput = findOutput(currentOutputId);
  if (requestedCurrentOutput && isPhysicalOutputDevice(requestedCurrentOutput)) {
    return requestedCurrentOutput.deviceId;
  }

  const requestedPreferredOutput = findOutput(preferredOutputId);
  if (requestedPreferredOutput && isPhysicalOutputDevice(requestedPreferredOutput)) {
    return requestedPreferredOutput.deviceId;
  }

  const requestedFallbackOutput = findOutput(fallbackOutputId);
  if (requestedFallbackOutput && isPhysicalOutputDevice(requestedFallbackOutput)) {
    return requestedFallbackOutput.deviceId;
  }

  const defaultPhysicalOutputs = compatibleOutputs.filter((option) => isPhysicalOutputDevice(option) && option.isDefault);
  if (defaultPhysicalOutputs.length === 1) return defaultPhysicalOutputs[0].deviceId;

  const physicalOutputs = compatibleOutputs.filter(isPhysicalOutputDevice);
  return physicalOutputs.length === 1 ? physicalOutputs[0].deviceId : "";
}

export function resolveAudioPair(
  inputDeviceId: string,
  outputDeviceId: string,
  catalog: AudioDevicesCatalog,
) {
  return resolveAudioPairWithAutoOutput({
    captureDeviceId: inputDeviceId,
    outputDeviceId,
    preferredOutputId: outputDeviceId,
    catalog,
  });
}

export function resolveAudioPairWithAutoOutput({
  captureDeviceId,
  outputDeviceId,
  preferredOutputId,
  fallbackOutputId,
  catalog,
}: {
  captureDeviceId: string;
  outputDeviceId: string;
  preferredOutputId?: string | null;
  fallbackOutputId?: string | null;
  catalog: AudioDevicesCatalog;
}) {
  const captureCandidates = resolveWasapiCaptureCandidates(catalog);
  const captureSourceOptions = resolveCaptureSourceOptions(catalog);
  const captureInputs = resolveCaptureInputs(catalog);
  const wasapiOutputs = resolveWasapiOutputs(catalog);
  const selectedCaptureCandidate = resolveRequestedCaptureCandidate(captureDeviceId, captureCandidates);
  const selectedCaptureSource = resolveRequestedCaptureSource(captureDeviceId, captureSourceOptions);
  const selectedInput = resolveRequestedInput(selectedCaptureSource, captureInputs);
  const filteredOutputs = resolveCompatibleOutputsForInput(selectedInput, wasapiOutputs)
    .filter(isPhysicalOutputDevice)
    .filter((option) => !isAudioRouteDeviceConflict({
      catalog,
      captureDeviceId,
      outputDeviceId: option.deviceId,
      captureSourceType: selectedCaptureSource?.sourceType,
    }));
  const resolvedOutputId = pickAutoOutputIdForCapture({
    captureDeviceId,
    currentOutputId: outputDeviceId,
    preferredOutputId,
    fallbackOutputId,
    catalog,
  });
  const resolvedOutput = filteredOutputs.find((option) => option.deviceId === resolvedOutputId)
    ?? null;
  const filteredInputs = resolvedOutput?.compatibleDeviceIds?.length
    ? captureInputs.filter((option) => resolvedOutput.compatibleDeviceIds?.includes(option.deviceId))
    : captureInputs;
  const resolvedInput = filteredInputs.find((option) => option.deviceId === captureDeviceId)
    ?? selectedInput
    ?? filteredInputs[0]
    ?? null;
  const sharedSampleRate = resolvedInput?.compatibleSampleRates?.find((value) => resolvedOutput?.compatibleSampleRates?.includes(value))
    ?? resolvedOutput?.defaultSampleRate
    ?? resolvedInput?.defaultSampleRate
    ?? "48000";

  return {
    input: selectedCaptureCandidate?.deviceId ?? captureDeviceId,
    output: resolvedOutput?.deviceId ?? "",
    sampleRate: sharedSampleRate,
  };
}

export function formatAudioDeviceLabel(device: AudioDeviceOption) {
  return device.kind === "input" && isVirtualCableInputDevice(device)
    ? "CABLE Output (VB-Audio Virtual Cable)"
    : device.label;
}

export function resolveAudioDeviceLabel(
  catalog: AudioDevicesCatalog,
  deviceId: string | null | undefined,
) {
  const resolvedId = String(deviceId ?? "");
  if (!resolvedId) return "Not selected";
  const device = [...catalog.inputs, ...catalog.outputs].find((option) => (
    option.deviceId === resolvedId || option.loopbackEndpointId === resolvedId
  ));
  return device ? formatAudioDeviceLabel(device) : `Недоступное устройство (${resolvedId})`;
}

function resolveConfigRouteLabels(
  catalog: AudioDevicesCatalog,
  config: { captureDeviceId?: string; inputDeviceId?: string; outputDeviceId: string } | null,
) {
  if (!config) {
    return {
      inputLabel: null,
      outputLabel: null,
    };
  }
  return {
    inputLabel: resolveAudioDeviceLabel(catalog, resolveConfigCaptureDeviceId(config)),
    outputLabel: resolveAudioDeviceLabel(catalog, config.outputDeviceId),
  };
}

export function resolveBackendMode(engineStatus?: EngineStatus): BackendMode {
  const mode = engineStatus?.backendMode;
  if (mode === "real" || mode === "mock") return mode;
  return "unknown";
}

export function resolveLogsPath(engineStatus?: EngineStatus) {
  return engineStatus?.logPaths?.logsDir ?? engineStatus?.logPaths?.runtimeRoot ?? "Unavailable";
}

export function isSampleRateMismatchReason(reason: string | null | undefined) {
  const value = String(reason ?? "").toLowerCase();
  return (
    value.includes("sample rate")
    || value.includes("частот")
    || value.includes("битрейт")
    || value.includes("no compatible sample rate")
  );
}

function formatCaptureSourceTypeLabel(sourceType: CaptureSourceType | null | undefined) {
  if (sourceType === "render_loopback") return "Render loopback";
  if (sourceType === "input") return "Вход / виртуальный вход";
  return null;
}

function formatCaptureStrategyLabel(sourceType: CaptureSourceType | null | undefined) {
  if (sourceType === "render_loopback") return "WASAPI loopback";
  if (sourceType === "input") return "WASAPI input";
  return null;
}

function resolveLoopbackEndpointId(
  catalog: AudioDevicesCatalog,
  sourceType: CaptureSourceType | null | undefined,
  deviceId: string | null | undefined,
) {
  if (sourceType !== "render_loopback" || !deviceId) return null;
  return resolveWasapiOutputs(catalog).find((device) => (
    device.deviceId === deviceId || device.loopbackEndpointId === deviceId
  ))?.loopbackEndpointId ?? null;
}

export function validateAudioRoute({
  catalog,
  selectedCaptureSource,
  selectedInput,
  selectedOutput,
  backendMode,
  runtimeStatus,
}: {
  catalog: AudioDevicesCatalog;
  selectedCaptureSource: CaptureSourceOption | null;
  selectedInput: AudioDeviceOption | null;
  selectedOutput: AudioDeviceOption | null;
  backendMode: BackendMode;
  runtimeStatus: EngineStatus["audioStatus"] | null | undefined;
}): RouteValidation {
  if (!selectedCaptureSource) {
    return { valid: false, reason: "no capture device selected" };
  }
  if (!selectedOutput) {
    return { valid: false, reason: "no output device selected" };
  }
  if (isAudioRouteDeviceConflict({
    catalog,
    captureDeviceId: selectedCaptureSource.deviceId,
    outputDeviceId: selectedOutput.deviceId,
    captureSourceType: selectedCaptureSource.sourceType,
  })) {
    return {
      valid: false,
      reason: "Устройство ввода и вывода не могут совпадать. Выберите другой физический выход.",
    };
  }
  if (backendMode === "mock") {
    return { valid: false, reason: "mock runtime active" };
  }
  if (runtimeStatus?.status === "failed" || runtimeStatus?.status === "device_unavailable") {
    return {
      valid: false,
      reason: formatAudioDeviceRecoveryError(runtimeStatus.lastError) ?? "backend audio error",
    };
  }
  if (!selectedCaptureSource.isSupported) {
    return {
      valid: false,
      reason: selectedCaptureSource.supportReason ?? LOOPBACK_SUPPORT_REASON,
    };
  }
  if (selectedCaptureSource.sourceType === "input" && !selectedInput) {
    return { valid: false, reason: "selected capture device has no input channels" };
  }
  return { valid: true, reason: "-" };
}

export function evaluateAudioSetupEnvironment(
  catalog: AudioDevicesCatalog,
  devices: AudioDevices,
  engineStatus?: EngineStatus,
): AudioSetupEvaluation {
  const runtimeStatus = engineStatus?.audioStatus;
  const attemptedInputId = devices.input || resolveConfigCaptureDeviceId(runtimeStatus?.desiredConfig);
  const attemptedOutputId = devices.output || runtimeStatus?.desiredConfig?.outputDeviceId;
  const captureCandidates = ensureDeviceOption(resolveWasapiCaptureCandidates(catalog), devices.input ? attemptedInputId : null, "input");
  const captureSourceOptions = ensureCaptureSourceOption(resolveCaptureSourceOptions(catalog), catalog, devices.input ? attemptedInputId : null);
  const captureInputs = resolveCaptureInputs(catalog);
  const wasapiInputs = resolveWasapiInputs(catalog);
  const wasapiOutputs = ensureDeviceOption(resolveWasapiOutputs(catalog), devices.output ? attemptedOutputId : null, "output");
  const selectedCaptureCandidate = captureCandidates.find((option) => option.deviceId === devices.input) ?? null;
  const selectedCaptureSource = captureSourceOptions.find((option) => option.deviceId === devices.input) ?? null;
  const selectedInput = resolveRequestedInput(selectedCaptureSource, captureInputs);
  const selectedOutput = wasapiOutputs.find((option) => option.deviceId === devices.output) ?? null;
  const resolvedCaptureOptions = captureSourceOptions;
  const compatibleOutputOptions = selectedInput?.compatibleDeviceIds?.length
    ? wasapiOutputs.filter((option) => selectedInput.compatibleDeviceIds?.includes(option.deviceId))
    : wasapiOutputs;
  const resolvedOutputOptions = compatibleOutputOptions;
  const hasVirtualCable = wasapiInputs.some(isVirtualCableInputDevice);
  const availableInputSources = captureSourceOptions.filter((option) => option.sourceType === "input");
  const availableLoopbackSources = captureSourceOptions.filter((option) => option.sourceType === "render_loopback");
  const hasCompatibleInputSource = availableInputSources.length > 0;
  const hasSupportedSystemAudioSource = captureSourceOptions.some((option) => option.isSupported);
  const backendMode = resolveBackendMode(engineStatus);
  const activeConfig = runtimeStatus?.activeConfig ?? null;
  const activeCaptureSourceType = resolveConfigCaptureSourceType(catalog, activeConfig);
  const activeRouteLabels = resolveConfigRouteLabels(catalog, activeConfig);
  const sourceAssistMeta = resolveSourceAssistMeta({
    hasSupportedSystemAudioSource,
    hasVirtualCable,
    hasLoopbackSources: availableLoopbackSources.length > 0,
  });
  const routeValidation = validateAudioRoute({
    catalog,
    selectedCaptureSource,
    selectedInput,
    selectedOutput,
    backendMode,
    runtimeStatus,
  });
  const isRouteValid = routeValidation.valid;
  const routeError = routeValidation.valid ? null : routeValidation.reason;
  const runtimeState = runtimeStatus?.status === "failed" || runtimeStatus?.status === "device_unavailable" ? "error" : "ok";
  const catalogState = String(catalog.status ?? "").toLocaleLowerCase("ru-RU");
  const isEvaluationReady = Boolean(catalogState)
    && catalogState !== "idle"
    && catalogState !== "loading"
    && catalogState !== "pending";
  const statusLabel = isRouteValid ? "Готово" : "Нужна настройка";
  const isActiveRouteDifferentFromAttempted = Boolean(
    activeConfig
    && (
    resolveConfigCaptureDeviceId(activeConfig) !== devices.input
      || activeConfig.outputDeviceId !== devices.output
    )
  );
  const shouldExplainFallbackActiveRoute = !isRouteValid && isActiveRouteDifferentFromAttempted;
  const statusToneClassName = isRouteValid
    ? "border-emerald-400/20 bg-emerald-400/10 text-emerald-100"
    : "border-amber-400/20 bg-amber-400/10 text-amber-100";
  const selectedCaptureLabel = selectedCaptureSource ? resolveAudioDeviceLabel(catalog, selectedCaptureSource.deviceId) : null;
  const selectedCaptureSourceTypeLabel = formatCaptureSourceTypeLabel(selectedCaptureSource?.sourceType ?? null);
  const activeCaptureSourceTypeLabel = formatCaptureSourceTypeLabel(activeCaptureSourceType);
  const selectedCaptureStrategyLabel = formatCaptureStrategyLabel(selectedCaptureSource?.sourceType ?? null);
  const activeCaptureStrategyLabel = formatCaptureStrategyLabel(activeCaptureSourceType);
  const selectedLoopbackEndpointId = resolveLoopbackEndpointId(catalog, selectedCaptureSource?.sourceType ?? null, selectedCaptureSource?.deviceId ?? null);
  const activeLoopbackEndpointId = resolveLoopbackEndpointId(catalog, activeCaptureSourceType, resolveConfigCaptureDeviceId(activeConfig));
  const routeModeHint = selectedCaptureSource?.sourceType === "render_loopback" ? "Способ захвата: WASAPI loopback" : null;

  return {
    captureCandidates,
    captureSourceOptions,
    availableInputSources,
    availableLoopbackSources,
    wasapiInputs,
    wasapiOutputs,
    selectedCaptureCandidate,
    selectedCaptureSource,
    selectedCaptureSourceType: selectedCaptureSource?.sourceType ?? null,
    activeCaptureSourceType,
    selectedCaptureSourceTypeLabel,
    activeCaptureSourceTypeLabel,
    selectedCaptureStrategyLabel,
    activeCaptureStrategyLabel,
    selectedInput,
    selectedOutput,
    selectedCaptureLabel,
    activeInputLabel: activeRouteLabels.inputLabel,
    activeOutputLabel: activeRouteLabels.outputLabel,
    selectedLoopbackEndpointId,
    activeLoopbackEndpointId,
    isActiveRouteDifferentFromAttempted,
    shouldExplainFallbackActiveRoute,
    resolvedCaptureOptions,
    resolvedOutputOptions,
    hasVirtualCable,
    hasCompatibleInputSource,
    hasSupportedSystemAudioSource,
    shouldRecommendVBCable: sourceAssistMeta.shouldRecommendVBCable,
    shouldOfferVBCableInstall: sourceAssistMeta.shouldOfferVBCableInstall,
    sourceAssistTitle: sourceAssistMeta.title,
    sourceAssistDescription: sourceAssistMeta.description,
    sourceAssistStatusText: sourceAssistMeta.statusText,
    sourceAssistTone: sourceAssistMeta.tone,
    routeValidation,
    isRouteValid,
    isEvaluationReady,
    routeError,
    statusLabel,
    statusToneClassName,
    runtimeState,
    backendMode,
    logsPath: resolveLogsPath(engineStatus),
    routeModeHint,
  };
}

export function buildAudioDiagnosticsText({
  catalog,
  devices,
  engineStatus,
  forceAudioSetupScreen = false,
}: AudioDiagnosticsPayload) {
  const evaluation = evaluateAudioSetupEnvironment(catalog, devices, engineStatus);
  return [
    "EarLoop Audio Diagnostics",
    `Attempted capture type: ${evaluation.selectedCaptureSourceType ?? "-"}`,
    `Attempted capture type label: ${evaluation.selectedCaptureSourceTypeLabel ?? "-"}`,
    `Attempted capture strategy: ${evaluation.selectedCaptureStrategyLabel ?? "-"}`,
    `Attempted input: ${resolveAudioDeviceLabel(catalog, devices.input)}`,
    `Attempted output: ${resolveAudioDeviceLabel(catalog, devices.output)}`,
    `Active capture type: ${evaluation.activeCaptureSourceType ?? "-"}`,
    `Active capture type label: ${evaluation.activeCaptureSourceTypeLabel ?? "-"}`,
    `Active capture strategy: ${evaluation.activeCaptureStrategyLabel ?? "-"}`,
    `Active input: ${evaluation.activeInputLabel ?? "-"}`,
    `Active output: ${evaluation.activeOutputLabel ?? "-"}`,
    `Selected loopback endpoint: ${evaluation.selectedLoopbackEndpointId ?? "-"}`,
    `Active loopback endpoint: ${evaluation.activeLoopbackEndpointId ?? "-"}`,
    `Virtual cable: ${evaluation.hasVirtualCable ? "detected" : "not detected"}`,
    `Input sources: ${evaluation.availableInputSources.length}`,
    `Loopback sources: ${evaluation.availableLoopbackSources.length}`,
    `Runtime: ${evaluation.runtimeState}`,
    `Backend mode: ${evaluation.backendMode}`,
    `Route: ${evaluation.isRouteValid ? "valid" : "invalid"}`,
    `Reason: ${evaluation.routeValidation.reason}`,
    `Fallback active route: ${evaluation.shouldExplainFallbackActiveRoute ? "yes" : "no"}`,
    `Logs: ${evaluation.logsPath}`,
    `App version: ${typeof __APP_VERSION__ === "string" ? __APP_VERSION__ : "unknown"}`,
    `Force audio setup screen: ${forceAudioSetupScreen ? "true" : "false"}`,
  ].join("\n");
}
