import type { Screen, ThemeMode, WaveSettings } from "@/lib/types/ui";
import type { PendingSessionFinalSelection } from "@/lib/api/engine.types";

export type PersistedAudioDeviceDescriptor = {
  endpointId: string | null;
  name: string;
  direction: "input" | "output";
  hostapi: string | null;
};

export const DEFAULT_WAVE_SETTINGS: WaveSettings = {
  backgroundMode: "dynamic",
  glowMode: "cheap",
  qualityPreset: "optimized",
};

export type UiSettings = {
  theme: ThemeMode;
  sidebarExpanded: boolean;
  hasSeenSessionIntro: boolean;
  hasSeenAppOnboarding: boolean;
  appOnboardingVersion: number | null;
  firstRunOnboardingStep: number;
  hasCompletedInitialAudioSetup: boolean;
  lastSelectedScreen: Screen;
  lastSelectedProfileId: string;
  lastSelectedInputDeviceId: string;
  lastSelectedOutputDeviceId: string;
  lastSelectedInputDevice: PersistedAudioDeviceDescriptor | null;
  lastSelectedOutputDevice: PersistedAudioDeviceDescriptor | null;
  waveSettings: WaveSettings;
  sessionHistoryView: { sessionId: string; iteration: number; target: "base" | "A" | "B" } | null;
  pendingHistoricalResult: {
    selection: PendingSessionFinalSelection;
    profileDraftName: string;
    finalizationKey: string;
  } | null;
};

const UI_SETTINGS_STORAGE_KEY = "earloop.ui.settings";

const defaultUiSettings: UiSettings = {
  theme: "system",
  sidebarExpanded: false,
  hasSeenSessionIntro: false,
  hasSeenAppOnboarding: false,
  appOnboardingVersion: null,
  firstRunOnboardingStep: 0,
  hasCompletedInitialAudioSetup: false,
  lastSelectedScreen: "home",
  lastSelectedProfileId: "",
  lastSelectedInputDeviceId: "CABLE Output (VB-Audio Virtual Cable)",
  lastSelectedOutputDeviceId: "Динамики (Razer Barracuda X 2.4)",
  lastSelectedInputDevice: null,
  lastSelectedOutputDevice: null,
  waveSettings: DEFAULT_WAVE_SETTINGS,
  sessionHistoryView: null,
  pendingHistoricalResult: null,
};

function cloneDefaultUiSettings(): UiSettings {
  return {
    ...defaultUiSettings,
    waveSettings: { ...DEFAULT_WAVE_SETTINGS },
  };
}

function sanitizeUiSettings(value: unknown): UiSettings {
  if (!value || typeof value !== "object") {
    return cloneDefaultUiSettings();
  }

  const candidate = value as Partial<UiSettings>;
  const persistedScreen = (candidate as { lastSelectedScreen?: string }).lastSelectedScreen;
  const sanitizeDeviceDescriptor = (
    descriptor: PersistedAudioDeviceDescriptor | null | undefined,
    direction: "input" | "output",
  ): PersistedAudioDeviceDescriptor | null => (
    descriptor
    && descriptor.direction === direction
    && typeof descriptor.name === "string"
    && (descriptor.endpointId === null || typeof descriptor.endpointId === "string")
    && (descriptor.hostapi === null || typeof descriptor.hostapi === "string")
      ? {
          ...descriptor,
          endpointId: descriptor.endpointId && /^\d+$/.test(descriptor.endpointId.trim())
            ? null
            : descriptor.endpointId,
        }
      : null
  );
  const sanitizePersistedDeviceId = (deviceId: unknown, fallback: string) => {
    if (typeof deviceId !== "string") return fallback;
    return /^\d+$/.test(deviceId.trim()) ? "" : deviceId;
  };
  return {
    theme: candidate.theme === "light" || candidate.theme === "dark" || candidate.theme === "system"
      ? candidate.theme
      : defaultUiSettings.theme,
    sidebarExpanded: typeof candidate.sidebarExpanded === "boolean" ? candidate.sidebarExpanded : defaultUiSettings.sidebarExpanded,
    hasSeenSessionIntro: typeof candidate.hasSeenSessionIntro === "boolean" ? candidate.hasSeenSessionIntro : defaultUiSettings.hasSeenSessionIntro,
    hasSeenAppOnboarding: typeof candidate.hasSeenAppOnboarding === "boolean" ? candidate.hasSeenAppOnboarding : defaultUiSettings.hasSeenAppOnboarding,
    appOnboardingVersion: typeof candidate.appOnboardingVersion === "number" ? candidate.appOnboardingVersion : defaultUiSettings.appOnboardingVersion,
    firstRunOnboardingStep: typeof candidate.firstRunOnboardingStep === "number"
      ? Math.max(0, Math.min(4, Math.trunc(candidate.firstRunOnboardingStep)))
      : defaultUiSettings.firstRunOnboardingStep,
    hasCompletedInitialAudioSetup: typeof candidate.hasCompletedInitialAudioSetup === "boolean"
      ? candidate.hasCompletedInitialAudioSetup
      : defaultUiSettings.hasCompletedInitialAudioSetup,
    lastSelectedScreen: persistedScreen === "profiles"
      ? "settings"
      : persistedScreen === "home" || persistedScreen === "settings" || persistedScreen === "session"
        ? persistedScreen
        : defaultUiSettings.lastSelectedScreen,
    lastSelectedProfileId: typeof candidate.lastSelectedProfileId === "string" ? candidate.lastSelectedProfileId : defaultUiSettings.lastSelectedProfileId,
    lastSelectedInputDeviceId: sanitizePersistedDeviceId(candidate.lastSelectedInputDeviceId, defaultUiSettings.lastSelectedInputDeviceId),
    lastSelectedOutputDeviceId: sanitizePersistedDeviceId(candidate.lastSelectedOutputDeviceId, defaultUiSettings.lastSelectedOutputDeviceId),
    lastSelectedInputDevice: sanitizeDeviceDescriptor(candidate.lastSelectedInputDevice, "input"),
    lastSelectedOutputDevice: sanitizeDeviceDescriptor(candidate.lastSelectedOutputDevice, "output"),
    waveSettings: {
      backgroundMode: candidate.waveSettings?.backgroundMode === "dynamic" || candidate.waveSettings?.backgroundMode === "video"
        ? candidate.waveSettings.backgroundMode
        : DEFAULT_WAVE_SETTINGS.backgroundMode,
      glowMode: candidate.waveSettings?.glowMode === "off" || candidate.waveSettings?.glowMode === "cheap"
        ? candidate.waveSettings.glowMode
        : DEFAULT_WAVE_SETTINGS.glowMode,
      qualityPreset: candidate.waveSettings?.qualityPreset === "legacy" || candidate.waveSettings?.qualityPreset === "optimized"
        ? candidate.waveSettings.qualityPreset
        : DEFAULT_WAVE_SETTINGS.qualityPreset,
    },
    sessionHistoryView: candidate.sessionHistoryView
      && typeof candidate.sessionHistoryView.sessionId === "string"
      && typeof candidate.sessionHistoryView.iteration === "number"
      && (candidate.sessionHistoryView.target === "base" || candidate.sessionHistoryView.target === "A" || candidate.sessionHistoryView.target === "B")
      ? { ...candidate.sessionHistoryView }
      : null,
    pendingHistoricalResult: candidate.pendingHistoricalResult
      && typeof candidate.pendingHistoricalResult.selection?.sessionId === "string"
      && typeof candidate.pendingHistoricalResult.selection.iteration === "number"
      && typeof candidate.pendingHistoricalResult.selection.pairVersion === "number"
      && (candidate.pendingHistoricalResult.selection.target === "base" || candidate.pendingHistoricalResult.selection.target === "A" || candidate.pendingHistoricalResult.selection.target === "B")
      && candidate.pendingHistoricalResult.selection.source === "history"
      && typeof candidate.pendingHistoricalResult.selection.label === "string"
      && typeof candidate.pendingHistoricalResult.profileDraftName === "string"
      && typeof candidate.pendingHistoricalResult.finalizationKey === "string"
      && candidate.pendingHistoricalResult.finalizationKey.length > 0
      ? {
          selection: { ...candidate.pendingHistoricalResult.selection },
          profileDraftName: candidate.pendingHistoricalResult.profileDraftName,
          finalizationKey: candidate.pendingHistoricalResult.finalizationKey,
        }
      : null,
  };
}

export function loadUiSettings(): UiSettings {
  if (typeof window === "undefined") {
    return cloneDefaultUiSettings();
  }

  try {
    const desktopSettings = window.earloopDesktop?.preferences?.getUiSettings?.();
    if (desktopSettings) return sanitizeUiSettings(desktopSettings);
    const raw = window.localStorage.getItem(UI_SETTINGS_STORAGE_KEY);
    if (!raw) return cloneDefaultUiSettings();
    return sanitizeUiSettings(JSON.parse(raw));
  } catch {
    return cloneDefaultUiSettings();
  }
}

export function saveUiSettings(settings: UiSettings): UiSettings {
  const nextSettings = sanitizeUiSettings(settings);
  if (typeof window !== "undefined") {
    window.localStorage.setItem(UI_SETTINGS_STORAGE_KEY, JSON.stringify(nextSettings));
    window.earloopDesktop?.preferences?.saveUiSettings?.(nextSettings);
  }
  return nextSettings;
}

export function getDefaultUiSettings(): UiSettings {
  return cloneDefaultUiSettings();
}

export function resetAppOnboardingInUiSettings(): UiSettings {
  const current = loadUiSettings();
  return saveUiSettings({
    ...current,
    hasSeenAppOnboarding: false,
    appOnboardingVersion: null,
  });
}
