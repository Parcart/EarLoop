declare global {
  const __APP_VERSION__: string;

interface Window {
    earloopDebug?: {
      systemNotifications: {
        test: () => Promise<boolean>;
      };
      toasts: {
        info: () => void;
        success: () => void;
        warning: () => void;
        error: () => void;
        clear: () => void;
      };
      startup: {
        error: () => void;
        ready: () => void;
      };
    };
    earloopStartupDiagnostics?: Array<{
      name: string;
      at: number;
      detail?: Record<string, unknown>;
    }>;
    earloopStartupSplash?: {
      setStatus: (status: {
        phase: string;
        title: string;
        detail?: string;
        recoverable?: boolean;
        errorCode?: string;
        technicalDetails?: string;
      }) => void;
      getStatus: () => unknown;
      destroy: () => void;
      fadeOutAndRemove: (delayMs?: number) => void;
    };
    earloopDesktop?: {
      isDesktop: boolean;
      app?: {
        getVersion: () => Promise<string>;
        openExternalLink: (destination: "github" | "telegram" | "issues") => Promise<{ ok: boolean; error?: string }>;
      };
      preferences?: {
        getUiSettings: () => unknown;
        saveUiSettings: (settings: unknown) => boolean;
        getCloseBehavior: () => "tray" | "quit";
        saveCloseBehavior: (closeBehavior: "tray" | "quit") => "tray" | "quit";
        getLaunchAtLogin: () => {
          desired: boolean;
          actual: boolean;
          currentRegistration: boolean;
          supported: boolean;
          hasExplicitPreference?: boolean;
          error?: string;
        };
        saveLaunchAtLogin: (launchAtLogin: boolean) => Promise<{
          desired: boolean;
          actual: boolean;
          currentRegistration: boolean;
          supported: boolean;
          error?: string;
        }>;
        onTrayStateChange: (listener: (state: {
          mainState: import("@/lib/api/engine.types").MainRuntimeState;
          profiles: import("@/lib/types/ui").SavedProfile[];
          config: import("@/lib/api/engine.types").EngineConfig;
          audioDevices: import("@/lib/api/engine.types").AudioDevicesCatalog;
          engineStatus: import("@/lib/api/engine.types").EngineStatus;
        }) => void) => () => void;
      };
      controller?: {
        isAvailable: boolean;
        sendCommand: (command: string, payload?: unknown) => Promise<{ ok: boolean; data?: unknown; error?: string }>;
        sendCommandSync: (command: string, payload?: unknown) => { ok: boolean; data?: unknown; error?: string };
        probe: () => Promise<boolean>;
        getStatus: () => Promise<{
          audioBridge: {
            state: string;
            transport: string;
            ready: boolean;
            pid: number | null;
            commandInFlightCount: number;
            lastError: string | null;
          };
          domainRuntime: {
            availability: string;
            implementation: string;
            lastError: string | null;
          };
          mlWorker: {
            state: string;
            availability: string;
            lastError: string | null;
          };
          runtime: {
            isPackaged: boolean;
            backendPath: string | null;
            runtimePaths: Record<string, string> | null;
          };
          audioRecovery?: {
            state: "idle" | "retrying" | "healthy" | string;
            attempt: number;
            lastError: string | null;
            lastRecoveredAt: string | null;
            resolutionState?: "resolved" | "ambiguous" | "unavailable" | null;
          };
        }>;
        startAudioBridge: () => Promise<unknown>;
        stopAudioBridge: () => Promise<unknown>;
        restartAudioBridge: () => Promise<unknown>;
        getMlWorkerStatus: () => Promise<{ state: string; availability: string; lastError: string | null }>;
        startMlWorker: () => Promise<{ ok: boolean; error?: string; status?: unknown }>;
        stopMlWorker: () => Promise<{ ok: boolean; error?: string; status?: unknown }>;
        sendMlCommand: (command: string, payload?: unknown) => Promise<{ ok: boolean; error?: string; status?: unknown }>;
        onStatusChange: (listener: (payload: {
          audioBridge: {
            state: string;
            transport: string;
            ready: boolean;
            pid: number | null;
            commandInFlightCount: number;
            lastError: string | null;
          };
          domainRuntime: {
            availability: string;
            implementation: string;
            lastError: string | null;
          };
          mlWorker: {
            state: string;
            availability: string;
            lastError: string | null;
          };
          runtime: {
            isPackaged: boolean;
            backendPath: string | null;
            runtimePaths: Record<string, string> | null;
          };
          audioRecovery?: {
            state: "idle" | "retrying" | "healthy" | string;
            attempt: number;
            lastError: string | null;
            lastRecoveredAt: string | null;
            resolutionState?: "resolved" | "ambiguous" | "unavailable" | null;
          };
        }) => void) => () => void;
      };
      flags?: {
        forceAudioSetupScreen: boolean;
        startupVisualDebug?: boolean;
        startupFixedTime?: number | null;
      };
      startup?: {
        getCurrentStatus: () => Promise<unknown>;
        getAppStartupStatus?: () => Promise<unknown>;
        onAppStartupStatus: (listener: (status: {
          phase: string;
          title: string;
          detail?: string;
          recoverable?: boolean;
          errorCode?: string;
          technicalDetails?: string;
        }) => void) => () => void;
        publishAppStartupStatus?: (status: unknown) => Promise<unknown>;
        retryAppStartup: () => Promise<{ ok: boolean; error?: string }>;
        openStartupLogs: () => Promise<{ ok: boolean; logsDir?: string }>;
        exitApplication: () => Promise<void>;
      };
      platformTools?: {
        getFlags: () => Promise<{ forceAudioSetupScreen: boolean }>;
        installVirtualCable: () => Promise<{ ok: boolean; error?: string; installerPath?: string; launchTarget?: "executable" }>;
        openSoundSettings: () => Promise<{ ok: boolean; error?: string }>;
      };
      windowControls?: {
        minimize: () => Promise<void>;
        toggleMaximize: () => Promise<{ isMaximized: boolean }>;
        close: () => Promise<void>;
        getState: () => Promise<{ isMaximized: boolean; visibility?: "visible" | "minimized" | "hidden" | "tray"; interaction?: "idle" | "moving" | "resizing" }>;
        onStateChange: (listener: (payload: { isMaximized: boolean }) => void) => () => void;
        onVisibilityChange?: (listener: (state: "visible" | "minimized" | "hidden" | "tray") => void) => () => void;
        onInteractionChange?: (listener: (state: "idle" | "moving" | "resizing") => void) => () => void;
      };
    };
  }
}

export {};
