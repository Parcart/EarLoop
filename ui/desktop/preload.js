const { contextBridge, ipcRenderer } = require('electron');

function getControllerClientConfigSync() {
  return ipcRenderer.sendSync('desktop-controller:get-client-config-sync');
}

function resolveInternalBridgeBaseUrl() {
  return getControllerClientConfigSync()?.internalBridgeBaseUrl ?? null;
}

function parseControllerResponse(raw) {
  const payload = JSON.parse(raw);
  if (typeof payload !== 'object' || payload === null || typeof payload.ok !== 'boolean') {
    throw new Error('Desktop controller returned invalid response');
  }
  return payload;
}

async function sendControllerCommand(command, payload) {
  return ipcRenderer.invoke('desktop-controller:send-command', { command, payload });
}

function sendControllerCommandSync(command, payload) {
  const baseUrl = resolveInternalBridgeBaseUrl();
  if (!baseUrl) {
    return {
      ok: false,
      error: 'Desktop controller bridge is unavailable',
    };
  }
  const xhr = new XMLHttpRequest();
  xhr.open('POST', `${baseUrl}/__engine/command`, false);
  xhr.setRequestHeader('Content-Type', 'application/json');
  xhr.send(JSON.stringify({
    command,
    payload,
  }));
  if (xhr.status < 200 || xhr.status >= 300) {
    return {
      ok: false,
      error: `Desktop controller HTTP error: ${xhr.status}`,
    };
  }
  return parseControllerResponse(xhr.responseText);
}

contextBridge.exposeInMainWorld('earloopDesktop', {
  isDesktop: true,
  app: {
    getVersion: () => ipcRenderer.invoke('app:get-version'),
    openExternalLink: (destination) => ipcRenderer.invoke('app:open-external-link', destination),
  },
  preferences: {
    getUiSettings: () => ipcRenderer.sendSync('desktop-preferences:get-ui-settings-sync'),
    saveUiSettings: (settings) => ipcRenderer.sendSync('desktop-preferences:set-ui-settings-sync', settings),
    getCloseBehavior: () => ipcRenderer.sendSync('desktop-preferences:get-close-behavior-sync'),
    saveCloseBehavior: (closeBehavior) => ipcRenderer.sendSync('desktop-preferences:set-close-behavior-sync', closeBehavior),
    getLaunchAtLogin: () => ipcRenderer.sendSync('desktop-preferences:get-launch-at-login-sync'),
    saveLaunchAtLogin: (launchAtLogin) => ipcRenderer.invoke('desktop-preferences:set-launch-at-login', launchAtLogin),
    onTrayStateChange: (listener) => {
      const wrappedListener = (_event, payload) => listener(payload);
      ipcRenderer.on('tray:state-changed', wrappedListener);
      return () => ipcRenderer.removeListener('tray:state-changed', wrappedListener);
    },
  },
  controller: {
    isAvailable: true,
    sendCommand: (command, payload) => sendControllerCommand(command, payload),
    sendCommandSync: (command, payload) => sendControllerCommandSync(command, payload),
    probe: () => ipcRenderer.invoke('desktop-controller:probe'),
    getStatus: () => ipcRenderer.invoke('desktop-controller:get-status'),
    startAudioBridge: () => ipcRenderer.invoke('desktop-controller:start-audio-bridge'),
    stopAudioBridge: () => ipcRenderer.invoke('desktop-controller:stop-audio-bridge'),
    restartAudioBridge: () => ipcRenderer.invoke('desktop-controller:restart-audio-bridge'),
    getMlWorkerStatus: () => ipcRenderer.invoke('desktop-controller:get-ml-worker-status'),
    startMlWorker: () => ipcRenderer.invoke('desktop-controller:start-ml-worker'),
    stopMlWorker: () => ipcRenderer.invoke('desktop-controller:stop-ml-worker'),
    sendMlCommand: (command, payload) => ipcRenderer.invoke('desktop-controller:send-ml-command', { command, payload }),
    onStatusChange: (listener) => {
      const wrappedListener = (_event, payload) => listener(payload);
      ipcRenderer.on('desktop-controller:status-changed', wrappedListener);
      return () => ipcRenderer.removeListener('desktop-controller:status-changed', wrappedListener);
    },
  },
  flags: {
    forceAudioSetupScreen: process.env.EARLOOP_FORCE_AUDIO_SETUP_SCREEN === '1',
    startupVisualDebug: process.env.EARLOOP_STARTUP_VISUAL_DEBUG === '1',
    startupFixedTime: Number.isFinite(Number(process.env.EARLOOP_STARTUP_FIXED_TIME))
      ? Number(process.env.EARLOOP_STARTUP_FIXED_TIME)
      : null,
  },
  startup: {
    getCurrentStatus: () => ipcRenderer.invoke('app-startup:get-status'),
    getAppStartupStatus: () => ipcRenderer.invoke('app-startup:get-status'),
    onAppStartupStatus: (listener) => {
      const wrappedListener = (_event, payload) => listener(payload);
      ipcRenderer.on('app-startup:status', wrappedListener);
      return () => ipcRenderer.removeListener('app-startup:status', wrappedListener);
    },
    publishAppStartupStatus: (status) => ipcRenderer.invoke('app-startup:publish-status', status),
    retryAppStartup: () => ipcRenderer.invoke('app-startup:retry'),
    openStartupLogs: () => ipcRenderer.invoke('app-startup:open-logs'),
    exitApplication: () => ipcRenderer.invoke('app-startup:exit'),
  },
  platformTools: {
    getFlags: () => ipcRenderer.invoke('desktop:get-flags'),
    installVirtualCable: () => ipcRenderer.invoke('desktop:install-virtual-cable'),
    openSoundSettings: () => ipcRenderer.invoke('desktop:open-sound-settings'),
  },
  windowControls: {
    minimize: () => ipcRenderer.invoke('window:minimize'),
    toggleMaximize: () => ipcRenderer.invoke('window:maximize-toggle'),
    close: () => ipcRenderer.invoke('window:close'),
    getState: () => ipcRenderer.invoke('window:get-state'),
    onStateChange: (listener) => {
      const wrappedListener = (_event, payload) => listener(payload);
      ipcRenderer.on('window-state-changed', wrappedListener);
      return () => ipcRenderer.removeListener('window-state-changed', wrappedListener);
    },
    onVisibilityChange: (listener) => {
      const wrappedListener = (_event, state) => listener(state);
      ipcRenderer.on('window-visibility-changed', wrappedListener);
      return () => ipcRenderer.removeListener('window-visibility-changed', wrappedListener);
    },
    onInteractionChange: (listener) => {
      const wrappedListener = (_event, state) => listener(state);
      ipcRenderer.on('window-interaction-changed', wrappedListener);
      return () => ipcRenderer.removeListener('window-interaction-changed', wrappedListener);
    },
  },
});
