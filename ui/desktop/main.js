const { app, BrowserWindow, ipcMain, Menu, nativeImage, screen, shell, Tray } = require('electron');
const path = require('path');
const fs = require('fs');

const startedByAutostart = process.argv.includes('--autostart');
const ownsPrimaryInstance = app.requestSingleInstanceLock();
if (!ownsPrimaryInstance) {
  app.exit(0);
}

const { DesktopController } = require('./desktop-controller');
const { registerAppBridge } = require('./app-bridge');
const { earloopDisplayVersion } = require('./package.json');

let mainWindow = null;
const desktopController = new DesktopController({ app });
let currentStartupStatus = null;
let startupPromise = null;
let isRetryingStartup = false;
let startupSequence = 0;
let startupRunId = `${Date.now()}-${process.pid}`;
let tray = null;
let trayMenu = null;
let isQuitting = false;
let windowInteractionState = 'idle';
let windowInteractionTimer = null;
let windowBoundsSaveTimer = null;

const startupVisualDebug = process.env.EARLOOP_STARTUP_VISUAL_DEBUG === '1';
const WM_ENTERSIZEMOVE = 0x0231;
const WM_EXITSIZEMOVE = 0x0232;

function logStartupPoint(name, detail = {}) {
  desktopController.writeDesktopLog('desktop.startup.diagnostic', {
    name,
    timestampUtc: new Date().toISOString(),
    ...detail,
  });
}

const STARTUP_TITLES = {
  window_initializing: 'Запускаем EarLoop…',
  backend_initializing: 'Подготавливаем локальные компоненты…',
  ml_worker_starting: 'Запускаем модуль обработки…',
  ml_worker_waiting: 'Проверяем модуль обработки…',
  audio_worker_starting: 'Запускаем аудиодвижок…',
  audio_worker_waiting: 'Подключаемся к аудиодвижку…',
  audio_profile_syncing: 'Применяем активный аудиопрофиль…',
  interface_loading: 'Загружаем интерфейс…',
  interface_initializing: 'Подготавливаем интерфейс…',
  audio_environment_checking: 'Проверяем аудиоустройства…',
  audio_setup_required: 'Требуется настройка аудио',
  ready: 'EarLoop готов',
  error: 'Не удалось запустить EarLoop',
};

function getFrontendPath() {
  if (app.isPackaged) {
    return path.join(process.resourcesPath, 'ui-dist', 'index.html');
  }
  return path.join(__dirname, '..', 'dist', 'index.html');
}

function getFrontendDevUrl() {
  const value = process.env.EARLOOP_RENDERER_URL || process.env.VITE_DEV_SERVER_URL;
  return typeof value === 'string' && value.trim() ? value.trim() : null;
}

function getSplashPath() {
  return path.join(__dirname, 'splash.html');
}

function getAppIconPath() {
  return path.join(__dirname, 'assets', 'earloop-app-icon.png');
}

function getDesktopPreferencesPath() {
  return path.join(app.getPath('userData'), 'desktop-preferences.json');
}

function readDesktopPreferences() {
  try {
    const payload = JSON.parse(fs.readFileSync(getDesktopPreferencesPath(), 'utf8'));
    return payload && typeof payload === 'object' && !Array.isArray(payload) ? payload : {};
  } catch {
    return {};
  }
}

function writeDesktopPreferences(patch) {
  const preferencesPath = getDesktopPreferencesPath();
  const nextPreferences = { ...readDesktopPreferences(), ...patch };
  fs.mkdirSync(path.dirname(preferencesPath), { recursive: true });
  fs.writeFileSync(preferencesPath, `${JSON.stringify(nextPreferences, null, 2)}\n`, 'utf8');
  return nextPreferences;
}

function readCloseBehavior() {
  const payload = readDesktopPreferences();
  return payload.closeBehavior === 'tray' || payload.closeBehavior === 'quit'
    ? payload.closeBehavior
    : 'tray';
}

function writeCloseBehavior(closeBehavior) {
  if (closeBehavior !== 'tray' && closeBehavior !== 'quit') {
    throw new Error('Unsupported close behavior');
  }
  writeDesktopPreferences({ closeBehavior });
  return closeBehavior;
}

function readLaunchAtLogin() {
  const preferences = readDesktopPreferences();
  if (typeof preferences.launchAtLogin === 'boolean') return preferences.launchAtLogin;
  return preferences.uiSettings?.hasSeenAppOnboarding !== true;
}

function hasExplicitLaunchAtLoginPreference() {
  return typeof readDesktopPreferences().launchAtLogin === 'boolean';
}

function getAutostartRegistrationStatus() {
  const desired = readLaunchAtLogin();
  if (!app.isPackaged || process.platform !== 'win32') {
    return { desired, actual: false, currentRegistration: false, supported: false };
  }
  const settings = app.getLoginItemSettings({
    path: process.execPath,
    args: ['--autostart'],
  });
  return {
    desired,
    hasExplicitPreference: hasExplicitLaunchAtLoginPreference(),
    actual: Boolean(settings.openAtLogin),
    currentRegistration: Boolean(settings.openAtLogin),
    executableWillLaunchAtLogin: Boolean(settings.executableWillLaunchAtLogin),
    supported: true,
  };
}

function reconcileAutostartRegistration() {
  const before = getAutostartRegistrationStatus();
  if (!before.supported) return before;
  if (!before.hasExplicitPreference) return before;
  if (before.desired !== before.currentRegistration) {
    app.setLoginItemSettings({
      openAtLogin: before.desired,
      path: process.execPath,
      args: ['--autostart'],
    });
  }
  return getAutostartRegistrationStatus();
}

function writeLaunchAtLogin(launchAtLogin) {
  const desired = Boolean(launchAtLogin);
  writeDesktopPreferences({ launchAtLogin: desired });
  try {
    return reconcileAutostartRegistration();
  } catch (error) {
    desktopController.writeDesktopLog('desktop.autostart.reconcile_failed', {
      desired,
      executablePath: process.execPath,
      error: error instanceof Error ? error.message : String(error),
    });
    return {
      desired,
      actual: false,
      currentRegistration: false,
      supported: app.isPackaged && process.platform === 'win32',
      error: error instanceof Error ? error.message : String(error),
    };
  }
}

function intersects(left, top, width, height, area) {
  return left < area.x + area.width
    && left + width > area.x
    && top < area.y + area.height
    && top + height > area.y;
}

function resolveSavedWindowState() {
  const saved = readDesktopPreferences().windowState;
  if (!saved || typeof saved !== 'object') return null;
  const width = Math.max(1100, Number(saved.width) || 1200);
  const height = Math.max(720, Number(saved.height) || 800);
  const x = Number(saved.x);
  const y = Number(saved.y);
  const visible = Number.isFinite(x) && Number.isFinite(y) && screen.getAllDisplays().some((display) => (
    intersects(x, y, width, height, display.workArea)
  ));
  if (!visible) return { maximized: Boolean(saved.maximized) };
  return { x, y, width, height, maximized: Boolean(saved.maximized) };
}

function persistWindowState(win) {
  if (!win || win.isDestroyed() || win.isMinimized() || !win.earloopHasBeenShown) return;
  const bounds = win.isMaximized() ? win.getNormalBounds() : win.getBounds();
  writeDesktopPreferences({
    windowState: {
      ...bounds,
      maximized: win.isMaximized(),
    },
  });
}

function scheduleWindowStatePersistence(win) {
  if (windowBoundsSaveTimer) clearTimeout(windowBoundsSaveTimer);
  windowBoundsSaveTimer = setTimeout(() => {
    windowBoundsSaveTimer = null;
    persistWindowState(win);
  }, 250);
}

function showMainWindow() {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  mainWindow.setSkipTaskbar(false);
  if (mainWindow.isMinimized()) mainWindow.restore();
  mainWindow.show();
  mainWindow.earloopHasBeenShown = true;
  if (mainWindow.earloopRestoreMaximized) {
    mainWindow.maximize();
    mainWindow.earloopRestoreMaximized = false;
  }
  mainWindow.moveTop();
  mainWindow.focus();
}

async function requestEngineResult(command, payload = {}) {
  const response = await desktopController.sendEngineCommand(command, payload);
  if (!response?.ok) throw new Error(response?.error?.message || `Engine command ${command} failed`);
  return response.result;
}

async function readTrayState() {
  const [mainState, profiles, config, audioDevices, engineStatus] = await Promise.all([
    requestEngineResult('getMainState'),
    requestEngineResult('listProfiles'),
    requestEngineResult('getEngineConfig'),
    requestEngineResult('listAudioDevices'),
    requestEngineResult('getEngineStatus'),
  ]);
  return { mainState, profiles, config, audioDevices, engineStatus };
}

function publishTrayState(state) {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  mainWindow.webContents.send('tray:state-changed', state);
}

async function refreshTrayState() {
  const state = await readTrayState();
  publishTrayState(state);
  trayMenu = buildTrayMenu(state);
  return state;
}

async function runTrayAction(action) {
  try {
    await action();
    await refreshTrayState();
  } catch (error) {
    desktopController.writeDesktopLog('desktop.tray.action_failed', {
      error: error instanceof Error ? error.message : String(error),
    });
  }
}

function chooseCompatibleSampleRate(currentRate, inputDevice, outputDevice) {
  const inputRates = inputDevice?.compatibleSampleRates ?? [];
  const outputRates = outputDevice?.compatibleSampleRates ?? [];
  const candidates = inputRates.length > 0 && outputRates.length > 0
    ? inputRates.filter((rate) => outputRates.includes(rate))
    : inputRates.length > 0 ? inputRates : outputRates;
  if (candidates.includes(currentRate)) return currentRate;
  return candidates[0] ?? inputDevice?.defaultSampleRate ?? outputDevice?.defaultSampleRate ?? currentRate;
}

function isWasapiDevice(device) {
  return String(device?.hostapi ?? '').includes('WASAPI');
}

function isVirtualCableDevice(device) {
  const label = String(device?.label ?? '').toLowerCase();
  return label.includes('vb-audio') || label.includes('cable ');
}

function resolveTrayCaptureDevices(audioDevices) {
  const inputs = audioDevices.inputs.filter(isWasapiDevice).map((device) => ({
    ...device,
    sourceType: 'input',
    displayLabel: isVirtualCableDevice(device)
      ? 'CABLE Output (VB-Audio Virtual Cable) · Виртуальный вход'
      : device.label,
  }));
  const inputIds = new Set(inputs.map((device) => device.deviceId));
  const loopbacks = audioDevices.outputs
    .filter((device) => isWasapiDevice(device) && !inputIds.has(device.deviceId))
    .map((device) => ({
      ...device,
      sourceType: 'render_loopback',
      displayLabel: `${device.label} · Loopback`,
    }));
  return [...inputs, ...loopbacks];
}

function resolveTrayOutputDevices(audioDevices, captureDeviceId) {
  const outputs = audioDevices.outputs.filter(isWasapiDevice);
  const selectedInput = audioDevices.inputs.find((device) => (
    device.deviceId === captureDeviceId && isWasapiDevice(device)
  ));
  if (!selectedInput?.compatibleDeviceIds?.length) return outputs;
  const compatible = outputs.filter((device) => selectedInput.compatibleDeviceIds.includes(device.deviceId));
  return compatible.length > 0 ? compatible : outputs;
}

async function selectTrayInput(deviceId) {
  const state = await readTrayState();
  const captureDevice = resolveTrayCaptureDevices(state.audioDevices).find((device) => device.deviceId === deviceId);
  if (!captureDevice) return;
  const inputDevice = captureDevice.sourceType === 'input' ? captureDevice : null;
  const outputs = state.audioDevices.outputs.filter(isWasapiDevice);
  const compatibleOutputs = inputDevice?.compatibleDeviceIds?.length
    ? outputs.filter((device) => inputDevice.compatibleDeviceIds.includes(device.deviceId))
    : outputs;
  const outputDevice = compatibleOutputs.find((device) => device.deviceId === state.config.audio.outputDeviceId)
    ?? compatibleOutputs.find((device) => device.isDefault)
    ?? compatibleOutputs[0]
    ?? outputs[0];
  await requestEngineResult('updateEngineConfig', {
    config: {
      audio: {
        ...state.config.audio,
        captureSourceType: captureDevice.sourceType,
        captureDeviceId: deviceId,
        inputDeviceId: deviceId,
        outputDeviceId: outputDevice?.deviceId ?? state.config.audio.outputDeviceId,
        sampleRate: chooseCompatibleSampleRate(state.config.audio.sampleRate, inputDevice, outputDevice),
      },
    },
  });
}

async function selectTrayOutput(deviceId) {
  const state = await readTrayState();
  const outputDevice = state.audioDevices.outputs.find((device) => device.deviceId === deviceId);
  if (!outputDevice) return;
  const inputDevice = state.audioDevices.inputs.find((device) => (
    device.deviceId === (state.config.audio.captureDeviceId ?? state.config.audio.inputDeviceId)
  ));
  await requestEngineResult('updateEngineConfig', {
    config: {
      audio: {
        ...state.config.audio,
        outputDeviceId: deviceId,
        sampleRate: chooseCompatibleSampleRate(state.config.audio.sampleRate, inputDevice, outputDevice),
      },
    },
  });
}

function buildTrayMenu(state) {
  const activeProfileId = state.mainState.activeProfileId ?? state.config.defaults?.activeProfileId ?? null;
  const activeInputId = state.config.audio.captureDeviceId ?? state.config.audio.inputDeviceId ?? null;
  const activeOutputId = state.config.audio.outputDeviceId ?? null;
  const processingEnabled = Boolean(state.mainState.processingEnabled);
  const captureDevices = resolveTrayCaptureDevices(state.audioDevices);
  const outputDevices = resolveTrayOutputDevices(state.audioDevices, activeInputId);
  return Menu.buildFromTemplate([
    { label: 'Открыть', click: showMainWindow },
    { type: 'separator' },
    {
      label: processingEnabled ? 'Обработка включена' : 'Обработка выключена',
      type: 'checkbox',
      checked: processingEnabled,
      click: () => void runTrayAction(() => requestEngineResult('setProcessingEnabled', { enabled: !processingEnabled })),
    },
    {
      label: 'Профили',
      submenu: state.profiles.length > 0
        ? state.profiles.map((profile) => ({
            label: profile.name,
            type: 'radio',
            checked: profile.id === activeProfileId,
            click: () => void runTrayAction(() => requestEngineResult('setActiveProfile', { profileId: profile.id })),
          }))
        : [{ label: 'Нет доступных профилей', enabled: false }],
    },
    {
      label: 'Устройство ввода',
      submenu: captureDevices.length > 0
        ? captureDevices.map((device) => ({
            label: device.displayLabel,
            type: 'radio',
            checked: device.deviceId === activeInputId,
            click: () => void runTrayAction(() => selectTrayInput(device.deviceId)),
          }))
        : [{ label: 'Нет доступных устройств', enabled: false }],
    },
    {
      label: 'Устройство вывода',
      submenu: outputDevices.length > 0
        ? outputDevices.map((device) => ({
            label: device.label,
            type: 'radio',
            checked: device.deviceId === activeOutputId,
            click: () => void runTrayAction(() => selectTrayOutput(device.deviceId)),
          }))
        : [{ label: 'Нет доступных устройств', enabled: false }],
    },
    { type: 'separator' },
    { label: 'Выход', click: () => void quitApplication() },
  ]);
}

async function openTrayMenu() {
  if (!tray || tray.isDestroyed()) return;
  try {
    await refreshTrayState();
  } catch (error) {
    desktopController.writeDesktopLog('desktop.tray.refresh_failed', {
      error: error instanceof Error ? error.message : String(error),
    });
  }
  if (trayMenu) tray.popUpContextMenu(trayMenu);
}

function ensureTray() {
  if (tray && !tray.isDestroyed()) return tray;
  const icon = nativeImage.createFromPath(getAppIconPath()).resize({ width: 20, height: 20, quality: 'best' });
  tray = new Tray(icon);
  tray.setToolTip('EarLoop');
  trayMenu = Menu.buildFromTemplate([
    { label: 'Открыть', click: showMainWindow },
    { type: 'separator' },
    { label: 'Обработка выключена', type: 'checkbox', checked: false, enabled: false },
    { label: 'Профили', submenu: [{ label: 'Загрузка…', enabled: false }] },
    { label: 'Устройство ввода', submenu: [{ label: 'Загрузка…', enabled: false }] },
    { label: 'Устройство вывода', submenu: [{ label: 'Загрузка…', enabled: false }] },
    { type: 'separator' },
    { label: 'Выход', click: () => void quitApplication() },
  ]);
  tray.on('right-click', () => void openTrayMenu());
  tray.on('click', showMainWindow);
  tray.on('double-click', showMainWindow);
  return tray;
}

function hideWindowToTray(win) {
  ensureTray();
  win.webContents.setBackgroundThrottling(true);
  win.setSkipTaskbar(true);
  win.hide();
  desktopController.writeDesktopLog('desktop.window.hidden_to_tray', {
    rendererThrottling: true,
  });
}

async function quitApplication() {
  if (isQuitting) return;
  isQuitting = true;
  await desktopController.shutdown();
  app.quit();
}

async function handleWindowClose(event, win) {
  if (isQuitting) return;
  event.preventDefault();
  if (readCloseBehavior() === 'tray') {
    hideWindowToTray(win);
    return;
  }
  await quitApplication();
}

function getDriversDir() {
  if (app.isPackaged) {
    return path.join(process.resourcesPath, 'drivers');
  }
  return path.join(__dirname, '..', '..', 'dist', 'driver');
}

function getVirtualCableInstallerPath() {
  const executableName = process.arch === 'ia32' ? 'VBCABLE_Setup.exe' : 'VBCABLE_Setup_x64.exe';
  return path.join(getDriversDir(), executableName);
}

function normalizeStartupStatus(status) {
  const phase = typeof status?.phase === 'string' ? status.phase : 'window_initializing';
  return {
    phase,
    title: typeof status?.title === 'string' && status.title.trim() ? status.title : (STARTUP_TITLES[phase] ?? STARTUP_TITLES.window_initializing),
    detail: typeof status?.detail === 'string' ? status.detail : undefined,
    recoverable: Boolean(status?.recoverable),
    errorCode: typeof status?.errorCode === 'string' ? status.errorCode : undefined,
    technicalDetails: typeof status?.technicalDetails === 'string' ? status.technicalDetails : undefined,
    failedPhase: typeof status?.failedPhase === 'string' ? status.failedPhase : undefined,
    timeoutMs: typeof status?.timeoutMs === 'number' ? status.timeoutMs : undefined,
    workerName: typeof status?.workerName === 'string' ? status.workerName : undefined,
    logsDir: typeof status?.logsDir === 'string' ? status.logsDir : desktopController.resolveRuntimePaths().logsDir,
  };
}

function sendStartupStatus(status) {
  currentStartupStatus = {
    ...normalizeStartupStatus(status),
    runId: startupRunId,
    sequence: ++startupSequence,
    timestampUtc: new Date().toISOString(),
  };
  desktopController.writeDesktopLog('desktop.startup.status', currentStartupStatus);
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send('app-startup:status', currentStartupStatus);
  }
}

function broadcastWindowState(win) {
  win.webContents.send('window-state-changed', {
    isMaximized: win.isMaximized(),
  });
}

function resolveWindowVisibility(win) {
  if (win.isMinimized()) return 'minimized';
  if (!win.isVisible()) return 'hidden';
  return 'visible';
}

function broadcastWindowVisibility(win) {
  if (win.isDestroyed()) return;
  const state = resolveWindowVisibility(win);
  desktopController.writeDesktopLog('desktop.window.visibility', { state });
  win.webContents.send('window-visibility-changed', state);
}

function setWindowInteraction(win, state) {
  if (win.isDestroyed()) return;
  if (windowInteractionTimer) {
    clearTimeout(windowInteractionTimer);
    windowInteractionTimer = null;
  }
  if (windowInteractionState !== state) {
    windowInteractionState = state;
    win.webContents.send('window-interaction-changed', state);
  }
}

function pulseWindowInteraction(win, state) {
  setWindowInteraction(win, state);
  windowInteractionTimer = setTimeout(() => {
    windowInteractionTimer = null;
    if (win.isDestroyed()) return;
    windowInteractionState = 'idle';
    win.webContents.send('window-interaction-changed', 'idle');
  }, 180);
}

function createWindow() {
  logStartupPoint('desktop_window_created');
  sendStartupStatus({
    phase: 'window_initializing',
    title: STARTUP_TITLES.window_initializing,
    detail: 'Первый запуск может занять немного больше времени.',
  });
  const savedWindowState = resolveSavedWindowState();
  const win = new BrowserWindow({
    width: savedWindowState?.width ?? 1200,
    height: savedWindowState?.height ?? 800,
    ...(Number.isFinite(savedWindowState?.x) ? { x: savedWindowState.x } : {}),
    ...(Number.isFinite(savedWindowState?.y) ? { y: savedWindowState.y } : {}),
    minWidth: 1100,
    minHeight: 720,
    frame: false,
    autoHideMenuBar: true,
    backgroundColor: '#05060a',
    icon: getAppIconPath(),
    show: !startedByAutostart,
    webPreferences: {
      contextIsolation: true,
      preload: path.join(__dirname, 'preload.js'),
    }
  });
  win.earloopHasBeenShown = !startedByAutostart;
  win.earloopRestoreMaximized = Boolean(savedWindowState?.maximized && startedByAutostart);

  win.on('maximize', () => { broadcastWindowState(win); scheduleWindowStatePersistence(win); });
  win.on('unmaximize', () => { broadcastWindowState(win); scheduleWindowStatePersistence(win); });
  win.on('enter-full-screen', () => broadcastWindowState(win));
  win.on('leave-full-screen', () => broadcastWindowState(win));
  win.on('minimize', () => broadcastWindowVisibility(win));
  win.on('restore', () => broadcastWindowVisibility(win));
  win.on('hide', () => broadcastWindowVisibility(win));
  win.on('show', () => broadcastWindowVisibility(win));
  win.on('will-move', () => setWindowInteraction(win, 'moving'));
  win.on('move', () => { pulseWindowInteraction(win, 'moving'); scheduleWindowStatePersistence(win); });
  win.on('will-resize', () => setWindowInteraction(win, 'resizing'));
  win.on('resize', () => { pulseWindowInteraction(win, 'resizing'); scheduleWindowStatePersistence(win); });
  if (process.platform === 'win32') {
    win.hookWindowMessage(WM_ENTERSIZEMOVE, () => setWindowInteraction(win, 'moving'));
    win.hookWindowMessage(WM_EXITSIZEMOVE, () => setWindowInteraction(win, 'idle'));
  }
  win.on('close', (event) => {
    void handleWindowClose(event, win);
  });

  console.log('Loading splash:', getSplashPath());
  win.loadFile(getSplashPath());
  win.webContents.once('did-finish-load', () => {
    logStartupPoint('splash_loaded');
    if (currentStartupStatus) {
      win.webContents.send('app-startup:status', currentStartupStatus);
    }
  });
  if (savedWindowState?.maximized && !startedByAutostart) win.maximize();
  return win;
}

async function loadMainUi(win) {
  const frontendPath = getFrontendPath();
  const frontendDevUrl = getFrontendDevUrl();
  console.log('Loading UI:', frontendDevUrl ?? frontendPath);
  sendStartupStatus({
    phase: 'interface_loading',
    title: STARTUP_TITLES.interface_loading,
  });
  logStartupPoint('before_frontend_load', {
    mode: frontendDevUrl ? 'vite-dev' : (app.isPackaged ? 'packaged' : 'production-file'),
    target: frontendDevUrl ?? frontendPath,
  });
  if (frontendDevUrl) {
    await win.loadURL(frontendDevUrl);
    win.webContents.openDevTools({ mode: 'detach' });
  } else {
    await win.loadFile(frontendPath);
  }
  logStartupPoint('frontend_load_resolved');
  sendStartupStatus({
    phase: 'interface_initializing',
    title: STARTUP_TITLES.interface_initializing,
  });
  broadcastWindowState(win);
  broadcastWindowVisibility(win);
}

function buildStartupErrorStatus(error, fallbackPhase = 'backend_initializing') {
  const message = error instanceof Error ? error.message : String(error);
  const lower = message.toLowerCase();
  let detail = 'Проверьте логи и повторите запуск.';
  let errorCode = 'STARTUP_FAILED';
  let workerName;
  if (lower.includes('ml_domain_worker') || lower.includes('domain_worker')) {
    detail = lower.includes('timed out') ? 'Модуль обработки не ответил вовремя.' : 'Не удалось запустить модуль обработки.';
    errorCode = lower.includes('timed out') ? 'ML_WORKER_TIMEOUT' : 'ML_WORKER_FAILED';
    workerName = 'ml_domain_worker';
  } else if (lower.includes('audio_bridge_worker') || lower.includes('audio bridge')) {
    detail = lower.includes('timed out') ? 'Аудиодвижок не ответил вовремя.' : 'Не удалось запустить аудиодвижок.';
    errorCode = lower.includes('timed out') ? 'AUDIO_WORKER_TIMEOUT' : 'AUDIO_WORKER_FAILED';
    workerName = 'audio_bridge_worker';
  } else if (fallbackPhase === 'interface_loading') {
    detail = 'Не удалось загрузить интерфейс.';
    errorCode = 'INTERFACE_LOAD_FAILED';
  }
  const timeoutMatch = message.match(/after\s+(\d+)ms/i);
  return {
    phase: 'error',
    failedPhase: currentStartupStatus?.phase ?? fallbackPhase,
    title: STARTUP_TITLES.error,
    detail,
    recoverable: true,
    errorCode,
    technicalDetails: message,
    timeoutMs: timeoutMatch ? Number(timeoutMatch[1]) : undefined,
    workerName,
  };
}

async function runStartupFlow() {
  if (startupPromise) {
    return startupPromise;
  }

  startupPromise = (async () => {
    try {
      logStartupPoint('backend_initialization_started');
      sendStartupStatus({
        phase: 'backend_initializing',
        title: STARTUP_TITLES.backend_initializing,
        detail: 'Первый запуск может занять немного больше времени.',
      });
      await desktopController.initialize();
      logStartupPoint('backend_ready');
      if (mainWindow && !mainWindow.isDestroyed()) {
        desktopController.writeDesktopLog('desktop.ui.load_allowed', {
          backendReady: desktopController.getStatus().audioBridge.ready,
        });
        await loadMainUi(mainWindow);
      }
    } catch (error) {
      const errorStatus = buildStartupErrorStatus(error, currentStartupStatus?.phase ?? 'backend_initializing');
      desktopController.writeDesktopLog('desktop.startup.failed', {
        error: errorStatus.technicalDetails,
        failedPhase: errorStatus.failedPhase,
        errorCode: errorStatus.errorCode,
      });
      sendStartupStatus(errorStatus);
    } finally {
      startupPromise = null;
      isRetryingStartup = false;
    }
  })();

  return startupPromise;
}

app.whenReady().then(async () => {
  desktopController.writeDesktopLog('desktop.app.ready', {
    runtimePaths: desktopController.resolveRuntimePaths(),
    isPackaged: app.isPackaged,
  });
  Menu.setApplicationMenu(null);
  let autostartStatus;
  try {
    autostartStatus = reconcileAutostartRegistration();
  } catch (error) {
    autostartStatus = {
      desired: readLaunchAtLogin(),
      supported: app.isPackaged && process.platform === 'win32',
      error: error instanceof Error ? error.message : String(error),
    };
  }
  desktopController.writeDesktopLog('desktop.autostart.reconciled', {
    ...autostartStatus,
    executablePath: process.execPath,
  });
  mainWindow = createWindow();
  ensureTray();
  const unsubscribeControllerStatus = desktopController.subscribeStatus((status) => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.webContents.send('desktop-controller:status-changed', status);
    }
  });
  const unsubscribeStartupStatus = desktopController.subscribeStartupStatus((status) => {
    sendStartupStatus(status);
  });
  if (startupVisualDebug) {
    logStartupPoint('visual_debug_backend_skipped');
    void loadMainUi(mainWindow);
  } else {
    void runStartupFlow();
  }
  mainWindow?.on('closed', () => {
    unsubscribeControllerStatus();
    unsubscribeStartupStatus();
  });
});

app.on('activate', showMainWindow);
app.on('second-instance', (_event, commandLine) => {
  if (commandLine.includes('--autostart')) return;
  showMainWindow();
});
app.on('before-quit', () => {
  isQuitting = true;
});
app.on('will-quit', () => {
  if (windowBoundsSaveTimer) clearTimeout(windowBoundsSaveTimer);
  persistWindowState(mainWindow);
  if (tray && !tray.isDestroyed()) tray.destroy();
  tray = null;
  void desktopController.shutdown();
});

ipcMain.handle('window:minimize', () => {
  const win = BrowserWindow.getFocusedWindow() || mainWindow;
  win?.minimize();
});

ipcMain.handle('window:maximize-toggle', () => {
  const win = BrowserWindow.getFocusedWindow() || mainWindow;
  if (!win) return { isMaximized: false };
  if (win.isMaximized()) {
    win.unmaximize();
  } else {
    win.maximize();
  }
  return { isMaximized: win.isMaximized() };
});

ipcMain.handle('window:close', () => {
  const win = BrowserWindow.getFocusedWindow() || mainWindow;
  win?.close();
});

ipcMain.handle('window:get-state', () => {
  const win = BrowserWindow.getFocusedWindow() || mainWindow;
  return {
    isMaximized: win?.isMaximized() ?? false,
    visibility: win ? resolveWindowVisibility(win) : 'hidden',
    interaction: windowInteractionState,
  };
});

ipcMain.handle('desktop:get-flags', () => ({
  forceAudioSetupScreen: process.env.EARLOOP_FORCE_AUDIO_SETUP_SCREEN === '1',
  startupVisualDebug,
  startupFixedTime: Number.isFinite(Number(process.env.EARLOOP_STARTUP_FIXED_TIME))
    ? Number(process.env.EARLOOP_STARTUP_FIXED_TIME)
    : null,
}));

registerAppBridge({
  ipcMain,
  app,
  shell,
  displayVersion: earloopDisplayVersion,
  writeLog: (eventName, detail) => desktopController.writeDesktopLog(eventName, detail),
});

ipcMain.handle('app-startup:get-status', () => currentStartupStatus);
ipcMain.handle('app-startup:publish-status', (_event, status) => {
  sendStartupStatus(status);
  return currentStartupStatus;
});

ipcMain.handle('app-startup:retry', async () => {
  if (isRetryingStartup || startupPromise) {
    return { ok: false, error: 'Startup retry is already running' };
  }
  isRetryingStartup = true;
  startupRunId = `${Date.now()}-${process.pid}`;
  startupSequence = 0;
  sendStartupStatus({
    phase: 'backend_initializing',
    title: STARTUP_TITLES.backend_initializing,
    detail: 'Повторяем запуск локальных компонентов…',
  });
  await desktopController.shutdown();
  void runStartupFlow();
  return { ok: true };
});

ipcMain.handle('app-startup:open-logs', async () => {
  const logsDir = desktopController.resolveRuntimePaths().logsDir;
  await shell.openPath(logsDir);
  return { ok: true, logsDir };
});

ipcMain.handle('app-startup:exit', () => {
  void quitApplication();
});

ipcMain.on('desktop-controller:get-client-config-sync', (event) => {
  event.returnValue = desktopController.getClientConfig();
});

ipcMain.on('desktop-preferences:get-ui-settings-sync', (event) => {
  event.returnValue = readDesktopPreferences().uiSettings ?? null;
});

ipcMain.on('desktop-preferences:set-ui-settings-sync', (event, settings) => {
  const uiSettings = settings && typeof settings === 'object' && !Array.isArray(settings) ? settings : null;
  if (uiSettings) writeDesktopPreferences({ uiSettings });
  event.returnValue = Boolean(uiSettings);
});

ipcMain.on('desktop-preferences:get-close-behavior-sync', (event) => {
  event.returnValue = readCloseBehavior();
});

ipcMain.on('desktop-preferences:set-close-behavior-sync', (event, closeBehavior) => {
  try {
    event.returnValue = writeCloseBehavior(closeBehavior);
  } catch {
    event.returnValue = readCloseBehavior();
  }
});

ipcMain.on('desktop-preferences:get-launch-at-login-sync', (event) => {
  event.returnValue = getAutostartRegistrationStatus();
});

ipcMain.handle('desktop-preferences:set-launch-at-login', (_event, launchAtLogin) => (
  writeLaunchAtLogin(launchAtLogin)
));

ipcMain.handle('desktop-controller:send-command', async (_event, message) => {
  const command = typeof message?.command === 'string' ? message.command : '';
  const payload = message?.payload && typeof message.payload === 'object' ? message.payload : {};
  if (!command) return { ok: false, error: 'command is required' };
  try {
    const response = await desktopController.sendEngineCommand(command, payload);
    return {
      ok: Boolean(response.ok),
      data: response.result,
      error: response.ok ? undefined : (response.error?.message || 'Engine command failed'),
    };
  } catch (error) {
    return { ok: false, error: error instanceof Error ? error.message : String(error) };
  }
});

ipcMain.handle('desktop-controller:get-status', () => desktopController.getStatus());
ipcMain.handle('desktop-controller:probe', () => desktopController.probe());
ipcMain.handle('desktop-controller:start-audio-bridge', async () => {
  desktopController.startAudioBridge();
  await desktopController.ensureAudioBridgeReady();
  return desktopController.getStatus();
});
ipcMain.handle('desktop-controller:stop-audio-bridge', async () => {
  await desktopController.stopAudioBridge();
  return desktopController.getStatus();
});
ipcMain.handle('desktop-controller:restart-audio-bridge', () => desktopController.restartAudioBridge());
ipcMain.handle('desktop-controller:get-ml-worker-status', () => desktopController.getMlWorkerStatus());
ipcMain.handle('desktop-controller:start-ml-worker', () => desktopController.startMlWorker());
ipcMain.handle('desktop-controller:stop-ml-worker', () => desktopController.stopMlWorker());
ipcMain.handle('desktop-controller:send-ml-command', (_event, payload) => {
  const command = typeof payload?.command === 'string' ? payload.command : '';
  const data = payload?.payload && typeof payload.payload === 'object' ? payload.payload : {};
  return desktopController.sendMlCommand(command, data);
});

ipcMain.handle('desktop:install-virtual-cable', async () => {
  if (process.platform !== 'win32') {
    desktopController.writeDesktopLog('desktop.install_virtual_cable.unsupported', {
      platform: process.platform,
    });
    return {
      ok: false,
      error: 'Virtual cable installer is only supported on Windows',
    };
  }

  const installerPath = getVirtualCableInstallerPath();
  if (!fs.existsSync(installerPath)) {
    desktopController.writeDesktopLog('desktop.install_virtual_cable.missing', {
      installerPath,
    });
    return {
      ok: false,
      error: `VB-Cable installer not found: ${installerPath}`,
    };
  }

  try {
    // VB-Cable declares an administrator requirement in its manifest. Calling
    // CreateProcess via child_process.spawn() turns Windows error 740
    // (elevation required) into EACCES instead of displaying the UAC prompt.
    // Electron's shell path uses ShellExecute, which handles that prompt.
    const launchError = await shell.openPath(installerPath);
    if (launchError) throw new Error(launchError);
    desktopController.writeDesktopLog('desktop.install_virtual_cable.started', {
      installerPath,
    });
    return {
      ok: true,
      installerPath,
      launchTarget: 'shell',
    };
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    desktopController.writeDesktopLog('desktop.install_virtual_cable.failed', {
      installerPath,
      error: message,
    });
    return {
      ok: false,
      error: message,
    };
  }
});

ipcMain.handle('desktop:open-sound-settings', async () => {
  if (process.platform !== 'win32') {
    desktopController.writeDesktopLog('desktop.open_sound_settings.unsupported', {
      platform: process.platform,
    });
    return {
      ok: false,
      error: 'Sound settings shortcut is only supported on Windows',
    };
  }

  try {
    await shell.openExternal('ms-settings:sound');
    desktopController.writeDesktopLog('desktop.open_sound_settings.started', {});
    return { ok: true };
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    desktopController.writeDesktopLog('desktop.open_sound_settings.failed', {
      error: message,
    });
    return {
      ok: false,
      error: message,
    };
  }
});

app.on('window-all-closed', () => {
  mainWindow = null;
  if (isQuitting) return;
  ensureTray();
});
