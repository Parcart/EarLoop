const http = require('http');
const path = require('path');
const fs = require('fs');

const { WorkerProcessClient } = require('./worker-process-client');

const ML_WORKER_READY_TIMEOUT_MS = 60000;
const AUDIO_WORKER_READY_TIMEOUT_MS = 120000;
const AUDIO_PROFILE_SYNC_TIMEOUT_MS = 120000;
const NORMAL_BACKEND_COMMAND_TIMEOUT_MS = 6000;
const DESKTOP_LOG_MAX_BYTES = 10 * 1024 * 1024;
const AUDIO_RECOVERY_INTERVAL_MS = 3000;

function normalizeAudioDeviceName(value) {
  return String(value ?? '').trim().replace(/\s+/g, ' ').toLocaleLowerCase('ru-RU');
}

function resolveSavedDevice(savedDevice, devices) {
  if (!savedDevice) return { state: 'unavailable', device: null };
  const candidates = devices.filter((device) => device.kind === savedDevice.direction);
  const endpointKey = normalizeAudioDeviceName(savedDevice.endpointId);
  if (endpointKey) {
    const endpointMatches = candidates.filter((device) => [
      device.endpointId,
      device.loopbackEndpointId,
      device.deviceId,
    ].some((identity) => normalizeAudioDeviceName(identity) === endpointKey));
    if (endpointMatches.length === 1) return { state: 'resolved', device: endpointMatches[0] };
    if (endpointMatches.length > 1) return { state: 'ambiguous', device: null };
  }
  const nameKey = normalizeAudioDeviceName(savedDevice.name);
  const hostapiKey = normalizeAudioDeviceName(savedDevice.hostapi);
  const nameMatches = candidates.filter((device) => (
    nameKey
    && normalizeAudioDeviceName(device.label) === nameKey
    && (!hostapiKey || normalizeAudioDeviceName(device.hostapi) === hostapiKey)
  ));
  if (nameMatches.length === 1) return { state: 'resolved', device: nameMatches[0] };
  if (nameMatches.length > 1) return { state: 'ambiguous', device: null };
  return { state: 'unavailable', device: null };
}

function resolveSavedAudioConfig(config, catalog) {
  const audio = config.audio ?? {};
  const captureDirection = audio.captureSourceType === 'input' ? 'input' : 'output';
  const captureId = audio.captureDeviceId ?? audio.inputDeviceId ?? '';
  const captureName = audio.captureDeviceName || (!/^\d+$/.test(captureId) ? captureId : '');
  const outputId = audio.outputDeviceId ?? '';
  const outputName = audio.outputDeviceName || (!/^\d+$/.test(outputId) ? outputId : '');
  const capture = resolveSavedDevice(captureName ? {
    endpointId: captureId,
    name: captureName,
    direction: captureDirection,
    hostapi: audio.captureDeviceHostapi ?? null,
  } : null, captureDirection === 'input' ? catalog.inputs : catalog.outputs);
  const output = resolveSavedDevice(outputName ? {
    endpointId: outputId,
    name: outputName,
    direction: 'output',
    hostapi: audio.outputDeviceHostapi ?? null,
  } : null, catalog.outputs);
  const states = [capture.state, output.state];
  const state = states.includes('ambiguous') ? 'ambiguous' : states.includes('unavailable') ? 'unavailable' : 'resolved';
  if (state !== 'resolved') {
    const repairedAudio = { ...audio };
    if (/^\d+$/.test(captureId)) {
      repairedAudio.captureDeviceId = '';
      repairedAudio.inputDeviceId = '';
    }
    if (/^\d+$/.test(outputId)) {
      repairedAudio.outputDeviceId = '';
    }
    return {
      state,
      config: null,
      repairConfig: JSON.stringify(repairedAudio) === JSON.stringify(audio)
        ? null
        : { ...config, audio: repairedAudio },
      message: state === 'ambiguous'
        ? 'Найдено несколько устройств с таким именем. Выберите нужное устройство.'
        : 'Ранее выбранное устройство сейчас недоступно.',
    };
  }
  const captureDeviceId = captureDirection === 'output'
    ? (capture.device.loopbackEndpointId ?? capture.device.endpointId ?? capture.device.deviceId)
    : capture.device.deviceId;
  return {
    state: 'resolved',
    message: null,
    repairConfig: null,
    config: {
      ...config,
      audio: {
        ...audio,
        captureDeviceId,
        inputDeviceId: captureDeviceId,
        captureDeviceName: capture.device.label,
        captureDeviceHostapi: capture.device.hostapi ?? null,
        outputDeviceId: output.device.deviceId,
        outputDeviceName: output.device.label,
        outputDeviceHostapi: output.device.hostapi ?? null,
      },
    },
  };
}

class DesktopController {
  constructor({ app }) {
    this.app = app;
    this.bridgeServer = null;
    this.bridgeBaseUrl = null;
    this.runtimePaths = null;
    this.statusListeners = new Set();
    this.startupStatusListeners = new Set();
    this.status = {
      audioBridge: {
        state: 'stopped',
        transport: 'idle',
        ready: false,
        pid: null,
        commandInFlightCount: 0,
        lastError: null,
      },
      audioBridgeWorker: {
        state: 'stopped',
        ready: false,
        pid: null,
        lastError: null,
        lastStartedAt: null,
        lastStoppedAt: null,
        lastExitCode: null,
        commandInFlightCount: 0,
      },
      domainRuntime: {
        availability: 'unknown',
        implementation: 'python',
        lastError: null,
      },
      mlWorker: {
        state: 'stopped',
        availability: 'unknown',
        ready: false,
        pid: null,
        managedBy: 'desktopController',
        lastError: null,
        lastStartedAt: null,
        lastStoppedAt: null,
        lastExitCode: null,
        commandInFlightCount: 0,
      },
      runtime: {
        isPackaged: this.app.isPackaged,
        audioBridgeWorkerPath: null,
        mlWorkerPath: null,
        runtimePaths: null,
      },
      audioRecovery: {
        state: 'idle',
        attempt: 0,
        lastError: null,
        lastRecoveredAt: null,
        resolutionState: null,
      },
    };

    this.audioBridgeReady = false;
    this.audioBridgeReadinessPromise = null;
    this.audioRuntimeProfileSynced = false;
    this.audioRuntimeProfileSyncPromise = null;
    this.mlWorkerReady = false;
    this.mlWorkerReadinessPromise = null;
    this.profileUpdateRevisions = new Map();
    this.sessionPreviewRevisions = new Map();
    this.sessionPreviewPreparations = new Map();
    this.audioRecoveryTimer = null;
    this.audioRecoveryInFlight = false;
    this.audioRecoveryAttempt = 0;
    this.audioRecoverySuspended = false;

    this.audioBridgeProcess = new WorkerProcessClient({
      name: 'audio_bridge_worker',
      healthCommand: 'get_audio_bridge_health',
      shutdownCommand: 'shutdown_audio_bridge',
      resolveCommand: () => this.resolveAudioBridgeWorkerCommand(),
      resolveEnv: () => this.buildAudioBridgeEnv(),
      resolveCwd: () => this.app.isPackaged ? this.resolveRuntimePaths().runtimeRoot : this.getProjectRoot(),
      writeLog: (event, payload) => this.writeDesktopLog(event, payload),
      onStatusChange: (workerStatus) => {
        this.audioBridgeReady = Boolean(workerStatus.ready);
        if (!workerStatus.ready) {
          this.audioRuntimeProfileSynced = false;
          this.audioRuntimeProfileSyncPromise = null;
        }
        this._setStatus((status) => {
          status.audioBridgeWorker = {
            ...status.audioBridgeWorker,
            ...workerStatus,
          };
        });
        this._refreshAggregateStatus();
      },
    });
    this.mlWorkerProcess = new WorkerProcessClient({
      name: 'ml_domain_worker',
      healthCommand: 'get_domain_worker_health',
      shutdownCommand: 'shutdown_domain_worker',
      resolveCommand: () => this.resolveMlWorkerCommand(),
      resolveEnv: () => this.buildMlWorkerEnv(),
      resolveCwd: () => this.app.isPackaged ? this.resolveRuntimePaths().runtimeRoot : this.getProjectRoot(),
      writeLog: (event, payload) => this.writeDesktopLog(event, payload),
      onStatusChange: (workerStatus) => {
        this._setStatus((status) => {
          status.mlWorker = {
            ...status.mlWorker,
            ...workerStatus,
            managedBy: 'desktopController',
            availability: workerStatus.ready ? 'available' : (workerStatus.state === 'stopped' ? 'unknown' : 'degraded'),
          };
        });
        this._refreshAggregateStatus();
      },
    });
  }

  ensureDir(dirPath) {
    fs.mkdirSync(dirPath, { recursive: true });
  }

  resolveRuntimePaths() {
    if (this.runtimePaths) {
      return this.runtimePaths;
    }

    const runtimeRoot = path.join(this.app.getPath('appData'), 'EarLoop', 'engine-runtime');
    const dataDir = path.join(runtimeRoot, 'data');
    const logsDir = path.join(runtimeRoot, 'logs');
    const paths = {
      runtimeRoot,
      dataDir,
      logsDir,
      domainStatePath: path.join(dataDir, 'domain-state.json'),
      userMetaPath: path.join(dataDir, 'user-meta.json'),
      eventLogPath: path.join(logsDir, 'session-events.jsonl'),
      audioDiagnosticLogPath: path.join(logsDir, 'audio-diagnostics.jsonl'),
      runtimeLogPath: path.join(logsDir, 'runtime.log'),
      desktopBridgeLogPath: path.join(logsDir, 'desktop-bridge.log'),
    };

    this.ensureDir(runtimeRoot);
    this.ensureDir(dataDir);
    this.ensureDir(logsDir);
    this.runtimePaths = paths;
    this.status.runtime.runtimePaths = { ...paths };
    return paths;
  }

  writeDesktopLog(event, payload = {}) {
    try {
      const paths = this.resolveRuntimePaths();
      const row = {
        timestampUtc: new Date().toISOString(),
        event,
        ...payload,
      };
      const line = `${JSON.stringify(row)}\n`;
      try {
        const currentSize = fs.existsSync(paths.desktopBridgeLogPath)
          ? fs.statSync(paths.desktopBridgeLogPath).size
          : 0;
        if (currentSize + Buffer.byteLength(line, 'utf-8') > DESKTOP_LOG_MAX_BYTES) {
          const backupPath = `${paths.desktopBridgeLogPath}.1`;
          if (fs.existsSync(backupPath)) fs.unlinkSync(backupPath);
          fs.renameSync(paths.desktopBridgeLogPath, backupPath);
        }
      } catch (rotationError) {
        console.warn('Failed to rotate desktop bridge log:', rotationError);
      }
      fs.appendFileSync(paths.desktopBridgeLogPath, line, 'utf-8');
    } catch (error) {
      console.error('Failed to write desktop bridge log:', error);
    }
  }

  getAudioBridgeWorkerPath() {
    if (this.app.isPackaged) {
      return path.join(process.resourcesPath, 'backend', 'audio_bridge_worker', 'audio_bridge_worker.exe');
    }
    return path.join(__dirname, 'backend', 'audio_bridge_worker', 'audio_bridge_worker.exe');
  }

  getMlWorkerPath() {
    if (this.app.isPackaged) {
      return path.join(process.resourcesPath, 'backend', 'ml_domain_worker', 'ml_domain_worker.exe');
    }
    return path.join(__dirname, 'backend', 'ml_domain_worker', 'ml_domain_worker.exe');
  }

  getProjectRoot() {
    return path.resolve(__dirname, '..', '..');
  }

  getAudioBridgeWorkerEntrypoint() {
    return path.join(this.getProjectRoot(), 'run_audio_bridge_worker.py');
  }

  getMlWorkerEntrypoint() {
    return path.join(this.getProjectRoot(), 'run_ml_domain_worker.py');
  }

  _resolveDevPythonForWorker({ envVarName, pyLauncherVersion }) {
    const override = process.env[envVarName] || process.env.EARLOOP_DEV_PYTHON;
    if (override && override.trim()) {
      return [override.trim()];
    }
    if (process.platform === 'win32') {
      return ['py', `-${pyLauncherVersion}`];
    }
    return ['python3'];
  }

  resolveAudioBridgeWorkerCommand() {
    const exePath = this.getAudioBridgeWorkerPath();
    const useStagedDevWorkers = process.env.EARLOOP_DESKTOP_USE_STAGED_WORKERS === '1';
    if (this.app.isPackaged || (useStagedDevWorkers && fs.existsSync(exePath))) {
      return [exePath];
    }
    return [
      ...this._resolveDevPythonForWorker({
        envVarName: 'EARLOOP_AUDIO_DEV_PYTHON',
        pyLauncherVersion: '3.14',
      }),
      this.getAudioBridgeWorkerEntrypoint(),
    ];
  }

  resolveMlWorkerCommand() {
    const exePath = this.getMlWorkerPath();
    const useStagedDevWorkers = process.env.EARLOOP_DESKTOP_USE_STAGED_WORKERS === '1';
    if (this.app.isPackaged || (useStagedDevWorkers && fs.existsSync(exePath))) {
      return [exePath];
    }
    return [
      ...this._resolveDevPythonForWorker({
        envVarName: 'EARLOOP_ML_DEV_PYTHON',
        pyLauncherVersion: '3.11',
      }),
      this.getMlWorkerEntrypoint(),
    ];
  }

  _buildCommonWorkerEnv() {
    const paths = this.resolveRuntimePaths();
    const diagnosticPreviewMode = process.argv.includes('--audio-diagnostic-mode') ? '1' : (process.env.EARLOOP_AUDIO_DIAGNOSTIC_MODE || '0');
    const srcDir = path.join(this.getProjectRoot(), 'src');
    return {
      ...process.env,
      EARLOOP_RUNTIME_ROOT: paths.runtimeRoot,
      EARLOOP_ENGINE_STATE_PATH: paths.domainStatePath,
      EARLOOP_ENGINE_USER_META_PATH: paths.userMetaPath,
      EARLOOP_ENGINE_EVENT_LOG_PATH: paths.eventLogPath,
      EARLOOP_AUDIO_DIAGNOSTIC_LOG_PATH: paths.audioDiagnosticLogPath,
      EARLOOP_RUNTIME_LOG_PATH: paths.runtimeLogPath,
      EARLOOP_DESKTOP_BRIDGE_LOG_PATH: paths.desktopBridgeLogPath,
      EARLOOP_AUDIO_DIAGNOSTIC_MODE: diagnosticPreviewMode,
      EARLOOP_APP_IS_PACKAGED: this.app.isPackaged ? '1' : '0',
      EARLOOP_STRICT_DESKTOP_MODE: this.app.isPackaged ? '1' : '0',
      EARLOOP_PARENT_PID: String(process.pid),
      PYTHONPATH: process.env.PYTHONPATH ? `${srcDir}${path.delimiter}${process.env.PYTHONPATH}` : srcDir,
    };
  }

  buildAudioBridgeEnv() {
    return {
      ...this._buildCommonWorkerEnv(),
      EARLOOP_WORKER_ROLE: 'audio_bridge_worker',
    };
  }

  buildMlWorkerEnv() {
    return {
      ...this._buildCommonWorkerEnv(),
      EARLOOP_WORKER_ROLE: 'ml_domain_worker',
    };
  }

  subscribeStatus(listener) {
    this.statusListeners.add(listener);
    return () => {
      this.statusListeners.delete(listener);
    };
  }

  subscribeStartupStatus(listener) {
    this.startupStatusListeners.add(listener);
    return () => {
      this.startupStatusListeners.delete(listener);
    };
  }

  _emitStartupStatus(status) {
    const snapshot = {
      recoverable: false,
      ...status,
    };
    for (const listener of this.startupStatusListeners) {
      try {
        listener(snapshot);
      } catch (error) {
        console.error('Desktop controller startup status listener failed:', error);
      }
    }
  }

  _snapshotStatus() {
    return JSON.parse(JSON.stringify(this.status));
  }

  _emitStatusChange() {
    const snapshot = this._snapshotStatus();
    for (const listener of this.statusListeners) {
      try {
        listener(snapshot);
      } catch (error) {
        console.error('Desktop controller status listener failed:', error);
      }
    }
  }

  _setStatus(mutator) {
    mutator(this.status);
    this._emitStatusChange();
  }

  _refreshAggregateStatus() {
    const audioWorker = this.audioBridgeProcess.getStatus();
    const mlWorker = this.mlWorkerProcess.getStatus();
    const aggregateReady = Boolean(audioWorker.ready && mlWorker.ready);
    const aggregateError = audioWorker.lastError || mlWorker.lastError || null;

    this._setStatus((status) => {
      status.audioBridge.state = aggregateReady ? 'running' : (audioWorker.state || 'stopped');
      status.audioBridge.transport = aggregateReady ? 'ok' : (
        audioWorker.state === 'failed' || mlWorker.state === 'failed' ? 'error' : 'connecting'
      );
      status.audioBridge.ready = aggregateReady;
      status.audioBridge.pid = audioWorker.pid;
      status.audioBridge.commandInFlightCount = audioWorker.commandInFlightCount + mlWorker.commandInFlightCount;
      status.audioBridge.lastError = aggregateError;
      status.domainRuntime.availability = aggregateReady ? 'available' : (
        aggregateError ? 'degraded' : 'unknown'
      );
      status.domainRuntime.lastError = aggregateError;
      status.runtime.audioBridgeWorkerPath = this.resolveAudioBridgeWorkerCommand().join(' ');
      status.runtime.mlWorkerPath = this.resolveMlWorkerCommand().join(' ');
    });
  }

  getStatus() {
    return this._snapshotStatus();
  }

  getClientConfig() {
    return {
      isDesktop: true,
      controllerAvailable: true,
      internalBridgeBaseUrl: this.bridgeBaseUrl,
      flags: {
        forceAudioSetupScreen: process.env.EARLOOP_FORCE_AUDIO_SETUP_SCREEN === '1',
      },
    };
  }

  getMlWorkerStatus() {
    return this._snapshotStatus().mlWorker;
  }

  getAudioBridgeWorkerStatus() {
    return this._snapshotStatus().audioBridgeWorker;
  }

  async startMlWorker() {
    this.mlWorkerProcess.start();
    await this.ensureMlWorkerReady();
    return {
      ok: true,
      status: this.getMlWorkerStatus(),
    };
  }

  async stopMlWorker() {
    this.mlWorkerReady = false;
    this.mlWorkerReadinessPromise = null;
    await this.mlWorkerProcess.stop();
    this._refreshAggregateStatus();
    return {
      ok: true,
      status: this.getMlWorkerStatus(),
    };
  }

  startAudioBridge() {
    this.audioRecoverySuspended = false;
    this.audioBridgeProcess.start();
    this._refreshAggregateStatus();
  }

  async stopAudioBridge() {
    this.audioRecoverySuspended = true;
    this.audioBridgeReady = false;
    this.audioBridgeReadinessPromise = null;
    this.audioRuntimeProfileSynced = false;
    this.audioRuntimeProfileSyncPromise = null;
    await this.audioBridgeProcess.stop();
    this._refreshAggregateStatus();
    return this.getStatus();
  }

  async restartAudioBridge() {
    await this.stopAudioBridge();
    this.audioRecoverySuspended = false;
    this.startAudioBridge();
    await this.ensureAudioBridgeReady();
    return this.getStatus();
  }

  async ensureMlWorkerReady() {
    if (this.mlWorkerReady) {
      return;
    }
    if (this.mlWorkerReadinessPromise) {
      return this.mlWorkerReadinessPromise;
    }

    this._emitStartupStatus({
      phase: 'ml_worker_starting',
      title: 'Запускаем модуль обработки…',
      detail: 'Первый запуск может занять немного больше времени.',
    });
    this.mlWorkerProcess.start();
    this._emitStartupStatus({
      phase: 'ml_worker_waiting',
      title: 'Проверяем модуль обработки…',
    });
    this.mlWorkerReadinessPromise = this._waitForWorkerHealth({
      workerClient: this.mlWorkerProcess,
      workerName: 'ml_domain_worker',
      healthCommand: 'get_domain_worker_health',
      timeoutMs: ML_WORKER_READY_TIMEOUT_MS,
      onReady: () => {
        this.mlWorkerReady = true;
      },
    });
    try {
      await this.mlWorkerReadinessPromise;
    } finally {
      if (!this.mlWorkerReady) {
        this.mlWorkerReadinessPromise = null;
      }
    }
  }

  async ensureAudioBridgeWorkerReady() {
    if (this.audioBridgeReady) {
      return;
    }
    if (this.audioBridgeReadinessPromise) {
      return this.audioBridgeReadinessPromise;
    }

    this._emitStartupStatus({
      phase: 'audio_worker_starting',
      title: 'Запускаем аудиодвижок…',
    });
    this.audioBridgeProcess.start();
    this._emitStartupStatus({
      phase: 'audio_worker_waiting',
      title: 'Подключаемся к аудиодвижку…',
    });
    this.audioBridgeReadinessPromise = this._waitForWorkerHealth({
      workerClient: this.audioBridgeProcess,
      workerName: 'audio_bridge_worker',
      healthCommand: 'get_audio_bridge_health',
      timeoutMs: AUDIO_WORKER_READY_TIMEOUT_MS,
      onReady: () => {
        this.audioBridgeReady = true;
      },
    });
    try {
      await this.audioBridgeReadinessPromise;
    } finally {
      if (!this.audioBridgeReady) {
        this.audioBridgeReadinessPromise = null;
      }
    }
  }

  async _waitForWorkerHealth({ workerClient, workerName, healthCommand, timeoutMs, onReady }) {
    const startedAt = Date.now();
    let attempt = 0;
    while (Date.now() - startedAt < timeoutMs) {
      attempt += 1;
      try {
        this.writeDesktopLog(`${workerName}.health.attempt`, {
          attempt,
          elapsedMs: Date.now() - startedAt,
        });
        const response = await workerClient.request(healthCommand, {}, {
          timeoutMs: Math.max(1500, timeoutMs - (Date.now() - startedAt)),
        });
        if (!response.ok) {
          throw new Error(response.error?.message || `${workerName} health command failed`);
        }
        onReady();
        this.writeDesktopLog(`${workerName}.health.ready`, {
          attempt,
          elapsedMs: Date.now() - startedAt,
        });
        this._refreshAggregateStatus();
        return;
      } catch (error) {
        this.writeDesktopLog(`${workerName}.health.retry`, {
          attempt,
          elapsedMs: Date.now() - startedAt,
          error: error instanceof Error ? error.message : String(error),
        });
        await new Promise((resolve) => setTimeout(resolve, 300));
      }
    }

    const error = new Error(`${workerName} startup timed out after ${timeoutMs}ms`);
    this.writeDesktopLog(`${workerName}.health.timeout`, {
      error: error.message,
      timeoutMs,
    });
    throw error;
  }

  async ensureAudioBridgeReady() {
    await this.ensureMlWorkerReady();
    await this.ensureAudioBridgeWorkerReady();
    if (this.audioRuntimeProfileSynced) {
      this._refreshAggregateStatus();
      return;
    }
    if (this.audioRuntimeProfileSyncPromise) {
      await this.audioRuntimeProfileSyncPromise;
      this._refreshAggregateStatus();
      return;
    }
    this._emitStartupStatus({
      phase: 'audio_profile_syncing',
      title: 'Применяем активный аудиопрофиль…',
    });
    this.audioRuntimeProfileSyncPromise = this._syncAudioRuntimeProfile('audio_bridge_startup');
    try {
      await this.audioRuntimeProfileSyncPromise;
      this.audioRuntimeProfileSynced = true;
    } finally {
      this.audioRuntimeProfileSyncPromise = null;
    }
    this._refreshAggregateStatus();
  }

  async _requestMl(command, payload = {}, options = {}) {
    const response = await this.mlWorkerProcess.request(command, payload, {
      timeoutMs: options.timeoutMs ?? NORMAL_BACKEND_COMMAND_TIMEOUT_MS,
      ensureStarted: options.ensureStarted,
    });
    if (!response.ok) {
      throw new Error(response.error?.message || `ML worker command failed: ${command}`);
    }
    return response.result;
  }

  async _requestAudio(command, payload = {}, options = {}) {
    const response = await this.audioBridgeProcess.request(command, payload, {
      timeoutMs: options.timeoutMs ?? NORMAL_BACKEND_COMMAND_TIMEOUT_MS,
      ensureStarted: options.ensureStarted,
    });
    if (!response.ok) {
      throw new Error(response.error?.message || `Audio bridge command failed: ${command}`);
    }
    return response.result;
  }

  async _syncAudioRuntimeProfile(reason = 'unspecified') {
    const config = await this._requestMl('get_engine_config', {});
    const profiles = await this._requestMl('list_profiles', {});
    const activeProfile = profiles.find((profile) => String(profile.id) === String(config.defaults?.activeProfileId)) ?? null;
    await this._requestAudio('sync_runtime_profile', {
      config,
      activeProfile,
      reason,
    }, { timeoutMs: AUDIO_PROFILE_SYNC_TIMEOUT_MS });
    return { config, profiles, activeProfile };
  }

  async _getCombinedMainState() {
    const [mainState, audioStatus, runtimeProfileStatus] = await Promise.all([
      this._requestMl('get_main_state', {}),
      this._requestAudio('get_audio_status', {}),
      this._requestAudio('get_runtime_profile_status', {}),
    ]);
    return {
      ...mainState,
      audioStatus,
      runtimeProfileStatus,
      domainWorkerStatus: this.getMlWorkerStatus(),
      mlDomainWorkerStatus: this.getMlWorkerStatus(),
      audioBridgeWorkerStatus: this.getAudioBridgeWorkerStatus(),
    };
  }

  async _getCombinedEngineStatus() {
    const [engineStatus, audioStatus, runtimeProfileStatus] = await Promise.all([
      this._requestMl('get_engine_status', {}),
      this._requestAudio('get_audio_status', {}),
      this._requestAudio('get_runtime_profile_status', {}),
    ]);
    return {
      ...engineStatus,
      audioStatus,
      runtimeProfileStatus,
      domainWorkerStatus: this.getMlWorkerStatus(),
      mlDomainWorkerStatus: this.getMlWorkerStatus(),
      audioBridgeWorkerStatus: this.getAudioBridgeWorkerStatus(),
    };
  }

  async _routeEngineCommand(command, payload = {}) {
    switch (command) {
      case 'getMainState':
        return this._getCombinedMainState();
      case 'getEngineStatus':
        return this._getCombinedEngineStatus();
      case 'listAudioDevices':
        return this._requestAudio('list_audio_devices', {});
      case 'getDefaultRenderEndpoint':
        return this._requestAudio('get_default_render_endpoint', {});
      case 'getDomainState':
        return this._requestMl('get_domain_state', {});
      case 'getEngineConfig':
        return this._requestMl('get_engine_config', {});
      case 'updateEngineConfig': {
        const previousConfig = await this._requestMl('get_engine_config', {});
        const requestedConfig = {
          ...previousConfig,
          ...(payload.config ?? {}),
          audio: {
            ...previousConfig.audio,
            ...(payload.config?.audio ?? {}),
          },
        };
        const catalog = await this._requestAudio('list_audio_devices', {});
        const resolution = resolveSavedAudioConfig(requestedConfig, catalog);
        if (!resolution.config) {
          this.writeDesktopLog('audio-route.resolve.rejected', {
            state: resolution.state,
            captureDeviceId: requestedConfig.audio.captureDeviceId ?? requestedConfig.audio.inputDeviceId ?? null,
            outputDeviceId: requestedConfig.audio.outputDeviceId ?? null,
          });
          throw new Error(resolution.message);
        }
        const config = await this._requestMl('update_engine_config', { config: resolution.config });
        const requestedAudio = config.audio ?? {};
        this.writeDesktopLog('audio-route.apply.requested', {
          captureDeviceId: requestedAudio.captureDeviceId ?? requestedAudio.inputDeviceId ?? null,
          outputDeviceId: requestedAudio.outputDeviceId ?? null,
          captureMode: requestedAudio.captureSourceType ?? 'input',
        });
        const audioStatus = await this._requestAudio('apply_engine_config', { config });
        if (audioStatus?.status !== 'applied') {
          const applyError = audioStatus?.lastError || `Audio runtime returned ${audioStatus?.status || 'unknown status'}`;
          this.writeDesktopLog('audio-route.apply.failed', {
            error: applyError,
            status: audioStatus?.status ?? null,
          });
          await this._requestMl('update_engine_config', { config: previousConfig });
          const rollbackStatus = await this._requestAudio('apply_engine_config', { config: previousConfig });
          await this._syncAudioRuntimeProfile('audio_route_rollback');
          this.writeDesktopLog('audio-route.rollback.completed', {
            status: rollbackStatus?.status ?? null,
            error: rollbackStatus?.lastError ?? null,
          });
          throw new Error(`Failed to apply audio route: ${applyError}`);
        }
        await this._syncAudioRuntimeProfile('update_engine_config');
        this.writeDesktopLog('audio-route.apply.completed', {
          captureDeviceId: audioStatus.activeConfig?.captureDeviceId ?? audioStatus.activeConfig?.inputDeviceId ?? null,
          outputDeviceId: audioStatus.activeConfig?.outputDeviceId ?? null,
        });
        return config;
      }
      case 'listProfiles':
        return this._requestMl('list_profiles', {});
      case 'prepareHistoricalResult': {
        const prepared = await this._requestMl('resolve_session_preview_target', {
          sessionId: payload.sessionId,
          iteration: payload.iteration,
          pairVersion: payload.pairVersion,
          target: payload.target,
        });
        return {
          ...prepared,
          sessionId: payload.sessionId,
          iteration: prepared.iteration,
          pairVersion: prepared.pairVersion,
          target: payload.target,
        };
      }
      case 'previewSessionTarget': {
        const previewKey = String(payload.sessionId);
        const previewRevision = (this.sessionPreviewRevisions.get(previewKey) ?? 0) + 1;
        this.sessionPreviewRevisions.set(previewKey, previewRevision);
        const isLatestPreview = () => this.sessionPreviewRevisions.get(previewKey) === previewRevision;
        const previewTarget = await this._requestMl('resolve_session_preview_target', {
          sessionId: payload.sessionId,
          target: payload.target,
          ...(payload.iteration === undefined ? {} : { iteration: payload.iteration }),
          ...(payload.pairVersion === undefined ? {} : { pairVersion: payload.pairVersion }),
        });
        const config = await this._requestMl('get_engine_config', {});
        const fitted = await this._requestAudio('fit_profile_curve', {
          frequencies: previewTarget.frequencies ?? [],
          eqDb: previewTarget.eqDb ?? [],
          config,
        }, { timeoutMs: AUDIO_PROFILE_SYNC_TIMEOUT_MS });
        if (!isLatestPreview()) return this._requestAudio('get_session_preview_status', {});
        return this._requestAudio('apply_session_preview', {
          sessionId: payload.sessionId,
          target: payload.target,
          params: previewTarget.params,
          label: previewTarget.label,
          frequencies: previewTarget.frequencies ?? [],
          eqDb: previewTarget.eqDb ?? [],
          preampDb: fitted.autoPreampDb,
          curveSource: previewTarget.curveSource ?? null,
          config,
        });
      }
      case 'prepareSessionPreviews': {
        const sessionId = String(payload.sessionId);
        const iteration = Number(payload.iteration);
        const pairVersion = Number(payload.pairVersion);
        const targets = Array.isArray(payload.targets) ? payload.targets : ['A', 'B'];
        if (!Number.isInteger(iteration) || !Number.isInteger(pairVersion)) {
          throw new Error('prepareSessionPreviews requires integer iteration and pairVersion');
        }
        if (targets.length === 0 || targets.some((target) => target !== 'A' && target !== 'B')) {
          throw new Error('prepareSessionPreviews targets must contain only A and B');
        }
        const preparationKey = `${sessionId}:${iteration}:${pairVersion}:${targets.join(',')}`;
        const existingPreparation = this.sessionPreviewPreparations.get(preparationKey);
        if (existingPreparation) return existingPreparation;

        const preparation = (async () => {
          const config = await this._requestMl('get_engine_config', {});
          const preparedTargets = [];
          const errors = [];
          for (const target of targets) {
            this.writeDesktopLog('session-preview.prepare-target.resolve', {
              sessionId,
              requestedIteration: iteration,
              requestedPairVersion: pairVersion,
              target,
            });
            try {
              const previewTarget = await this._requestMl('resolve_session_preview_target', {
                sessionId,
                iteration,
                pairVersion,
                target,
              });
              if (String(previewTarget.sessionId ?? sessionId) !== sessionId
                || Number(previewTarget.iteration) !== iteration
                || Number(previewTarget.pairVersion) !== pairVersion) {
                throw new Error(`Resolved stale preview target ${target}`);
              }
              await this._requestAudio('fit_profile_curve', {
                frequencies: previewTarget.frequencies ?? [],
                eqDb: previewTarget.eqDb ?? [],
                config,
              }, { timeoutMs: AUDIO_PROFILE_SYNC_TIMEOUT_MS });
              preparedTargets.push(target);
            } catch (error) {
              const message = error instanceof Error ? error.message : String(error);
              errors.push({ target, error: message });
              this.writeDesktopLog('session-preview.prepare-target.failed', {
                sessionId,
                iteration,
                pairVersion,
                target,
                error: message,
              });
            }
          }
          return { sessionId, iteration, pairVersion, preparedTargets, errors };
        })();
        this.sessionPreviewPreparations.set(preparationKey, preparation);
        try {
          return await preparation;
        } finally {
          if (this.sessionPreviewPreparations.get(preparationKey) === preparation) {
            this.sessionPreviewPreparations.delete(preparationKey);
          }
        }
      }
      case 'setActiveProfile': {
        const mainState = await this._requestMl('set_active_profile', payload);
        await this._syncAudioRuntimeProfile('set_active_profile');
        const [audioStatus, runtimeProfileStatus] = await Promise.all([
          this._requestAudio('get_audio_status', {}),
          this._requestAudio('get_runtime_profile_status', {}),
        ]);
        return {
          ...mainState,
          audioStatus,
          runtimeProfileStatus,
          domainWorkerStatus: this.getMlWorkerStatus(),
          mlDomainWorkerStatus: this.getMlWorkerStatus(),
          audioBridgeWorkerStatus: this.getAudioBridgeWorkerStatus(),
        };
      }
      case 'setProcessingEnabled': {
        const mainState = await this._requestMl('set_processing_enabled', payload);
        await this._syncAudioRuntimeProfile('set_processing_enabled');
        const [audioStatus, runtimeProfileStatus] = await Promise.all([
          this._requestAudio('get_audio_status', {}),
          this._requestAudio('get_runtime_profile_status', {}),
        ]);
        return {
          ...mainState,
          audioStatus,
          runtimeProfileStatus,
          domainWorkerStatus: this.getMlWorkerStatus(),
          mlDomainWorkerStatus: this.getMlWorkerStatus(),
          audioBridgeWorkerStatus: this.getAudioBridgeWorkerStatus(),
        };
      }
      case 'updateProfile': {
        const profileId = String(payload.profileId);
        const revision = (this.profileUpdateRevisions.get(profileId) ?? 0) + 1;
        this.profileUpdateRevisions.set(profileId, revision);
        const isLatest = () => this.profileUpdateRevisions.get(profileId) === revision;
        const updateKind = payload.updateKind ?? 'legacy';
        let updatePayload = { ...payload, revision };

        if (updateKind === 'perceptual') {
          const mapped = await this._requestMl('map_profile_params', { zContract: payload.zContract });
          if (!isLatest()) return this._requestMl('list_profiles', {});
          const config = await this._requestMl('get_engine_config', {});
          if (String(config.defaults?.activeProfileId ?? '') !== profileId) {
            return this._requestMl('list_profiles', {});
          }
          const fitted = await this._requestAudio('fit_profile_curve', {
            frequencies: mapped.frequencies,
            eqDb: mapped.eqDb,
            config,
          }, { timeoutMs: AUDIO_PROFILE_SYNC_TIMEOUT_MS });
          if (!isLatest()) return this._requestMl('list_profiles', {});
          updatePayload = {
            ...payload,
            revision,
            updateKind: 'exact',
            expectedActiveProfileId: profileId,
            params: mapped.params,
            zContract: mapped.zContract,
            frequencies: mapped.frequencies,
            eqDb: mapped.eqDb,
            preampDb: (payload.preampAutoLocked || payload.preservePreamp) ? payload.preampDb : fitted.autoPreampDb,
          };
          const latestConfig = await this._requestMl('get_engine_config', {});
          if (!isLatest() || String(latestConfig.defaults?.activeProfileId ?? '') !== profileId) {
            return this._requestMl('list_profiles', {});
          }
        }

        const result = await this._requestMl('update_profile', updatePayload);
        if (!isLatest()) return this._requestMl('list_profiles', {});
        if (updateKind !== 'rename' && updateKind !== 'lock') {
          await this._syncAudioRuntimeProfile(`update_profile:${updateKind}`);
        }
        return result;
      }
      case 'mapProfileParams':
        return this._requestMl('map_profile_params', payload);
      case 'deleteProfile': {
        const result = await this._requestMl('delete_profile', payload);
        await this._syncAudioRuntimeProfile('delete_profile');
        return result;
      }
      case 'createSession':
        return this._requestMl('create_session', payload);
      case 'startSession':
        return this._requestMl('start_session', payload);
      case 'generateNextPair':
        return this._requestMl('generate_next_pair', payload);
      case 'continueSession':
        return this._requestMl('continue_session', payload);
      case 'saveProfile': {
        const result = await this._requestMl('save_profile', payload);
        await this._syncAudioRuntimeProfile('save_profile');
        return result;
      }
      case 'saveProfileFromSession': {
        let savePayload = payload;
        if (payload.sessionId) {
          const previewTarget = await this._requestMl('resolve_session_preview_target', {
            sessionId: payload.sessionId,
            target: payload.sourceTarget ?? payload.finalChoice ?? 'base',
            ...(payload.sourceIteration === undefined ? {} : { iteration: payload.sourceIteration }),
            ...(payload.sourcePairVersion === undefined ? {} : { pairVersion: payload.sourcePairVersion }),
          });
          const config = await this._requestMl('get_engine_config', {});
          const fitted = await this._requestAudio('fit_profile_curve', {
            frequencies: previewTarget.frequencies ?? [],
            eqDb: previewTarget.eqDb ?? [],
            config,
          }, { timeoutMs: AUDIO_PROFILE_SYNC_TIMEOUT_MS });
          savePayload = { ...payload, preampDb: fitted.autoPreampDb, preampAutoLocked: false };
        }
        const result = await this._requestMl('save_profile_from_session', savePayload);
        await this._syncAudioRuntimeProfile('save_profile_from_session');
        return result;
      }
      default:
        throw new Error(`Unsupported command: ${command}`);
    }
  }

  async sendEngineCommand(command, payload = {}) {
    await this.ensureAudioBridgeReady();
    const result = await this._routeEngineCommand(command, payload);
    return {
      ok: true,
      result,
    };
  }

  async sendMlCommand(command, payload = {}) {
    await this.ensureMlWorkerReady();
    const result = await this._requestMl(command, payload);
    return {
      ok: true,
      data: result,
      status: this.getMlWorkerStatus(),
    };
  }

  readJsonBody(req) {
    return new Promise((resolve, reject) => {
      const chunks = [];
      req.on('data', (chunk) => chunks.push(Buffer.from(chunk)));
      req.on('end', () => {
        try {
          const raw = Buffer.concat(chunks).toString('utf-8').trim();
          resolve(raw ? JSON.parse(raw) : {});
        } catch (error) {
          reject(error);
        }
      });
      req.on('error', reject);
    });
  }

  writeJson(res, statusCode, payload) {
    res.statusCode = statusCode;
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.end(JSON.stringify(payload));
  }

  async startBridgeServer() {
    if (this.bridgeServer && this.bridgeBaseUrl) {
      return this.bridgeBaseUrl;
    }

    this._emitStartupStatus({
      phase: 'backend_initializing',
      title: 'Подготавливаем локальные компоненты…',
      detail: 'Первый запуск может занять немного больше времени.',
    });
    this.bridgeServer = http.createServer(async (req, res) => {

      const requestOrigin = req.headers.origin;
      const rendererDevUrl = process.env.EARLOOP_RENDERER_URL;

      let allowedDevOrigin = null;

      if (!this.app.isPackaged && rendererDevUrl) {
        try {
          allowedDevOrigin = new URL(rendererDevUrl).origin;
        } catch {
          allowedDevOrigin = null;
        }
      }

      const isAllowedDevOrigin =
        Boolean(allowedDevOrigin) && requestOrigin === allowedDevOrigin;

      if (isAllowedDevOrigin) {
        res.setHeader('Access-Control-Allow-Origin', allowedDevOrigin);
        res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
        res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
        res.setHeader('Vary', 'Origin');
      }

      if (req.method === 'OPTIONS') {
        res.writeHead(isAllowedDevOrigin ? 204 : 403);
        res.end();
        return;
      }

      if (!req.url) {
        this.writeJson(res, 400, { ok: false, error: 'Missing request URL' });
        return;
      }

      if (req.url === '/__engine/health') {
        try {
          await this.ensureAudioBridgeReady();
          this.writeJson(res, 200, { ok: true });
        } catch (error) {
          this.writeJson(res, 503, { ok: false, error: error instanceof Error ? error.message : 'Engine health check failed' });
        }
        return;
      }

      if (req.url === '/__engine/command' && req.method === 'POST') {
        try {
          const body = await this.readJsonBody(req);
          const command = typeof body?.command === 'string' ? body.command : '';
          const payload = body?.payload && typeof body.payload === 'object' ? body.payload : {};
          if (!command) {
            this.writeJson(res, 400, { ok: false, error: 'command is required' });
            return;
          }

          const response = await this.sendEngineCommand(command, payload);
          this.writeJson(res, 200, {
            ok: Boolean(response.ok),
            data: response.result,
            error: response.ok ? undefined : (response.error?.message || 'Engine command failed'),
          });
        } catch (error) {
          this.writeJson(res, 500, { ok: false, error: error instanceof Error ? error.message : 'Engine bridge request failed' });
        }
        return;
      }

      this.writeJson(res, 404, { ok: false, error: 'Not found' });
    });

    await new Promise((resolve, reject) => {
      this.bridgeServer.once('error', reject);
      this.bridgeServer.listen(0, '127.0.0.1', () => resolve());
    });

    const address = this.bridgeServer.address();
    if (!address || typeof address === 'string') {
      throw new Error('Failed to resolve desktop engine bridge address');
    }

    this.bridgeBaseUrl = `http://127.0.0.1:${address.port}`;
    this.writeDesktopLog('desktop.controller.bridge_ready', {
      bridgeBaseUrl: this.bridgeBaseUrl,
    });
    return this.bridgeBaseUrl;
  }

  async probe() {
    try {
      await this.ensureAudioBridgeReady();
      return true;
    } catch {
      return false;
    }
  }

  async initialize() {
    this.writeDesktopLog('desktop.controller.initialize', {
      runtimePaths: this.resolveRuntimePaths(),
      isPackaged: this.app.isPackaged,
    });
    this._emitStartupStatus({
      phase: 'backend_initializing',
      title: 'Подготавливаем локальные компоненты…',
      detail: 'Первый запуск может занять немного больше времени.',
    });
    await this.startBridgeServer();
    await this.ensureAudioBridgeReady();
    this._startAudioRecoveryLoop();
    return this.getStatus();
  }

  _startAudioRecoveryLoop() {
    if (this.audioRecoveryTimer) return;
    this.audioRecoveryTimer = setInterval(() => {
      void this._recoverSavedAudioRoute();
    }, AUDIO_RECOVERY_INTERVAL_MS);
    void this._recoverSavedAudioRoute();
  }

  async _recoverSavedAudioRoute() {
    if (this.audioRecoveryInFlight || this.audioRecoverySuspended) return;
    this.audioRecoveryInFlight = true;
    try {
      const currentStatus = await this._requestAudio('get_audio_status', {});
      if (currentStatus?.status === 'applied') {
        this._setStatus((status) => {
          status.audioRecovery = {
            ...status.audioRecovery,
            state: 'healthy',
            lastError: null,
            resolutionState: 'resolved',
          };
        });
        return;
      }

      const config = await this._requestMl('get_engine_config', {});
      const catalog = await this._requestAudio('list_audio_devices', {});
      const resolution = resolveSavedAudioConfig(config, catalog);
      this.audioRecoveryAttempt += 1;
      if (!resolution.config) {
        if (resolution.repairConfig) {
          await this._requestMl('update_engine_config', { config: { audio: resolution.repairConfig.audio } });
          this.writeDesktopLog('audio-route.recovery.legacy_identity_cleared', {
            captureDeviceId: resolution.repairConfig.audio.captureDeviceId ?? resolution.repairConfig.audio.inputDeviceId ?? null,
            outputDeviceId: resolution.repairConfig.audio.outputDeviceId ?? null,
          });
        }
        this.writeDesktopLog('audio-route.recovery.needs_selection', {
          state: resolution.state,
          captureDeviceId: config.audio?.captureDeviceId ?? config.audio?.inputDeviceId ?? null,
          outputDeviceId: config.audio?.outputDeviceId ?? null,
        });
        this._setStatus((status) => {
          status.audioRecovery = {
            ...status.audioRecovery,
            state: 'needs_selection',
            attempt: this.audioRecoveryAttempt,
            lastError: resolution.message,
            resolutionState: resolution.state,
          };
        });
        return;
      }
      const resolvedConfig = resolution.config;
      if (JSON.stringify(resolvedConfig.audio) !== JSON.stringify(config.audio)) {
        await this._requestMl('update_engine_config', { config: { audio: resolvedConfig.audio } });
        this.writeDesktopLog('audio-route.recovery.identity_rebound', {
          captureDeviceId: resolvedConfig.audio.captureDeviceId,
          outputDeviceId: resolvedConfig.audio.outputDeviceId,
        });
      }
      this._setStatus((status) => {
        status.audioRecovery = {
          ...status.audioRecovery,
          state: 'retrying',
          attempt: this.audioRecoveryAttempt,
          lastError: currentStatus?.lastError ?? null,
          resolutionState: 'resolved',
        };
      });
      const recoveredStatus = await this._requestAudio('apply_engine_config', { config: resolvedConfig }, {
        timeoutMs: AUDIO_PROFILE_SYNC_TIMEOUT_MS,
      });
      if (recoveredStatus?.status !== 'applied') {
        this._setStatus((status) => {
          status.audioRecovery = {
            ...status.audioRecovery,
            state: 'retrying',
            attempt: this.audioRecoveryAttempt,
            lastError: recoveredStatus?.lastError ?? `Audio runtime returned ${recoveredStatus?.status ?? 'unknown status'}`,
            resolutionState: 'resolved',
          };
        });
        return;
      }
      await this._syncAudioRuntimeProfile('automatic_device_recovery');
      const recoveredAt = new Date().toISOString();
      this.writeDesktopLog('audio-route.recovery.completed', {
        attempt: this.audioRecoveryAttempt,
        captureDeviceId: recoveredStatus.activeConfig?.captureDeviceId ?? recoveredStatus.activeConfig?.inputDeviceId ?? null,
        outputDeviceId: recoveredStatus.activeConfig?.outputDeviceId ?? null,
      });
      this._setStatus((status) => {
        status.audioRecovery = {
          state: 'healthy',
          attempt: this.audioRecoveryAttempt,
          lastError: null,
          lastRecoveredAt: recoveredAt,
          resolutionState: 'resolved',
        };
      });
    } catch (error) {
      this.audioBridgeReady = false;
      this.audioRuntimeProfileSynced = false;
      const message = error instanceof Error ? error.message : String(error);
      this._setStatus((status) => {
        status.audioRecovery = {
          ...status.audioRecovery,
          state: 'retrying',
          attempt: this.audioRecoveryAttempt,
          lastError: message,
        };
      });
    } finally {
      this.audioRecoveryInFlight = false;
    }
  }

  async shutdown() {
    if (this.audioRecoveryTimer) {
      clearInterval(this.audioRecoveryTimer);
      this.audioRecoveryTimer = null;
    }
    if (this.bridgeServer) {
      this.bridgeServer.close();
      this.bridgeServer = null;
    }
    this.bridgeBaseUrl = null;
    this.audioBridgeReady = false;
    this.audioBridgeReadinessPromise = null;
    this.audioRuntimeProfileSynced = false;
    this.audioRuntimeProfileSyncPromise = null;
    this.mlWorkerReady = false;
    this.mlWorkerReadinessPromise = null;
    await this.stopAudioBridge();
    await this.stopMlWorker();
  }
}

module.exports = {
  DesktopController,
};
