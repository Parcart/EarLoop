const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const { DesktopController } = require('./desktop-controller');

test('Electron package includes local main-process modules', () => {
  const packageJson = JSON.parse(
    fs.readFileSync(path.join(__dirname, 'package.json'), 'utf8'),
  );
  const packagedFiles = new Set(packageJson.build.files);

  assert.ok(packagedFiles.has('main.js'));
  assert.ok(packagedFiles.has('desktop-controller.js'));
  assert.ok(packagedFiles.has('worker-process-client.js'));
  assert.ok(packagedFiles.has('assets/**/*'));
  assert.equal(packageJson.build.win.icon, 'assets/earloop-app-icon.ico');
  assert.equal(packageJson.scripts.build, 'electron-builder --dir');
  assert.equal(packageJson.build.win.target, undefined);
  assert.ok(fs.existsSync(path.join(__dirname, 'assets', 'earloop-app-icon.ico')));
  assert.ok(fs.existsSync(path.join(__dirname, 'assets', 'earloop-app-icon.png')));
  assert.ok(fs.existsSync(path.join(__dirname, '..', '..', 'dist', 'driver', 'VBCABLE_Setup_x64.exe')));
  const mainSource = fs.readFileSync(path.join(__dirname, 'main.js'), 'utf8');
  assert.match(mainSource, /process\.arch === 'ia32' \? 'VBCABLE_Setup\.exe' : 'VBCABLE_Setup_x64\.exe'/);
  assert.match(mainSource, /await shell\.openPath\(installerPath\)/);
  assert.match(mainSource, /launchTarget: 'shell'/);
});

test('test package copies the unpacked Electron directory', () => {
  const packageScript = fs.readFileSync(path.join(__dirname, '..', '..', 'scripts', 'build_test_package.py'), 'utf8');
  assert.match(packageScript, /DESKTOP_UNPACKED_DIR = DESKTOP_DIST_DIR \/ "win-unpacked"/);
  assert.match(packageScript, /RELEASE_BASENAME = f"EarLoop-\{PROJECT_VERSION\}-win-x64"/);
  assert.match(packageScript, /FINAL_ZIP_PATH = RELEASE_DIR \/ f"\{RELEASE_BASENAME\}\.zip"/);
  assert.doesNotMatch(packageScript, /FINAL_ZIP_BASE\.with_suffix\("\.zip"\)/);
  assert.match(packageScript, /validate_project_versions\(\)/);
  assert.match(packageScript, /ensure_directory_is_not_in_use\(path\)/);
  assert.match(packageScript, /Закрыть EarLoop полностью/);
  assert.match(packageScript, /copy_tree_contents\(DESKTOP_UNPACKED_DIR, FINAL_DIR\)/);
  assert.match(packageScript, /root_dir=FINAL_DIR/);
  assert.match(packageScript, /PACKAGED_MAPPER_MODEL/);
  assert.match(packageScript, /github\.com\/Parcart\/EarLoop\/issues/);
  assert.match(packageScript, /"EarLoop\.exe" not in names/);
  assert.doesNotMatch(packageScript, /find_desktop_exe/);
});

test('desktop startup and background rendering use bounded resource budgets', () => {
  const controllerSource = fs.readFileSync(path.join(__dirname, 'desktop-controller.js'), 'utf8');
  const startupSource = fs.readFileSync(path.join(__dirname, '..', 'startup-source', 'startup.js'), 'utf8');
  const mainSource = fs.readFileSync(path.join(__dirname, 'main.js'), 'utf8');

  assert.match(controllerSource, /ML_WORKER_READY_TIMEOUT_MS = 60000/);
  assert.match(controllerSource, /AUDIO_WORKER_READY_TIMEOUT_MS = 120000/);
  assert.match(controllerSource, /AUDIO_PROFILE_SYNC_TIMEOUT_MS = 120000/);
  assert.match(startupSource, /1000 \/ 24/);
  assert.match(startupSource, /1000 \/ 12/);
  assert.match(startupSource, /devicePixelRatio \|\| 1, 1\.25/);
  assert.match(mainSource, /setBackgroundThrottling\(true\)/);
  assert.match(mainSource, /Перенести в трей/);
});

test('startup shell matches the border-only layout without a separate titlebar', () => {
  const splashSource = fs.readFileSync(path.join(__dirname, 'splash.html'), 'utf8');
  const startupCss = fs.readFileSync(path.join(__dirname, '..', 'startup-source', 'startup.css'), 'utf8');

  assert.doesNotMatch(splashSource, /startup-titlebar/);
  assert.doesNotMatch(splashSource, /data-window-(?:minimize|maximize|close)/);
  assert.match(startupCss, /border-radius: 9px/);
  assert.match(startupCss, /-webkit-app-region: drag/);
});

test('wave settings expose optimized and legacy quality presets', () => {
  const typesSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'lib', 'types', 'ui.ts'), 'utf8');
  const settingsSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'features', 'settings', 'SettingsScreen.tsx'), 'utf8');
  const waveSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'components', 'shared', 'AnimatedWave.tsx'), 'utf8');

  assert.match(typesSource, /WaveQualityPreset = "optimized" \| "legacy"/);
  assert.match(settingsSource, /Максимальная детализация/);
  assert.match(waveSource, /waveFps: 45/);
  assert.match(waveSource, /waveDpr: 1\.5/);
  assert.match(waveSource, /pointStep: 1/);
});

test('session stability prompt remains optional and reuses the packaged app icon', () => {
  const appSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'screens', 'EarloopUiPrototype.tsx'), 'utf8');
  const dialogSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'features', 'session', 'SessionStabilityDialog.tsx'), 'utf8');
  const startSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'features', 'session', 'SessionStartScreen.tsx'), 'utf8');

  assert.match(appSource, /stabilityPromptPending/);
  assert.match(appSource, /continueSession\(\{ decisionId:/);
  assert.match(appSource, /completionReason: "stable-profile"/);
  assert.match(dialogSource, /Профиль уже устойчив/);
  assert.match(dialogSource, /Продолжить/);
  assert.match(dialogSource, /Завершить и сохранить/);
  assert.match(dialogSource, /onEscapeKeyDown=\{\(event\) => event\.preventDefault\(\)\}/);
  assert.match(startSource, /desktop\/assets\/earloop-app-icon\.svg/);
  assert.doesNotMatch(startSource, /scale: \[/);
});

test('guided onboarding remains enabled while it navigates between screens', () => {
  const appSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'screens', 'EarloopUiPrototype.tsx'), 'utf8');
  const stepsSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'features', 'onboarding', 'app-onboarding.tsx'), 'utf8');
  const startScreenSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'features', 'session', 'SessionStartScreen.tsx'), 'utf8');

  assert.match(appSource, /enabled: appStartupPhase === "ready" && shouldShowAppOnboarding/);
  assert.doesNotMatch(appSource, /enabled: appStartupPhase === "ready" && screen === "home"/);
  assert.match(startScreenSource, /currentStep\?\.id === "session-base-profile"/);
  assert.match(startScreenSource, /setSetupVisible\(true\)/);
  for (const eventName of [
    'navigation.new-profile.clicked',
    'session.base-profile.interacted',
    'session.start.clicked',
    'session.compare.card.clicked',
    'session.finish.clicked',
  ]) {
    assert.match(stepsSource, new RegExp(eventName.replaceAll('.', '\\.')));
    assert.match(appSource + startScreenSource
      + fs.readFileSync(path.join(__dirname, '..', 'src', 'features', 'session', 'SessionCompareScreen.tsx'), 'utf8')
      + fs.readFileSync(path.join(__dirname, '..', 'src', 'components', 'layout', 'Sidebar.tsx'), 'utf8'), new RegExp(eventName.replaceAll('.', '\\.')));
  }
  assert.match(stepsSource, /id: "session-start"[\s\S]*?autoScroll: "smooth-center"/);
  assert.match(stepsSource, /id: "compare-feedback"[\s\S]*?type: "info"[\s\S]*?nextLabel: "Дальше"/);
  assert.match(stepsSource, /id: "compare-finish"[\s\S]*?autoScroll: "smooth-center"[\s\S]*?autoAdvanceOnComplete: true/);
  assert.doesNotMatch(stepsSource, /id: "result-screen"/);
});

test('desktop pauses animated backgrounds while the native window is moving or resizing', () => {
  const mainSource = fs.readFileSync(path.join(__dirname, 'main.js'), 'utf8');
  const preloadSource = fs.readFileSync(path.join(__dirname, 'preload.js'), 'utf8');
  const backgroundSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'components', 'shared', 'EarloopBackground.tsx'), 'utf8');
  const startupSource = fs.readFileSync(path.join(__dirname, '..', 'startup-source', 'startup.js'), 'utf8');

  assert.match(mainSource, /win\.on\('will-move'/);
  assert.match(mainSource, /win\.on\('will-resize'/);
  assert.match(mainSource, /hookWindowMessage\(WM_ENTERSIZEMOVE/);
  assert.match(mainSource, /hookWindowMessage\(WM_EXITSIZEMOVE/);
  assert.match(mainSource, /window-interaction-changed/);
  assert.match(preloadSource, /onInteractionChange/);
  assert.match(backgroundSource, /windowInteraction === "idle"/);
  assert.match(startupSource, /windowInteraction !== "idle"/);
});

test('window controls use full-height rectangular hit targets', () => {
  const appSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'screens', 'EarloopUiPrototype.tsx'), 'utf8');

  assert.match(appSource, /className="flex h-full items-stretch"/);
  assert.match(appSource, /h-full w-10 items-center justify-center rounded-none/);
});

test('desktop preferences persist onboarding and first-run audio setup state', () => {
  const mainSource = fs.readFileSync(path.join(__dirname, 'main.js'), 'utf8');
  const preloadSource = fs.readFileSync(path.join(__dirname, 'preload.js'), 'utf8');
  const settingsSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'lib', 'storage', 'ui-settings.ts'), 'utf8');
  const appSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'screens', 'EarloopUiPrototype.tsx'), 'utf8');

  assert.match(mainSource, /desktop-preferences:get-ui-settings-sync/);
  assert.match(mainSource, /writeDesktopPreferences\(\{ uiSettings \}\)/);
  assert.match(preloadSource, /preferences:[\s\S]*?getUiSettings:[\s\S]*?saveUiSettings:/);
  assert.match(settingsSource, /hasCompletedInitialAudioSetup: boolean/);
  assert.match(settingsSource, /window\.earloopDesktop\?\.preferences\?\.saveUiSettings/);
  assert.match(appSource, /forceAudioSetupScreen \|\| !hasCompletedInitialAudioSetup/);
  assert.match(appSource, /hasSeenAppOnboarding: true,[\s\S]*?appOnboardingVersion: APP_ONBOARDING_VERSION/);
});

test('UI, desktop and engine versions stay aligned', () => {
  const desktopPackage = JSON.parse(fs.readFileSync(path.join(__dirname, 'package.json'), 'utf8'));
  const uiPackage = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'package.json'), 'utf8'));
  const engineVersionSource = fs.readFileSync(path.join(__dirname, '..', '..', 'src', 'earloop', '__init__.py'), 'utf8');

  assert.equal(desktopPackage.version, '0.3.1-beta.1');
  assert.equal(uiPackage.version, desktopPackage.version);
  assert.match(engineVersionSource, /__version__ = "0\.3\.1-beta\.1"/);
});


function createController() {
  return new DesktopController({
    app: {
      isPackaged: false,
      getPath: () => process.cwd(),
      getAppPath: () => process.cwd(),
    },
  });
}


test('combined read-only state does not synchronize the runtime profile', async () => {
  const controller = createController();
  const audioCommands = [];
  controller._requestMl = async (command) => ({ command });
  controller._requestAudio = async (command) => {
    audioCommands.push(command);
    return { command };
  };

  await controller._getCombinedMainState();
  await controller._getCombinedEngineStatus();

  assert.deepEqual(audioCommands, [
    'get_audio_status',
    'get_runtime_profile_status',
    'get_audio_status',
    'get_runtime_profile_status',
  ]);
  assert.ok(!audioCommands.includes('sync_runtime_profile'));
});

test('default render endpoint command is routed read-only to the audio bridge', async () => {
  const controller = createController();
  const requests = [];
  const expected = {
    endpointId: '{render-endpoint-id}',
    deviceId: '{render-endpoint-id}',
    label: 'CABLE Input (VB-Audio Virtual Cable)',
    available: true,
    source: 'windows_core_audio_multimedia',
    error: null,
  };
  controller._requestAudio = async (command, payload) => {
    requests.push({ command, payload });
    return expected;
  };

  const result = await controller._routeEngineCommand('getDefaultRenderEndpoint', {});

  assert.deepEqual(requests, [{ command: 'get_default_render_endpoint', payload: {} }]);
  assert.deepEqual(result, expected);
});


test('startup profile synchronization is performed once', async () => {
  const controller = createController();
  let syncCount = 0;
  controller.ensureMlWorkerReady = async () => {};
  controller.ensureAudioBridgeWorkerReady = async () => {};
  controller._syncAudioRuntimeProfile = async () => {
    syncCount += 1;
  };

  await controller.ensureAudioBridgeReady();
  await controller.ensureAudioBridgeReady();

  assert.equal(syncCount, 1);
});

test('runtime profile synchronization receives the extended audio timeout', async () => {
  const controller = createController();
  const audioRequests = [];
  controller._requestMl = async (command) => command === 'get_engine_config'
    ? { defaults: { activeProfileId: 'profile-a' } }
    : [{ id: 'profile-a', name: 'Profile A' }];
  controller._requestAudio = async (command, payload, options) => {
    audioRequests.push({ command, payload, options });
    return {};
  };

  await controller._syncAudioRuntimeProfile('test');

  assert.equal(audioRequests.length, 1);
  assert.equal(audioRequests[0].command, 'sync_runtime_profile');
  assert.equal(audioRequests[0].options.timeoutMs, 120000);
});


test('session preview forwards the generated 23-band curve to audio runtime', async () => {
  const controller = createController();
  let audioPayload = null;
  controller._requestMl = async (command) => {
    if (command === 'resolve_session_preview_target') {
      return {
        params: { bass: 0, tilt: 0, presence: 0, air: 0, lowmid: 0, sparkle: 0 },
        label: 'A',
        frequencies: [100, 1000, 10000],
        eqDb: [-3, 6, 1],
        preampDb: 0,
        curveSource: 'session_pair_23_band',
      };
    }
    return { audio: { sampleRate: '48000', channels: '2' } };
  };
  controller._requestAudio = async (command, payload) => {
    if (command === 'fit_profile_curve') {
      assert.deepEqual(payload.eqDb, [-3, 6, 1]);
      return { actualPeakDb: 6.4, autoPreampDb: -6.9 };
    }
    assert.equal(command, 'apply_session_preview');
    audioPayload = payload;
    return { applyStatus: 'queued' };
  };

  await controller._routeEngineCommand('previewSessionTarget', { sessionId: 'session', target: 'A' });

  assert.deepEqual(audioPayload.frequencies, [100, 1000, 10000]);
  assert.deepEqual(audioPayload.eqDb, [-3, 6, 1]);
  assert.equal(audioPayload.curveSource, 'session_pair_23_band');
  assert.equal(audioPayload.preampDb, -6.9);
});

test('session preview preparation fits A and B sequentially without applying either target', async () => {
  const controller = createController();
  const requests = [];
  controller._requestMl = async (command, payload) => {
    if (command === 'get_engine_config') {
      requests.push('config');
      return { audio: { sampleRate: '48000', channels: '2' } };
    }
    assert.equal(command, 'resolve_session_preview_target');
    requests.push(`resolve:${payload.target}`);
    return {
      sessionId: payload.sessionId,
      iteration: payload.iteration,
      pairVersion: payload.pairVersion,
      frequencies: [100, 1000, 10000],
      eqDb: payload.target === 'A' ? [-3, 6, 1] : [2, -1, 4],
    };
  };
  controller._requestAudio = async (command, payload, options) => {
    assert.equal(command, 'fit_profile_curve');
    assert.equal(options.timeoutMs, 120000);
    requests.push(`fit:${payload.eqDb[0] === -3 ? 'A' : 'B'}`);
    return { autoPreampDb: -6.9 };
  };

  const result = await controller._routeEngineCommand('prepareSessionPreviews', {
    sessionId: 'session-1',
    iteration: 3,
    pairVersion: 7,
    targets: ['A', 'B'],
  });

  assert.deepEqual(requests, ['config', 'resolve:A', 'fit:A', 'resolve:B', 'fit:B']);
  assert.deepEqual(result, {
    sessionId: 'session-1',
    iteration: 3,
    pairVersion: 7,
    preparedTargets: ['A', 'B'],
    errors: [],
  });
});

test('duplicate preparation of the same pair shares one in-flight operation', async () => {
  const controller = createController();
  let fitCount = 0;
  controller._requestMl = async (command, payload) => command === 'get_engine_config'
    ? { audio: { sampleRate: '48000', channels: '2' } }
    : {
        sessionId: payload.sessionId,
        iteration: payload.iteration,
        pairVersion: payload.pairVersion,
        frequencies: [100, 1000, 10000],
        eqDb: [0, 1, 0],
      };
  controller._requestAudio = async (command) => {
    assert.equal(command, 'fit_profile_curve');
    fitCount += 1;
    await new Promise((resolve) => setImmediate(resolve));
    return { autoPreampDb: -1.5 };
  };
  const payload = {
    sessionId: 'session-1',
    iteration: 3,
    pairVersion: 7,
    targets: ['A', 'B'],
  };

  const [first, second] = await Promise.all([
    controller._routeEngineCommand('prepareSessionPreviews', payload),
    controller._routeEngineCommand('prepareSessionPreviews', payload),
  ]);

  assert.equal(fitCount, 2);
  assert.deepEqual(second, first);
});

test('renderer prepares the runtime current-pair identity instead of the top-level UI iteration', () => {
  const appSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'screens', 'EarloopUiPrototype.tsx'), 'utf8');

  assert.match(appSource, /function currentSessionPairIdentity\(snapshot: SessionSnapshot\)/);
  assert.match(appSource, /const currentPair = \[\.\.\.history\]\.reverse\(\)\.find\(\(item\) => item\.isCurrent\) \?\? history\[history\.length - 1\]/);
  assert.match(appSource, /requestEngineCommand\("prepareSessionPreviews", \{[\s\S]*?iteration: pairIdentity\.iteration,[\s\S]*?pairVersion: pairIdentity\.pairVersion/);
});

test('older profile fitting result cannot commit after a newer revision', async () => {
  const controller = createController();
  const commits = [];
  let releaseOldFit;
  const oldFit = new Promise((resolve) => { releaseOldFit = resolve; });
  controller._requestMl = async (command, payload) => {
    if (command === 'map_profile_params') {
      const marker = payload.zContract[0];
      return {
        params: { bass: 0, tilt: 0, presence: 0, air: 0, lowmid: 0, sparkle: 0 },
        frequencies: [100, 1000, 10000],
        eqDb: [marker, marker, marker],
        zContract: payload.zContract,
      };
    }
    if (command === 'get_engine_config') return { defaults: { activeProfileId: 'profile-a' }, audio: { sampleRate: '48000', channels: '2' } };
    if (command === 'update_profile') { commits.push(payload); return [{ id: 'profile-a' }]; }
    if (command === 'list_profiles') return [{ id: 'profile-a' }];
    throw new Error(`unexpected ML command ${command}`);
  };
  controller._requestAudio = async (command, payload) => {
    assert.equal(command, 'fit_profile_curve');
    if (payload.eqDb[0] === 1) await oldFit;
    return { autoPreampDb: payload.eqDb[0] === 1 ? -1.5 : -2.5 };
  };
  controller._syncAudioRuntimeProfile = async () => {};

  const oldRequest = controller._routeEngineCommand('updateProfile', { profileId: 'profile-a', updateKind: 'perceptual', zContract: [1, 0, 0, 0, 0, 0, 0, 0], preampAutoLocked: false });
  await new Promise((resolve) => setImmediate(resolve));
  const newRequest = controller._routeEngineCommand('updateProfile', { profileId: 'profile-a', updateKind: 'perceptual', zContract: [2, 0, 0, 0, 0, 0, 0, 0], preampAutoLocked: false });
  await newRequest;
  releaseOldFit();
  await oldRequest;

  assert.equal(commits.length, 1);
  assert.deepEqual(commits[0].eqDb, [2, 2, 2]);
  assert.equal(commits[0].preampDb, -2.5);
});

test('historical result preparation resolves an exact snapshot without touching audio', async () => {
  const controller = createController();
  const mlRequests = [];
  let audioRequestCount = 0;
  controller._requestMl = async (command, payload) => {
    mlRequests.push({ command, payload });
    return {
      iteration: 2,
      pairVersion: 7,
      target: 'base',
      label: 'Опорный вариант',
      params: { bass: 0, tilt: 0, presence: 0, air: 0, lowmid: 0, sparkle: 0 },
      frequencies: [100, 1000],
      eqDb: [1, -1],
    };
  };
  controller._requestAudio = async () => {
    audioRequestCount += 1;
  };

  const result = await controller._routeEngineCommand('prepareHistoricalResult', {
    sessionId: 'session-1',
    iteration: 2,
    pairVersion: 7,
    target: 'base',
  });

  assert.deepEqual(mlRequests, [{
    command: 'resolve_session_preview_target',
    payload: { sessionId: 'session-1', iteration: 2, pairVersion: 7, target: 'base' },
  }]);
  assert.equal(audioRequestCount, 0);
  assert.equal(result.sessionId, 'session-1');
  assert.equal(result.iteration, 2);
  assert.equal(result.pairVersion, 7);
  assert.equal(result.target, 'base');
});
