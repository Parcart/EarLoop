const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const { DesktopController } = require('./desktop-controller');

const main = fs.readFileSync(path.join(__dirname, 'main.js'), 'utf8');
const preload = fs.readFileSync(path.join(__dirname, 'preload.js'), 'utf8');
const controller = fs.readFileSync(path.join(__dirname, 'desktop-controller.js'), 'utf8');

test('Electron singleton lock precedes controller construction and distinguishes duplicate launch intent', () => {
  assert.ok(main.indexOf('app.requestSingleInstanceLock()') < main.indexOf('new DesktopController({ app })'));
  assert.match(main, /if \(!ownsPrimaryInstance\) \{\s*app\.exit\(0\);/);
  assert.match(main, /app\.on\('second-instance',[\s\S]*commandLine\.includes\('--autostart'\)[\s\S]*showMainWindow\(\)/);
});

test('packaged autostart uses current executable, marker, desired preference, and hidden creation', () => {
  assert.match(main, /process\.argv\.includes\('--autostart'\)/);
  assert.match(main, /app\.isPackaged \|\| process\.platform !== 'win32'/);
  assert.match(main, /app\.getLoginItemSettings\(\{\s*path: process\.execPath,\s*args: \['--autostart'\]/);
  assert.match(main, /app\.setLoginItemSettings\(\{\s*openAtLogin: before\.desired,\s*path: process\.execPath,\s*args: \['--autostart'\]/);
  assert.match(main, /writeDesktopPreferences\(\{ launchAtLogin: desired \}\)/);
  assert.match(main, /show: !startedByAutostart/);
  assert.match(preload, /getLaunchAtLogin/);
  assert.match(preload, /saveLaunchAtLogin/);
});

test('window state is persisted and off-screen positions are rejected', () => {
  assert.match(main, /screen\.getAllDisplays\(\)\.some/);
  assert.match(main, /intersects\(x, y, width, height, display\.workArea\)/);
  assert.match(main, /win\.getNormalBounds\(\)/);
  assert.match(main, /maximized: win\.isMaximized\(\)/);
});

test('audio recovery retries persisted config without replacing it and reports one current condition', () => {
  const recoveryStart = controller.indexOf('async _recoverSavedAudioRoute()');
  const recoveryEnd = controller.indexOf('async shutdown()', recoveryStart);
  const recovery = controller.slice(recoveryStart, recoveryEnd);
  assert.match(recovery, /_requestMl\('get_engine_config'/);
  assert.match(recovery, /_requestAudio\('apply_engine_config', \{ config \}/);
  assert.doesNotMatch(recovery, /update_engine_config/);
  assert.match(recovery, /state: 'retrying'/);
  assert.match(recovery, /state: 'healthy'/);
  assert.match(recovery, /_syncAudioRuntimeProfile\('automatic_device_recovery'\)/);
});

test('audio recovery reapplies the saved route and resynchronizes the active processing state', async () => {
  const instance = new DesktopController({
    app: {
      isPackaged: false,
      getPath: () => process.cwd(),
    },
  });
  const config = { audio: { captureDeviceId: 'saved-input', outputDeviceId: 'saved-output' } };
  const audioRequests = [];
  instance._requestMl = async (command) => {
    assert.equal(command, 'get_engine_config');
    return config;
  };
  instance._requestAudio = async (command, payload) => {
    audioRequests.push({ command, payload });
    if (command === 'get_audio_status') return { status: 'device_unavailable', lastError: 'USB output unavailable' };
    return {
      status: 'applied',
      activeConfig: { captureDeviceId: 'saved-input', outputDeviceId: 'saved-output' },
    };
  };
  let syncReason = null;
  instance._syncAudioRuntimeProfile = async (reason) => { syncReason = reason; };

  await instance._recoverSavedAudioRoute();

  assert.deepEqual(audioRequests[1], { command: 'apply_engine_config', payload: { config } });
  assert.equal(syncReason, 'automatic_device_recovery');
  assert.equal(instance.getStatus().audioRecovery.state, 'healthy');
  assert.equal(instance.getStatus().audioRecovery.lastError, null);
});

test('close preference is the only X behavior source and recovery clears the one renderer issue', () => {
  const prototype = fs.readFileSync(path.join(__dirname, '..', 'src', 'screens', 'EarloopUiPrototype.tsx'), 'utf8');
  assert.match(main, /async function handleWindowClose[\s\S]*readCloseBehavior\(\) === 'tray'/);
  assert.doesNotMatch(main, /showMessageBox|hasChosenCloseBehavior|hasAskedCloseBehavior/);
  assert.match(prototype, /const \[transportIssue, setTransportIssue\] = useState<string \| null>\(null\)/);
  assert.match(prototype, /recovery\.state === "retrying"[\s\S]*setTransportIssue\(`audio-engine:/);
  assert.match(prototype, /recovery\.state !== "healthy"[\s\S]*setTransportIssue\(null\)/);
  assert.doesNotMatch(prototype, /setTransportIssue\(\(current\) => \[\.\.\.current/);
});

test('configured missing devices are preserved for recovery instead of selecting a permanent fallback', () => {
  const prototype = fs.readFileSync(path.join(__dirname, '..', 'src', 'screens', 'EarloopUiPrototype.tsx'), 'utf8');
  assert.match(prototype, /persistedDesiredAudioConfig = initialEngineStatus\.audioStatus\?\.desiredConfig \?\? initialEngineConfig\.audio/);
  assert.match(prototype, /initialUiSettings\.hasCompletedInitialAudioSetup\s*\? \(persistedDesiredAudioConfig\.captureDeviceId/);
  assert.match(prototype, /initialUiSettings\.hasCompletedInitialAudioSetup\s*\? persistedDesiredAudioConfig\.outputDeviceId/);
  assert.match(prototype, /initialCompatiblePair = initialUiSettings\.hasCompletedInitialAudioSetup\s*\? \{/);
});
