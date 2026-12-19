const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const settingsPath = path.join(__dirname, '..', 'src', 'features', 'settings', 'SettingsScreen.tsx');
const aboutPath = path.join(__dirname, '..', 'src', 'features', 'settings', 'AboutEarLoopCard.tsx');
const preloadPath = path.join(__dirname, 'preload.js');

test('About EarLoop is the final card in SettingsScreen', () => {
  const source = fs.readFileSync(settingsPath, 'utf8');
  const aboutIndex = source.lastIndexOf('<AboutEarLoopCard />');

  assert.ok(aboutIndex > source.lastIndexOf('Диагностика'));
  assert.ok(aboutIndex < source.lastIndexOf('</div>'));
});

test('About card exposes app metadata, runtime version loading, and a safe fallback', () => {
  const source = fs.readFileSync(aboutPath, 'utf8');

  assert.match(source, /Об EarLoop/);
  assert.match(source, /Parcart/);
  assert.match(source, /app\?\.getVersion/);
  assert.match(source, /__APP_VERSION__/);
  assert.match(source, /"dev"/);
  assert.match(source, /runtimeVersion\.trim\(\)/);
});

test('About actions use semantic destinations and accessible labels', () => {
  const source = fs.readFileSync(aboutPath, 'utf8');

  assert.match(source, /openExternalLink\("github"\)/);
  assert.match(source, /openExternalLink\("telegram"\)/);
  assert.match(source, /openExternalLink\("issues"\)/);
  assert.match(source, /aria-label="Открыть GitHub EarLoop"/);
  assert.match(source, /aria-label="Открыть Telegram EarLoop"/);
  assert.match(source, /aria-label="Сообщить о проблеме на GitHub"/);
  assert.match(source, /role="status"/);
});

test('preload exposes only version and semantic destination methods to the renderer', () => {
  const source = fs.readFileSync(preloadPath, 'utf8');

  assert.match(source, /getVersion: \(\) => ipcRenderer\.invoke\('app:get-version'\)/);
  assert.match(source, /openExternalLink: \(destination\) => ipcRenderer\.invoke\('app:open-external-link', destination\)/);
  assert.doesNotMatch(source, /shell\.openExternal/);
});
