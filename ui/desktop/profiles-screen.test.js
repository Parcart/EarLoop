const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const uiRoot = path.join(__dirname, '..', 'src');

test('profile editor exposes the refined eight-channel mixer without a 3-column breakpoint', () => {
  const screen = fs.readFileSync(path.join(uiRoot, 'features', 'profiles', 'ProfilesScreen.tsx'), 'utf8');
  const fader = fs.readFileSync(path.join(uiRoot, 'features', 'profiles', 'ProfileFader.tsx'), 'utf8');
  const helpers = fs.readFileSync(path.join(uiRoot, 'lib', 'profile-editor.ts'), 'utf8');

  for (const key of ['subBass', 'bass', 'lowmid', 'warmth', 'presence', 'clarity', 'air', 'brightness']) {
    assert.match(helpers, new RegExp(`"${key}"`));
  }
  assert.match(screen, /grid-cols-2[^\n]*min-\[520px\]:grid-cols-4/);
  assert.doesNotMatch(screen, /grid-cols-3/);
  assert.match(fader, /role="slider"/);
  assert.match(fader, /event\.shiftKey \? \.01 : \.05/);
  assert.match(fader, /onDoubleClick=\{\(\) => onChange\(0\)\}/);
});

test('profile EQ keeps labels crisp and recalculates them from actual width', () => {
  const chart = fs.readFileSync(path.join(uiRoot, 'components', 'shared', 'EqChart.tsx'), 'utf8');
  assert.match(chart, /new ResizeObserver\(update\)/);
  assert.match(chart, /viewBox=\{`0 0 \$\{chart\.width\} \$\{chart\.height\}`\}/);
  assert.match(chart, /vectorEffect="non-scaling-stroke"/);
  assert.doesNotMatch(chart, /preserveAspectRatio="none"/);
});

test('profiles stay inside settings and do not create a separate navigation destination', () => {
  const sidebar = fs.readFileSync(path.join(uiRoot, 'components', 'layout', 'Sidebar.tsx'), 'utf8');
  const settings = fs.readFileSync(path.join(uiRoot, 'features', 'settings', 'SettingsScreen.tsx'), 'utf8');
  const prototype = fs.readFileSync(path.join(uiRoot, 'screens', 'EarloopUiPrototype.tsx'), 'utf8');
  assert.doesNotMatch(sidebar, /id: "profiles" as const/);
  assert.match(settings, /<ProfilesScreen/);
  assert.doesNotMatch(prototype, /screen === "profiles"/);
});

test('profile persistence separates update reasons and copies exact state for save-as-new', () => {
  const prototype = fs.readFileSync(path.join(uiRoot, 'screens', 'EarloopUiPrototype.tsx'), 'utf8');
  assert.match(prototype, /requestEngineCommand\("updateProfile"/);
  assert.match(prototype, /window\.setTimeout\(\(\) => \{[\s\S]*requestEngineCommand\("updateProfile"[\s\S]*\}, 520\)/);
  assert.match(prototype, /updateKind: "perceptual"/);
  assert.match(prototype, /preampAutoLocked: profileEditorPreampAutoLocked/);
  const saveAsNew = prototype.slice(prototype.indexOf('const handleSaveManagedProfileAsNew'), prototype.indexOf('const handleStartSessionTutorial'));
  assert.match(saveAsNew, /frequencies: \[\.\.\.profileEditorCurve\.frequencies\]/);
  assert.match(saveAsNew, /preampDb: profileEditorCurve\.preampDb/);
  assert.doesNotMatch(saveAsNew, /mapProfileParams/);
  assert.match(prototype, /Название не может быть пустым/);
});

test('preamp master is controlled, accessible, lockable, and supports the manual range', () => {
  const master = fs.readFileSync(path.join(uiRoot, 'features', 'profiles', 'PreampMaster.tsx'), 'utf8');
  assert.match(master, /const MIN_DB = -16/);
  assert.match(master, /const MAX_DB = 6/);
  assert.match(master, /role="slider"/);
  assert.match(master, /preampAutoLocked/);
  assert.match(master, /onPreampChange/);
  assert.match(master, /onLockToggle/);
  assert.match(master, /danger|positive/i);
});
