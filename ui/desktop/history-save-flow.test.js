const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const readUi = (relativePath) => fs.readFileSync(path.join(__dirname, '..', 'src', relativePath), 'utf8');

test('session start readability changes remain local and expose clear primary actions', () => {
  const source = readUi(path.join('features', 'session', 'SessionStartScreen.tsx'));
  const globalCss = readUi('index.css');

  assert.match(source, /text-\[15px\][^\n]*font-semibold[^\n]*leading-\[1\.3\]/);
  assert.match(source, /text-xs leading-\[1\.4\] text-white\/58/);
  assert.match(source, /aria-label="Начать подготовку новой сессии"/);
  assert.match(source, /min-h-11[^\n]*bg-cyan-200[^\n]*font-semibold[^\n]*text-\[#061018\]/);
  assert.match(source, />Базовый профиль<\/Label>/);
  assert.match(source, />Маршрут прослушивания<\/Label>/);
  assert.doesNotMatch(globalCss, /html\s*\{[^}]*font-size\s*:/s);
});

test('historical selection opens pending result without a confirmation dialog or immediate finalize', () => {
  const appSource = readUi(path.join('screens', 'EarloopUiPrototype.tsx'));
  const compareSource = readUi(path.join('features', 'session', 'SessionCompareScreen.tsx'));

  assert.match(compareSource, /Сохранить этот вариант/);
  assert.match(compareSource, /aria-label=\{isHistoryMode \? "Сохранить выбранный вариант из истории"/);
  assert.match(appSource, /const prepared = prepareHistoricalResult\(/);
  assert.match(appSource, /setResultSaveState\("pending"\)/);
  assert.doesNotMatch(appSource, /Завершить сессию вариантом из истории\?/);
  const prepareHandler = appSource.slice(appSource.indexOf('const handleRequestHistoricalFinish'), appSource.indexOf('const startNextPairGeneration'));
  assert.doesNotMatch(prepareHandler, /saveProfileFromSession/);
});

test('historical finalize happens only from Save profile and uses immutable reference metadata', () => {
  const appSource = readUi(path.join('screens', 'EarloopUiPrototype.tsx'));
  const resultSource = readUi(path.join('features', 'session', 'SessionResultScreen.tsx'));

  const saveHandler = appSource.slice(appSource.indexOf('const handleSaveProfile'), appSource.indexOf('const handleCancelSession'));
  assert.match(saveHandler, /completionReason: "history-selection"/);
  assert.match(saveHandler, /selectionSource: "history"/);
  assert.match(saveHandler, /sourceIteration: historicalSelection\.iteration/);
  assert.match(saveHandler, /sourcePairVersion: historicalSelection\.pairVersion/);
  assert.match(saveHandler, /sourceTarget: historicalSelection\.target/);
  assert.match(resultSource, /aria-label="Вернуться к сравнению"/);
  assert.match(resultSource, /aria-label="Сохранить профиль"/);
  assert.match(resultSource, /saveState === "saving"/);
  assert.match(resultSource, /maxLength=\{80\}/);
});

test('pending historical result and idempotency key are persisted for restart', () => {
  const settingsSource = readUi(path.join('lib', 'storage', 'ui-settings.ts'));
  const appSource = readUi(path.join('screens', 'EarloopUiPrototype.tsx'));

  assert.match(settingsSource, /pendingHistoricalResult:/);
  assert.match(settingsSource, /finalizationKey: string/);
  assert.match(appSource, /savedPendingHistoricalResult/);
  assert.match(appSource, /historicalFinalizationKeyRef/);
  assert.match(appSource, /profileDraftName,/);
  assert.match(appSource, /pendingRestorationValidatedRef/);
});
