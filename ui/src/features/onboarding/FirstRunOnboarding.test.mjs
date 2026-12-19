import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const component = await readFile(new URL("./FirstRunOnboarding.tsx", import.meta.url), "utf8");
const styles = await readFile(new URL("./FirstRunOnboarding.css", import.meta.url), "utf8");
const prototype = await readFile(new URL("../../screens/EarloopUiPrototype.tsx", import.meta.url), "utf8");
const animatedWave = await readFile(new URL("../../components/shared/AnimatedWave.tsx", import.meta.url), "utf8");
const background = await readFile(new URL("../../components/shared/EarloopBackground.tsx", import.meta.url), "utf8");

test("every Step 3 particle follows an existing visible route path", () => {
  const routeIds = ["fr-r3a1", "fr-r3a2", "fr-r3b1", "fr-r3b2", "fr-r3c1", "fr-r3c2"];

  for (const routeId of routeIds) {
    assert.match(component, new RegExp(`<path[^>]+id="${routeId}"[^>]+stroke="#[0-9a-f]+"`, "i"));
    assert.match(component, new RegExp(`<mpath href="#${routeId}"`));
  }

  assert.match(styles, /\.route-detail-stroke\{[^}]*opacity:1[^}]*filter:none/);
  assert.match(styles, /\.route-detail-stroke\.support\{[^}]*stroke-width:1\.65[^}]*opacity:\.82/);
  assert.match(styles, /\.route-detail-lines \.route-particle\{filter:url\(#fr-r3pg\)\}/);
  assert.doesNotMatch(component, /\[first-run\]\[step4\]/);
});

test("Steps 2 and 3 share the stable dropdown and expose disabled route conflicts", async () => {
  const sharedSelect = await readFile(new URL("./OnboardingDeviceSelect.tsx", import.meta.url), "utf8");

  assert.match(component, /captureOptions\.length > 0/);
  assert.doesNotMatch(component, /captureOptions\.length > 1/);
  assert.match(component, /resolveOnboardingCaptureOptions\(props\.catalog\)/);
  assert.match(component, /resolveOnboardingPhysicalOutputs\(props\.catalog\)/);
  assert.equal(component.match(/<OnboardingDeviceSelect/g)?.length, 2);
  assert.match(component, /Нельзя выбрать — используется как источник перехвата/);
  assert.match(component, /disabledReason: disabled/);
  assert.match(sharedSelect, /aria-disabled=\{disabled\}/);
  assert.match(sharedSelect, /disabled=\{disabled\}/);
  assert.doesNotMatch(component, /catalog\.outputs\[\]\.isDefault/);
});

test("Step 6 stays in bypass until one confirmed launch transition", () => {
  assert.match(component, /ОБРАБОТКА ВЫКЛЮЧЕНА/);
  assert.match(component, /" · BYPASS"/);
  assert.doesNotMatch(component, /Запустить EarLoop/);
  assert.doesNotMatch(component, /Перейти в EarLoop/);
  assert.doesNotMatch(component, /HomePowerButton/);
  assert.match(component, /<button type="button" className=\{`earloop-power-button \$\{props\.activationActive/);
  assert.match(component, /disabled=\{launching \|\| !props\.selectedProfile\} onClick=\{\(\) => void launchEarLoop\(\)\}/);
  assert.match(component, /Нажмите, чтобы включить EarLoop/);
  assert.doesNotMatch(component, /кнопка питания/i);
  assert.match(styles, /\.step5 \.earloop-power-button\{cursor:pointer\}/);
  assert.match(styles, /\.step5 \.earloop-power-button:disabled\{cursor:wait\}/);
  assert.match(component, /await props\.onLaunch\(\)/);
  assert.match(component, /<fieldset className="card profile-card" disabled=\{launching\}/);
  assert.match(component, /className="secondary step5-back" disabled=\{launching\}/);
  assert.match(prototype, /const handleFirstRunProfileSelection = \(profileId: string\) => \{[\s\S]*?setSelectedProfile\(profileId\);[\s\S]*?\};/);

  const launchHandlerAt = prototype.indexOf("const handleFirstRunLaunch = async () =>");
  const selectProfileAt = prototype.indexOf('requestEngineCommand("setActiveProfile"', launchHandlerAt);
  const enableProcessingAt = prototype.indexOf('requestEngineCommand("setProcessingEnabled"', selectProfileAt);
  const confirmAppliedAt = prototype.indexOf("runtimeProfileStatus?.appliedToAudio");
  const activateWaveAt = prototype.indexOf("setFirstRunWaveActive(true)", enableProcessingAt);
  const completeAt = prototype.indexOf("completeFirstRun()", activateWaveAt);
  assert.ok(launchHandlerAt >= 0);
  assert.ok(selectProfileAt > launchHandlerAt);
  assert.ok(enableProcessingAt > selectProfileAt);
  assert.ok(confirmAppliedAt > enableProcessingAt);
  assert.ok(activateWaveAt > confirmAppliedAt);
  assert.ok(completeAt > activateWaveAt);
  assert.match(prototype, /window\.setTimeout\(resolve, 700\)/);
  assert.match(prototype, /requestEngineCommand\("setProcessingEnabled", \{\s*enabled: false,?\s*\}\)/);
});

test("onboarding inserts a six-dot behavior step without a heading subtitle", () => {
  assert.match(component, /aria-label=\{`Шаг \$\{step \+ 1\} из 6`\}/);
  assert.match(component, /\[0, 1, 2, 3, 4, 5\]\.map/);
  assert.match(component, /step="Шаг 5 · Поведение EarLoop" title="Настройте поведение EarLoop" \/>/);
  assert.doesNotMatch(component, /Последний шаг/);
  assert.match(component, /Запускать EarLoop вместе с Windows/);
  assert.match(component, /При автозапуске приложение открывается свёрнутым в трей/);
  assert.match(component, /value="tray" checked=\{behaviorCloseBehavior === "tray"\}/);
  assert.match(component, /value="quit" checked=\{behaviorCloseBehavior === "quit"\}/);
  assert.match(component, /await props\.onSaveBehavior/);
  assert.match(component, /setStep\(5\)/);
  assert.match(component, /step="Шаг 6 · Запуск"/);
  assert.match(prototype, /onSaveBehavior=\{handleFirstRunBehaviorSave\}/);
  assert.match(prototype, /saveCloseBehavior\?\.\(settings\.closeBehavior\)/);
  assert.match(prototype, /saveLaunchAtLogin\?\.\(settings\.launchAtLogin\)/);
});

test("inactive wave uses the existing animated off state without freezing", () => {
  assert.match(animatedWave, /opacity = scenePreset\.waveOpacity \* \(0\.48 \+ processingRef\.current\.mix \* 0\.52\)/);
  assert.match(animatedWave, /alpha = opacity \* \(0\.10 \+ style\.depthRatio \* 0\.52\);/);
  assert.match(animatedWave, /waveSpeedFactor = scenePreset\.waveSpeed \* \(0\.52 \+ processingRef\.current\.mix \* 0\.48\) \* playbackFactor/);
  assert.match(animatedWave, /lavaSpeedFactor = scenePreset\.lavaSpeed \* \(0\.52 \+ processingRef\.current\.mix \* 0\.48\) \* playbackFactor/);
  assert.doesNotMatch(animatedWave, /animation-play-state/);
  assert.doesNotMatch(background, /appVisible && enabled && !dynamicMode/);
  assert.match(styles, /\.step5\.is-inactive/);
  assert.match(styles, /\.step5\.is-activating/);
});

test("Step 2 popup is wider than its trigger and Step 4 copy is left aligned", () => {
  assert.match(styles, /\.capture-select \.options-panel\{[^}]*left:50%[^}]*right:auto[^}]*width:420px[^}]*max-width:calc\(100vw - 48px\)[^}]*translateX\(-50%\)/);
  assert.match(styles, /\.instruction>div:first-child\{text-align:left\}/);
});

test("Step 1 reads and renders the current Core Audio default output", () => {
  assert.match(component, /if \(step !== 0 && step !== 3\) return/);
  assert.match(component, /defaultRender\?\.label \?\? "Определяем устройство…"/);
});

test("onboarding state does not replace normal Home profile and processing handlers", () => {
  assert.match(prototype, /const handleHomeToggle = async \(\) => \{[\s\S]*?requestEngineCommand\("setProcessingEnabled", \{[\s\S]*?enabled: nextEnabled,[\s\S]*?applyMainRuntimeState\(nextMainState\);[\s\S]*?\};/);
  assert.match(prototype, /const handleActiveProfileChange = async \(profileId: string\) => \{[\s\S]*?requestEngineCommand\("setActiveProfile", \{[\s\S]*?profileId,[\s\S]*?applyMainRuntimeState\(nextMainState\);[\s\S]*?\};/);
  assert.match(prototype, /const waveProcessingEnabled = showFirstRunOnboarding[\s\S]*?: mainStateSnapshot\.processingEnabled;/);
  assert.match(prototype, /onSelectProfile=\{handleActiveProfileChange\}/);
  assert.match(prototype, /onToggleHome=\{handleHomeToggle\}/);
});

test("VITE_FORCE_AUDIO_SETUP_SCREEN forces FirstRunOnboarding instead of the legacy audio setup overlay", () => {
  assert.match(prototype, /const forceFirstRunOnboardingFromVite = viteEnv\?\.VITE_FORCE_AUDIO_SETUP_SCREEN === "1"/);
  assert.match(prototype, /useState\(forceFirstRunOnboardingFromVite\)/);
  assert.doesNotMatch(prototype, /forceAudioSetupScreen = Boolean\([\s\S]*?VITE_FORCE_AUDIO_SETUP_SCREEN[\s\S]*?\);/);
  assert.match(prototype, /const showFirstRunOnboarding = \(shouldShowAppOnboarding \|\| forceFirstRunOnboarding\)/);
});
