import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const read = (path) => readFile(new URL(path, import.meta.url), "utf8");
const [prototype, settings, hook, overlay, steps, types, sessionStart, sessionCompare] = await Promise.all([
  read("../../screens/EarloopUiPrototype.tsx"),
  read("../settings/SettingsScreen.tsx"),
  read("./useAppOnboarding.tsx"),
  read("./OnboardingOverlay.tsx"),
  read("./app-onboarding.tsx"),
  read("./types.ts"),
  read("../session/SessionStartScreen.tsx"),
  read("../session/SessionCompareScreen.tsx"),
]);

test("Settings exposes independent first-run and interactive tutorial actions", () => {
  assert.match(settings, /onRestartFirstRunOnboarding: \(\) => void/);
  assert.match(settings, /onStartInteractiveTutorial: \(\) => void/);
  assert.match(settings, /Первоначальная настройка/);
  assert.match(settings, /Интерактивное обучение/);
  assert.match(settings, /onClick=\{onRestartFirstRunOnboarding\}/);
  assert.match(settings, /onClick=\{onStartInteractiveTutorial\}/);
  assert.doesNotMatch(settings, /onRestartAppOnboarding/);
});

test("interactive tutorial uses the existing hook without changing first-run completion", () => {
  assert.match(prototype, /const \[interactiveTutorialActive, setInteractiveTutorialActive\] = useState\(false\)/);
  assert.match(prototype, /useAppOnboarding\(\{[\s\S]*?enabled: interactiveTutorialActive/);
  assert.match(prototype, /onComplete: \(\) => \{\s*setInteractiveTutorialActive\(false\);\s*\}/);
  assert.match(prototype, /const handleStartInteractiveTutorial = \(\) => \{[\s\S]*?setScreen\("settings"\);[\s\S]*?setInteractiveTutorialActive\(true\);[\s\S]*?appOnboarding\.restart\(\);[\s\S]*?\};/);

  const handler = prototype.match(/const handleStartInteractiveTutorial = \(\) => \{([\s\S]*?)\n  \};/)?.[1] ?? "";
  assert.doesNotMatch(handler, /setForceFirstRunOnboarding|setFirstRunOnboardingStep|setHasCompletedInitialAudioSetup|setHasSeenAppOnboarding|setAppOnboardingVersion/);
});

test("manual first-run restart does not reset interactive tutorial completion flags", () => {
  const handler = prototype.match(/const handleRestartFirstRunOnboarding = \(\) => \{([\s\S]*?)\n  \};/)?.[1] ?? "";
  assert.match(handler, /setFirstRunOnboardingStep\(0\)/);
  assert.match(handler, /setForceFirstRunOnboarding\(true\)/);
  assert.doesNotMatch(handler, /setHasSeenAppOnboarding|setAppOnboardingVersion|setHasCompletedInitialAudioSetup/);
});

test("legacy session intro tutorial is absent from the user flow", () => {
  assert.doesNotMatch(prototype, /SessionIntroDialog|sessionTutorialMode|hasSeenSessionIntroPrompt/);
  assert.doesNotMatch(sessionStart, /sessionTutorialMode|Обучение\./);
  assert.doesNotMatch(sessionCompare, /sessionTutorialMode/);
});

test("disabling app onboarding closes and resets the existing state machine", () => {
  assert.match(hook, /if \(!enabled\) \{[\s\S]*?setActive\(false\);[\s\S]*?setCurrentStepCompleted\(false\);[\s\S]*?setActiveTargetId\(null\);[\s\S]*?return;/);
  assert.match(hook, /setActive\(true\);\s*setCurrentIndex\(0\);/);
});

test("base profile is optional and keeps the current selection without interaction", () => {
  const profileStep = steps.match(/id: "session-base-profile",([\s\S]*?)\n  \},/)?.[1] ?? "";
  assert.match(profileStep, /type: "info"/);
  assert.doesNotMatch(profileStep, /completeOn/);
  assert.match(sessionStart, /value=\{sessionBaseProfileId\}/);
  assert.match(sessionStart, /onValueChange=\{\(value\) => \{[\s\S]*?onSelectSessionBaseProfileId\(value\)/);
  assert.doesNotMatch(sessionStart, /useEffect/);
});

test("opening setup and launching selection are separate real UI actions", () => {
  assert.equal(steps.match(/\bid: "/g)?.length, 10);
  assert.match(types, /\| "session-setup-button"/);
  assert.match(types, /\| "session\.setup\.opened"/);

  const openStep = steps.match(/id: "session-open-setup",([\s\S]*?)\n  \},/)?.[1] ?? "";
  assert.match(openStep, /targetId: "session-setup-button"/);
  assert.match(openStep, /completeOn: \["session\.setup\.opened"\]/);
  assert.match(openStep, /autoAdvanceOnComplete: true/);
  assert.match(sessionStart, /currentStep\?\.id === "session-open-setup"\s*\? false\s*: setupManuallyVisible \|\| currentStep\?\.id === "session-base-profile" \|\| currentStep\?\.id === "session-start"/);

  const launchStep = steps.match(/id: "session-start",([\s\S]*?)\n  \},/)?.[1] ?? "";
  assert.match(launchStep, /targetId: "session-start-button"/);
  assert.match(launchStep, /completeOn: \["session\.start\.clicked"\]/);

  const setupButton = sessionStart.match(/<OnboardingTarget targetId="session-setup-button">([\s\S]*?)<\/OnboardingTarget>/)?.[1] ?? "";
  assert.match(setupButton, /data-onboarding-target="session-setup-button"/);
  assert.match(setupButton, /emitEvent\("session\.setup\.opened"\)/);
  assert.doesNotMatch(setupButton, /onStart\(/);

  const launchButton = sessionStart.match(/<OnboardingTarget targetId="session-start-button">([\s\S]*?)<\/OnboardingTarget>/)?.[1] ?? "";
  assert.match(launchButton, /data-onboarding-target="session-start-button"/);
  assert.match(launchButton, /emitEvent\("session\.start\.clicked"\)/);
  assert.match(launchButton, /onStart\(\)/);
});

test("interactive tutorial has the final ten-step order and informational ending", () => {
  const stepIds = [...steps.matchAll(/\bid: "([^"]+)"/g)].map((match) => match[1]);
  assert.deepEqual(stepIds, [
    "intro",
    "home-new-profile",
    "session-open-setup",
    "session-base-profile",
    "session-start",
    "compare-ab",
    "compare-previous-choice",
    "compare-feedback",
    "compare-history",
    "compare-finish",
  ]);

  const compareStep = steps.match(/id: "compare-ab",([\s\S]*?)\n  \},/)?.[1] ?? "";
  assert.match(compareStep, /двойным кликом по карточке/);

  const historyStep = steps.match(/id: "compare-history",([\s\S]*?)\n  \},/)?.[1] ?? "";
  assert.match(historyStep, /type: "info"/);
  assert.match(historyStep, /targetId: "compare-history"/);
  assert.doesNotMatch(historyStep, /completeOn|autoAdvanceOnComplete/);
  assert.match(sessionCompare, /<OnboardingTarget targetId="compare-history">/);
  assert.match(sessionCompare, /data-onboarding-target="compare-history"/);

  const finishStep = steps.match(/id: "compare-finish",([\s\S]*?)\n  \},/)?.[1] ?? "";
  assert.match(finishStep, /type: "info"/);
  assert.match(finishStep, /nextLabel: "Завершить обучение"/);
  assert.doesNotMatch(finishStep, /completeOn|autoAdvanceOnComplete/);
  assert.match(hook, /currentStep\.type === "info" && !currentStep\.completeOn\?\.length/);
  assert.match(overlay, /ШАГ \{currentIndex \+ 1\}\/\{appOnboardingSteps\.length\}/);
  assert.match(overlay, /disabled=\{!currentStepCompleted\}/);
});
