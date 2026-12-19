import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const read = (path) => readFile(new URL(path, import.meta.url), "utf8");
const [styles, compare, sidebar, home, onboardingStyles, settings, fader, preamp, prototype] = await Promise.all([
  read("./index.css"),
  read("./features/session/SessionCompareScreen.tsx"),
  read("./components/layout/Sidebar.tsx"),
  read("./features/home/HomeScreen.tsx"),
  read("./features/onboarding/FirstRunOnboarding.css"),
  read("./features/settings/SettingsScreen.tsx"),
  read("./features/profiles/ProfileFader.tsx"),
  read("./features/profiles/PreampMaster.tsx"),
  read("./screens/EarloopUiPrototype.tsx"),
]);

test("semantic controls and A/B cards suppress accidental text selection", () => {
  assert.match(styles, /button,[\s\S]*?\[role="button"\][\s\S]*?\[role="slider"\][\s\S]*?-webkit-user-select: none;[\s\S]*?user-select: none;/);
  assert.match(compare, /role="button"[\s\S]*?onDoubleClick=[\s\S]*?cursor-pointer select-none/);
  assert.match(compare, /onClick=\{preview\}/);
  assert.match(compare, /onCardDoubleClick\(item\.key\)/);
});

test("interactive application surfaces opt out without changing handlers", () => {
  assert.match(sidebar, /<aside[\s\S]*?select-none/);
  assert.match(home, /<section className="[^"]*select-none/);
  assert.match(onboardingStyles, /\.first-run-onboarding\{[^}]*-webkit-user-select:none;user-select:none/);
  assert.equal((settings.match(/cursor-pointer select-none/g) ?? []).length, 2);
  assert.match(fader, /min-w-0 select-none flex-col/);
  assert.match(preamp, /min-w-0 select-none flex-col/);
  assert.match(prototype, /h-\[38px\] shrink-0 select-none/);
});

test("editable and copy-oriented text remains selectable", () => {
  assert.match(styles, /input,[\s\S]*?textarea,[\s\S]*?\[contenteditable="true"\],[\s\S]*?pre,[\s\S]*?code,[\s\S]*?\.select-text[\s\S]*?user-select: text;/);
  assert.doesNotMatch(styles, /\*\s*\{[^}]*user-select:\s*none/);
  assert.doesNotMatch(prototype, /preventDefault\(\)[\s\S]*?selectstart/);
});
