import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

const source = await readFile(new URL("./setup.ts", import.meta.url), "utf8");
const compiled = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ES2020, target: ts.ScriptTarget.ES2020 },
}).outputText;
const setup = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`);

function device({
  deviceId,
  label,
  kind,
  hostapi = "Windows WASAPI",
  isDefault = false,
  supportsLoopback = kind === "output" && hostapi === "Windows WASAPI",
  loopbackEndpointId = null,
  maxInputChannels = kind === "input" ? 2 : 0,
  maxOutputChannels = kind === "output" ? 2 : 0,
}) {
  return {
    deviceId,
    label,
    kind,
    isDefault,
    hostapi,
    supportsLoopback,
    loopbackEndpointId,
    maxInputChannels,
    maxOutputChannels,
    defaultSampleRate: "48000",
    compatibleSampleRates: ["48000"],
  };
}

const cableRender = device({
  deviceId: "7",
  label: "CABLE Input (VB-Audio Virtual Cable)",
  kind: "output",
  loopbackEndpointId: "{cable-render-endpoint}",
});
const headphones = device({
  deviceId: "8",
  label: "Headphones (Razer USB Sound Card)",
  kind: "output",
  isDefault: true,
  loopbackEndpointId: "{razer-render-endpoint}",
});
const speakers = device({
  deviceId: "9",
  label: "Speakers",
  kind: "output",
  loopbackEndpointId: "{speakers-render-endpoint}",
});
const ordinaryMicrophone = device({
  deviceId: "10",
  label: "Microphone (Razer USB Sound Card)",
  kind: "input",
});
const legacyCable = device({
  deviceId: "2",
  label: "CABLE Output (VB-Audio Virtual Cable)",
  kind: "input",
  hostapi: "MME",
});

const catalog = {
  inputs: [ordinaryMicrophone, legacyCable],
  outputs: [headphones, cableRender, speakers],
  status: "ok",
  error: null,
};

test("Step 2 exposes WASAPI render loopback endpoints and one legacy MME fallback", () => {
  const options = setup.resolveOnboardingCaptureOptions(catalog);

  assert.equal(options[0].deviceId, cableRender.deviceId);
  assert.equal(options[0].recommended, true);
  assert.equal(options[0].captureSourceType, "render_loopback");
  assert.equal(options[0].transport, "WASAPI");
  assert.deepEqual(new Set(options.slice(1, -1).map((option) => option.deviceId)), new Set([headphones.deviceId, speakers.deviceId]));
  assert.equal(options.at(-1).deviceId, legacyCable.deviceId);
  assert.equal(options.at(-1).captureSourceType, "input");
  assert.equal(options.at(-1).transport, "MME");
  assert.equal(options.at(-1).legacy, true);
  assert.equal(options.some((option) => option.deviceId === ordinaryMicrophone.deviceId), false);
});

test("Step 3 keeps a conflicting physical render endpoint visible", () => {
  const outputs = setup.resolveOnboardingPhysicalOutputs(catalog);

  assert.deepEqual(outputs.map((option) => option.deviceId), [headphones.deviceId, speakers.deviceId]);
  assert.equal(setup.isAudioRouteDeviceConflict({
    catalog,
    captureDeviceId: headphones.deviceId,
    outputDeviceId: headphones.deviceId,
    captureSourceType: "render_loopback",
  }), true);
});

test("equivalent label and Core Audio endpoint representations are rejected", () => {
  assert.equal(setup.isAudioRouteDeviceConflict({
    catalog,
    captureDeviceId: headphones.label,
    outputDeviceId: headphones.deviceId,
    captureSourceType: "render_loopback",
  }), true);
  assert.equal(setup.isAudioRouteDeviceConflict({
    catalog,
    captureDeviceId: headphones.loopbackEndpointId,
    outputDeviceId: headphones.deviceId,
    captureSourceType: "render_loopback",
  }), true);
});

test("UI route resolver never preserves a render source as its own output", () => {
  const resolved = setup.resolveAudioPairWithAutoOutput({
    captureDeviceId: headphones.deviceId,
    outputDeviceId: headphones.deviceId,
    preferredOutputId: headphones.deviceId,
    catalog,
  });

  assert.equal(resolved.input, headphones.deviceId);
  assert.equal(resolved.output, speakers.deviceId);
  assert.equal(resolved.sampleRate, "48000");
});

test("route validation rejects equal resolved render endpoints", () => {
  const selectedCaptureSource = {
    deviceId: headphones.deviceId,
    label: headphones.label,
    displayLabel: headphones.label,
    sourceType: "render_loopback",
    supportState: "supported",
    isAvailable: true,
    isSupported: true,
    supportReason: null,
    hostapi: headphones.hostapi,
    device: headphones,
  };

  const result = setup.validateAudioRoute({
    catalog,
    selectedCaptureSource,
    selectedInput: null,
    selectedOutput: headphones,
    backendMode: "real",
    runtimeStatus: null,
  });

  assert.equal(result.valid, false);
  assert.match(result.reason, /не могут совпадать/);
});
