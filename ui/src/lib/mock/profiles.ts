import type { PerceptualParams, PipelineCatalog, PipelineConfig, SavedProfile } from "@/lib/types/ui";

export const INITIAL_ITERATION = 12;
export const INITIAL_PROGRESS = 62;
export const DEFAULT_PROFILE_NAME = "Новый профиль";
export const SESSION_DEFAULT_PROFILE_ID = "__default__";

export const eqBands = [
  25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630,
  800, 1000, 1600, 2500, 4000, 6300, 10000, 16000,
];

export const mlpEqFrequencies = [
  20, 50, 83, 120, 159.5102997, 200.0437622, 254.0482178, 308.5627136,
  383, 443.8639832, 622.0435181, 798.0671387, 1000, 1485.9825439, 1875,
  2368.0808105, 3389.6481934, 4365.3632812, 6934.2607422, 8568.9951172,
  12000, 14000, 16000,
];

export const defaultProfileParams: PerceptualParams = {
  bass: 0.18,
  tilt: -0.08,
  presence: 0.24,
  air: 0.16,
  lowmid: -0.12,
  sparkle: 0.2,
};

export const defaultPipelineConfig: PipelineConfig = {
  modelId: "logistic-distance-preference-v6",
  eqId: "23-band-eq-v6",
  mapperId: "numpy-model-b-contract-controllable-mlp",
  generatorId: "contract-pair-generator-v6",
  strategyId: "phase_aware_feedback",
};

export const pipelineCatalog: PipelineCatalog = {
  models: [{ id: "logistic-distance-preference-v6", label: "Logistic Distance Preference v6" }],
  eqs: [{ id: "23-band-eq-v6", label: "23-band EQ" }],
  mappers: [{ id: "numpy-model-b-contract-controllable-mlp", label: "Contract 8D → 23-band mapper" }],
  generators: [{ id: "contract-pair-generator-v6", label: "Contract Pair Generator v6" }],
  strategies: [{ id: "phase_aware_feedback", label: "Phase-aware feedback" }],
};

export const profileParamMeta: Array<{ key: keyof PerceptualParams; label: string }> = [
  { key: "bass", label: "Bass" },
  { key: "tilt", label: "Tilt" },
  { key: "presence", label: "Presence" },
  { key: "air", label: "Air" },
  { key: "lowmid", label: "Low Mid" },
  { key: "sparkle", label: "Sparkle" },
];

export const sliderClassName =
  "[&>span:first-child]:h-2.5 [&>span:first-child]:bg-white/10 [&>span:first-child>span]:bg-violet-300 [&_[role=slider]]:h-4 [&_[role=slider]]:w-4 [&_[role=slider]]:border-violet-200 [&_[role=slider]]:bg-[#0b0c11] [&_[role=slider]]:shadow-[0_0_0_4px_rgba(196,181,253,0.18)]";

export const initialSavedProfiles: SavedProfile[] = [
  {
    id: "preset-bass-boost",
    name: "Усиление баса",
    params: { bass: 0.35, tilt: -0.2, presence: -0.03, air: 0.04, lowmid: -0.01, sparkle: -0.05 },
    pipelineConfig: { ...defaultPipelineConfig },
    frequencies: [...mlpEqFrequencies],
    eqDb: [2.16009, 6.160132, 6.405064, 5.597872, 4.121603, 2.671409, 1.368224, 0.635227, 0.229381, 0.156633, 0.220981, 0.243218, 0.129718, -0.102901, -0.208406, -0.211793, -0.135085, -0.124272, -0.096724, -0.02141, 0.110677, 0.091759, 0.017662],
    preampDb: -6.4,
  },
  {
    id: "preset-detail",
    name: "Детальный",
    params: { bass: 0.24, tilt: 0.04, presence: 0.02, air: 0.19, lowmid: -0.06, sparkle: 0.21 },
    pipelineConfig: { ...defaultPipelineConfig },
    frequencies: [...mlpEqFrequencies],
    eqDb: [-0.6234967, 2.3448784, 2.5299034, 1.8538134, 0.8676355, -0.1068525, -0.8810729, -1.3033159, -1.5201879, -1.4769313, -1.1680245, -0.7992615, -0.4231301, 0.2221359, 0.7599952, 1.3534325, 2.1269467, 2.7890449, 3.8467577, 4.5118136, 5.4120626, 5.7768416, 5.9182334],
    preampDb: -6.0,
    zContract: [0.4, 0.35, -0.15, -0.1, 0.05, 0.1, 0.45, 0.55],
  },
  {
    id: "preset-vocal-clarity",
    name: "Чёткий вокал",
    params: { bass: -0.06, tilt: 0.11, presence: 0.23, air: 0.09, lowmid: -0.02, sparkle: 0.07 },
    pipelineConfig: { ...defaultPipelineConfig },
    frequencies: [...mlpEqFrequencies],
    eqDb: [-0.756421, -1.915835, -1.765681, -1.476535, -1.35098, -1.243603, -1.150812, -1.057676, -0.91347, -0.727843, -0.255268, 0.159489, 0.596244, 1.460778, 2.111644, 2.786949, 3.562465, 3.936005, 3.775102, 3.450914, 2.948772, 2.773987, 2.673553],
    preampDb: -3.9,
  },
];

export const LEGACY_BUILTIN_PROFILE_IDS = new Set(["wave", "night", "soft", "preset-v-shape"]);
export const BUILTIN_PROFILE_IDS = new Set(initialSavedProfiles.map((profile) => profile.id));
