export type Screen = "home" | "settings" | "session";
export type ThemeMode = "dark" | "light" | "system";
export type ListeningTarget = "base" | "A" | "B";
export type SessionPhase = "idle" | "starting" | "ready";
export type PairKey = "A" | "B";
export type WavePreset = "compact" | "default" | "expanded";
export type WaveBackgroundMode = "dynamic" | "video";
export type WaveGlowMode = "off" | "cheap";
export type WaveQualityPreset = "optimized" | "legacy";
export type WaveRenderProfile = "home" | "reduced" | "paused";
export type WaveSettings = {
  backgroundMode: WaveBackgroundMode;
  glowMode: WaveGlowMode;
  qualityPreset: WaveQualityPreset;
};
export type AppVisibility = "visible" | "minimized" | "hidden" | "tray";
export type WindowInteraction = "idle" | "moving" | "resizing";

export type PerceptualParams = {
  bass: number;
  tilt: number;
  presence: number;
  air: number;
  lowmid: number;
  sparkle: number;
};

export type PairData = {
  id: PairKey;
  params: PerceptualParams;
  score: number;
  frequencies?: number[];
  eqDb?: number[];
  eq_db?: number[];
  preampDb?: number;
  preamp_db?: number;
  preampAutoLocked?: boolean;
  preamp_auto_locked?: boolean;
  points?: Array<{ freq: number; db: number }>;
  zContract?: number[];
  z_contract?: number[];
  debug?: Record<string, unknown>;
};

export type ProfileEditorParams = {
  subBass: number;
  bass: number;
  lowmid: number;
  warmth: number;
  presence: number;
  clarity: number;
  air: number;
  brightness: number;
};

export type PipelineConfig = {
  modelId: string;
  eqId: string;
  mapperId: string;
  generatorId?: string;
  strategyId?: string;
};

export type PipelineOption = {
  id: string;
  label: string;
};

export type PipelineCatalog = {
  models: PipelineOption[];
  eqs: PipelineOption[];
  mappers: PipelineOption[];
  generators: PipelineOption[];
  strategies: PipelineOption[];
};

export type SavedProfile = {
  id: string;
  name: string;
  params: PerceptualParams;
  pipelineConfig: PipelineConfig;
  frequencies?: number[];
  eqDb?: number[];
  preampDb?: number;
  preampAutoLocked?: boolean;
  zContract?: number[];
  metadata?: Record<string, unknown>;
};

export type AudioDevices = {
  input: string;
  output: string;
  sampleRate: string;
  channels: string;
};

export type RouteApplyStatus = "idle" | "applying" | "applied" | "failed";

export type AudioDeviceOption = {
  deviceId: string;
  endpointId?: string | null;
  label: string;
  kind: "input" | "output";
  isDefault: boolean;
  hostapi: string | null;
  maxInputChannels: number | null;
  maxOutputChannels: number | null;
  defaultSampleRate: string | null;
  compatibleDeviceIds?: string[];
  compatibleSampleRates?: string[];
  supportsLoopback?: boolean | null;
  loopbackInputDeviceId?: string | null;
  loopbackEndpointId?: string | null;
};
