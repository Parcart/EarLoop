import type { PerceptualParams, ProfileEditorParams, SavedProfile } from "@/lib/types/ui";

export const PROFILE_EDITOR_KEYS = [
  "subBass",
  "bass",
  "lowmid",
  "warmth",
  "presence",
  "clarity",
  "air",
  "brightness",
] as const satisfies readonly (keyof ProfileEditorParams)[];

export const PROFILE_EDITOR_META: Record<keyof ProfileEditorParams, { frequency: string }> = {
  subBass: { frequency: "45 Hz" },
  bass: { frequency: "120 Hz" },
  lowmid: { frequency: "350 Hz" },
  warmth: { frequency: "700 Hz" },
  presence: { frequency: "2.5 kHz" },
  clarity: { frequency: "5.5 kHz" },
  air: { frequency: "8 kHz+" },
  brightness: { frequency: "high − low shelf" },
};

const clamp = (value: number) => Math.max(-2, Math.min(2, Number.isFinite(value) ? value : 0));

export function editorParamsFromZContract(zContract?: number[]): ProfileEditorParams {
  const values = zContract?.length === 8 ? zContract : Array(8).fill(0);
  return Object.fromEntries(PROFILE_EDITOR_KEYS.map((key, index) => [key, clamp(values[index])])) as ProfileEditorParams;
}

export function editorParamsFromProfile(profile: SavedProfile): ProfileEditorParams {
  if (profile.zContract?.length === 8) return editorParamsFromZContract(profile.zContract);
  const { bass, tilt, presence, air, lowmid, sparkle } = profile.params;
  return editorParamsFromZContract([
    bass / 0.64 - tilt / 0.72,
    bass / 0.64 - tilt / 0.72,
    lowmid / 0.48,
    lowmid / 0.48,
    presence / 0.42,
    presence / 0.42,
    air / 0.42 + tilt / 0.72,
    sparkle / 0.38 + tilt / 0.72,
  ]);
}

export function editorParamsToZContract(params: ProfileEditorParams): number[] {
  return PROFILE_EDITOR_KEYS.map((key) => clamp(params[key]));
}

export function legacyParamsFromEditor(params: ProfileEditorParams): PerceptualParams {
  const z = editorParamsToZContract(params);
  return {
    bass: Number(Math.max(-1, Math.min(1, (z[0] + z[1]) * 0.32)).toFixed(2)),
    tilt: Number(Math.max(-1, Math.min(1, (z[6] + z[7] - z[0] - z[1]) * 0.18)).toFixed(2)),
    presence: Number(Math.max(-1, Math.min(1, z[4] * 0.42)).toFixed(2)),
    air: Number(Math.max(-1, Math.min(1, z[6] * 0.42)).toFixed(2)),
    lowmid: Number(Math.max(-1, Math.min(1, (z[2] + z[3]) * 0.24)).toFixed(2)),
    sparkle: Number(Math.max(-1, Math.min(1, z[7] * 0.38)).toFixed(2)),
  };
}
