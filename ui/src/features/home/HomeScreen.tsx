import { Activity } from "lucide-react";

import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

import type { SavedProfile, WavePreset } from "@/lib/types/ui";

const EARLOOP_LOGO_URL = `${import.meta.env.BASE_URL}earloop-logo-clean-white.svg`;

export function HomeProfileSelect({
  value,
  profiles,
  onValueChange,
  className = "",
}: {
  value: string;
  profiles: SavedProfile[];
  onValueChange: (value: string) => void;
  className?: string;
}) {
  return (
    <Select value={value} onValueChange={onValueChange}>
      <SelectTrigger
        aria-label="Выбрать активный профиль"
        className={`h-11 rounded-full border-white/10 bg-[#090c14]/44 px-5 text-[13px] font-semibold text-white/86 shadow-[inset_0_1px_0_rgba(255,255,255,.035),0_14px_34px_rgba(0,0,0,.18)] backdrop-blur-xl transition hover:border-white/15 hover:bg-white/7 focus-visible:ring-cyan-200/35 ${className}`}
      >
        <SelectValue />
      </SelectTrigger>
      <SelectContent className="z-[10080] rounded-2xl border-white/10 bg-[#070910]/96 text-white shadow-[0_26px_70px_rgba(0,0,0,.52)] backdrop-blur-2xl">
        {profiles.map((profile) => (
          <SelectItem key={profile.id} value={profile.id} className="rounded-xl">
            {profile.name}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

export function HomePowerButton({ isEnabled, onToggle }: { isEnabled: boolean; onToggle: () => void }) {
  return (
    <button
      type="button"
      aria-label={isEnabled ? "Выключить обработку" : "Включить обработку"}
      aria-pressed={isEnabled}
      onClick={onToggle}
      className={`earloop-power-button ${isEnabled ? "is-enabled" : "is-disabled"}`}
    >
      <img src={EARLOOP_LOGO_URL} alt="" aria-hidden="true" className="h-14 w-14 object-contain" />
    </button>
  );
}

type HomeScreenProps = {
  isEnabled: boolean;
  isPlaying: boolean;
  homeWavePreset: WavePreset;
  saveNotice: string | null;
  activeProfileName: string | null;
  selectedProfile: string;
  savedProfiles: SavedProfile[];
  showIntroHint: boolean;
  processingStatus: string | null;
  processingError: string | null;
  onSelectProfile: (value: string) => void;
  onToggleHome: () => void;
};

export function HomeScreen({
  isEnabled,
  saveNotice,
  activeProfileName,
  selectedProfile,
  savedProfiles,
  showIntroHint,
  processingStatus,
  processingError,
  onSelectProfile,
  onToggleHome,
}: HomeScreenProps) {
  const selectedName = activeProfileName
    ?? savedProfiles.find((profile) => profile.id === selectedProfile)?.name
    ?? "EarLoop";
  const routeReady = isEnabled && processingStatus !== "failed";

  return (
    <section className="relative grid h-full min-h-0 w-full select-none grid-rows-[1fr_auto] overflow-hidden px-[clamp(18px,3vw,44px)] py-[clamp(18px,3vw,40px)]">
      {saveNotice && (
        <div className="absolute left-1/2 top-4 z-20 w-[min(560px,calc(100%-32px))] -translate-x-1/2 rounded-full border border-cyan-200/16 bg-[#070a12]/62 px-4 py-2 text-center text-xs text-cyan-100 shadow-[0_16px_48px_rgba(0,0,0,.28)] backdrop-blur-2xl">
          {saveNotice}
        </div>
      )}

      <div className="flex min-h-0 flex-col items-center justify-center pb-6 text-center sm:pb-10">
        <div className="mb-2 text-[10px] font-semibold uppercase tracking-[.22em] text-white/40">Активный профиль</div>
        <h1 className="m-0 max-w-[min(820px,88vw)] text-[clamp(42px,7vw,92px)] font-[610] leading-[.94] tracking-[-.065em] text-white/96 [text-shadow:0_0_18px_rgba(255,255,255,.11),0_0_44px_rgba(118,222,255,.08),0_0_54px_rgba(184,116,255,.10),0_20px_60px_rgba(0,0,0,.48)]">
          {selectedName}
        </h1>

        <HomeProfileSelect value={selectedProfile} profiles={savedProfiles} onValueChange={onSelectProfile} className="mt-5 w-[min(290px,calc(100vw-120px))]" />

        <div className="mt-8 flex flex-col items-center">
          <HomePowerButton isEnabled={isEnabled} onToggle={onToggleHome} />
          <div className={`mt-5 text-xs font-semibold tracking-[.015em] transition-colors ${isEnabled ? "text-white/86" : "text-white/54"}`}>
            {isEnabled ? "Обработка включена" : "Обработка выключена"}
          </div>
          {showIntroHint && (
            <div className="mt-1.5 text-[10px] text-white/30">
              Нажмите, чтобы {isEnabled ? "выключить" : "включить"}
            </div>
          )}
        </div>

        {processingError && <p className="mt-5 max-w-xl text-sm text-red-200/85">{processingError}</p>}
      </div>

      <footer className="grid min-h-10 grid-cols-[1fr_auto] items-end gap-4">
        <div className="inline-flex min-h-9 w-fit items-center gap-2 rounded-full border border-white/9 bg-[#070910]/34 px-3.5 text-[10px] text-white/50 backdrop-blur-xl">
          <span className={`h-1.5 w-1.5 rounded-full ${routeReady ? "bg-emerald-300 shadow-[0_0_12px_rgba(102,227,189,.65)]" : "bg-white/30"}`} />
          <Activity className="h-3.5 w-3.5" aria-hidden="true" />
          {routeReady ? "Аудиомаршрут активен" : processingStatus ?? "Ожидание"}
        </div>
        <div className="pb-2 text-[10px] text-white/25">{__APP_VERSION__}</div>
      </footer>
    </section>
  );
}
