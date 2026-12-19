import { FolderOpen } from "lucide-react";

import { AudioSetupPanel } from "@/features/audio/AudioSetupPanel";
import { ProfilesScreen } from "@/features/profiles/ProfilesScreen";
import type { ProfileSaveStatus } from "@/features/profiles/ProfilesScreen";
import type { PreampValueOrigin } from "@/features/profiles/PreampMaster";
import { AboutEarLoopCard } from "@/features/settings/AboutEarLoopCard";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";

import type { AudioDevicesCatalog, EngineStatus } from "@/lib/api/engine.types";
import type { AudioDevices, PipelineCatalog, ProfileEditorParams, RouteApplyStatus, SavedProfile, ThemeMode, WaveSettings } from "@/lib/types/ui";

type SettingsScreenProps = {
  devices: AudioDevices;
  appliedDevices: AudioDevices | null;
  routeApplyStatus: RouteApplyStatus;
  routeApplyError: string | null;
  themeMode: ThemeMode;
  waveSettings: WaveSettings;
  closeBehavior: "tray" | "quit";
  launchAtLogin: boolean;
  audioDevicesCatalog: AudioDevicesCatalog;
  engineStatusSnapshot: EngineStatus;
  savedProfiles: SavedProfile[];
  selectedProfile: string;
  managedProfile: SavedProfile | null;
  profileEditorName: string;
  profileEditorParams: ProfileEditorParams;
  profileEditorCurveValues: number[];
  profileEditorCurveFrequencies: number[];
  profileEditorPreampDb: number;
  profileEditorPreampAutoLocked: boolean;
  profileEditorPreampOrigin: PreampValueOrigin;
  profileEditorCurvePending: boolean;
  profileEditorDirty: boolean;
  profileSaveStatus: ProfileSaveStatus;
  profileSaveError: string | null;
  pipelineCatalog: PipelineCatalog;
  onDeviceChange: (field: keyof AudioDevices, value: string) => void;
  onThemeModeChange: (value: ThemeMode) => void;
  onWaveSettingsChange: (settings: WaveSettings) => void;
  onCloseBehaviorChange: (value: "tray" | "quit") => void;
  onLaunchAtLoginChange: (value: boolean) => void;
  onRestartFirstRunOnboarding: () => void;
  onStartInteractiveTutorial: () => void;
  onRefreshAudioEnvironment: () => void;
  onOpenLogs: () => void;
  onSelectProfile: (value: string) => void;
  onProfileEditorNameChange: (value: string) => void;
  onProfileParamChange: (key: keyof ProfileEditorParams, value: number) => void;
  onPreampChange: (value: number) => void;
  onPreampLockToggle: () => void;
  onDeleteProfile: () => void;
  onResetProfile: () => void;
  onSaveAsNew: () => void;
};

export function SettingsScreen({
  devices,
  appliedDevices,
  routeApplyStatus,
  routeApplyError,
  themeMode,
  waveSettings,
  closeBehavior,
  launchAtLogin,
  audioDevicesCatalog,
  engineStatusSnapshot,
  savedProfiles,
  selectedProfile,
  managedProfile,
  profileEditorName,
  profileEditorParams,
  profileEditorCurveValues,
  profileEditorCurveFrequencies,
  profileEditorPreampDb,
  profileEditorPreampAutoLocked,
  profileEditorPreampOrigin,
  profileEditorCurvePending,
  profileEditorDirty,
  profileSaveStatus,
  profileSaveError,
  pipelineCatalog,
  onDeviceChange,
  onThemeModeChange,
  onWaveSettingsChange,
  onCloseBehaviorChange,
  onLaunchAtLoginChange,
  onRestartFirstRunOnboarding,
  onStartInteractiveTutorial,
  onRefreshAudioEnvironment,
  onOpenLogs,
  onSelectProfile,
  onProfileEditorNameChange,
  onProfileParamChange,
  onPreampChange,
  onPreampLockToggle,
  onDeleteProfile,
  onResetProfile,
  onSaveAsNew,
}: SettingsScreenProps) {
  return (
    <div className="mx-auto flex w-full max-w-[1600px] flex-col gap-6 text-left">
      <AudioSetupPanel
        title="Настройки аудиотракта"
        description="Выберите источник захвата и устройство вывода, затем проверьте готовность аудиомаршрута."
        devices={devices}
        appliedDevices={appliedDevices}
        audioDevicesCatalog={audioDevicesCatalog}
        engineStatus={engineStatusSnapshot}
        routeApplyStatus={routeApplyStatus}
        routeApplyError={routeApplyError}
        onDeviceChange={onDeviceChange}
        onRecheck={onRefreshAudioEnvironment}
      />

      <Card
        className="rounded-[28px] border border-white/10 bg-[#0b0c11] shadow-none transition-opacity duration-200"
      >
        <CardHeader>
          <CardTitle className="text-2xl text-white">Интерфейс</CardTitle>
          <CardDescription className="text-white/70">Персонализация внешнего вида и фоновой анимации EarLoop.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4 pb-5">
          <div className="space-y-3 rounded-2xl border border-white/10 bg-white/5 p-4">
            <div>
              <div className="font-medium text-white/88">Тема</div>
              <div className="text-sm text-white/68">Выбор светлой, тёмной темы или режима как на устройстве.</div>
            </div>
            <RadioGroup value={themeMode} onValueChange={(value) => onThemeModeChange(value as ThemeMode)} className="grid gap-3 md:grid-cols-3">
              {[
                ["light", "Светлая", "Всегда использовать светлую тему"],
                ["dark", "Тёмная", "Всегда использовать тёмную тему"],
                ["system", "Как на устройстве", "Следовать системной теме"],
              ].map(([value, label, description]) => (
                <label key={value} htmlFor={`theme-${value}`} className="flex cursor-pointer select-none items-start gap-3 rounded-2xl border border-white/12 bg-black/25 p-3 text-white transition hover:border-violet-300/35 hover:bg-white/5">
                  <RadioGroupItem value={value} id={`theme-${value}`} className="mt-0.5 border-slate-300 text-violet-300 data-[state=checked]:border-violet-300 data-[state=checked]:bg-violet-300" />
                  <div>
                    <div className="text-sm font-medium text-white">{label}</div>
                    <div className="mt-1 text-xs text-white/60">{description}</div>
                  </div>
                </label>
              ))}
            </RadioGroup>
          </div>

          <div className="space-y-4 rounded-2xl border border-white/10 bg-white/5 p-4">
            <div>
              <div className="font-medium text-white/88">Фоновая анимация</div>
              <div className="text-sm text-white/68">Настройте внешний вид и плавность фоновой волны.</div>
            </div>

            <div className="flex flex-col gap-3 rounded-2xl border border-white/10 bg-black/20 p-4 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <div className="text-sm font-medium text-white">Динамическая волна</div>
                <div className="mt-1 text-xs text-white/60">Живой фон плавно меняется вместе с состоянием обработки.</div>
              </div>
              <div className="flex items-center gap-3">
                <span className="text-xs text-white/55">{waveSettings.backgroundMode === "dynamic" ? "Включена" : "Выключена"}</span>
                <Switch
                  aria-label="Динамическая волна"
                  className="data-[state=checked]:bg-cyan-300 data-[state=unchecked]:bg-white/15"
                  checked={waveSettings.backgroundMode === "dynamic"}
                  onCheckedChange={(checked) => onWaveSettingsChange({
                    ...waveSettings,
                    backgroundMode: checked ? "dynamic" : "video",
                  })}
                />
              </div>
            </div>

            <div className="space-y-3 rounded-2xl border border-white/10 bg-black/20 p-4">
              <div>
                <div className="text-sm font-medium text-white">Качество анимации</div>
                <div className="mt-1 text-xs text-white/60">
                  Выберите баланс между плавностью интерфейса и детализацией волны.
                </div>
              </div>
              <RadioGroup
                value={waveSettings.qualityPreset}
                onValueChange={(value) => onWaveSettingsChange({
                  ...waveSettings,
                  qualityPreset: value as WaveSettings["qualityPreset"],
                })}
                className="grid gap-3 md:grid-cols-2"
                disabled={waveSettings.backgroundMode !== "dynamic"}
              >
                {[
                  ["optimized", "Сбалансированный", "Плавная анимация с умеренной нагрузкой"],
                  ["legacy", "Максимальная детализация", "Больше линий и более высокая частота обновления"],
                ].map(([value, label, description]) => (
                  <label key={value} htmlFor={`wave-quality-${value}`} className="flex cursor-pointer select-none items-start gap-3 rounded-2xl border border-white/12 bg-black/25 p-3 text-white transition hover:border-cyan-200/30 hover:bg-white/5 has-[:disabled]:cursor-not-allowed has-[:disabled]:opacity-40">
                    <RadioGroupItem value={value} id={`wave-quality-${value}`} className="mt-0.5 border-slate-300 text-cyan-200 data-[state=checked]:border-cyan-200 data-[state=checked]:bg-cyan-200" />
                    <div>
                      <div className="text-sm font-medium text-white">{label}</div>
                      <div className="mt-1 text-xs text-white/60">{description}</div>
                    </div>
                  </label>
                ))}
              </RadioGroup>
              {waveSettings.qualityPreset === "legacy" && waveSettings.backgroundMode === "dynamic" && (
                <div className="rounded-xl border border-amber-300/15 bg-amber-300/8 px-3 py-2 text-xs text-amber-100/75">
                  Повышенная детализация может увеличить нагрузку на видеокарту и расход энергии.
                </div>
              )}
            </div>

            <div className="flex flex-col gap-3 rounded-2xl border border-white/10 bg-black/20 p-4 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <div className="text-sm font-medium text-white">Свечение</div>
                <div className="mt-1 text-xs text-white/60">
                  {waveSettings.backgroundMode === "dynamic"
                    ? "Добавляет мягкое свечение вокруг линий волны."
                    : "Доступно только для динамической волны."}
                </div>
              </div>
              <div role="group" aria-label="Качество свечения" className="flex rounded-xl border border-white/10 bg-black/30 p-1">
                {(["off", "cheap"] as const).map((mode) => (
                  <button
                    key={mode}
                    type="button"
                    aria-pressed={waveSettings.glowMode === mode}
                    disabled={waveSettings.backgroundMode !== "dynamic"}
                    className="rounded-lg px-4 py-2 text-xs font-medium text-white/55 transition-colors hover:text-white disabled:cursor-not-allowed disabled:opacity-35 aria-pressed:bg-cyan-200 aria-pressed:text-[#061018]"
                    onClick={() => onWaveSettingsChange({ ...waveSettings, glowMode: mode })}
                  >
                    {mode === "off" ? "Выкл." : "Мягкое"}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </CardContent>
      </Card>

      <ProfilesScreen
        savedProfiles={savedProfiles}
        selectedProfile={selectedProfile}
        managedProfile={managedProfile}
        profileEditorName={profileEditorName}
        profileEditorParams={profileEditorParams}
        profileEditorCurveValues={profileEditorCurveValues}
        profileEditorCurveFrequencies={profileEditorCurveFrequencies}
        profileEditorPreampDb={profileEditorPreampDb}
        profileEditorPreampAutoLocked={profileEditorPreampAutoLocked}
        profileEditorPreampOrigin={profileEditorPreampOrigin}
        profileEditorCurvePending={profileEditorCurvePending}
        profileEditorDirty={profileEditorDirty}
        saveStatus={profileSaveStatus}
        saveError={profileSaveError}
        pipelineCatalog={pipelineCatalog}
        engineStatus={engineStatusSnapshot}
        onSelectProfile={onSelectProfile}
        onProfileEditorNameChange={onProfileEditorNameChange}
        onProfileParamChange={onProfileParamChange}
        onPreampChange={onPreampChange}
        onPreampLockToggle={onPreampLockToggle}
        onDeleteProfile={onDeleteProfile}
        onResetProfile={onResetProfile}
        onSaveAsNew={onSaveAsNew}
      />

      <Card
        className="rounded-[28px] border border-white/10 bg-[#0b0c11] shadow-none transition-opacity duration-200"
      >
        <CardHeader>
          <CardTitle className="text-2xl text-white">Обучение</CardTitle>
          <CardDescription className="text-white/70">Повторите первоначальную настройку или откройте подсказки по интерфейсу.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-3 pb-5">
          <div className="flex flex-col gap-4 rounded-[24px] border border-white/10 bg-white/5 p-4 md:flex-row md:items-center md:justify-between">
            <div>
              <div className="text-base font-medium text-white">Первоначальная настройка</div>
              <div className="mt-1 max-w-2xl text-sm text-white/60">
                Повторите настройку устройств, аудиомаршрута и поведения EarLoop.
              </div>
            </div>
            <Button
              variant="outline"
              className="rounded-2xl border-white/12 bg-white/5 text-white transition-colors hover:bg-white/10"
              onClick={onRestartFirstRunOnboarding}
            >
              Повторить настройку
            </Button>
          </div>
          <div className="flex flex-col gap-4 rounded-[24px] border border-white/10 bg-white/5 p-4 md:flex-row md:items-center md:justify-between">
            <div>
              <div className="text-base font-medium text-white">Интерактивное обучение</div>
              <div className="mt-1 max-w-2xl text-sm text-white/60">
                Покажите подсказки по созданию профиля, A/B-сравнению и сохранению результата.
              </div>
            </div>
            <Button
              className="rounded-2xl bg-cyan-300 text-slate-950 shadow-[0_12px_30px_rgba(56,189,248,0.22)] transition-colors hover:bg-cyan-200 active:bg-cyan-100"
              onClick={onStartInteractiveTutorial}
            >
              Запустить обучение
            </Button>
          </div>
        </CardContent>
      </Card>

      <Card className="rounded-[28px] border border-white/10 bg-[#0b0c11] shadow-none transition-opacity duration-200">
        <CardHeader>
          <CardTitle className="text-2xl text-white">Поведение приложения</CardTitle>
          <CardDescription className="text-white/70">Настройте поведение основного окна EarLoop.</CardDescription>
        </CardHeader>
        <CardContent className="pb-5">
          <div className="space-y-4">
          <div className="flex select-none flex-col gap-4 rounded-2xl border border-white/10 bg-white/5 p-4 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <div className="font-medium text-white/88">Запускать EarLoop вместе с Windows</div>
              <div className="mt-1 text-sm text-white/68">При автозапуске приложение открывается свёрнутым в трей.</div>
            </div>
            <Switch
              aria-label="Запускать EarLoop вместе с Windows"
              checked={launchAtLogin}
              onCheckedChange={onLaunchAtLoginChange}
              className="data-[state=checked]:bg-cyan-300 data-[state=unchecked]:bg-white/15"
            />
          </div>
          <div className="flex flex-col gap-4 rounded-2xl border border-white/10 bg-white/5 p-4 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <div className="font-medium text-white/88">При закрытии окна</div>
              <div className="mt-1 text-sm text-white/68">Определяет, что произойдёт при закрытии основного окна EarLoop.</div>
            </div>
            <Select value={closeBehavior} onValueChange={(value) => onCloseBehaviorChange(value as "tray" | "quit")}>
              <SelectTrigger className="h-10 w-full min-w-[250px] border-white/12 bg-black/25 text-white sm:w-auto">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="tray">Свернуть в системный трей</SelectItem>
                <SelectItem value="quit">Завершить работу</SelectItem>
              </SelectContent>
            </Select>
          </div>
          </div>
        </CardContent>
      </Card>

      <Card className="rounded-[28px] border border-white/10 bg-[#0b0c11] shadow-none">
        <CardHeader>
          <CardTitle className="text-2xl text-white">Диагностика</CardTitle>
          <CardDescription className="text-white/70">Журналы EarLoop автоматически ротируются и суммарно занимают не более примерно 100 МБ.</CardDescription>
        </CardHeader>
        <CardContent className="pb-5">
          <Button variant="outline" className="rounded-2xl border-white/10 bg-white/5 text-white hover:bg-white/10" onClick={onOpenLogs}>
            <FolderOpen className="mr-2 h-4 w-4" /> Открыть папку с логами
          </Button>
        </CardContent>
      </Card>

      <AboutEarLoopCard />
    </div>
  );
}
