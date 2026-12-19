import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AudioLines, ChevronDown, Headphones, Sparkles } from "lucide-react";

import { OnboardingTarget } from "@/features/onboarding/OnboardingTarget";
import { useAppOnboardingContext } from "@/features/onboarding/useAppOnboarding";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { SESSION_DEFAULT_PROFILE_ID } from "@/lib/mock/profiles";
import sessionAppIcon from "../../../desktop/assets/earloop-app-icon.svg";

import type { PipelineCatalog, PipelineConfig, SavedProfile, SessionPhase } from "@/lib/types/ui";

type SessionStartScreenProps = {
  pipelineCatalog: PipelineCatalog;
  sessionPipelineConfig: PipelineConfig;
  comparisonSessionPhase: SessionPhase;
  sessionBaseProfileId: string;
  savedProfiles: SavedProfile[];
  showAdvancedConfig: boolean;
  sessionStartupStep: number;
  sessionStartupSteps: readonly string[] | undefined;
  audioRouteLabel: string;
  onPipelineConfigChange: (key: keyof PipelineConfig, value: string) => void;
  onSelectSessionBaseProfileId: (value: string) => void;
  onStart: () => void;
  onToggleAdvancedConfig: () => void;
};

const flowSteps = [
  { title: "Подготовка аудио", description: "Выберем основу и параметры новой сессии" },
  { title: "Сравнение вариантов", description: "Несколько коротких A/B-сравнений" },
  { title: "Готовый профиль", description: "Сохраним результат и применим его" },
];

export function SessionStartScreen({
  pipelineCatalog,
  sessionPipelineConfig,
  comparisonSessionPhase,
  sessionBaseProfileId,
  savedProfiles,
  showAdvancedConfig,
  sessionStartupStep,
  sessionStartupSteps,
  audioRouteLabel,
  onPipelineConfigChange,
  onSelectSessionBaseProfileId,
  onStart,
  onToggleAdvancedConfig,
}: SessionStartScreenProps) {
  const { currentStep, emitEvent, setActiveTargetId } = useAppOnboardingContext();
  const [setupManuallyVisible, setSetupVisible] = useState(false);
  const profiles = Array.isArray(savedProfiles) ? savedProfiles : [];
  const startupSteps = Array.isArray(sessionStartupSteps) ? sessionStartupSteps : [];

  const setupVisible = currentStep?.id === "session-open-setup"
    ? false
    : setupManuallyVisible || currentStep?.id === "session-base-profile" || currentStep?.id === "session-start";

  const pipelineFields: Array<{ key: keyof PipelineConfig; label: string; options: PipelineCatalog[keyof PipelineCatalog] }> = [
    { key: "modelId", label: "Модель", options: Array.isArray(pipelineCatalog?.models) ? pipelineCatalog.models : [] },
    { key: "eqId", label: "Эквалайзер", options: Array.isArray(pipelineCatalog?.eqs) ? pipelineCatalog.eqs : [] },
    { key: "mapperId", label: "Маппер", options: Array.isArray(pipelineCatalog?.mappers) ? pipelineCatalog.mappers : [] },
    { key: "generatorId", label: "Генератор кандидатов", options: Array.isArray(pipelineCatalog?.generators) ? pipelineCatalog.generators : [] },
    { key: "strategyId", label: "Стратегия", options: Array.isArray(pipelineCatalog?.strategies) ? pipelineCatalog.strategies : [] },
  ];

  if (comparisonSessionPhase === "starting") {
    return (
      <div className="grid min-h-full w-full place-items-center px-4 py-10">
        <div className="flex max-w-md flex-col items-center text-center">
          <motion.img
            src={sessionAppIcon}
            alt="EarLoop"
            className="h-[72px] w-[72px] object-contain"
            initial={{ opacity: 0.55 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.35, ease: "easeOut" }}
          />
          <strong className="mt-7 text-lg font-semibold text-white">Подготавливаем персонализацию</strong>
          <span className="mt-2 text-sm text-white/42">{startupSteps[Math.max(0, sessionStartupStep - 1)] ?? "Запускаем аудиокомпоненты…"}</span>
          <div className="mt-6 flex gap-2" aria-label="Прогресс запуска">
            {flowSteps.map((step, index) => (
              <span key={step.title} className={`h-1.5 w-10 rounded-full transition-colors ${index < sessionStartupStep ? "bg-cyan-200/75" : "bg-white/10"}`} />
            ))}
          </div>
        </div>
      </div>
    );
  }

  const setupStepButtonClass = "min-h-11 min-w-[88px] rounded-xl border border-cyan-100/35 bg-cyan-200 px-5 text-sm font-semibold text-[#061018] shadow-[0_8px_22px_rgba(56,189,248,.14)] transition hover:border-cyan-50/55 hover:bg-cyan-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-100/70 focus-visible:ring-offset-2 focus-visible:ring-offset-[#080b13] disabled:cursor-default disabled:opacity-55 max-[760px]:col-start-2 max-[760px]:justify-self-start";

  return (
    <div className="grid min-h-full w-full place-items-center px-6 py-[clamp(28px,5vh,64px)] max-[760px]:px-2.5 max-[760px]:py-4">
      <motion.section
        layout
        className={`w-full overflow-hidden rounded-3xl border border-white/10 bg-[linear-gradient(145deg,rgba(255,255,255,.027),transparent_38%),rgba(7,10,18,.64)] text-left shadow-[inset_0_1px_0_rgba(255,255,255,.025),0_32px_100px_rgba(0,0,0,.32),0_0_80px_rgba(59,130,246,.035)] backdrop-blur-[26px] transition-[max-width,box-shadow] duration-300 max-[760px]:rounded-2xl ${setupVisible ? "max-w-[920px] shadow-[inset_0_1px_0_rgba(255,255,255,.03),0_36px_110px_rgba(0,0,0,.36),0_0_90px_rgba(59,130,246,.045)]" : "max-w-[720px]"}`}
      >
        <div className="px-[38px] pb-[22px] pt-[38px] max-[760px]:px-5 max-[760px]:pb-[18px] max-[760px]:pt-[26px]">
          <div className="text-[10px] font-bold uppercase tracking-[.16em] text-cyan-200/76">Новый профиль</div>
          <h1 className="mb-0 mt-3 text-[clamp(34px,4.2vw,48px)] font-[620] leading-[1.08] tracking-[-.045em] text-white">Настроим звук под вас</h1>
          <p className="mt-[15px] max-w-[600px] text-[15px] leading-[1.5] text-white/68">Начнём с базового профиля, затем сравним несколько вариантов и сохраним результат.</p>
        </div>

        <div>
          <div className="grid gap-[9px] px-[38px] pb-9 max-[760px]:px-5 max-[760px]:pb-6">
            {flowSteps.map((step, index) => (
              <div key={step.title} className={`grid min-h-[64px] grid-cols-[32px_minmax(0,1fr)_auto] items-center gap-[13px] rounded-[13px] border px-3 py-2.5 transition max-[760px]:grid-cols-[30px_minmax(0,1fr)] ${index === 0 ? "border-cyan-200/28 bg-[linear-gradient(100deg,rgba(92,221,255,.08),rgba(158,115,255,.04)),rgba(255,255,255,.035)] text-white" : "border-white/10 bg-white/[.025] text-white/74"}`}>
                <span className={`grid h-[30px] w-[30px] place-items-center rounded-full border text-xs font-bold ${index === 0 ? "border-cyan-100/40 bg-cyan-200/12 text-cyan-50" : "border-white/12 bg-white/5 text-white/72"}`}>{index + 1}</span>
                <span className="min-w-0">
                  <strong className="block text-[15px] font-semibold leading-[1.3] text-current">{step.title}</strong>
                  <small className="mt-[3px] block text-xs leading-[1.4] text-white/58">{step.description}</small>
                </span>
                {index === 0 && !setupVisible && (
                  <OnboardingTarget targetId="session-setup-button">
                    <button
                      type="button"
                      data-onboarding-target="session-setup-button"
                      aria-label="Начать подготовку новой сессии"
                      className={setupStepButtonClass}
                      onClick={() => {
                        setSetupVisible(true);
                        emitEvent("session.setup.opened");
                      }}
                    >
                      Начать
                    </button>
                  </OnboardingTarget>
                )}
                {index === 0 && setupVisible && <button type="button" disabled className={setupStepButtonClass}>Открыто</button>}
              </div>
            ))}
          </div>

          <AnimatePresence initial={false}>
            {setupVisible && (
              <motion.div initial={{ opacity: 0, height: 0, y: -8 }} animate={{ opacity: 1, height: "auto", y: 0 }} exit={{ opacity: 0, height: 0, y: -8 }} transition={{ duration: .4, ease: [.2, .76, .2, 1] }} className="overflow-hidden border-t border-white/7">
                <div className="px-[38px] pb-9 pt-7 max-[760px]:px-5 max-[760px]:pb-[26px] max-[760px]:pt-[22px]">
                  <div className="mb-[22px] flex items-start justify-between gap-5">
                    <div>
                      <div className="text-[10px] font-bold uppercase tracking-[.16em] text-cyan-200/76">Основа новой сессии</div>
                      <h2 className="mb-0 mt-[7px] text-2xl font-[620] tracking-[-.03em] text-white">С чего начнём</h2>
                    </div>
                    <span className="inline-flex min-h-[26px] shrink-0 items-center whitespace-nowrap rounded-full border border-emerald-300/16 bg-emerald-300/7 px-2.5 text-[9px] font-bold text-emerald-100/84">Аудио готово</span>
                  </div>

                  <div className="grid gap-[14px] md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
                    <div className="min-w-0">
                      <Label className="mb-2 block text-[15px] font-semibold leading-[1.35] text-white/84">Базовый профиль</Label>
                      <div className="relative">
                        <span className="pointer-events-none absolute left-[13px] top-1/2 z-10 grid h-6 w-6 -translate-y-1/2 place-items-center rounded-lg bg-[linear-gradient(145deg,rgba(92,221,255,.12),rgba(158,115,255,.10)),rgba(255,255,255,.025)] text-white/76">
                          <AudioLines className="h-[15px] w-[15px]" aria-hidden="true" />
                        </span>
                      <Select
                        value={sessionBaseProfileId}
                        onOpenChange={(open) => {
                          setActiveTargetId(open ? "session-base-profile-dropdown" : "session-base-profile");
                          emitEvent("session.base-profile.interacted");
                        }}
                        onValueChange={(value) => {
                          onSelectSessionBaseProfileId(value);
                          setActiveTargetId("session-base-profile");
                          emitEvent("session.base-profile.interacted");
                        }}
                      >
                        <OnboardingTarget targetId="session-base-profile">
                          <SelectTrigger className="h-[52px] w-full rounded-[11px] border-white/12 bg-black/22 pl-[49px] text-sm leading-5 text-white shadow-none"><SelectValue /></SelectTrigger>
                        </OnboardingTarget>
                        <SelectContent className="border-white/10 bg-[#090b13] text-white">
                          <OnboardingTarget targetId="session-base-profile-dropdown">
                            <div>
                              <SelectItem value={SESSION_DEFAULT_PROFILE_ID}>С нуля</SelectItem>
                              {profiles.map((profile) => <SelectItem key={profile.id} value={profile.id}>{profile.name}</SelectItem>)}
                            </div>
                          </OnboardingTarget>
                        </SelectContent>
                      </Select>
                      </div>
                      <p className="mt-2 text-xs leading-[1.45] text-white/60">Новые варианты будут генерироваться относительно выбранного профиля.</p>
                    </div>

                    <div className="min-w-0">
                      <Label className="mb-2 block text-[15px] font-semibold leading-[1.35] text-white/84">Маршрут прослушивания</Label>
                      <div className="grid min-h-[52px] min-w-0 grid-cols-[32px_minmax(0,1fr)_auto] items-center gap-2.5 rounded-[11px] border border-white/12 bg-white/[.035] px-2.5 py-2">
                        <span className="grid h-[30px] w-[30px] place-items-center rounded-[9px] bg-white/[.035] text-white/68">
                          <Headphones className="h-[15px] w-[15px]" aria-hidden="true" />
                        </span>
                        <span className="min-w-0">
                          <strong className="block text-[13px] font-semibold leading-[1.35] text-white/88">Системный вывод</strong>
                          <small className="mt-[3px] block truncate text-[11px] leading-[1.4] text-white/58">{audioRouteLabel}</small>
                        </span>
                        <span className="text-[10px] font-bold text-emerald-200/85">Готово</span>
                      </div>
                    </div>
                  </div>

                  <button type="button" className="mt-4 flex min-h-[42px] w-full items-center justify-center gap-[9px] rounded-[11px] border border-white/10 bg-white/[.028] px-4 text-[13px] font-medium text-white/74 transition hover:border-white/16 hover:bg-white/6 hover:text-white/90" onClick={onToggleAdvancedConfig} aria-expanded={showAdvancedConfig}>
                    <ChevronDown className={`h-4 w-4 transition-transform ${showAdvancedConfig ? "rotate-180" : ""}`} aria-hidden="true" />
                    <span>Расширенные настройки</span>
                  </button>

                  <AnimatePresence initial={false}>
                    {showAdvancedConfig && (
                      <motion.div initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }} exit={{ opacity: 0, height: 0 }} className="overflow-hidden">
                        <div className="mt-2.5 rounded-[11px] border border-white/8 bg-[linear-gradient(145deg,rgba(255,255,255,.018),transparent_46%),rgba(0,0,0,.18)] p-4">
                          <p className="mb-4 text-[13px] leading-[1.5] text-white/64">Эти параметры влияют на генерацию кандидатов и итоговую обработку. Для обычного подбора можно оставить значения по умолчанию.</p>
                          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                          {pipelineFields.map((field) => (
                            <div key={field.key} className="min-w-0">
                              <Label className="mb-2 block text-xs font-medium text-white/62">{field.label}</Label>
                              <Select value={sessionPipelineConfig[field.key] ?? ""} onValueChange={(value) => onPipelineConfigChange(field.key, value)}>
                                <SelectTrigger className="h-10 w-full min-w-0 rounded-xl border-white/10 bg-black/20 text-[13px] text-white"><SelectValue /></SelectTrigger>
                                <SelectContent className="border-white/10 bg-[#090b13] text-white">
                                  {field.options.map((option) => <SelectItem key={option.id} value={option.id}>{option.label}</SelectItem>)}
                                </SelectContent>
                              </Select>
                            </div>
                          ))}
                          </div>
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>

                  <div className="mt-[18px] grid grid-cols-[auto_minmax(220px,1fr)] items-center gap-3 max-[760px]:grid-cols-1">
                    <button type="button" className="min-h-[46px] rounded-[11px] border border-white/10 bg-white/3 px-[18px] text-[13px] font-medium text-white/72 transition hover:border-white/16 hover:bg-white/6 hover:text-white/90 max-[760px]:order-2" onClick={() => setSetupVisible(false)}>Свернуть</button>
                    <OnboardingTarget targetId="session-start-button">
                      <Button
                        type="button"
                        data-onboarding-target="session-start-button"
                        aria-label="Запустить подбор звукового профиля"
                        className="h-12 w-full rounded-[11px] bg-cyan-200 px-7 text-[15px] font-semibold text-[#061018] shadow-[0_14px_36px_rgba(56,189,248,.18)] transition hover:-translate-y-0.5 hover:bg-cyan-100 focus-visible:ring-2 focus-visible:ring-cyan-100/70 focus-visible:ring-offset-2 focus-visible:ring-offset-[#080b13]"
                        onClick={() => {
                          emitEvent("session.start.clicked");
                          onStart();
                        }}
                      >
                        <Sparkles className="mr-2 h-4 w-4" aria-hidden="true" />
                        Запустить подбор
                      </Button>
                    </OnboardingTarget>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </motion.section>
    </div>
  );
}
