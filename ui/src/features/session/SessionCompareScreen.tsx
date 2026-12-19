import { AnimatePresence, motion } from "framer-motion";
import { AudioLines, CheckCircle2, ChevronLeft, ChevronRight, History, Sparkles } from "lucide-react";
import type { RefObject } from "react";

import { OnboardingTarget } from "@/features/onboarding/OnboardingTarget";
import { useAppOnboardingContext } from "@/features/onboarding/useAppOnboarding";
import { EqChart } from "@/components/shared/EqChart";
import { Button } from "@/components/ui/button";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { curveFromParams } from "@/lib/session/helpers";

import type { ListeningTarget, PairData, PairKey, PerceptualParams } from "@/lib/types/ui";
import type { SessionIterationSnapshot } from "@/lib/api/engine.types";

type SessionCompareScreenProps = {
  iteration: number;
  sessionBaseLabel: string;
  listeningTarget: ListeningTarget;
  isGeneratingPair: boolean;
  pairVersion: number;
  pairA: PairData;
  pairB: PairData;
  sessionBaseParams: PerceptualParams;
  paramsModalFor: PairKey | null;
  modalParams: PerceptualParams | null;
  feedback: string;
  previewApplyStatus: string | null;
  previewError: string | null;
  feedbackAnchorRef: RefObject<HTMLDivElement | null>;
  feedbackSectionRef: RefObject<HTMLDivElement | null>;
  onSelectListeningTarget: (target: ListeningTarget) => void;
  onCardDoubleClick: (target: PairKey) => void;
  onOpenParamsModal: (target: PairKey) => void;
  onCloseParamsModal: () => void;
  onFinish: () => void;
  onReject: () => void;
  onFeedbackChange: (value: string) => void;
  iterationHistory: SessionIterationSnapshot[];
  viewedIterationIndex: number;
  onViewIteration: (index: number) => void;
  onReturnToCurrent: () => void;
  onFinishHistorical: () => void;
  historicalResultPending?: boolean;
};

const feedbackOptions = [
  ["none", "Без дополнительного комментария"],
  ["more_bass", "Хочется больше баса"],
  ["less_harsh", "Слишком резко"],
  ["more_air", "Хочется больше воздуха"],
  ["warmer", "Сделать теплее"],
] as const;

export function SessionCompareScreen({
  iteration,
  sessionBaseLabel,
  listeningTarget,
  isGeneratingPair,
  pairVersion,
  pairA,
  pairB,
  sessionBaseParams,
  feedback,
  previewApplyStatus,
  previewError,
  feedbackAnchorRef,
  feedbackSectionRef,
  onSelectListeningTarget,
  onCardDoubleClick,
  onFinish,
  onReject,
  onFeedbackChange,
  iterationHistory,
  viewedIterationIndex,
  onViewIteration,
  onReturnToCurrent,
  onFinishHistorical,
  historicalResultPending = false,
}: SessionCompareScreenProps) {
  const { emitEvent } = useAppOnboardingContext();
  const currentIterationIndex = Math.max(0, iterationHistory.length - 1);
  const viewedSnapshot = iterationHistory[viewedIterationIndex] ?? iterationHistory[currentIterationIndex];
  const isHistoryMode = viewedIterationIndex !== currentIterationIndex;
  const viewedIteration = viewedSnapshot?.iteration ?? iteration;
  const currentListeningLabel = listeningTarget === "base" ? "опорный вариант" : `вариант ${listeningTarget}`;
  const displayPairA: PairData = viewedSnapshot ? { ...pairA, ...viewedSnapshot.A, id: "A" as const, score: viewedSnapshot.A.score ?? pairA.score } : pairA;
  const displayPairB: PairData = viewedSnapshot ? { ...pairB, ...viewedSnapshot.B, id: "B" as const, score: viewedSnapshot.B.score ?? pairB.score } : pairB;
  const displayBase = viewedSnapshot?.base;

  const resolvePairCurve = (pair: PairData) => {
    if (Array.isArray(pair.eqDb) && pair.eqDb.length > 0) return { values: pair.eqDb, frequencies: pair.frequencies };
    if (Array.isArray(pair.eq_db) && pair.eq_db.length > 0) return { values: pair.eq_db, frequencies: pair.frequencies };
    if (Array.isArray(pair.points) && pair.points.length > 0) {
      return { values: pair.points.map((point) => point.db), frequencies: pair.points.map((point) => point.freq) };
    }
    return { values: curveFromParams(pair.id, pairVersion + 1, sessionBaseParams), frequencies: undefined };
  };

  const cards = [
    { key: "A" as const, title: "Вариант A", pair: displayPairA },
    { key: "B" as const, title: "Вариант B", pair: displayPairB },
  ];

  return (
    <section className="mx-auto w-full max-w-[1480px] select-none px-[clamp(10px,2vw,28px)] py-[clamp(18px,2vw,28px)] text-left">
      <header className="mb-5 flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div className="min-w-0">
          <div className="text-[10px] font-semibold uppercase tracking-[.18em] text-cyan-200/65">Новый профиль · шаг 2</div>
          <h1 className="mb-0 mt-2 text-[clamp(25px,3vw,36px)] font-semibold leading-tight tracking-[-.04em] text-white">Сравните варианты</h1>
          <p className="mt-2 max-w-2xl text-sm leading-6 text-white/46">Один клик запускает прослушивание. Двойной клик принимает вариант и создаёт следующую пару.</p>
        </div>
        <div className="flex shrink-0 flex-wrap gap-2 text-[10px]">
          <OnboardingTarget targetId="compare-history">
            <div data-onboarding-target="compare-history" className="inline-flex items-center rounded-xl border border-white/8 bg-white/4">
              <button type="button" aria-label="Предыдущая итерация" disabled={viewedIterationIndex <= 0} onClick={() => onViewIteration(viewedIterationIndex - 1)} className="flex h-8 w-9 items-center justify-center text-white/70 disabled:opacity-25"><ChevronLeft className="h-4 w-4" /></button>
              <span className="min-w-32 text-center text-white/64">Итерация {viewedIterationIndex + 1} из {Math.max(1, iterationHistory.length)}</span>
              <button type="button" aria-label="Следующая итерация" disabled={viewedIterationIndex >= currentIterationIndex} onClick={() => onViewIteration(viewedIterationIndex + 1)} className="flex h-8 w-9 items-center justify-center text-white/70 disabled:opacity-25"><ChevronRight className="h-4 w-4" /></button>
            </div>
          </OnboardingTarget>
          <span className="rounded-full border border-white/8 bg-white/4 px-3 py-1.5 text-white/52">Основа: {sessionBaseLabel}</span>
          <span className="rounded-full border border-cyan-200/14 bg-cyan-200/7 px-3 py-1.5 text-cyan-100/78">Сейчас играет: {currentListeningLabel}</span>
        </div>
      </header>

      {isHistoryMode && <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-cyan-200/18 bg-cyan-200/7 px-4 py-3 text-sm text-white/70">
        <div><strong className="text-cyan-100"><History className="mr-2 inline h-4 w-4" />Просмотр истории · Итерация {viewedIteration}</strong><div className="mt-1 text-xs text-white/45">Завершённая итерация: варианты можно прослушать или выбрать как итоговый профиль.</div></div>
        <Button type="button" variant="outline" aria-label="Вернуться к текущей итерации" onClick={onReturnToCurrent} className="border-cyan-200/20 bg-cyan-200/8 text-cyan-50">Вернуться к текущей итерации</Button>
      </div>}

      {isHistoryMode && displayBase && <button type="button" aria-pressed={listeningTarget === "base"} onClick={() => onSelectListeningTarget("base")} className={`mb-4 flex w-full items-center justify-between rounded-2xl border p-4 text-left transition ${listeningTarget === "base" ? "border-cyan-200/45 bg-cyan-200/8" : "border-white/9 bg-white/3 hover:bg-white/5"}`}>
        <span><strong className="block text-white">Опорный вариант итерации</strong><span className="mt-1 block text-xs text-white/42">Вектор предпочтений перед сравнением A/B</span></span><span className="text-sm text-cyan-100">Прослушать</span>
      </button>}

      {previewError && <div className="mb-4 rounded-xl border border-red-300/16 bg-red-400/8 px-4 py-2 text-sm text-red-100/85">{previewError}</div>}

      <OnboardingTarget targetId="compare-cards">
        <div>
          <AnimatePresence mode="wait">
            <motion.div
              key={`pair-set-${pairVersion}`}
              initial={{ opacity: 0, y: 14 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -14 }}
              transition={{ duration: .36, ease: "easeOut" }}
              className="grid min-w-0 grid-cols-1 items-stretch gap-4 min-[761px]:grid-cols-2"
            >
              {cards.map((item, index) => {
                const active = listeningTarget === item.key;
                const curve = resolvePairCurve(item.pair);
                const preview = () => {
                  if (isGeneratingPair) return;
                  emitEvent("session.compare.card.clicked");
                  onSelectListeningTarget(item.key);
                };
                return (
                  <motion.div
                    key={`${item.key}-${pairVersion}`}
                    role="button"
                    tabIndex={isGeneratingPair ? -1 : 0}
                    aria-label={`Прослушать ${item.title}`}
                    aria-pressed={active}
                    aria-disabled={isGeneratingPair}
                    onClick={preview}
                    onDoubleClick={() => !isGeneratingPair && !isHistoryMode && onCardDoubleClick(item.key)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        preview();
                      }
                    }}
                    initial={{ opacity: 0, y: 18 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: index * .07, duration: .4, ease: "easeOut" }}
                    className={`group relative flex min-w-0 cursor-pointer select-none flex-col overflow-hidden rounded-[18px] border bg-[linear-gradient(180deg,rgba(255,255,255,.018),rgba(255,255,255,.006)),rgba(10,12,18,.62)] shadow-[inset_0_1px_0_rgba(255,255,255,.025),0_16px_40px_rgba(0,0,0,.18)] backdrop-blur-xl transition duration-200 hover:-translate-y-0.5 hover:border-cyan-200/18 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-200/32 ${active ? "border-cyan-200/55 shadow-[inset_0_0_34px_rgba(92,221,255,.025),0_0_0_1px_rgba(92,221,255,.13),0_18px_48px_rgba(0,0,0,.24),0_0_30px_rgba(92,221,255,.06)]" : "border-white/9"}`}
                  >
                    {isGeneratingPair && <motion.div className="pointer-events-none absolute inset-0 z-10 bg-[linear-gradient(110deg,transparent_20%,rgba(255,255,255,.055)_48%,transparent_76%)]" initial={{ x: "-120%" }} animate={{ x: "120%" }} transition={{ repeat: Infinity, duration: 1.15, ease: "linear" }} />}
                    <header className="flex min-w-0 items-start justify-between gap-4 border-b border-white/5 px-[clamp(16px,2vw,22px)] py-4">
                      <div className="min-w-0">
                        <h2 className="m-0 text-[17px] font-semibold tracking-[-.02em] text-white">{item.title}</h2>
                        <p className="mt-1 text-[10px] text-white/34">Нажмите для прослушивания</p>
                      </div>
                      <span className="shrink-0 rounded-full border border-white/7 bg-white/4 px-2.5 py-1.5 text-[10px] font-semibold text-white/64">score {item.pair.score.toFixed(2)}</span>
                      {isHistoryMode && viewedSnapshot?.selectedTarget === item.key && <span className="shrink-0 rounded-full border border-emerald-200/15 bg-emerald-200/8 px-2 py-1 text-[9px] text-emerald-100">Выбран ранее</span>}
                    </header>
                    <div className="flex min-w-0 flex-1 flex-col p-[clamp(12px,1.5vw,18px)]">
                      <EqChart values={curve.values} frequencies={curve.frequencies} accentShift={pairVersion + index} />
                      <div className="mt-3 flex min-h-7 items-center justify-end">
                        {active && <span className="inline-flex h-7 w-auto items-center whitespace-nowrap rounded-full border border-cyan-200/18 bg-cyan-200/9 px-2.5 text-[9px] font-bold uppercase tracking-[.05em] text-cyan-100">Выбран для прослушивания</span>}
                      </div>
                    </div>
                  </motion.div>
                );
              })}
            </motion.div>
          </AnimatePresence>
        </div>
      </OnboardingTarget>

      <OnboardingTarget targetId="compare-toolbar">
        <div className="sticky bottom-3 z-20 mt-4 grid grid-cols-1 gap-3 rounded-[18px] border border-white/8 bg-[#070910]/70 p-3 shadow-[0_18px_56px_rgba(0,0,0,.34)] backdrop-blur-2xl min-[560px]:grid-cols-2">
          <Button type="button" variant="outline" className={`h-11 rounded-xl border text-sm ${listeningTarget === "base" ? "border-cyan-200/22 bg-cyan-200/10 text-cyan-50 hover:bg-cyan-200/14" : "border-white/9 bg-white/3 text-white/76 hover:bg-white/7"}`} onClick={() => onSelectListeningTarget("base")}>
            <AudioLines className="mr-2 h-4 w-4" aria-hidden="true" /> Слушать прошлый выбор
          </Button>
          <OnboardingTarget targetId="finish-button">
            <Button type="button" variant="outline" aria-label={isHistoryMode ? "Сохранить выбранный вариант из истории" : "Завершить сравнение"} disabled={historicalResultPending} className="h-11 rounded-xl border-white/9 bg-white/3 text-white/76 hover:bg-white/7 disabled:cursor-wait disabled:opacity-55" onClick={() => { emitEvent("session.finish.clicked"); (isHistoryMode ? onFinishHistorical : onFinish)(); }}>
              <CheckCircle2 className="mr-2 h-4 w-4" aria-hidden="true" /> {isHistoryMode ? (historicalResultPending ? "Подготавливаем…" : "Сохранить этот вариант") : "Завершить"}
            </Button>
          </OnboardingTarget>
        </div>
      </OnboardingTarget>

      {!isHistoryMode && <><div ref={feedbackAnchorRef} className="my-6 flex items-center gap-3" aria-hidden="true">
        <div className="h-px flex-1 bg-white/7" />
        <span className="text-[9px] font-semibold uppercase tracking-[.2em] text-white/28">Обратная связь</span>
        <div className="h-px flex-1 bg-white/7" />
      </div>

      <OnboardingTarget targetId="feedback-panel">
        <section ref={feedbackSectionRef} className="rounded-[18px] border border-dashed border-white/9 bg-[#0a0c12]/52 p-[clamp(16px,2vw,24px)] backdrop-blur-xl">
          <h2 className="m-0 text-lg font-semibold text-white">Обратная связь</h2>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-white/46">Отметьте, чего не хватает. Текущий выбранный вариант станет основой следующей пары.</p>
          <div className="mt-5 grid min-w-0 gap-5 lg:grid-cols-2">
            <RadioGroup value={feedback} onValueChange={onFeedbackChange} className="grid min-w-0 gap-2">
              {feedbackOptions.map(([value, label]) => (
                <label key={value} htmlFor={`feedback-${value}`} className="flex min-h-11 min-w-0 cursor-pointer select-none items-center gap-3 rounded-xl border border-white/8 bg-black/16 px-3 text-sm text-white/74 transition hover:border-cyan-200/22 hover:bg-white/4">
                  <RadioGroupItem value={value} id={`feedback-${value}`} className="border-white/35 text-cyan-200 data-[state=checked]:border-cyan-200 data-[state=checked]:bg-cyan-200" />
                  <span className="min-w-0">{label}</span>
                </label>
              ))}
            </RadioGroup>
            <div className="flex flex-col gap-3">
              <Button type="button" variant="outline" className="h-11 w-full rounded-xl border-white/9 bg-white/3 text-white/78 hover:bg-white/7" onClick={() => { emitEvent("session.generate-next.clicked"); onReject(); }} disabled={isGeneratingPair}>
                <Sparkles className="mr-2 h-4 w-4" aria-hidden="true" /> {isGeneratingPair ? "Генерация…" : "Сгенерировать следующую пару"}
              </Button>
              <div className="rounded-xl border border-white/6 bg-black/18 p-4 text-sm leading-7 text-white/48">
                Активное прослушивание: <strong className="font-medium text-white/86">{currentListeningLabel}</strong><br />
                Причина: <strong className="font-medium text-cyan-100/80">{feedback === "none" ? "не указана" : feedback}</strong>
              </div>
              {previewApplyStatus && <div className="text-xs text-white/34">Preview: {previewApplyStatus}</div>}
            </div>
          </div>
        </section>
      </OnboardingTarget>
      </>}
    </section>
  );
}
