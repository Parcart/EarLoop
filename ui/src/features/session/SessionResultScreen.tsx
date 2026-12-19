import { CheckCircle2 } from "lucide-react";

import { OnboardingTarget } from "@/features/onboarding/OnboardingTarget";
import { EqChart } from "@/components/shared/EqChart";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import type { ListeningTarget } from "@/lib/types/ui";

export type ResultSaveState = "pending" | "saving" | "saved";

type SessionResultScreenProps = {
  finalChoice: ListeningTarget;
  profileDraftName: string;
  saveNotice: string | null;
  resultProfileLabel: string;
  resultCurveValues: number[];
  resultCurveFrequencies?: number[];
  pairVersion: number;
  iteration: number;
  progress: number;
  onProfileDraftNameChange: (value: string) => void;
  onSaveProfile: () => void;
  onReturnToSession: () => void;
  onCancelSession: () => void;
  saveState: ResultSaveState;
  onGoHome?: () => void;
  sourceDescription?: string;
};

export function SessionResultScreen({
  profileDraftName,
  saveNotice,
  resultProfileLabel,
  resultCurveValues,
  resultCurveFrequencies,
  pairVersion,
  iteration,
  progress,
  onProfileDraftNameChange,
  onSaveProfile,
  onReturnToSession,
  onCancelSession,
  saveState,
  onGoHome,
  sourceDescription,
}: SessionResultScreenProps) {
  const saved = saveState === "saved";
  const saving = saveState === "saving";

  return (
    <section className="mx-auto w-full max-w-[1380px] px-[clamp(12px,3vw,42px)] py-[clamp(20px,4vw,48px)] text-left">
      <header className="mb-6">
        <div className="text-[10px] font-semibold uppercase tracking-[.18em] text-emerald-200/65">Новый профиль · {saved ? "сохранён" : "результат"}</div>
        <h1 className="mb-0 mt-2 text-[clamp(28px,4vw,42px)] font-semibold leading-tight tracking-[-.045em] text-white">Результат</h1>
        <p className="mt-2 text-sm text-white/44">Проверьте итоговую кривую и сохраните профиль под удобным названием.</p>
        {sourceDescription && <p className="mt-3 rounded-xl border border-cyan-200/14 bg-cyan-200/6 px-3 py-2 text-sm text-cyan-50/78">Источник: {sourceDescription}</p>}
      </header>

      <div className="grid min-w-0 gap-5 min-[900px]:grid-cols-[minmax(0,1.35fr)_minmax(280px,.65fr)]">
        <div className="min-w-0 space-y-5">
          <OnboardingTarget targetId="result-actions">
            <section className="rounded-[18px] border border-white/9 bg-[#0a0c12]/58 p-[clamp(16px,2vw,24px)] backdrop-blur-xl">
              <Label htmlFor="profile-name" className="mb-2 block text-xs font-medium text-white/58">Название профиля</Label>
              <div className="grid gap-3 sm:grid-cols-[minmax(0,1fr)_auto]">
                <Input id="profile-name" value={profileDraftName} maxLength={80} disabled={saved || saving} aria-invalid={saveNotice?.includes("назван") || undefined} onChange={(event) => onProfileDraftNameChange(event.target.value)} placeholder="Например, Ночной бас" className="h-11 min-w-0 rounded-xl border-white/9 bg-black/20 text-white placeholder:text-white/38 disabled:opacity-60" />
                {saved ? (
                  <Button type="button" className="h-11 rounded-xl bg-cyan-200 px-6 font-semibold text-[#061018] hover:bg-cyan-100" onClick={onGoHome}>На главный экран</Button>
                ) : (
                  <Button type="button" aria-label="Сохранить профиль" disabled={saving} className="h-11 rounded-xl bg-cyan-200 px-6 font-semibold text-[#061018] shadow-[0_12px_30px_rgba(56,189,248,.16)] hover:bg-cyan-100 focus-visible:ring-2 focus-visible:ring-cyan-100/70 disabled:cursor-wait disabled:opacity-65" onClick={onSaveProfile}>{saving ? "Сохраняем…" : "Сохранить профиль"}</Button>
                )}
              </div>
              {!saved && <div className="mt-3 grid grid-cols-2 gap-3">
                <Button type="button" variant="outline" aria-label="Вернуться к сравнению" disabled={saving} className="h-10 rounded-xl border-white/12 bg-white/4 text-white/78 hover:bg-white/8 hover:text-white disabled:opacity-45" onClick={onReturnToSession}>Вернуться к сравнению</Button>
                <Button type="button" variant="outline" disabled={saving} className="h-10 rounded-xl border-white/12 bg-white/4 text-white/78 hover:bg-white/8 hover:text-white disabled:opacity-45" onClick={onCancelSession}>Отмена</Button>
              </div>}
              {saveNotice && <p role="status" className="mt-3 text-sm text-cyan-100/82">{saveNotice}</p>}
            </section>
          </OnboardingTarget>

          <section className="min-w-0 rounded-[18px] border border-white/9 bg-[#0a0c12]/58 p-[clamp(14px,2vw,22px)] backdrop-blur-xl">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="text-[10px] uppercase tracking-[.14em] text-white/34">Выбранный профиль</div>
                <div className="mt-1 text-xl font-semibold tracking-[-.02em] text-white">{resultProfileLabel}</div>
              </div>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200/14 bg-emerald-200/7 px-3 py-1.5 text-[10px] font-semibold text-emerald-100/78">
                <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" /> готово к сохранению
              </span>
            </div>
            <EqChart values={resultCurveValues} frequencies={resultCurveFrequencies} accentShift={pairVersion + 11} variant="result" />
          </section>
        </div>

        <aside className="rounded-[18px] border border-white/9 bg-[#0a0c12]/48 p-[clamp(16px,2vw,22px)] backdrop-blur-xl min-[900px]:self-start">
          <h2 className="m-0 text-lg font-semibold text-white">Краткая сводка</h2>
          <div className="mt-4 grid gap-2 text-sm">
            <div className="flex items-center justify-between rounded-xl border border-white/5 bg-black/16 px-3 py-3 text-white/46"><span>Итераций</span><strong className="font-medium text-white/88">{iteration}</strong></div>
            <div className="flex items-center justify-between rounded-xl border border-white/5 bg-black/16 px-3 py-3 text-white/46"><span>Прогресс</span><strong className="font-medium text-white/88">{progress}%</strong></div>
            <div className="flex items-center justify-between gap-4 rounded-xl border border-white/5 bg-black/16 px-3 py-3 text-white/46"><span>Последний выбор</span><strong className="truncate font-medium text-white/88">{resultProfileLabel}</strong></div>
          </div>
        </aside>
      </div>
    </section>
  );
}
