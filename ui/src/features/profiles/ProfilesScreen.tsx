import { AnimatePresence, motion } from "framer-motion";
import { AlertCircle, Check, ChevronDown, CircleCheck, CopyPlus, LoaderCircle, Pencil, RotateCcw, Trash2 } from "lucide-react";
import { Select as SelectPrimitive } from "radix-ui";
import { useState } from "react";
import type { ReactNode } from "react";

import { EqChart } from "@/components/shared/EqChart";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select, SelectTrigger, SelectValue } from "@/components/ui/select";
import { ProfileFader } from "@/features/profiles/ProfileFader";
import { PreampMaster } from "@/features/profiles/PreampMaster";
import type { PreampValueOrigin } from "@/features/profiles/PreampMaster";
import { PROFILE_EDITOR_KEYS, PROFILE_EDITOR_META } from "@/lib/profile-editor";

import type { EngineStatus } from "@/lib/api/engine.types";
import type { PipelineCatalog, ProfileEditorParams, SavedProfile } from "@/lib/types/ui";

export type ProfileSaveStatus = "idle" | "saving" | "saved" | "error";

const profileCardBaseClass = "relative flex min-h-[188px] flex-col overflow-visible rounded-[24px] border bg-[linear-gradient(180deg,rgba(19,22,31,.92),rgba(14,16,23,.88))] px-[22px] pb-6 pt-[22px] min-[431px]:min-h-[174px] min-[431px]:px-[26px] min-[431px]:py-6 min-[780px]:min-h-[178px]";
const profileCardTitleClass = "mb-[22px] text-[19px] font-bold leading-[normal] text-[#f4f6f9]";
const profileControlClass = "!h-16 w-full items-center gap-[14px] rounded-[18px] bg-[#090b10] px-[22px] py-0 text-[18px] font-normal leading-[normal] text-white shadow-none dark:bg-[#090b10]";
const profileHelperClass = "mt-[15px] min-h-5 text-[11px] leading-[1.45] text-white/45 [overflow-wrap:anywhere]";

function ProfileSelectContent({ children }: { children: ReactNode }) {
  return (
    <SelectPrimitive.Portal>
      <SelectPrimitive.Content
        position="popper"
        align="start"
        sideOffset={2}
        className="z-50 ml-[58px] w-[calc(var(--radix-select-trigger-width)-70px)] min-w-0 overflow-hidden rounded-[12px] border border-white/16 bg-[linear-gradient(180deg,#0b0e15_0%,#090c12_100%)] text-[#f2f4f7] shadow-[0_16px_36px_rgba(0,0,0,.46),inset_0_1px_0_rgba(255,255,255,.04)]"
      >
        <SelectPrimitive.Viewport className="p-1">{children}</SelectPrimitive.Viewport>
      </SelectPrimitive.Content>
    </SelectPrimitive.Portal>
  );
}

function ProfileSelectItem({ value, children }: { value: string; children: ReactNode }) {
  return (
    <SelectPrimitive.Item
      value={value}
      className="group/profile-item flex h-11 w-full cursor-default select-none items-center gap-3 rounded-lg px-[14px] text-sm text-[#f2f4f7] outline-none hover:bg-white/6 focus:**:!text-white data-[highlighted]:bg-white/6 data-[highlighted]:**:!text-white data-[state=checked]:bg-[rgba(181,134,255,.16)] data-[state=checked]:**:!text-white data-[state=checked]:data-[highlighted]:bg-[rgba(181,134,255,.16)]"
    >
      <SelectPrimitive.ItemText>
        <span className="text-[#f2f4f7] group-hover/profile-item:text-white group-data-[highlighted]/profile-item:text-white group-data-[state=checked]/profile-item:text-white">
          {children}
        </span>
      </SelectPrimitive.ItemText>
      <span className="ml-auto flex size-4 items-center justify-center text-[#9fd2ff] group-data-[highlighted]/profile-item:text-white group-data-[state=checked]/profile-item:text-[#9fd2ff]">
        <SelectPrimitive.ItemIndicator>
          <Check className="size-[15px]" />
        </SelectPrimitive.ItemIndicator>
      </span>
    </SelectPrimitive.Item>
  );
}

type ProfilesScreenProps = {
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
  saveStatus: ProfileSaveStatus;
  saveError: string | null;
  pipelineCatalog: PipelineCatalog;
  engineStatus: EngineStatus;
  onSelectProfile: (value: string) => void;
  onProfileEditorNameChange: (value: string) => void;
  onProfileParamChange: (key: keyof ProfileEditorParams, value: number) => void;
  onPreampChange: (value: number) => void;
  onPreampLockToggle: () => void;
  onDeleteProfile: () => void;
  onResetProfile: () => void;
  onSaveAsNew: () => void;
};

export function ProfilesScreen({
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
  saveStatus,
  saveError,
  pipelineCatalog,
  engineStatus,
  onSelectProfile,
  onProfileEditorNameChange,
  onProfileParamChange,
  onPreampChange,
  onPreampLockToggle,
  onDeleteProfile,
  onResetProfile,
  onSaveAsNew,
}: ProfilesScreenProps) {
  const [pipelineOpen, setPipelineOpen] = useState(false);
  const nameInvalid = profileEditorName.trim().length === 0;
  const resolvePipelineLabel = (options: PipelineCatalog[keyof PipelineCatalog], id?: string) => id ? options.find((option) => option.id === id)?.label ?? id : "—";
  const pipelineItems = managedProfile ? [
    ["Модель", resolvePipelineLabel(pipelineCatalog.models, managedProfile.pipelineConfig.modelId)],
    ["Эквалайзер", resolvePipelineLabel(pipelineCatalog.eqs, managedProfile.pipelineConfig.eqId)],
    ["Маппер", resolvePipelineLabel(pipelineCatalog.mappers, managedProfile.pipelineConfig.mapperId)],
    ["Генератор кандидатов", resolvePipelineLabel(pipelineCatalog.generators, managedProfile.pipelineConfig.generatorId)],
    ["Стратегия", resolvePipelineLabel(pipelineCatalog.strategies, managedProfile.pipelineConfig.strategyId)],
    ["Backend mode", engineStatus.backendMode ?? "unknown"],
    ["Runtime", engineStatus.audioStatus?.status ?? "—"],
    ["Источник кривой", String(managedProfile.metadata?.curveSource ?? "saved profile")],
  ] : [];

  return (
    <Card className="w-full gap-0 rounded-[28px] border border-white/10 bg-[#0b0c11]/96 p-4 text-left shadow-none sm:p-6">
      <header className="mb-6">
        <h2 className="m-0 text-[clamp(24px,3vw,31px)] font-semibold tracking-[-.025em] text-white">Профили</h2>
        <p className="mt-2 text-[14px] text-white/62">Выбери профиль, измени его название и параметры звучания.</p>
      </header>

      <div className="grid gap-5 min-[780px]:grid-cols-2 min-[1100px]:gap-[22px]">
        <div className={`${profileCardBaseClass} border-[rgba(194,133,255,.28)] shadow-[inset_0_1px_0_rgba(255,255,255,.03),0_14px_40px_rgba(0,0,0,.2),0_0_0_1px_rgba(194,133,255,.06)] before:absolute before:bottom-[18px] before:left-0 before:top-[18px] before:w-[3px] before:rounded-r-[3px] before:bg-[linear-gradient(180deg,rgba(206,141,255,.95),rgba(122,87,255,.35))] before:shadow-[0_0_20px_rgba(190,126,255,.28)]`}>
          <div className={profileCardTitleClass}>Профиль для редактирования</div>
          <Select value={selectedProfile} onValueChange={onSelectProfile}>
            <SelectTrigger className={`${profileControlClass} border-[rgba(183,123,255,.42)] hover:border-[rgba(183,123,255,.56)] hover:bg-[#090b10] focus-visible:border-[rgba(183,123,255,.42)] focus-visible:ring-0 [&>svg]:size-[18px] [&>svg]:text-[#dfe3e9] [&_[data-slot=select-value]]:flex-1 [&_[data-slot=select-value]]:text-left [&_[data-slot=select-value]]:text-[18px] [&_[data-slot=select-value]]:font-normal [&_[data-slot=select-value]]:leading-[normal] md:[&_[data-slot=select-value]]:text-[18px]`}>
              <span aria-hidden="true" className="shrink-0 text-[24px] leading-none text-[#b995ff]">◉</span>
              <SelectValue />
            </SelectTrigger>
            <ProfileSelectContent>
              {savedProfiles.map((profile) => (
                <ProfileSelectItem key={profile.id} value={profile.id}>{profile.name}</ProfileSelectItem>
              ))}
            </ProfileSelectContent>
          </Select>
          <p className={profileHelperClass}>Выбранный профиль можно настроить ниже.</p>
        </div>

        <div className={`${profileCardBaseClass} border-[rgba(157,205,255,.2)] shadow-[inset_0_1px_0_rgba(255,255,255,.03),0_14px_40px_rgba(0,0,0,.18)]`}>
          <div className={profileCardTitleClass}>Название профиля</div>
          <div className={`${profileControlClass} relative flex border-white/14 transition-[border-color,box-shadow] duration-200 focus-within:border-[rgba(183,123,255,.42)] ${nameInvalid ? "border-[rgba(255,111,115,.66)] shadow-[0_0_0_3px_rgba(255,111,115,.07)]" : ""}`}>
            <Input
              value={profileEditorName}
              aria-invalid={nameInvalid}
              aria-describedby="profile-name-help"
              onChange={(event) => onProfileEditorNameChange(event.target.value)}
              className="h-full min-w-0 flex-1 rounded-none border-0 bg-transparent p-0 text-[18px] font-normal leading-[normal] text-white shadow-none focus-visible:border-0 focus-visible:ring-0 aria-invalid:border-0 aria-invalid:ring-0 md:text-[18px] dark:bg-transparent"
            />
            <div className="pointer-events-none grid size-6 shrink-0 place-items-center text-white/46 opacity-[.92]">
              <AnimatePresence mode="wait" initial={false}>
                {saveStatus === "saved" && !nameInvalid ? <motion.span key="check" initial={{ scale: .65, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} exit={{ opacity: 0 }}><Check className="size-[17px] text-emerald-300" /></motion.span> : <motion.span key="pencil" animate={saveStatus === "saving" ? { x: [0, 2, 0], rotate: [0, -8, 0] } : {}} transition={{ repeat: saveStatus === "saving" ? Infinity : 0, duration: .65 }}><Pencil className="size-[17px]" /></motion.span>}
              </AnimatePresence>
            </div>
          </div>
          <p id="profile-name-help" className={`${profileHelperClass} ${nameInvalid ? "text-[#ff9a9e]" : ""}`}>{nameInvalid ? "Название не может быть пустым" : "Это название будет отображаться в вашей библиотеке."}</p>
        </div>
      </div>

      {managedProfile && <div className="mt-[18px] overflow-hidden rounded-[18px] border border-white/10 bg-[linear-gradient(180deg,rgba(20,23,30,.78),rgba(14,16,22,.70))]">
        <div className="flex flex-col gap-4 px-4 pb-3 pt-4 sm:flex-row sm:items-start sm:justify-between">
          <div><h3 className="m-0 text-[17px] font-semibold text-white/94">Эквалайзер профиля</h3><p className="mt-1 text-[12px] text-white/48">Текущая 23-полосная кривая, рассчитанная MLP mapper.</p></div>
          <div className="flex flex-wrap items-center gap-2 text-[11px]"><span className="rounded-full border border-cyan-200/16 bg-cyan-200/7 px-3 py-1.5 text-cyan-100/82">MLP · 23 полосы</span><span className="rounded-full border border-violet-300/18 bg-violet-300/7 px-3 py-1.5 text-violet-100/82">Preamp · {profileEditorPreampDb.toFixed(1)} dB</span>{profileEditorCurvePending && <LoaderCircle className="h-4 w-4 animate-spin text-white/40" />}</div>
        </div>
        <div className="px-3 pb-5 sm:px-5"><EqChart values={profileEditorCurveValues} frequencies={profileEditorCurveFrequencies} accentShift={7} variant="profile" /></div>

        <div className="border-t border-white/8 px-3 py-5 sm:px-4">
          <h3 className="m-0 text-[17px] font-semibold text-white/94">Параметры</h3>
          <div className="mx-auto mt-4 w-full max-w-[980px] overflow-visible rounded-2xl border border-white/10 bg-white/8">
            <div className="grid grid-cols-[188px_minmax(0,1fr)] gap-px overflow-visible bg-white/7 max-[760px]:grid-cols-[150px_minmax(0,1fr)] max-[560px]:grid-cols-1">
              <PreampMaster preampDb={profileEditorPreampDb} preampAutoLocked={profileEditorPreampAutoLocked} origin={profileEditorPreampOrigin} onPreampChange={onPreampChange} onLockToggle={onPreampLockToggle} />
              <div className="grid grid-cols-2 gap-px min-[520px]:grid-cols-4 max-[560px]:grid-cols-2">
                {PROFILE_EDITOR_KEYS.map((key) => <ProfileFader key={key} label={key} frequency={PROFILE_EDITOR_META[key].frequency} value={profileEditorParams[key]} onChange={(value) => onProfileParamChange(key, value)} />)}
              </div>
            </div>
          </div>

          <div className="mx-auto mt-3 flex w-full max-w-[800px] flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <Button variant="ghost" className="justify-start px-1 text-red-300/78 hover:bg-transparent hover:text-red-200" onClick={onDeleteProfile} disabled={savedProfiles.length <= 1}><Trash2 />Удалить профиль</Button>
            <div className="flex flex-wrap items-center gap-2.5 sm:justify-end">
              <Button variant="outline" className="border-violet-300/18 bg-violet-300/7 text-violet-100 hover:bg-violet-300/12" onClick={onSaveAsNew} disabled={nameInvalid || profileEditorDirty || profileEditorCurvePending || saveStatus === "saving"}><CopyPlus />Сохранить как новый</Button>
              <Button variant="outline" className="border-white/10 bg-white/4 text-white/78 hover:bg-white/8" onClick={onResetProfile}><RotateCcw />Сбросить изменения</Button>
              <div className={`flex min-h-8 items-center gap-2 px-1 text-[12px] ${saveStatus === "error" ? "text-red-300" : saveStatus === "saving" ? "text-cyan-100/80" : "text-white/52"}`}>
                {saveStatus === "saving" ? <LoaderCircle className="h-4 w-4 animate-spin" /> : saveStatus === "error" ? <AlertCircle className="h-4 w-4" /> : <CircleCheck className={`h-4 w-4 ${saveStatus === "saved" ? "text-emerald-300" : "text-white/35"}`} />}
                <span>{saveStatus === "saving" ? "Сохраняем…" : saveStatus === "error" ? saveError ?? "Не удалось сохранить" : "Профиль сохранён"}</span>
              </div>
            </div>
          </div>
        </div>
      </div>}

      <div className="mt-3 overflow-hidden rounded-[14px] border border-white/10 bg-white/[.025]">
        <button type="button" className="flex w-full items-center justify-between gap-4 px-5 py-4 text-left transition hover:bg-white/[.025] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-cyan-200/25" onClick={() => setPipelineOpen((open) => !open)} aria-expanded={pipelineOpen}>
          <span className="text-[14px] font-semibold text-white/86">Конфигурация пайплайна</span>
          <span className="flex items-center gap-2 rounded-full border border-white/10 bg-white/5 px-3 py-1 text-[11px] text-white/62">{pipelineOpen ? "Свернуть" : "Развернуть"}<ChevronDown className={`h-3.5 w-3.5 transition-transform ${pipelineOpen ? "rotate-180" : ""}`} /></span>
        </button>
        <AnimatePresence initial={false}>{pipelineOpen && <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }} className="overflow-hidden"><div className="border-t border-white/10 px-5 py-5"><div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">{pipelineItems.map(([label, value]) => <div key={label} className="rounded-2xl border border-white/10 bg-black/20 p-3"><div className="text-[11px] uppercase tracking-[.14em] text-white/45">{label}</div><div className="mt-2 break-words text-sm text-white/84">{value}</div></div>)}</div></div></motion.div>}</AnimatePresence>
      </div>
    </Card>
  );
}
