import { Lock, LockOpen } from "lucide-react";
import { useRef } from "react";

export type PreampValueOrigin = "stored" | "auto" | "manual" | "locked";

type PreampMasterProps = {
  preampDb: number;
  preampAutoLocked: boolean;
  origin: PreampValueOrigin;
  onPreampChange: (value: number) => void;
  onLockToggle: () => void;
};

const MIN_DB = -16;
const MAX_DB = 6;
const TRAVEL_INSET = 18;
const SCALE = [
  { value: 6, label: "+6" },
  { value: 3, label: "+3" },
  { value: 0, label: "0" },
  { value: -4, label: "−4" },
  { value: -8, label: "−8" },
  { value: -12, label: "−12" },
  { value: -16, label: "−16" },
];

const clamp = (value: number) => Math.max(MIN_DB, Math.min(MAX_DB, Math.round(value * 10) / 10));
const position = (value: number) => ((MAX_DB - clamp(value)) / (MAX_DB - MIN_DB)) * 100;

const originLabel: Record<PreampValueOrigin, string> = {
  stored: "Сохранён",
  auto: "Авто",
  manual: "Вручную",
  locked: "Зафикс.",
};

export function PreampMaster({
  preampDb,
  preampAutoLocked,
  origin,
  onPreampChange,
  onLockToggle,
}: PreampMasterProps) {
  const faderRef = useRef<HTMLDivElement>(null);
  const percent = position(preampDb);
  const zeroPercent = position(0);
  const positive = preampDb > 0;
  const updateFromPointer = (clientY: number) => {
    const rect = faderRef.current?.getBoundingClientRect();
    if (!rect) return;
    const top = rect.top + TRAVEL_INSET;
    const travel = Math.max(1, rect.height - TRAVEL_INSET * 2);
    const boundedY = Math.max(top, Math.min(rect.bottom - TRAVEL_INSET, clientY));
    onPreampChange(clamp(MAX_DB - ((boundedY - top) / travel) * (MAX_DB - MIN_DB)));
  };

  return (
    <div className="relative row-span-2 flex min-h-[437px] min-w-0 select-none flex-col items-center overflow-visible bg-[linear-gradient(180deg,rgba(20,23,31,.99),rgba(8,10,15,.99))] px-3 pb-3 pt-[13px] shadow-[inset_-1px_0_0_rgba(255,255,255,.02)] max-[760px]:px-2 max-[560px]:row-auto max-[560px]:min-h-[330px]">
      <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_50%_30%,rgba(114,221,255,.055),transparent_35%),radial-gradient(circle_at_50%_70%,rgba(183,123,255,.045),transparent_34%)]" />
      <div className="relative z-[2] flex w-full items-start justify-between gap-2 px-0.5">
        <div>
          <div className="flex items-center gap-1.5">
            <div className="text-[13px] font-bold tracking-[.01em] text-[#f7f8fb]">Preamp</div>
            <button type="button" aria-label="О предусилении" className="group/help relative inline-flex size-4 items-center justify-center rounded-full border border-white/20 bg-white/[.035] text-[10px] font-bold leading-none text-[#8893a2] outline-none transition hover:border-cyan-200/40 hover:bg-cyan-200/8 hover:text-[#dff7ff] focus-visible:border-cyan-200/40 focus-visible:text-[#dff7ff]">?
              <span role="tooltip" className="pointer-events-none invisible absolute left-1/2 top-6 z-20 w-[226px] -translate-x-[18%] -translate-y-1 rounded-[10px] border border-white/10 bg-[#080a0f]/[.98] px-2.5 py-2 text-left text-[10px] font-medium normal-case leading-[1.42] tracking-normal text-[#cfd6df] opacity-0 shadow-[0_12px_28px_rgba(0,0,0,.44)] transition group-hover/help:visible group-hover/help:translate-y-0 group-hover/help:opacity-100 group-focus-visible/help:visible group-focus-visible/help:translate-y-0 group-focus-visible/help:opacity-100">Береги свои ушки. Предусиление автоматически подстраивается при изменении параметров, чтобы сохранить запас по уровню. Замок фиксирует текущее значение и отключает автоподстройку.</span>
            </button>
          </div>
          <div className="mt-0.5 text-[9px] text-[#697381]">Master gain</div>
        </div>
        <div className="flex items-center gap-[5px]">
          <div className={`mt-px whitespace-nowrap rounded-full border px-1.5 py-1 text-[7px] font-bold uppercase tracking-[.08em] ${origin === "auto" ? "border-cyan-200/25 bg-cyan-200/[.055] text-[#a7ecff]" : origin === "stored" ? "border-white/10 bg-white/[.025] text-[#9fa8b4]" : "border-violet-300/30 bg-violet-300/[.07] text-[#d9baff]"}`}>{originLabel[origin]}</div>
          <button type="button" aria-pressed={preampAutoLocked} aria-label={preampAutoLocked ? "Разблокировать автоматическое изменение Preamp" : "Заблокировать автоматическое изменение Preamp"} title={preampAutoLocked ? "Разблокировать автоматическое изменение Preamp" : "Заблокировать автоматическое изменение Preamp"} onClick={onLockToggle} className={`grid size-6 min-w-6 place-items-center rounded-lg border outline-none transition ${preampAutoLocked ? "border-violet-300/40 bg-violet-300/10 text-[#d9baff] shadow-[0_0_14px_rgba(183,123,255,.08)]" : "border-white/10 bg-white/[.025] text-[#8f99a7] hover:border-cyan-200/30 hover:bg-cyan-200/[.055] hover:text-[#e7f8ff]"}`}>
            {preampAutoLocked ? <Lock className="size-3" /> : <LockOpen className="size-3" />}
          </button>
        </div>
      </div>

      <div className={`relative z-[2] mt-[15px] text-[24px] font-semibold leading-none tracking-[-.03em] tabular-nums ${positive ? "text-[#ff8b90] drop-shadow-[0_0_12px_rgba(255,70,74,.18)]" : "text-[#f5f7fa] drop-shadow-[0_0_12px_rgba(123,197,255,.10)]"}`}>{preampDb.toFixed(1)} dB</div>
      <div ref={faderRef} role="slider" tabIndex={0} aria-label="Preamp" aria-valuemin={MIN_DB} aria-valuemax={MAX_DB} aria-valuenow={preampDb} aria-valuetext={`${preampDb.toFixed(1)} dB`} className="relative z-[2] mt-[13px] h-[286px] w-[116px] touch-none select-none outline-none max-[560px]:h-[218px]" onDoubleClick={() => onPreampChange(0)} onPointerDown={(event) => { event.currentTarget.setPointerCapture(event.pointerId); updateFromPointer(event.clientY); }} onPointerMove={(event) => { if (event.currentTarget.hasPointerCapture(event.pointerId)) updateFromPointer(event.clientY); }} onPointerUp={(event) => event.currentTarget.releasePointerCapture(event.pointerId)} onKeyDown={(event) => {
        const step = event.shiftKey ? 1 : .1;
        if (["ArrowUp", "ArrowRight"].includes(event.key)) { event.preventDefault(); onPreampChange(clamp(preampDb + step)); }
        else if (["ArrowDown", "ArrowLeft"].includes(event.key)) { event.preventDefault(); onPreampChange(clamp(preampDb - step)); }
        else if (event.key === "Home") { event.preventDefault(); onPreampChange(MIN_DB); }
        else if (event.key === "End") { event.preventDefault(); onPreampChange(MAX_DB); }
        else if (event.key === "0") { event.preventDefault(); onPreampChange(0); }
      }}>
        {SCALE.map(({ value, label }) => <div key={value} className="pointer-events-none absolute left-[-2px] w-[30px] -translate-y-1/2 text-right text-[12px] font-medium leading-none tracking-[-.01em] text-[#a5afbc] tabular-nums" style={{ top: `calc(${TRAVEL_INSET}px + (100% - ${TRAVEL_INSET * 2}px) * ${position(value) / 100})` }}>{label}</div>)}
        <div className="absolute left-1/2 top-3 h-[27.27%] w-12 -translate-x-1/2 rounded-t-[10px] bg-[linear-gradient(180deg,rgba(255,108,114,.095),rgba(255,108,114,.04)_70%,transparent)] shadow-[inset_0_0_0_1px_rgba(255,128,134,.13)]" />
        <div className="absolute bottom-3 left-1/2 top-3 w-[15px] -translate-x-1/2 rounded-lg border border-white/10 bg-[linear-gradient(90deg,#020305,#090b10_40%,#14171d_50%,#080a0e_60%,#020305)] shadow-[inset_2px_0_5px_rgba(0,0,0,.86),inset_-2px_0_5px_rgba(0,0,0,.86)]" />
        <div className="absolute bottom-[18px] left-1/2 top-[18px] w-[3px] -translate-x-1/2">
          <div className={`absolute left-0 w-full rounded bg-gradient-to-b ${positive ? "from-[#ff6c72] to-[#ed353d] shadow-[0_0_11px_rgba(255,70,74,.26)]" : "from-[#72ddff] to-[#b77bff] shadow-[0_0_11px_rgba(114,221,255,.24)]"}`} style={{ top: `${Math.min(percent, zeroPercent)}%`, height: `${Math.max(.5, Math.abs(percent - zeroPercent))}%` }} />
        </div>
        {[0, 13.64, 20.45, 27.27, 36.36, 45.45, 54.55, 63.64, 72.73, 81.82, 90.91, 100].map((tick, index) => <div key={tick} className="pointer-events-none absolute left-[34px] right-[14px]" style={{ top: `calc(${TRAVEL_INSET}px + (100% - ${TRAVEL_INSET * 2}px) * ${tick / 100})` }}><span className={`absolute right-[58px] h-px ${index % 2 === 0 ? "w-[13px] bg-white/60" : "w-[9px] bg-white/15"}`} /><span className={`absolute left-[58px] h-px ${index % 2 === 0 ? "w-[13px] bg-white/60" : "w-[9px] bg-white/15"}`} /></div>)}
        <div className="absolute left-1/2 z-[5] h-[29px] w-11 -translate-x-1/2 -translate-y-1/2 cursor-grab rounded-[7px] border border-[#808994] bg-[linear-gradient(180deg,#e2e5e9_0%,#b9c0c8_22%,#707985_47%,#b1b8c1_54%,#e4e7ea_100%)] shadow-[0_4px_10px_rgba(0,0,0,.62),inset_0_1px_0_rgba(255,255,255,.88),inset_0_-1px_0_rgba(0,0,0,.36)] active:cursor-grabbing" style={{ top: `calc(${TRAVEL_INSET}px + (100% - ${TRAVEL_INSET * 2}px) * ${percent / 100})` }}><span className="absolute left-1/2 top-1/2 h-[13px] w-1.5 -translate-x-1/2 -translate-y-1/2 rounded-sm bg-[linear-gradient(180deg,#ff8083,#ed353d_48%,#ae1017)] shadow-[0_0_0_1px_rgba(75,0,0,.35),0_0_5px_rgba(255,70,74,.22)]" /></div>
      </div>
      <div className="relative z-[2] mt-auto max-w-[150px] px-1 pb-0.5 text-center text-[9px] leading-[1.35] text-[#68717e] max-[760px]:max-w-[125px] max-[560px]:max-w-[240px]">{preampAutoLocked ? "Автоподстройка заблокирована" : "Автоматический расчёт"}</div>
    </div>
  );
}
