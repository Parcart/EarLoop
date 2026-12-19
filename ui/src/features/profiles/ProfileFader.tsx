import { useRef } from "react";

type ProfileFaderProps = {
  label: string;
  frequency: string;
  value: number;
  onChange: (value: number) => void;
};

const TICKS = [2, 1.5, 1, .5, 0, -.5, -1, -1.5, -2];
const FADER_INSET = 14;
const clamp = (value: number) => Math.max(-2, Math.min(2, Number(value.toFixed(2))));

export function ProfileFader({ label, frequency, value, onChange }: ProfileFaderProps) {
  const trackRef = useRef<HTMLDivElement>(null);
  const updateFromPointer = (clientY: number) => {
    const rect = trackRef.current?.getBoundingClientRect();
    if (!rect) return;
    const top = rect.top + FADER_INSET;
    const travel = Math.max(1, rect.height - FADER_INSET * 2);
    const y = Math.max(top, Math.min(rect.bottom - FADER_INSET, clientY));
    onChange(clamp(2 - ((y - top) / travel) * 4));
  };
  const percentage = ((2 - value) / 4) * 100;
  const thumbTop = `calc(${FADER_INSET}px + ${percentage}% - ${(percentage * FADER_INSET * 2) / 100}px)`;

  return (
    <div className="flex min-h-[218px] min-w-0 select-none flex-col items-center bg-[linear-gradient(180deg,rgba(18,21,28,.97),rgba(10,12,17,.98))] px-1 py-2.5 transition-colors hover:bg-[linear-gradient(180deg,rgba(21,24,32,.985),rgba(12,14,20,.99))]">
      <div className="flex min-h-5 max-w-full items-center truncate text-center text-[11.5px] font-semibold leading-tight text-white/90">{label}</div>
      <div className="max-w-full text-center text-[9px] leading-3 text-white/40">{frequency}</div>
      <div
        ref={trackRef}
        role="slider"
        tabIndex={0}
        aria-label={`${label}, ${frequency}`}
        aria-valuemin={-2}
        aria-valuemax={2}
        aria-valuenow={value}
        aria-valuetext={value.toFixed(2)}
        className="relative mt-1 h-[154px] w-[88px] touch-none select-none outline-none"
        onDoubleClick={() => onChange(0)}
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          updateFromPointer(event.clientY);
        }}
        onPointerMove={(event) => {
          if (event.currentTarget.hasPointerCapture(event.pointerId)) updateFromPointer(event.clientY);
        }}
        onPointerUp={(event) => event.currentTarget.releasePointerCapture(event.pointerId)}
        onKeyDown={(event) => {
          const step = event.shiftKey ? .01 : .05;
          if (["ArrowUp", "ArrowRight"].includes(event.key)) {
            event.preventDefault();
            onChange(clamp(value + step));
          } else if (["ArrowDown", "ArrowLeft"].includes(event.key)) {
            event.preventDefault();
            onChange(clamp(value - step));
          } else if (event.key === "Home") {
            event.preventDefault();
            onChange(-2);
          } else if (event.key === "End") {
            event.preventDefault();
            onChange(2);
          }
        }}
      >
        <div className="absolute bottom-[10px] left-[31px] right-[18px] top-1/4 border-y border-cyan-100/10 bg-gradient-to-b from-cyan-200/[.025] to-violet-300/[.025]" />
        <div className="absolute bottom-[10px] left-1/2 top-[10px] w-[13px] -translate-x-1/2 rounded-full border border-white/10 bg-[linear-gradient(90deg,#030406,#0a0c11_42%,#11141a_50%,#07090d_58%,#020304)] shadow-[inset_2px_0_4px_rgba(0,0,0,.8),inset_-2px_0_4px_rgba(0,0,0,.8),0_0_0_1px_rgba(0,0,0,.25)]" />
        <div className="absolute left-1/2 z-[1] w-[3px] -translate-x-1/2 rounded-full bg-gradient-to-b from-cyan-300 to-violet-400 shadow-[0_0_10px_rgba(114,221,255,.2)]" style={{ top: `${Math.min(50, percentage)}%`, height: `${Math.max(1, Math.abs(percentage - 50))}%` }} />
        {TICKS.map((tick) => {
          const top = ((2 - tick) / 4) * 100;
          const major = tick === 0;
          const work = Math.abs(tick) === 1;
          return (
            <div key={tick} className="absolute inset-x-0" style={{ top: `calc(${top}% - 0.5px)` }}>
              <span className={`absolute right-[calc(50%+8px)] h-px ${major ? "w-4 bg-white/65" : work ? "w-3 bg-white/45" : "w-2 bg-white/20"}`} />
              <span className={`absolute left-[calc(50%+8px)] h-px ${major ? "w-4 bg-white/65" : work ? "w-3 bg-white/45" : "w-2 bg-white/20"}`} />
              {(tick === 2 || tick === 0 || tick === -2) && (
                <span className="absolute left-0 w-3 -translate-y-1/2 text-right text-[8px] tabular-nums text-white/45">
                  {tick > 0 ? "+" : ""}{tick}
                </span>
              )}
            </div>
          );
        })}
        <div
          className="absolute left-1/2 z-10 h-[25px] w-[36px] -translate-x-1/2 -translate-y-1/2 rounded-md border border-[#7d858f] bg-[linear-gradient(180deg,#e1e4e7_0%,#b8bec5_24%,#747c86_48%,#b8bec5_55%,#e5e7e9_100%)] shadow-[0_4px_9px_rgba(0,0,0,.6),inset_0_1px_0_rgba(255,255,255,.9),inset_0_-1px_0_rgba(0,0,0,.35)] transition-[top] duration-75 focus-within:duration-0"
          style={{ top: thumbTop }}
        >
          <span className="absolute left-1/2 top-1/2 h-[11px] w-[5px] -translate-x-1/2 -translate-y-1/2 rounded-[2px] bg-[linear-gradient(180deg,#ff777a,#e93239_50%,#ad1118)] shadow-[0_0_0_1px_rgba(75,0,0,.38),0_0_4px_rgba(255,70,74,.22)]" />
        </div>
      </div>
    </div>
  );
}
