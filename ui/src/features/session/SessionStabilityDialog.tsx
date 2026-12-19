import { useRef } from "react";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";

type SessionStabilityDialogProps = {
  open: boolean;
  completedSteps: number;
  busy: boolean;
  onContinue: () => void;
  onFinish: () => void;
};

export function SessionStabilityDialog({ open, completedSteps, busy, onContinue, onFinish }: SessionStabilityDialogProps) {
  const continueButtonRef = useRef<HTMLButtonElement>(null);

  return (
    <Dialog open={open}>
      <DialogContent
        showCloseButton={false}
        className="max-w-[470px] gap-0 rounded-[22px] border-white/10 bg-[#0b0e16]/96 p-0 text-white shadow-[0_28px_100px_rgba(0,0,0,.62)]"
        aria-labelledby="session-stability-title"
        aria-describedby="session-stability-description"
        onEscapeKeyDown={(event) => event.preventDefault()}
        onPointerDownOutside={(event) => event.preventDefault()}
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          continueButtonRef.current?.focus();
        }}
      >
        <DialogHeader className="gap-3 px-7 pb-6 pt-7">
          <div className="text-[10px] font-semibold uppercase tracking-[.17em] text-cyan-200/68">{completedSteps} сравнений</div>
          <DialogTitle id="session-stability-title" className="text-[25px] font-semibold tracking-[-.025em] text-white">
            Профиль уже устойчив
          </DialogTitle>
          <DialogDescription id="session-stability-description" className="text-[14px] leading-6 text-white/58">
            Мы получили достаточно сравнений, чтобы сформировать стабильный звуковой профиль. Вы можете завершить персонализацию сейчас или продолжить, чтобы уточнить результат.
          </DialogDescription>
        </DialogHeader>
        <DialogFooter className="m-0 flex-row justify-end gap-3 rounded-b-[22px] border-white/8 bg-white/[.025] px-7 py-5">
          <Button ref={continueButtonRef} type="button" variant="outline" className="h-11 rounded-xl border-white/10 bg-white/4 px-5 text-white/82 hover:bg-white/8" disabled={busy} onClick={onContinue}>
            Продолжить
          </Button>
          <Button type="button" className="h-11 rounded-xl bg-cyan-200 px-5 font-semibold text-[#061018] hover:bg-cyan-100" disabled={busy} onClick={onFinish}>
            {busy ? "Сохраняем…" : "Завершить и сохранить"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
