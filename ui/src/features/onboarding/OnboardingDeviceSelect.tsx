import { useEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent, ReactNode } from "react";
import { ChevronDown } from "lucide-react";

export type OnboardingDeviceSelectOption = {
  value: string;
  label: string;
  sublabel: string;
  icon: ReactNode;
  badge?: string;
  disabled?: boolean;
  disabledReason?: string;
};

type Props = {
  label: string;
  value: string;
  placeholder: string;
  options: OnboardingDeviceSelectOption[];
  onValueChange: (value: string) => void;
  className?: string;
};

export function OnboardingDeviceSelect({
  label,
  value,
  placeholder,
  options,
  onValueChange,
  className = "",
}: Props) {
  const rootRef = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const selected = useMemo(
    () => options.find((option) => option.value === value) ?? null,
    [options, value],
  );

  useEffect(() => {
    if (!open) return;
    const closeOutside = (event: MouseEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", closeOutside);
    return () => document.removeEventListener("mousedown", closeOutside);
  }, [open]);

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      setOpen((current) => !current);
    } else if (event.key === "Escape") {
      setOpen(false);
    } else if (event.key === "ArrowDown") {
      event.preventDefault();
      setOpen(true);
    }
  };

  return (
    <div className={`onboarding-device-field ${className}`.trim()}>
      <div className="field-label">{label}</div>
      <div ref={rootRef} className={`custom-select ${open ? "open" : ""}`}>
        <div
          className={`select-shell ${open ? "open" : ""}`}
          role="button"
          tabIndex={0}
          aria-haspopup="listbox"
          aria-expanded={open}
          aria-label={label}
          onClick={() => setOpen((current) => !current)}
          onKeyDown={handleKeyDown}
        >
          {selected?.icon ?? options[0]?.icon}
          <div className="selected-value" title={selected?.label}>
            {selected?.label ?? placeholder}
          </div>
          <ChevronDown className="chevron" />
        </div>
        <div className="options-panel">
          <div className="options-scroll" role="listbox" aria-label={label}>
            {options.map((option) => {
              const disabled = Boolean(option.disabled);
              return (
                <button
                  key={option.value}
                  type="button"
                  role="option"
                  title={disabled ? option.disabledReason ?? option.label : option.label}
                  aria-selected={option.value === value}
                  aria-disabled={disabled}
                  disabled={disabled}
                  className={`option-item ${option.value === value ? "active" : ""} ${disabled ? "disabled" : ""}`}
                  onClick={() => {
                    if (disabled) return;
                    onValueChange(option.value);
                    setOpen(false);
                  }}
                >
                  {option.icon}
                  <div className="option-copy">
                    <span className="option-title">{option.label}</span>
                    <span className="option-sub">{disabled ? option.disabledReason ?? option.sublabel : option.sublabel}</span>
                  </div>
                  {option.badge && <span className="option-badge">{option.badge}</span>}
                  <span className="option-check" />
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
