import { ChevronLeft, ChevronRight, Home, Settings2, Wand2 } from "lucide-react";

import { OnboardingTarget } from "@/features/onboarding/OnboardingTarget";
import { useAppOnboardingContext } from "@/features/onboarding/useAppOnboarding";
import type { Screen } from "@/lib/types/ui";

type SidebarProps = {
  screen: Screen;
  sidebarExpanded: boolean;
  onToggleSidebar: () => void;
  onSelectScreen: (screen: Screen) => void;
};

const navItems = [
  { id: "home" as const, label: "Главная", icon: Home },
  { id: "session" as const, label: "Новый профиль", icon: Wand2 },
  { id: "settings" as const, label: "Настройки", icon: Settings2 },
];

export function Sidebar({ screen, sidebarExpanded, onToggleSidebar, onSelectScreen }: SidebarProps) {
  const { emitEvent } = useAppOnboardingContext();

  return (
    <aside
      className={`${sidebarExpanded ? "w-[218px]" : "w-[74px]"} relative z-20 flex h-full shrink-0 select-none flex-col overflow-hidden bg-[linear-gradient(90deg,rgba(2,3,7,.42),rgba(2,3,7,.10)_72%,transparent)] transition-[width] duration-300 ease-out`}
    >
      <nav className={`flex flex-col gap-2 pb-2 pt-4 ${sidebarExpanded ? "px-3" : "items-center px-0"}`} aria-label="Основная навигация">
        {navItems.map((item) => {
          const Icon = item.icon;
          const active = screen === item.id;
          const button = (
            <button
              key={item.id}
              type="button"
              aria-current={active ? "page" : undefined}
              aria-label={!sidebarExpanded ? item.label : undefined}
              className={`group relative flex min-h-12 items-center overflow-hidden rounded-2xl border transition duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-200/35 ${sidebarExpanded ? "w-full gap-3 px-3.5" : "w-12 justify-center px-0"} ${active ? "border-white/9 bg-[linear-gradient(90deg,rgba(92,221,255,.12),rgba(158,115,255,.07))] text-white shadow-[inset_0_1px_0_rgba(255,255,255,.025),0_10px_28px_rgba(0,0,0,.12)] backdrop-blur-xl" : "border-transparent text-white/54 hover:border-white/7 hover:bg-[#080b12]/30 hover:text-white/90"}`}
              onClick={() => {
                onSelectScreen(item.id);
                if (item.id === "session") emitEvent("navigation.new-profile.clicked");
              }}
            >
              {active && <span className="absolute inset-y-3 left-0 w-0.5 rounded-full bg-gradient-to-b from-cyan-200 to-violet-300 shadow-[0_0_12px_rgba(92,221,255,.35)]" />}
              <Icon className="h-5 w-5 shrink-0" aria-hidden="true" />
              <span className={`overflow-hidden whitespace-nowrap text-sm font-medium transition-all duration-300 ${sidebarExpanded ? "max-w-[150px] opacity-100" : "max-w-0 opacity-0"}`}>{item.label}</span>
            </button>
          );

          return item.id === "session" ? (
            <OnboardingTarget key={item.id} targetId="sidebar-new-profile">{button}</OnboardingTarget>
          ) : button;
        })}
      </nav>

      <div className={`mt-auto pb-3 ${sidebarExpanded ? "px-3" : "flex justify-center px-0"}`}>
        <button
          type="button"
          aria-label={sidebarExpanded ? "Свернуть боковую панель" : "Развернуть боковую панель"}
          className={`flex min-h-12 items-center rounded-2xl border border-transparent text-white/48 transition hover:border-white/7 hover:bg-[#080b12]/30 hover:text-white/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-200/35 ${sidebarExpanded ? "w-full gap-3 px-3.5" : "w-12 justify-center"}`}
          onClick={onToggleSidebar}
        >
          {sidebarExpanded ? <ChevronLeft className="h-5 w-5 shrink-0" aria-hidden="true" /> : <ChevronRight className="h-5 w-5 shrink-0" aria-hidden="true" />}
          <span className={`overflow-hidden whitespace-nowrap text-sm font-medium transition-all duration-300 ${sidebarExpanded ? "max-w-[150px] opacity-100" : "max-w-0 opacity-0"}`}>Свернуть</span>
        </button>
      </div>
    </aside>
  );
}
