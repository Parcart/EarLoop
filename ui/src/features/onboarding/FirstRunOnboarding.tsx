import { useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties } from "react";
import { Gamepad2, Grid2X2, Headphones, Plus } from "lucide-react";

import { HomeProfileSelect } from "@/features/home/HomeScreen";
import { OnboardingDeviceSelect } from "@/features/onboarding/OnboardingDeviceSelect";
import {
  formatAudioDeviceRecoveryError,
  isAudioRouteDeviceConflict,
  isVirtualCableDevice,
  resolveOnboardingCaptureOptions,
  resolveOnboardingPhysicalOutputs,
  resolveOnboardingVBCableCaptureOption,
} from "@/lib/audio/setup";
import type { AudioDeviceOption, AudioDevicesCatalog, DefaultRenderEndpoint } from "@/lib/api/engine.types";
import type { AudioDevices, RouteApplyStatus, SavedProfile } from "@/lib/types/ui";

import "./FirstRunOnboarding.css";

const BASE = import.meta.env.BASE_URL;
const LOGO = `${BASE}earloop-logo-clean-white.svg`;
const APP_ASSETS = {
  spotify: `${BASE}assets/apps/spotify.svg`,
  youtube: `${BASE}assets/apps/youtube.svg`,
  discord: `${BASE}assets/apps/discord.svg`,
  chrome: `${BASE}assets/apps/chrome.svg`,
};

type Props = {
  initialStep: number;
  devices: AudioDevices;
  catalog: AudioDevicesCatalog;
  routeApplyStatus: RouteApplyStatus;
  routeApplyError: string | null;
  activeCaptureDeviceId: string | null;
  activeOutputDeviceId: string | null;
  activationActive: boolean;
  launchAtLogin: boolean;
  closeBehavior: "tray" | "quit";
  selectedProfile: string;
  profiles: SavedProfile[];
  onStepChange: (step: number) => void;
  onDeviceChange: (field: keyof AudioDevices, value: string) => void;
  onRecheck: () => void;
  onRescanAudioDevices: () => Promise<AudioDevicesCatalog | null>;
  onReadDefaultRenderEndpoint: () => Promise<DefaultRenderEndpoint>;
  onEnsureBypass: () => void;
  onSelectProfile: (profileId: string) => void;
  onSaveBehavior: (settings: { launchAtLogin: boolean; closeBehavior: "tray" | "quit" }) => Promise<{ ok: boolean; error?: string }>;
  onLaunch: () => Promise<void>;
};

function AppsCard({ className = "" }: { className?: string }) {
  return (
    <div className={`card apps-card ${className}`}>
      <div className="card-title">Приложения</div>
      <div className="apps-grid">
        <div className="app-chip" title="Spotify"><img src={APP_ASSETS.spotify} alt="Spotify" draggable={false} /></div>
        <div className="app-chip" title="YouTube"><img src={APP_ASSETS.youtube} alt="YouTube" draggable={false} /></div>
        <div className="app-chip" title="Discord"><img src={APP_ASSETS.discord} alt="Discord" draggable={false} /></div>
        <div className="app-chip" title="Google Chrome"><img className="chrome" src={APP_ASSETS.chrome} alt="Google Chrome" draggable={false} /></div>
        <div className="app-chip" title="Игры"><Gamepad2 aria-label="Игры" /></div>
        <div className="app-chip" title="Другие приложения"><Plus aria-label="Другие приложения" /></div>
      </div>
    </div>
  );
}

function VbMark() { return <span aria-label="VB-Cable" className="vb-mark">VB</span>; }

function HeadphonesMark({ className = "" }: { className?: string }) {
  return <svg className={className} fill="none" viewBox="0 0 64 64" aria-hidden="true"><path d="M12 34v-3C12 20 21 11 32 11s20 9 20 20v3" stroke="currentColor" strokeLinecap="round" strokeWidth="3.2" /><rect height="20" rx="5" stroke="currentColor" strokeWidth="3" width="10" x="8" y="32" /><rect height="20" rx="5" stroke="currentColor" strokeWidth="3" width="10" x="46" y="32" /></svg>;
}

function CoreCard({ className = "", status = "Аудиомаршрут активен" }: { className?: string; status?: string }) {
  return <div className={`core-shell ${className}`}><div className="core-card"><div className="logo-orb-wrap"><div className="logo-orb"><img className="app-mark" src={LOGO} alt="EarLoop" /></div></div><div className="core-name">EarLoop</div><div className="core-status"><i /><span>{status}</span></div></div></div>;
}

function WizardHead({ step, title, children }: { step: string; title: string; children?: React.ReactNode }) {
  return <div className="wizard-head"><div className="wizard-step">{step}</div><h1>{title}</h1>{children ? <p>{children}</p> : null}</div>;
}

function Pager({ step }: { step: number }) {
  return <div className="pager" aria-label={`Шаг ${step + 1} из 6`}>{[0, 1, 2, 3, 4, 5].map((index) => <span key={index} className={index < step ? "done" : index === step ? "active" : ""} />)}</div>;
}

function Step1Route() {
  return <svg className="streams" preserveAspectRatio="none" viewBox="0 0 611 150" aria-hidden="true">
    <defs><linearGradient id="fr-in1"><stop stopColor="#4ce7b8" /><stop offset=".58" stopColor="#64ddff" /><stop offset="1" stopColor="#7ba9ff" /></linearGradient><linearGradient id="fr-in2"><stop stopColor="#62dfff" /><stop offset="1" stopColor="#82a2ff" /></linearGradient><linearGradient id="fr-in3"><stop stopColor="#7ea4ff" /><stop offset="1" stopColor="#9e89ff" /></linearGradient><linearGradient id="fr-in4"><stop stopColor="#ae7cff" /><stop offset="1" stopColor="#bd7cff" /></linearGradient><filter id="fr-route-glow" height="300%" width="160%" x="-30%" y="-100%"><feGaussianBlur result="b" stdDeviation="1.3" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter><filter id="fr-particle-glow" height="440%" width="440%" x="-220%" y="-220%"><feGaussianBlur result="b" stdDeviation="2.3" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter></defs>
    <g>
      <path className="route-main" d="M-24 28 L0 28 C48 28 77 30 105 42 C130 53 151 56 195 56 L219 56" id="fr-L1" stroke="url(#fr-in1)" /><path className="route-soft" d="M0 23 C48 23 77 25 105 37 C130 48 151 51 195 51" stroke="#55e8c4" /><path className="route-support" d="M-18 32 L2 32 C45 32 73 34 101 45 C127 55 149 59 193 59 L214 59" id="fr-L1s" stroke="#66f0cc" />
      <path className="route-main" d="M-24 62 L0 62 C51 62 80 63 111 68 C137 72 159 74 195 74 L219 74" id="fr-L2" stroke="url(#fr-in2)" /><path className="route-soft" d="M0 57 C51 57 80 58 111 63 C137 67 159 69 195 69" stroke="#63dbff" /><path className="route-support" d="M-18 66 L3 66 C49 66 78 67 109 72 C135 76 157 78 193 78 L214 78" id="fr-L2s" stroke="#83e7ff" />
      <path className="route-main" d="M-24 94 L0 94 C52 94 81 94 111 91 C139 88 161 88 195 88 L219 88" id="fr-L3" stroke="url(#fr-in3)" /><path className="route-soft" d="M0 99 C52 99 81 99 111 96 C139 93 161 93 195 93" stroke="#8fb3ff" /><path className="route-support" d="M-18 98 L4 98 C51 98 80 98 110 95 C137 92 159 92 194 92 L214 92" id="fr-L3s" stroke="#9abaff" />
      <path className="route-main" d="M-24 123 L0 123 C49 123 78 121 105 109 C131 98 153 96 195 96 L219 96" id="fr-L4" stroke="url(#fr-in4)" /><path className="route-soft" d="M0 128 C49 128 78 126 105 114 C131 103 153 101 195 101" stroke="#bd79ff" /><path className="route-support" d="M-18 119 L2 119 C46 119 75 117 102 106 C128 95 151 92 194 92 L214 92" id="fr-L4s" stroke="#d399ff" />
      <circle className="route-particle" fill="#56efc4" r="2"><animateMotion dur="4.2s" repeatCount="indefinite"><mpath href="#fr-L1" /></animateMotion></circle><circle className="route-particle" fill="#7ff7d7" r="1.5"><animateMotion begin="-.9s" dur="5.1s" repeatCount="indefinite"><mpath href="#fr-L1s" /></animateMotion></circle><circle className="route-particle" fill="#65deff" r="1.9"><animateMotion begin="-1.3s" dur="4.6s" repeatCount="indefinite"><mpath href="#fr-L2" /></animateMotion></circle><circle className="route-particle" fill="#99f1ff" r="1.45"><animateMotion begin="-2.6s" dur="5.2s" repeatCount="indefinite"><mpath href="#fr-L2s" /></animateMotion></circle><circle className="route-particle" fill="#80a5ff" r="1.8"><animateMotion begin="-2.2s" dur="4.8s" repeatCount="indefinite"><mpath href="#fr-L3" /></animateMotion></circle><circle className="route-particle" fill="#c4d4ff" r="1.4"><animateMotion begin="-3.2s" dur="5.35s" repeatCount="indefinite"><mpath href="#fr-L3s" /></animateMotion></circle><circle className="route-particle" fill="#b17cff" r="1.85"><animateMotion begin="-3s" dur="4.4s" repeatCount="indefinite"><mpath href="#fr-L4" /></animateMotion></circle><circle className="route-particle" fill="#e2b7ff" r="1.45"><animateMotion begin="-1.7s" dur="5.05s" repeatCount="indefinite"><mpath href="#fr-L4s" /></animateMotion></circle>
    </g>
    <g>
      <path className="route-right-halo" d="M425 58 C459 58 485 60 504 67 C512 70 518 72 526 73 C553 73 590 73 611 73" stroke="#55ddff" /><path className="route-right-halo" d="M425 70 C459 70 485 71 504 73 C512 74 518 75 526 75" stroke="#66cfff" /><path className="route-right-halo" d="M425 82 C459 82 485 81 504 79 C512 78 518 77 526 77" stroke="#8d9cff" /><path className="route-right-halo" d="M425 94 C459 94 485 89 504 85 C512 82 518 80 526 79 C553 79 590 79 611 79" stroke="#c172ff" />
      <path className="route-support" d="M401 61 C454 61 487 63 507 69 C515 71.5 520 73.5 528 74 C555 74 592 74 635 74" id="fr-R1s" stroke="#8cedff" /><path className="route-main route-right" d="M401 58 C454 58 487 60 507 67 C515 70 520 72 528 73 C555 73 592 73 635 73" id="fr-R1" stroke="#66e3ff" /><path className="route-support" d="M401 72 C454 72 487 73 507 74 C515 75 520 76 528 76.2 C555 76.2 592 76.2 635 76.2" id="fr-R2s" stroke="#9bdbff" /><path className="route-main route-right" d="M401 70 C454 70 487 71 507 73 C515 74 520 75 528 75 C555 75 592 75 635 75" id="fr-R2" stroke="#76cfff" /><path className="route-support" d="M401 84 C454 84 487 83 507 80 C515 79 520 78 528 77.8 C555 77.8 592 77.8 635 77.8" id="fr-R3s" stroke="#b1c4ff" /><path className="route-main route-right" d="M401 82 C454 82 487 81 507 79 C515 78 520 77 528 77 C555 77 592 77 635 77" id="fr-R3" stroke="#929dff" /><path className="route-support" d="M401 96 C454 96 487 91 507 86 C515 83 520 81 528 80 C555 80 592 80 635 80" id="fr-R4s" stroke="#ddb2ff" /><path className="route-main route-right" d="M401 94 C454 94 487 89 507 85 C515 82 520 80 528 79 C555 79 592 79 635 79" id="fr-R4" stroke="#c77bff" />
      <circle className="route-particle" fill="#d8f8ff" r="2.2"><animateMotion begin="-.4s" dur="4.4s" repeatCount="indefinite"><mpath href="#fr-R1" /></animateMotion></circle><circle className="route-particle" fill="#effdff" r="1.45"><animateMotion begin="-1.8s" dur="5.05s" repeatCount="indefinite"><mpath href="#fr-R1s" /></animateMotion></circle><circle className="route-particle" fill="#d8ecff" r="2.05"><animateMotion begin="-2.15s" dur="4.55s" repeatCount="indefinite"><mpath href="#fr-R2" /></animateMotion></circle><circle className="route-particle" fill="#eef8ff" r="1.4"><animateMotion begin="-.8s" dur="5.15s" repeatCount="indefinite"><mpath href="#fr-R2s" /></animateMotion></circle><circle className="route-particle" fill="#e2e6ff" r="2.1"><animateMotion begin="-1.3s" dur="4.7s" repeatCount="indefinite"><mpath href="#fr-R3" /></animateMotion></circle><circle className="route-particle" fill="#eef0ff" r="1.42"><animateMotion begin="-2.9s" dur="5.3s" repeatCount="indefinite"><mpath href="#fr-R3s" /></animateMotion></circle><circle className="route-particle" fill="#f0dcff" r="2.2"><animateMotion begin="-.8s" dur="4.5s" repeatCount="indefinite"><mpath href="#fr-R4" /></animateMotion></circle><circle className="route-particle" fill="#fae7ff" r="1.45"><animateMotion begin="-2.2s" dur="5.1s" repeatCount="indefinite"><mpath href="#fr-R4s" /></animateMotion></circle>
    </g>
  </svg>;
}

function Step2Route() {
  return <svg className="s2-route" viewBox="0 0 578 120" aria-hidden="true"><defs><filter id="fr-s2g"><feGaussianBlur result="b" stdDeviation="1.25" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter><filter id="fr-s2pg"><feGaussianBlur result="b" stdDeviation="2" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter></defs>
    <path className="s2-halo-line" d="M-14 46 L182 46" stroke="#4fe5bd" /><path className="s2-halo-line" d="M-14 56 L182 56" stroke="#63dfff" /><path className="s2-halo-line" d="M-14 66 L182 66" stroke="#879fff" /><path className="s2-halo-line" d="M-14 76 L182 76" stroke="#b87dff" />
    <path className="s2-support-line" d="M-14 41 L182 41" id="fr-s2a1s" stroke="#86f5d6" /><path className="s2-primary-line" d="M-14 46 L182 46" id="fr-s2a1" stroke="#4fe5bd" /><path className="s2-support-line" d="M-14 51 L182 51" id="fr-s2a2s" stroke="#93ebff" /><path className="s2-primary-line" d="M-14 56 L182 56" id="fr-s2a2" stroke="#63dfff" /><path className="s2-support-line" d="M-14 61 L182 61" id="fr-s2a3s" stroke="#b4c5ff" /><path className="s2-primary-line" d="M-14 66 L182 66" id="fr-s2a3" stroke="#879fff" /><path className="s2-support-line" d="M-14 81 L182 81" id="fr-s2a4s" stroke="#ddb4ff" /><path className="s2-primary-line" d="M-14 76 L182 76" id="fr-s2a4" stroke="#b87dff" />
    <path className="s2-halo-line" d="M404 46 L592 46" stroke="#64deff" /><path className="s2-halo-line" d="M404 56 L592 56" stroke="#79c3ff" /><path className="s2-halo-line" d="M404 66 L592 66" stroke="#9699ff" /><path className="s2-halo-line" d="M404 76 L592 76" stroke="#c27dff" />
    <path className="s2-support-line" d="M404 41 L592 41" id="fr-s2b1s" stroke="#9feeff" /><path className="s2-primary-line" d="M404 46 L592 46" id="fr-s2b1" stroke="#64deff" /><path className="s2-support-line" d="M404 51 L592 51" id="fr-s2b2s" stroke="#add6ff" /><path className="s2-primary-line" d="M404 56 L592 56" id="fr-s2b2" stroke="#79c3ff" /><path className="s2-support-line" d="M404 61 L592 61" id="fr-s2b3s" stroke="#c3c2ff" /><path className="s2-primary-line" d="M404 66 L592 66" id="fr-s2b3" stroke="#9699ff" /><path className="s2-support-line" d="M404 81 L592 81" id="fr-s2b4s" stroke="#e0b2ff" /><path className="s2-primary-line" d="M404 76 L592 76" id="fr-s2b4" stroke="#c27dff" />
    <circle className="route-particle" fill="#55edc5" filter="url(#fr-s2pg)" r="2.1"><animateMotion dur="3.7s" repeatCount="indefinite"><mpath href="#fr-s2a1" /></animateMotion></circle><circle className="route-particle" fill="#d8fff0" filter="url(#fr-s2pg)" r="1.4"><animateMotion begin="-1.5s" dur="4.65s" repeatCount="indefinite"><mpath href="#fr-s2a1s" /></animateMotion></circle><circle className="route-particle" fill="#84a8ff" filter="url(#fr-s2pg)" r="1.9"><animateMotion begin="-2s" dur="4.2s" repeatCount="indefinite"><mpath href="#fr-s2a3" /></animateMotion></circle><circle className="route-particle" fill="#edf0ff" filter="url(#fr-s2pg)" r="1.35"><animateMotion begin="-.7s" dur="4.9s" repeatCount="indefinite"><mpath href="#fr-s2a3s" /></animateMotion></circle><circle className="route-particle" fill="#87d4ff" filter="url(#fr-s2pg)" r="2.1"><animateMotion dur="3.8s" repeatCount="indefinite"><mpath href="#fr-s2b1" /></animateMotion></circle><circle className="route-particle" fill="#effdff" filter="url(#fr-s2pg)" r="1.4"><animateMotion begin="-1.2s" dur="4.8s" repeatCount="indefinite"><mpath href="#fr-s2b1s" /></animateMotion></circle><circle className="route-particle" fill="#c485ff" filter="url(#fr-s2pg)" r="1.9"><animateMotion begin="-1.7s" dur="4.25s" repeatCount="indefinite"><mpath href="#fr-s2b4" /></animateMotion></circle><circle className="route-particle" fill="#fcecff" filter="url(#fr-s2pg)" r="1.35"><animateMotion begin="-2.9s" dur="4.95s" repeatCount="indefinite"><mpath href="#fr-s2b4s" /></animateMotion></circle>
  </svg>;
}

function Step3Route() {
  return <svg className="route-detail-lines" preserveAspectRatio="none" viewBox="0 0 860 92" aria-hidden="true">
    <defs><filter id="fr-r3pg" height="440%" width="440%" x="-220%" y="-220%"><feGaussianBlur result="b" stdDeviation="2" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter></defs>
    <path className="route-detail-stroke main" d="M146 41 L249 41" id="fr-r3a1" stroke="#55e3c7" vectorEffect="non-scaling-stroke" />
    <path className="route-detail-stroke support" d="M146 51 L249 51" id="fr-r3a2" stroke="#69dfff" vectorEffect="non-scaling-stroke" />
    <path className="route-detail-stroke main" d="M371 41 L472 41" id="fr-r3b1" stroke="#7ca8ff" vectorEffect="non-scaling-stroke" />
    <path className="route-detail-stroke support" d="M371 51 L472 51" id="fr-r3b2" stroke="#9b92ff" vectorEffect="non-scaling-stroke" />
    <path className="route-detail-stroke main" d="M584 41 L679 41" id="fr-r3c1" stroke="#c17eff" vectorEffect="non-scaling-stroke" />
    <path className="route-detail-stroke support" d="M584 51 L679 51" id="fr-r3c2" stroke="#a998ff" vectorEffect="non-scaling-stroke" />
    <circle className="route-particle" fill="#5fe9ce" filter="url(#fr-r3pg)" r="2"><animateMotion dur="2.7s" repeatCount="indefinite"><mpath href="#fr-r3a1" /></animateMotion></circle>
    <circle className="route-particle" fill="#7fe7ff" filter="url(#fr-r3pg)" r="1.8"><animateMotion begin="-1.2s" dur="3s" repeatCount="indefinite"><mpath href="#fr-r3a2" /></animateMotion></circle>
    <circle className="route-particle" fill="#8db0ff" filter="url(#fr-r3pg)" r="2"><animateMotion begin="-.4s" dur="2.8s" repeatCount="indefinite"><mpath href="#fr-r3b1" /></animateMotion></circle>
    <circle className="route-particle" fill="#b2a6ff" filter="url(#fr-r3pg)" r="1.8"><animateMotion begin="-1.6s" dur="3.1s" repeatCount="indefinite"><mpath href="#fr-r3b2" /></animateMotion></circle>
    <circle className="route-particle" fill="#ca86ff" filter="url(#fr-r3pg)" r="2"><animateMotion begin="-.8s" dur="2.9s" repeatCount="indefinite"><mpath href="#fr-r3c1" /></animateMotion></circle>
    <circle className="route-particle" fill="#c2b4ff" filter="url(#fr-r3pg)" r="1.8"><animateMotion begin="-2s" dur="3.2s" repeatCount="indefinite"><mpath href="#fr-r3c2" /></animateMotion></circle>
  </svg>;
}

const s4Lines = [
  ["fr-s4a0", "M191 73 L299 73", "#7ff0d8", "support"], ["fr-s4a1", "M191 78 L299 78", "#50e4c5", "main"], ["fr-s4a1s", "M191 83 L299 83", "#8feaff", "support"], ["fr-s4a2", "M191 88 L299 88", "#66dfff", "thin"], ["fr-s4a3s", "M191 103 L299 103", "#b9c8ff", "support"], ["fr-s4a3", "M191 98 L299 98", "#7eaaff", "soft"],
  ["fr-s4b0", "M476 73 L584 73", "#9ce3ff", "support"], ["fr-s4b1", "M476 78 L584 78", "#71c9ff", "main"], ["fr-s4b1s", "M476 83 L584 83", "#b2d4ff", "support"], ["fr-s4b2", "M476 88 L584 88", "#869fff", "thin"], ["fr-s4b3s", "M476 103 L584 103", "#cfbcff", "support"], ["fr-s4b3", "M476 98 L584 98", "#9c8dff", "soft"],
  ["fr-s4c0", "M761 73 L869 73", "#b7b0ff", "support"], ["fr-s4c1", "M761 78 L869 78", "#9c96ff", "main"], ["fr-s4c1s", "M761 83 L869 83", "#d0b1ff", "support"], ["fr-s4c2", "M761 88 L869 88", "#b784ff", "thin"], ["fr-s4c3s", "M761 103 L869 103", "#edb0ff", "support"], ["fr-s4c3", "M761 98 L869 98", "#ca7cff", "soft"],
] as const;
const s4Particles = [
  ["fr-s4a0", "#dffff3", "1.35", "-.4s", "3.15s"], ["fr-s4a1", "#5deacb", "2", "0s", "2.5s"], ["fr-s4a1s", "#effdff", "1.3", "-1.3s", "3.25s"], ["fr-s4a2", "#7fe7ff", "1.85", "-1.1s", "2.8s"], ["fr-s4a3s", "#eef2ff", "1.28", "-2.1s", "3.35s"], ["fr-s4a3", "#9abaff", "1.75", "-2s", "3.1s"],
  ["fr-s4b0", "#effdff", "1.35", "-.35s", "3.15s"], ["fr-s4b1", "#83c7ff", "2", "-.35s", "2.7s"], ["fr-s4b1s", "#f2f7ff", "1.3", "-1.55s", "3.3s"], ["fr-s4b2", "#9cb7ff", "1.85", "-1.45s", "3s"], ["fr-s4b3s", "#f8efff", "1.28", "-2.45s", "3.45s"], ["fr-s4b3", "#b49fff", "1.75", "-2.3s", "3.2s"],
  ["fr-s4c0", "#f5f0ff", "1.35", "-.7s", "3.2s"], ["fr-s4c1", "#c687ff", "2", "-.7s", "2.9s"], ["fr-s4c1s", "#fff0ff", "1.3", "-1.75s", "3.35s"], ["fr-s4c2", "#d39aff", "1.85", "-1.75s", "3.05s"], ["fr-s4c3s", "#fff0ff", "1.28", "-2.75s", "3.5s"], ["fr-s4c3", "#e08fff", "1.75", "-2.55s", "3.3s"],
] as const;

function Step4Route() {
  return <svg className="s4-lines" viewBox="0 0 1060 178" aria-hidden="true"><defs><filter id="fr-s4glow"><feGaussianBlur result="b" stdDeviation="1.25" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter><filter id="fr-s4pg" height="440%" width="440%" x="-220%" y="-220%"><feGaussianBlur result="b" stdDeviation="2" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter></defs>{s4Lines.map(([id, d, stroke, type]) => <path key={id} className={type === "support" ? "s4-support-line" : undefined} d={d} fill="none" filter={type === "main" ? "url(#fr-s4glow)" : undefined} id={id} opacity={type === "thin" ? ".72" : type === "soft" ? ".5" : undefined} stroke={stroke} strokeWidth={type === "main" ? "2.2" : type === "thin" ? "1.5" : type === "soft" ? "1.35" : undefined} />)}{s4Particles.map(([path, fill, radius, begin, duration]) => <circle key={`${path}-particle`} className="route-particle" fill={fill} filter="url(#fr-s4pg)" r={radius}><animateMotion begin={begin} dur={duration} repeatCount="indefinite"><mpath href={`#${path}`} /></animateMotion></circle>)}</svg>;
}

function normalize(value: string | null | undefined) {
  return (value ?? "")
    .trim()
    .replace(/\s+/g, " ")
    .toLocaleLowerCase("ru-RU");
}

function labelsMatch(
  leftValue: string | null | undefined,
  rightValue: string | null | undefined,
) {
  const left = normalize(leftValue);
  const right = normalize(rightValue);

  if (!left || !right) return false;

  if (left === right) return true;

  // PortAudio/WASAPI может обрезать длинные Windows device names.
  // Поэтому полное Core Audio имя и его достаточно длинный
  // префикс считаем одним устройством.
  const shorter = left.length <= right.length ? left : right;
  const longer = left.length > right.length ? left : right;

  return shorter.length >= 16 && longer.startsWith(shorter);
}

function isCurrentDefault(
  endpoint: DefaultRenderEndpoint | null,
  expected: AudioDeviceOption | null,
) {
  if (!endpoint?.available || !expected) return false;

  // Если когда-нибудь в каталоге будет настоящий Windows endpoint ID,
  // это наиболее надёжная проверка.
  if (
    expected.loopbackEndpointId &&
    endpoint.endpointId &&
    normalize(expected.loopbackEndpointId) === normalize(endpoint.endpointId)
  ) {
    return true;
  }

  // expected.deviceId здесь является PortAudio index ("7"),
  // а endpoint.deviceId — Windows Core Audio GUID.
  // Их сравнивать нельзя.

  return labelsMatch(endpoint.label, expected.label);
}

export function FirstRunOnboarding(props: Props) {
  const { onDeviceChange, onEnsureBypass, onReadDefaultRenderEndpoint } = props;
  const rootRef = useRef<HTMLElement>(null);
  const vbCableInstallFlowRef = useRef(0);
  const vbCableInstallRunningRef = useRef(false);
  const [step, setStep] = useState(Math.max(0, Math.min(5, props.initialStep)));
  const [scale, setScale] = useState(1);
  const [notice, setNotice] = useState<string | null>(null);
  const [vbCableInstallPhase, setVbCableInstallPhase] = useState<"idle" | "installerOpened" | "scanning" | "detected" | "failed">("idle");
  const [vbCableStatus, setVbCableStatus] = useState<string | null>(null);
  const [vbCableStatusTone, setVbCableStatusTone] = useState<"info" | "error">("info");
  const [defaultRender, setDefaultRender] = useState<DefaultRenderEndpoint | null>(null);
  const [launching, setLaunching] = useState(false);
  const [launchError, setLaunchError] = useState<string | null>(null);
  const [behaviorLaunchAtLogin, setBehaviorLaunchAtLogin] = useState(props.launchAtLogin);
  const [behaviorCloseBehavior, setBehaviorCloseBehavior] = useState<"tray" | "quit">(props.closeBehavior);
  const [behaviorSaving, setBehaviorSaving] = useState(false);
  const [behaviorError, setBehaviorError] = useState<string | null>(null);
  const bypassRequestedRef = useRef(false);

  const captureOptions = useMemo(
    () => resolveOnboardingCaptureOptions(props.catalog),
    [props.catalog],
  );
  const outputOptions = useMemo(
    () => resolveOnboardingPhysicalOutputs(props.catalog),
    [props.catalog],
  );
  const capture = captureOptions.find((item) => item.deviceId === props.devices.input) ?? null;
  const output = outputOptions.find((item) => item.deviceId === props.devices.output) ?? null;
  const vbCable = useMemo(
    () => resolveOnboardingVBCableCaptureOption(props.catalog),
    [props.catalog],
  );
  const selectedIsVbCable = Boolean(capture && isVirtualCableDevice(capture.device));
  const expectedDefault = props.catalog.outputs.find((item) => isVirtualCableDevice(item) && /cable input/i.test(item.label)) ?? props.catalog.outputs.find((item) => isVirtualCableDevice(item)) ?? null;
  const captureConfirmed = Boolean(capture && props.routeApplyStatus === "applied" && props.activeCaptureDeviceId === capture.deviceId);
  const selectedRouteConflicts = isAudioRouteDeviceConflict({
    catalog: props.catalog,
    captureDeviceId: capture?.deviceId ?? props.devices.input,
    outputDeviceId: output?.deviceId ?? props.devices.output,
    captureSourceType: capture?.captureSourceType,
  });
  const routeApplyReportsSameEndpoint = /same audio endpoint|capture render endpoint and output device/i.test(props.routeApplyError ?? "");
  const routeRecoveryMessage = formatAudioDeviceRecoveryError(props.routeApplyError);
  const step2RouteConflicts = selectedRouteConflicts || routeApplyReportsSameEndpoint;
  const step2RouteMessage = step2RouteConflicts
    ? "Источник перехвата не может совпадать с устройством вывода. Выберите другое устройство."
    : props.routeApplyStatus === "failed"
      ? routeRecoveryMessage ?? "Не удалось применить аудиомаршрут. Проверьте выбранные устройства и попробуйте снова."
      : null;
  const outputConfirmed = Boolean(output && !selectedRouteConflicts && props.routeApplyStatus === "applied" && props.activeOutputDeviceId === output.deviceId);
  const routeReady = captureConfirmed && outputConfirmed;
  const captureStepReady = Boolean(capture && !step2RouteConflicts);
  const windowsReady = isCurrentDefault(defaultRender, expectedDefault);
  const vbCableInstallBusy = vbCableInstallPhase === "installerOpened" || vbCableInstallPhase === "scanning";

  useEffect(() => {
    if (bypassRequestedRef.current) return;
    bypassRequestedRef.current = true;
    onEnsureBypass();
  }, [onEnsureBypass]);

  useEffect(() => {
    const node = rootRef.current;
    if (!node) return;
    const update = () => setScale(Math.min(node.clientWidth / 1452, node.clientHeight / 922));
    update();
    const observer = new ResizeObserver(update);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  useEffect(() => () => {
    vbCableInstallRunningRef.current = false;
    vbCableInstallFlowRef.current += 1;
  }, []);

  useEffect(() => {
    if (!vbCable || vbCableInstallPhase !== "scanning" || props.routeApplyStatus === "applying") return;
    vbCableInstallRunningRef.current = false;
    vbCableInstallFlowRef.current += 1;
    onDeviceChange("input", vbCable.deviceId);
    setVbCableInstallPhase("detected");
    setVbCableStatusTone("info");
    setVbCableStatus("VB-Cable обнаружен и выбран.");
  }, [onDeviceChange, props.routeApplyStatus, vbCable, vbCableInstallPhase]);

  useEffect(() => {
    if (step !== 1 || capture || captureOptions.length === 0 || vbCableInstallPhase === "scanning") return;
    const preferred = captureOptions.find((item) => item.recommended) ?? captureOptions[0];
    onDeviceChange("input", preferred.deviceId);
  }, [capture, captureOptions, onDeviceChange, step, vbCableInstallPhase]);

  useEffect(() => {
    if (step !== 0 && step !== 3) return;
    let current = true;
    const read = async () => {
      try {
        const result = await onReadDefaultRenderEndpoint();
        if (current) setDefaultRender(result);
      } catch (error) {
        if (current) {
          setDefaultRender({
            endpointId: null,
            deviceId: null,
            label: null,
            available: false,
            source: "unavailable",
            error: error instanceof Error ? error.message : String(error),
          });
        }
      }
    };
    void read();
    const timer = window.setInterval(() => void read(), 1500);
    return () => {
      current = false;
      window.clearInterval(timer);
    };
  }, [onReadDefaultRenderEndpoint, step]);

  const go = (next: number) => {
    const bounded = Math.max(0, Math.min(5, next));
    if (launching || behaviorSaving) return;
    if (bounded !== 1) {
      vbCableInstallRunningRef.current = false;
      vbCableInstallFlowRef.current += 1;
      setVbCableInstallPhase("idle");
      setVbCableStatus(null);
    }
    setNotice(null); setStep(bounded); props.onStepChange(bounded);
  };
  const saveBehaviorAndContinue = async () => {
    if (behaviorSaving) return;
    setBehaviorSaving(true);
    setBehaviorError(null);
    try {
      const result = await props.onSaveBehavior({
        launchAtLogin: behaviorLaunchAtLogin,
        closeBehavior: behaviorCloseBehavior,
      });
      if (!result.ok && result.error) setBehaviorError(result.error);
      setStep(5);
      props.onStepChange(5);
    } finally {
      setBehaviorSaving(false);
    }
  };
  const launchEarLoop = async () => {
    if (launching) return;
    setLaunching(true);
    setLaunchError(null);
    try {
      await props.onLaunch();
    } catch (error) {
      setLaunchError(error instanceof Error ? error.message : "Не удалось запустить обработку EarLoop");
      setLaunching(false);
    }
  };
  const recheckWindows = async () => {
    props.onRecheck();
    try { setDefaultRender(await onReadDefaultRenderEndpoint()); }
    catch (error) { setDefaultRender({ endpointId: null, deviceId: null, label: null, available: false, source: "unavailable", error: error instanceof Error ? error.message : String(error) }); }
  };
  const installCable = async () => {
    if (vbCableInstallRunningRef.current || vbCableInstallBusy) return;
    vbCableInstallRunningRef.current = true;
    const platformTools = window.earloopDesktop?.platformTools;
    if (!platformTools) {
      vbCableInstallRunningRef.current = false;
      setVbCableInstallPhase("failed");
      setVbCableStatusTone("error");
      setVbCableStatus("Desktop bridge недоступен");
      return;
    }

    const flowId = ++vbCableInstallFlowRef.current;
    setVbCableInstallPhase("installerOpened");
    setVbCableStatusTone("info");
    setVbCableStatus("Завершите установку VB-Cable. EarLoop обнаружит устройство автоматически.");

    let result: Awaited<ReturnType<typeof platformTools.installVirtualCable>>;
    try {
      result = await platformTools.installVirtualCable();
    } catch (error) {
      if (flowId !== vbCableInstallFlowRef.current) return;
      vbCableInstallRunningRef.current = false;
      setVbCableInstallPhase("failed");
      setVbCableStatusTone("error");
      setVbCableStatus(error instanceof Error ? error.message : "Не удалось запустить установщик VB-Cable");
      return;
    }
    if (flowId !== vbCableInstallFlowRef.current) return;
    if (!result.ok) {
      vbCableInstallRunningRef.current = false;
      setVbCableInstallPhase("failed");
      setVbCableStatusTone("error");
      setVbCableStatus(result.error ?? "Не удалось запустить установщик VB-Cable");
      return;
    }

    setVbCableInstallPhase("scanning");
    while (flowId === vbCableInstallFlowRef.current) {
      await props.onRescanAudioDevices();
      if (flowId !== vbCableInstallFlowRef.current) return;
      await new Promise<void>((resolve) => window.setTimeout(resolve, 1_000));
    }
  };
  const openSound = async () => { const result = await window.earloopDesktop?.platformTools?.openSoundSettings(); setNotice(result?.ok ? "Настройки звука Windows открыты" : result?.error ?? "Не удалось открыть настройки звука"); void recheckWindows(); };
  const stageStyle = { "--fr-scale": scale } as CSSProperties;

  return <section ref={rootRef} className="first-run-onboarding" aria-label="Первоначальная настройка EarLoop"><div className="fr-stage" style={stageStyle}>
    {step === 0 && <div className="fr-screen step1"><div className="ambient-orb" /><h1 className="hero-brand">EarLoop</h1><div className="hero-title">Персонализируем системный звук</div><div className="hero-sub">EarLoop направляет звук из приложений через наш аудиомаршрут,<br />чтобы вы могли наслаждаться идеальным звучанием.</div><AppsCard /><Step1Route /><CoreCard /><div className="card output-card"><div className="card-title">Устройство вывода</div><div className="output-body"><HeadphonesMark className="headphones" /><div className="output-note">{defaultRender?.label ?? "Определяем устройство…"}</div></div></div><button type="button" className="cta" onClick={() => go(1)}>Начать настройку</button><Pager step={0} /></div>}

    {step === 1 && <div className="fr-screen step2">
      <div className="ambient-orb" />
      <WizardHead step="Шаг 2 · Перехват звука" title="Сначала перехватим системный звук">Чтобы EarLoop мог обработать звук из музыки, игр и других приложений,<br />сначала его нужно перехватить и направить в EarLoop.</WizardHead>
      <AppsCard className="s2-apps" />
      <div className={`card capture-card ${capture ? "" : "warning"}`}>
        <div className={`capture-icon-box ${capture ? "" : "warning"}`}>
          {selectedIsVbCable ? <VbMark /> : <HeadphonesMark />}
        </div>
        <div className="capture-heading">{selectedIsVbCable ? "VB-Cable выбран" : capture ? "Источник выбран" : "Источник не выбран"}</div>
        <div className="capture-device" title={capture?.label}>{capture?.label ?? "Выберите устройство для перехвата"}</div>
        {capture && <div className="capture-transport">{capture.transport === "WASAPI" ? "Windows WASAPI" : "Legacy MME"}</div>}
        <div className="capture-status"><span className={`status-chip ${capture ? "" : "warning"}`}><i />{capture ? (captureConfirmed ? "Маршрут подтверждён" : "Источник готов к проверке") : "Нужен источник"}</span></div>
        {captureOptions.length > 0 ? <>
          <OnboardingDeviceSelect
            className="capture-select"
            label="Источник для перехвата"
            value={props.devices.input}
            placeholder="Выберите источник"
            onValueChange={(value) => props.onDeviceChange("input", value)}
            options={captureOptions.map((item) => ({
              value: item.deviceId,
              label: item.label,
              sublabel: item.transport === "WASAPI" ? "Windows WASAPI" : "Legacy MME",
              badge: item.recommended ? "Рекомендуется" : item.legacy ? "MME" : undefined,
              icon: isVirtualCableDevice(item.device) ? <VbMark /> : <HeadphonesMark />,
            }))}
          />
          {step2RouteMessage
            ? <div className="capture-route-error">{step2RouteMessage}</div>
            : <div className="capture-help">Через это устройство системный звук попадёт в EarLoop.</div>}
          {!step2RouteMessage && capture && !selectedIsVbCable && vbCable && <div className="capture-advice">VB-Cable остаётся доступен в списке как рекомендуемый источник.</div>}
        </> : <div className="capture-help capture-empty">Подходящие устройства для перехвата не найдены.</div>}
      </div>
      <CoreCard className="s2-core" status="Готов принять звук" />
      <Step2Route />
      <div className="s2-actions">
        <div className="s2-action-left">
          <button
            type="button"
            className="secondary back-btn s2-back"
            onClick={() => go(0)}
          >
            Назад
          </button>
        </div>

        <div className="s2-action-center">
          {vbCable ? (
            <button
              type="button"
              className="cta s2-cta"
              disabled={!captureStepReady || vbCableInstallBusy}
              onClick={() => go(2)}
            >
              Использовать выбранное
            </button>
          ) : (
            <button
              type="button"
              className="cta s2-install-primary"
              disabled={vbCableInstallBusy}
              onClick={() => void installCable()}
            >
              Установить VB-Cable
            </button>
          )}
        </div>

        <div className="s2-action-right">
          {!vbCable && (
            <button
              type="button"
              className="secondary s2-use-selected"
              disabled={!captureStepReady}
              onClick={() => go(2)}
            >
              Использовать выбранное
            </button>
          )}
        </div>
      </div>
      {vbCableStatus && <div className={`vb-cable-status ${vbCableStatusTone}`} role="status" aria-live="polite">{vbCableStatus}</div>}
      <Pager step={1} />
    </div>}

    {step === 2 && <div className="fr-screen step3">
      <div className="ambient-orb" />
      <WizardHead step="Шаг 3 · Вывод" title="Выберите устройство вывода">Выберите устройство, на которое EarLoop будет выводить обработанный звук —<br />наушники, колонки или другой физический аудиовыход.</WizardHead>
      <div className="route-detail"><Step3Route /><div className="route-detail-node apps"><span className="mini-icon"><Grid2X2 /></span>Приложения</div><div className="route-detail-node cable active"><span className="mini-icon"><VbMark /></span>VB-Cable</div><div className="route-detail-node earloop active"><span className="mini-icon"><img className="app-mark" src={LOGO} alt="EarLoop" /></span>EarLoop</div><div className="route-detail-node output active"><span className="mini-icon"><Headphones /></span><span title={output?.label}>{output?.label ?? "Выберите устройство"}</span></div></div>
      <div className="card output-select-card">
        <OnboardingDeviceSelect
          label="Физическое устройство вывода"
          value={props.devices.output}
          placeholder="Выберите наушники или колонки"
          onValueChange={(value) => props.onDeviceChange("output", value)}
          options={outputOptions.map((item) => {
            const disabled = isAudioRouteDeviceConflict({
              catalog: props.catalog,
              captureDeviceId: props.devices.input,
              outputDeviceId: item.deviceId,
              captureSourceType: capture?.captureSourceType,
            });
            return {
              value: item.deviceId,
              label: item.label,
              sublabel: `Физический output · ${item.hostapi ?? "Windows"}`,
              disabled,
              disabledReason: disabled ? "Нельзя выбрать — используется как источник перехвата" : undefined,
              icon: <Headphones />,
            };
          })}
        />
        <div className="selected-info"><span className="selected-dot" /><span>{outputConfirmed ? `Обработанный звук будет выводиться на ${output?.label}` : outputOptions.length === 0 ? "Нет доступного физического выхода" : props.routeApplyStatus === "failed" ? "Маршрут не применён" : "Ожидаем подтверждения аудиомаршрута…"}</span></div>
        <div className="output-help">Выбранное устройство можно будет изменить позже в настройках аудиотракта EarLoop.</div>
        {props.routeApplyStatus === "failed" && <div className="output-error">{routeRecoveryMessage ?? "Не удалось применить аудиомаршрут. Проверьте выбранные устройства и попробуйте снова."}</div>}
      </div>
      <button type="button" className="secondary back-btn s3-back" onClick={() => go(1)}>Назад</button>
      <button type="button" className="cta with-back s3-cta" disabled={!outputConfirmed} onClick={() => go(3)}>Продолжить</button>
      <Pager step={2} />
    </div>}

    {step === 3 && <div className="fr-screen step4"><div className="ambient-orb" /><WizardHead step="Шаг 4 · Windows" title="Направьте звук в EarLoop">EarLoop уже запустил маршрут в режиме bypass. Теперь в Windows выберите<br /><b>CABLE Input (VB-Audio Virtual Cable)</b> устройством вывода.</WizardHead><div className="s4-grid"><div className="s4-node" style={{ left: 0 }}><div className="s4-icon-tile"><svg fill="none" viewBox="0 0 48 48"><path d="M6 8l16-2v17H6V8Zm18-2 18-2v19H24V6ZM6 25h16v17L6 40V25Zm18 0h18v19l-18-2V25Z" fill="currentColor" opacity=".92" /></svg></div><strong>Windows</strong><small>Системный звук</small></div><div className="s4-node active" style={{ left: 285 }}><div className="s4-icon-tile"><VbMark /></div><strong>CABLE Input</strong><small>VB-Audio Virtual Cable</small></div><div className="s4-node active" style={{ left: 570 }}><div className="s4-icon-tile"><img src={LOGO} alt="EarLoop" /></div><strong>EarLoop</strong><small>Маршрут запущен</small><span className="status-chip"><i />BYPASS</span></div><div className="s4-node" style={{ left: 855 }}><div className="s4-icon-tile"><HeadphonesMark /></div><strong>{output?.label.slice(0, 22) ?? "Физический вывод"}</strong><small>{output?.label ?? "Выберите устройство"}</small></div><Step4Route /></div><div className="instruction"><div><h3>В настройках Windows выберите устройство вывода:</h3><div className="instruction-device">CABLE Input (VB-Audio Virtual Cable)</div><p>Несмотря на название «CABLE Input», в Windows это устройство находится среди устройств вывода.</p><div className={`wait ${windowsReady && routeReady ? "success" : ""}`}><i /><span>{!routeReady ? "Маршрут EarLoop ещё не подтверждён…" : windowsReady ? "Системный звук направлен в EarLoop" : "Ожидаем переключения устройства…"}</span></div></div><div className="instruction-actions"><button type="button" className="secondary" onClick={() => void openSound()}>Открыть настройки звука</button><button type="button" className="tiny-link" onClick={() => void recheckWindows()}>Проверить снова</button></div></div>{notice && <div className="output-error">{notice}</div>}<button type="button" className="secondary back-btn s4-back" onClick={() => go(2)}>Назад</button><button type="button" className="cta with-back s4-cta" disabled={!routeReady || !windowsReady} onClick={() => go(4)}>Продолжить</button><Pager step={3} /></div>}

    {step === 4 && <div className="fr-screen behavior-step"><div className="ambient-orb" /><WizardHead step="Шаг 5 · Поведение EarLoop" title="Настройте поведение EarLoop" /><div className="behavior-panel"><section><div className="behavior-section-label">Автозапуск</div><button type="button" className="behavior-autostart-row" aria-pressed={behaviorLaunchAtLogin} onClick={() => setBehaviorLaunchAtLogin((value) => !value)}><span><strong>Запускать EarLoop вместе с Windows</strong><small>При автозапуске приложение открывается свёрнутым в трей. <em>Рекомендуется</em></small></span><span className={`behavior-toggle ${behaviorLaunchAtLogin ? "is-on" : ""}`} aria-hidden="true"><i /></span></button></section><section className="behavior-close-section"><div className="behavior-section-label">Поведение при закрытии</div><label className={`behavior-radio-row ${behaviorCloseBehavior === "tray" ? "is-selected" : ""}`}><input type="radio" name="onboarding-close-behavior" value="tray" checked={behaviorCloseBehavior === "tray"} onChange={() => setBehaviorCloseBehavior("tray")} /><span className="behavior-radio" /><strong>Свернуть в трей</strong></label><label className={`behavior-radio-row ${behaviorCloseBehavior === "quit" ? "is-selected" : ""}`}><input type="radio" name="onboarding-close-behavior" value="quit" checked={behaviorCloseBehavior === "quit"} onChange={() => setBehaviorCloseBehavior("quit")} /><span className="behavior-radio" /><strong>Завершить работу</strong></label></section><p className="behavior-footnote">Этот параметр можно изменить позже в настройках EarLoop.</p>{behaviorError && <div className="behavior-error" role="status">Настройка автозапуска сохранена и будет повторно применена при следующем запуске: {behaviorError}</div>}</div><button type="button" className="secondary behavior-back" disabled={behaviorSaving} onClick={() => go(3)}>Назад</button><button type="button" className="cta behavior-continue" disabled={behaviorSaving} onClick={() => void saveBehaviorAndContinue()}>{behaviorSaving ? "Сохраняем…" : "Продолжить"}</button><Pager step={4} /></div>}

    {step === 5 && <div className={`fr-screen step5 ${launching ? "is-launching" : "is-inactive"} ${props.activationActive ? "is-activating" : ""}`}><div className="ambient-orb" /><WizardHead step="Шаг 6 · Запуск" title="Всё готово">Маршрут готов. Выберите профиль — обработка включится после запуска EarLoop.</WizardHead><fieldset className="card profile-card" disabled={launching} aria-disabled={launching}><div className="profile-copy"><small>Выбранный профиль</small><strong>{props.profiles.find((profile) => profile.id === props.selectedProfile)?.name ?? "Профиль EarLoop"}</strong><HomeProfileSelect className="fr-profile-select" value={props.selectedProfile} profiles={props.profiles} onValueChange={props.onSelectProfile} /></div><svg className="eq-mini" viewBox="0 0 210 54" aria-hidden="true"><defs><linearGradient id="fr-eqg"><stop stopColor="#63e1ff" /><stop offset="1" stopColor="#c27bff" /></linearGradient></defs><path d="M3 38 C28 31 42 12 70 13 C91 14 101 31 128 29 C156 27 173 12 207 15" fill="none" stroke="url(#fr-eqg)" strokeWidth="2.2" /><path d="M3 38 C28 31 42 12 70 13 C91 14 101 31 128 29 C156 27 173 12 207 15 L207 53 L3 53Z" fill="url(#fr-eqg)" opacity=".08" /></svg></fieldset><div className="fr-power"><button type="button" className={`earloop-power-button ${props.activationActive ? "is-enabled" : "is-disabled"}`} aria-label={props.activationActive ? "EarLoop включён" : "Включить EarLoop"} aria-pressed={props.activationActive} disabled={launching || !props.selectedProfile} onClick={() => void launchEarLoop()}><img src={LOGO} alt="" aria-hidden="true" /></button></div><div className="power-label" aria-live="polite"><strong>{props.activationActive ? "ОБРАБОТКА ВКЛЮЧЕНА" : launching ? "ЗАПУСК EARLOOP" : "ОБРАБОТКА ВЫКЛЮЧЕНА"}</strong>{launchError ? ` · ${launchError}` : props.activationActive ? " · профиль активен" : launching ? " · применяем профиль…" : " · BYPASS"}</div>{!props.activationActive && <div className="power-helper">{launching ? "Включаем EarLoop…" : "Нажмите, чтобы включить EarLoop"}</div>}<button type="button" className="secondary step5-back" disabled={launching} onClick={() => go(4)}>Назад</button><Pager step={5} /></div>}
  </div></section>;
}
