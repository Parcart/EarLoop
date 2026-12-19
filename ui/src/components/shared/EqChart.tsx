import { motion } from "framer-motion";
import { useId, useLayoutEffect, useMemo, useRef, useState } from "react";

type EqChartProps = {
  values: number[];
  frequencies?: number[];
  accentShift?: number;
  variant?: "card" | "result" | "profile";
};

const FALLBACK_FREQUENCIES = [20, 50, 83, 120, 159.510295, 200.043762, 254.048212, 308.562725, 383, 443.863998, 622.04351, 798.067155, 1000, 1485.982561, 1875, 2368.080868, 3389.648225, 4365.363477, 6934.260773, 8568.995166, 12000, 14000, 16000];

function formatFrequency(hz: number) {
  if (hz < 1000) return `${Math.round(hz)}`;
  const khz = hz / 1000;
  return `${Number(khz.toFixed(1)).toString()}k`;
}

function smoothPath(points: Array<[number, number]>) {
  if (points.length < 2) return "";
  let path = `M ${points[0][0]} ${points[0][1]}`;
  for (let index = 0; index < points.length - 1; index += 1) {
    const previous = points[index - 1] ?? points[index];
    const current = points[index];
    const next = points[index + 1];
    const following = points[index + 2] ?? next;
    const c1x = current[0] + (next[0] - previous[0]) / 6;
    const c1y = current[1] + (next[1] - previous[1]) / 6;
    const c2x = next[0] - (following[0] - current[0]) / 6;
    const c2y = next[1] - (following[1] - current[1]) / 6;
    path += ` C ${c1x} ${c1y}, ${c2x} ${c2y}, ${next[0]} ${next[1]}`;
  }
  return path;
}

export function EqChart({ values, frequencies, accentShift = 0, variant = "card" }: EqChartProps) {
  const id = useId().replace(/:/g, "");
  const hostRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 900, height: variant === "profile" ? 260 : 220 });

  useLayoutEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const update = () => {
      const rect = host.getBoundingClientRect();
      setSize({ width: Math.max(280, Math.round(rect.width)), height: Math.max(170, Math.round(rect.height)) });
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(host);
    return () => observer.disconnect();
  }, []);

  const chart = useMemo(() => {
    const { width, height } = size;
    const resolvedFrequencies = frequencies?.length === values.length ? frequencies : FALLBACK_FREQUENCIES.slice(0, values.length);
    const profile = variant === "profile";
    const compactProfile = profile && width < 620;
    const veryCompactProfile = profile && width < 470;
    const margin = profile
      ? {
          top: compactProfile ? 18 : 24,
          right: compactProfile ? 12 : 18,
          bottom: veryCompactProfile ? 31 : compactProfile ? 35 : 42,
          left: veryCompactProfile ? 55 : compactProfile ? 62 : 78,
        }
      : { top: 12, right: 14, bottom: 14, left: 14 };
    const innerWidth = width - margin.left - margin.right;
    const innerHeight = height - margin.top - margin.bottom;
    const minFrequency = resolvedFrequencies[0] ?? 20;
    const maxFrequency = resolvedFrequencies[resolvedFrequencies.length - 1] ?? 16000;
    const logMin = Math.log10(minFrequency);
    const logMax = Math.log10(maxFrequency);
    const maxAbs = profile ? 12 : Math.max(10, ...values.map((value) => Math.abs(value)));
    const minDb = profile ? -24 : -maxAbs;
    const maxDb = maxAbs;
    const x = (frequency: number) => margin.left + ((Math.log10(frequency) - logMin) / Math.max(0.001, logMax - logMin)) * innerWidth;
    const y = (db: number) => margin.top + ((maxDb - db) / (maxDb - minDb)) * innerHeight;
    const points = values.map((value, index) => [x(resolvedFrequencies[index]), y(Math.max(minDb, Math.min(maxDb, value)))] as [number, number]);
    const path = smoothPath(points);
    const floor = margin.top + innerHeight;
    const area = points.length ? `${path} L ${points[points.length - 1][0]} ${floor} L ${points[0][0]} ${floor} Z` : "";
    const minimumGap = width >= 900 ? 68 : width >= 620 ? 58 : 48;
    const labels: number[] = [];
    resolvedFrequencies.forEach((frequency, index) => {
      if (index === 0 || index === resolvedFrequencies.length - 1 || !labels.length || x(frequency) - x(labels[labels.length - 1]) >= minimumGap) labels.push(frequency);
    });
    if (labels.length > 2 && x(labels[labels.length - 1]) - x(labels[labels.length - 2]) < minimumGap * 0.65) labels.splice(-2, 1);
    return { width, height, margin, innerWidth, innerHeight, resolvedFrequencies, x, y, points, path, area, labels, profile };
  }, [frequencies, size, values, variant]);

  const gradientId = `eq-line-${id}-${accentShift}`;
  const areaId = `eq-area-${id}-${accentShift}`;
  const glowId = `eq-glow-${id}-${accentShift}`;
  const heightClass = variant === "result" ? "h-[clamp(210px,32vh,340px)]" : variant === "profile" ? "h-[clamp(232px,27vw,336px)]" : "h-[clamp(170px,23vh,260px)]";
  const shellClass = variant === "profile"
    ? "rounded-[18px] border border-white/7 bg-[linear-gradient(180deg,rgba(255,255,255,.012),transparent)] p-0"
    : "rounded-2xl border border-white/6 bg-[linear-gradient(180deg,rgba(255,255,255,.012),rgba(255,255,255,.002))] p-2.5";
  const hostClass = variant === "profile" ? "rounded-[18px] bg-transparent" : "rounded-xl bg-white/[.008]";

  return (
    <div className={`w-full min-w-0 ${shellClass}`}>
      <div ref={hostRef} className={`relative w-full overflow-hidden ${hostClass} ${heightClass}`}>
        <svg viewBox={`0 0 ${chart.width} ${chart.height}`} width={chart.width} height={chart.height} className="absolute inset-0 h-full w-full" role={chart.profile ? "img" : undefined} aria-label={chart.profile ? "Эквалайзер профиля" : undefined} aria-hidden={chart.profile ? undefined : true}>
          <defs>
            <linearGradient id={gradientId} gradientUnits="userSpaceOnUse" x1={chart.margin.left} x2={chart.margin.left + chart.innerWidth}>
              <stop offset="0%" stopColor="#8defff" />
              <stop offset="46%" stopColor="#d9ddff" />
              <stop offset="100%" stopColor="#d477ff" />
            </linearGradient>
            <linearGradient id={areaId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#a6dfff" stopOpacity=".28" />
              <stop offset="60%" stopColor="#b783ff" stopOpacity=".09" />
              <stop offset="100%" stopColor="#111827" stopOpacity="0" />
            </linearGradient>
            <filter id={glowId} x="-15%" y="-35%" width="130%" height="170%"><feGaussianBlur stdDeviation="3" /></filter>
          </defs>
          {chart.profile && [-24, -18, -12, -6, 0, 6, 12].map((db) => (
            <line key={db} x1={chart.margin.left} x2={chart.margin.left + chart.innerWidth} y1={chart.y(db)} y2={chart.y(db)} stroke={db % 12 === 0 ? "rgba(255,255,255,.105)" : "rgba(255,255,255,.045)"} strokeDasharray={db % 12 === 0 ? "5 6" : "3 8"} vectorEffect="non-scaling-stroke" />
          ))}
          {chart.resolvedFrequencies.map((frequency) => <line key={frequency} x1={chart.x(frequency)} x2={chart.x(frequency)} y1={chart.margin.top} y2={chart.margin.top + chart.innerHeight} stroke="rgba(255,255,255,.045)" vectorEffect="non-scaling-stroke" />)}
          {chart.profile && [12, 0, -12, -24].map((db) => <text key={db} x={chart.margin.left - 10} y={chart.y(db) + 3.5} textAnchor="end" fill="rgba(255,255,255,.52)" fontSize="10">{db > 0 ? "+" : ""}{db} dB</text>)}
          <path d={chart.area} fill={`url(#${areaId})`} />
          <path d={chart.path} fill="none" stroke={`url(#${gradientId})`} strokeWidth="8" opacity=".2" filter={`url(#${glowId})`} vectorEffect="non-scaling-stroke" />
          <motion.path d={chart.path} fill="none" stroke={`url(#${gradientId})`} strokeWidth={variant === "result" ? 3.5 : 3} strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" initial={{ pathLength: 0, opacity: .5 }} animate={{ pathLength: 1, opacity: 1 }} transition={{ duration: .55, ease: "easeOut" }} />
          {chart.profile && chart.labels.map((frequency) => <text key={frequency} x={chart.x(frequency)} y={chart.height - 10} textAnchor="middle" fill="rgba(255,255,255,.48)" fontSize="10">{formatFrequency(frequency)}</text>)}
        </svg>
      </div>
    </div>
  );
}
