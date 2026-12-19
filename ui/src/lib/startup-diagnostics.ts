export type StartupDiagnosticEntry = {
  name: string;
  at: number;
  detail?: Record<string, unknown>;
};

export function recordStartupDiagnostic(name: string, detail?: Record<string, unknown>) {
  const entry: StartupDiagnosticEntry = {
    name,
    at: performance.now(),
    detail,
  };
  window.earloopStartupDiagnostics ??= [];
  window.earloopStartupDiagnostics.push(entry);
  console.info(`[startup] ${name}`, entry);
}
