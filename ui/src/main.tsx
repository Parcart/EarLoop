import React, { useEffect, useState } from "react";
import ReactDOM from "react-dom/client";
import "./index.css";
import { recordStartupDiagnostic } from "@/lib/startup-diagnostics";

recordStartupDiagnostic("frontend_index_script_started");
window.earloopStartupSplash?.setStatus({
  phase: "interface_initializing",
  title: "Подготавливаем интерфейс…",
});

let appImportPromise: ReturnType<typeof importApp> | null = null;

function importApp() {
  recordStartupDiagnostic("react_import_started");
  return import("./App").then((module) => {
    recordStartupDiagnostic("react_import_finished");
    return module.default;
  });
}

function BootstrapShell() {
  const [AppComponent, setAppComponent] = useState<Awaited<ReturnType<typeof importApp>> | null>(null);

  useEffect(() => {
    recordStartupDiagnostic("first_react_effect_started");
    let active = true;
    appImportPromise ??= importApp();
    void appImportPromise.then((component) => {
      if (active) setAppComponent(() => component);
    });
    return () => {
      active = false;
    };
  }, []);

  return AppComponent ? <AppComponent /> : null;
}

const root = ReactDOM.createRoot(document.getElementById("root")!);
recordStartupDiagnostic("root_render_called");
root.render(
  <React.StrictMode>
    <BootstrapShell />
  </React.StrictMode>,
);

export {};
