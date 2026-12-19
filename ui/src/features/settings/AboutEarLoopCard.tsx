import { useEffect, useState } from "react";
import { ExternalLink, GitFork, MessageCircle } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

type ExternalDestination = "github" | "telegram" | "issues";

function getFallbackVersion() {
  return typeof __APP_VERSION__ === "string" && __APP_VERSION__.trim()
    ? __APP_VERSION__.trim()
    : "dev";
}

export function AboutEarLoopCard() {
  const [version, setVersion] = useState(getFallbackVersion);
  const [linkError, setLinkError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const getVersion = window.earloopDesktop?.app?.getVersion;
    if (!getVersion) return () => { active = false; };

    void getVersion()
      .then((runtimeVersion) => {
        if (active && typeof runtimeVersion === "string" && runtimeVersion.trim()) {
          setVersion(runtimeVersion.trim());
        }
      })
      .catch((error: unknown) => {
        console.error("Failed to load EarLoop version", error);
      });

    return () => { active = false; };
  }, []);

  const openExternalLink = async (destination: ExternalDestination) => {
    setLinkError(null);
    const openLink = window.earloopDesktop?.app?.openExternalLink;
    if (!openLink) {
      setLinkError("Открытие ссылок доступно в приложении EarLoop.");
      return;
    }

    try {
      const result = await openLink(destination);
      if (!result.ok) throw new Error(result.error || "Не удалось открыть ссылку");
    } catch (error) {
      console.error("Failed to open EarLoop external link", { destination, error });
      setLinkError("Не удалось открыть ссылку. Попробуйте ещё раз.");
    }
  };

  const linkButtonClassName = "h-auto min-h-9 rounded-xl border-white/10 bg-white/5 px-3 py-2 text-white/75 hover:border-white/20 hover:bg-white/10 hover:text-white focus-visible:ring-cyan-200/70";

  return (
    <Card className="mt-4 rounded-[28px] border border-white/10 bg-[#0b0c11] shadow-none">
      <CardHeader className="pb-4">
        <CardTitle className="text-xl text-white">Об EarLoop</CardTitle>
        <CardDescription className="max-w-2xl text-white/60">
          Персонализированный звуковой профиль на основе ваших предпочтений.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-5 pb-5">
        <dl className="grid max-w-2xl gap-2 text-sm">
          <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 border-b border-white/6 pb-2">
            <dt className="text-white/50">Разработчик</dt>
            <dd className="font-medium text-white/78">Parcart</dd>
          </div>
          <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
            <dt className="text-white/50">Версия</dt>
            <dd className="break-all font-mono text-xs text-white/70">{version}</dd>
          </div>
        </dl>

        <div className="flex flex-wrap gap-2">
          <Button
            type="button"
            variant="outline"
            className={linkButtonClassName}
            aria-label="Открыть GitHub EarLoop"
            onClick={() => void openExternalLink("github")}
          >
            <GitFork className="h-4 w-4" aria-hidden="true" />
            GitHub
            <ExternalLink className="h-3.5 w-3.5 opacity-60" aria-hidden="true" />
          </Button>
          <Button
            type="button"
            variant="outline"
            className={linkButtonClassName}
            aria-label="Открыть Telegram EarLoop"
            onClick={() => void openExternalLink("telegram")}
          >
            <MessageCircle className="h-4 w-4" aria-hidden="true" />
            Telegram
            <ExternalLink className="h-3.5 w-3.5 opacity-60" aria-hidden="true" />
          </Button>
          <Button
            type="button"
            variant="outline"
            className={`${linkButtonClassName} basis-full sm:basis-auto`}
            aria-label="Сообщить о проблеме на GitHub"
            onClick={() => void openExternalLink("issues")}
          >
            <MessageCircle className="h-4 w-4" aria-hidden="true" />
            Сообщить о проблеме
            <ExternalLink className="h-3.5 w-3.5 opacity-60" aria-hidden="true" />
          </Button>
        </div>

        {linkError && (
          <p role="status" className="rounded-xl border border-red-300/15 bg-red-300/8 px-3 py-2 text-xs text-red-100/80">
            {linkError}
          </p>
        )}

        <p className="text-xs text-white/35">© 2026 EarLoop</p>
      </CardContent>
    </Card>
  );
}
