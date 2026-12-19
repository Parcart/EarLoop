const EXTERNAL_DESTINATIONS = Object.freeze({
  github: 'https://github.com/Parcart/EarLoop',
  telegram: 'https://t.me/EarloopAudio',
  issues: 'https://github.com/Parcart/EarLoop/issues',
});

function isExternalDestination(value) {
  return typeof value === 'string'
    && Object.prototype.hasOwnProperty.call(EXTERNAL_DESTINATIONS, value);
}

function createAppBridgeHandlers({ app, shell, displayVersion, writeLog = () => {} }) {
  return {
    getVersion: () => displayVersion || app.getVersion(),
    openExternalLink: async (destination) => {
      const safeDestination = isExternalDestination(destination) ? destination : 'unknown';
      writeLog('external link open requested', { destination: safeDestination });

      if (!isExternalDestination(destination)) {
        const error = 'Unknown external destination';
        writeLog('external link open failed', { destination: safeDestination, error });
        return { ok: false, error };
      }

      const externalUrl = EXTERNAL_DESTINATIONS[destination];
      const parsedUrl = new URL(externalUrl);
      if (parsedUrl.protocol !== 'https:' || parsedUrl.href !== externalUrl) {
        const error = 'External destination is not allowed';
        writeLog('external link open failed', { destination, error });
        return { ok: false, error };
      }

      try {
        await shell.openExternal(externalUrl);
        return { ok: true };
      } catch (caughtError) {
        const error = caughtError instanceof Error ? caughtError.message : String(caughtError);
        writeLog('external link open failed', { destination, error });
        return { ok: false, error };
      }
    },
  };
}

function registerAppBridge({ ipcMain, app, shell, displayVersion, writeLog }) {
  const handlers = createAppBridgeHandlers({ app, shell, displayVersion, writeLog });
  ipcMain.handle('app:get-version', handlers.getVersion);
  ipcMain.handle('app:open-external-link', (_event, destination) => (
    handlers.openExternalLink(destination)
  ));
}

module.exports = {
  EXTERNAL_DESTINATIONS,
  createAppBridgeHandlers,
  isExternalDestination,
  registerAppBridge,
};
