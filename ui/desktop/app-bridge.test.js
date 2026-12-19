const test = require('node:test');
const assert = require('node:assert/strict');

const {
  EXTERNAL_DESTINATIONS,
  createAppBridgeHandlers,
} = require('./app-bridge');

function createHarness(overrides = {}) {
  const openedUrls = [];
  const logEntries = [];
  const handlers = createAppBridgeHandlers({
    app: { getVersion: () => '0.3.1-beta.1' },
    shell: {
      openExternal: async (url) => {
        openedUrls.push(url);
      },
    },
    writeLog: (eventName, detail) => logEntries.push({ eventName, detail }),
    ...overrides,
  });
  return { handlers, openedUrls, logEntries };
}

test('getVersion returns the Electron runtime version', () => {
  const { handlers } = createHarness();
  assert.equal(handlers.getVersion(), '0.3.1-beta.1');
});

for (const [destination, expectedUrl] of Object.entries(EXTERNAL_DESTINATIONS)) {
  test(`${destination} opens only its allowlisted HTTPS URL`, async () => {
    const { handlers, openedUrls } = createHarness();

    assert.deepEqual(await handlers.openExternalLink(destination), { ok: true });
    assert.deepEqual(openedUrls, [expectedUrl]);
    assert.equal(new URL(openedUrls[0]).protocol, 'https:');
  });
}

test('unknown destinations and arbitrary URLs are rejected without opening the shell', async () => {
  const { handlers, openedUrls, logEntries } = createHarness();
  const arbitraryUrl = 'https://example.com/not-allowed';

  const result = await handlers.openExternalLink(arbitraryUrl);

  assert.equal(result.ok, false);
  assert.deepEqual(openedUrls, []);
  assert.equal(logEntries[0].detail.destination, 'unknown');
  assert.doesNotMatch(JSON.stringify(logEntries), /example\.com/);
});

test('shell failures return a structured error and are logged', async () => {
  const logEntries = [];
  const { handlers } = createHarness({
    shell: { openExternal: async () => { throw new Error('browser unavailable'); } },
    writeLog: (eventName, detail) => logEntries.push({ eventName, detail }),
  });

  const result = await handlers.openExternalLink('github');

  assert.deepEqual(result, { ok: false, error: 'browser unavailable' });
  assert.equal(logEntries.at(-1).eventName, 'external link open failed');
  assert.equal(logEntries.at(-1).detail.destination, 'github');
});
