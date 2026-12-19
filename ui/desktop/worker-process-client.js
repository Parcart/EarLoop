const { spawn } = require('child_process');
const readline = require('readline');
const { randomUUID } = require('crypto');

class WorkerProcessClient {
  constructor({
    name,
    healthCommand,
    shutdownCommand,
    resolveCommand,
    resolveEnv,
    resolveCwd,
    writeLog,
    onStatusChange,
  }) {
    this.name = name;
    this.healthCommand = healthCommand;
    this.shutdownCommand = shutdownCommand;
    this.resolveCommand = resolveCommand;
    this.resolveEnv = resolveEnv;
    this.resolveCwd = resolveCwd;
    this.writeLog = writeLog;
    this.onStatusChange = onStatusChange;

    this.process = null;
    this.stdoutReader = null;
    this.stderrReader = null;
    this.pendingRequests = new Map();
    this.expectedStop = false;
    this.status = {
      implementation: 'python',
      state: 'stopped',
      ready: false,
      pid: null,
      lastError: null,
      lastStartedAt: null,
      lastStoppedAt: null,
      lastExitCode: null,
      commandInFlightCount: 0,
    };
  }

  getStatus() {
    return JSON.parse(JSON.stringify(this.status));
  }

  _emitStatus() {
    if (typeof this.onStatusChange === 'function') {
      this.onStatusChange(this.getStatus());
    }
  }

  _setStatus(updates) {
    Object.assign(this.status, updates);
    this._emitStatus();
  }

  _updatePendingCount() {
    this._setStatus({
      commandInFlightCount: this.pendingRequests.size,
    });
  }

  isRunning() {
    return Boolean(this.process && this.process.exitCode === null && !this.process.killed);
  }

  start() {
    if (this.isRunning()) {
      return;
    }

    const command = this.resolveCommand();
    const cwd = this.resolveCwd();
    const env = this.resolveEnv();
    this.expectedStop = false;
    this.writeLog(`${this.name}.spawn.start`, {
      command,
      cwd,
    });
    this.process = spawn(command[0], command.slice(1), {
      stdio: ['pipe', 'pipe', 'pipe'],
      cwd,
      env,
    });

    this.stdoutReader = readline.createInterface({ input: this.process.stdout });
    this.stderrReader = readline.createInterface({ input: this.process.stderr });
    this._setStatus({
      state: 'starting',
      ready: false,
      pid: this.process.pid ?? null,
      lastError: null,
      lastStartedAt: new Date().toISOString(),
      lastExitCode: null,
    });

    this.stdoutReader.on('line', (line) => this._handleStdout(line));
    this.stderrReader.on('line', (line) => this._handleStderr(line));
    this.process.on('error', (error) => this._handleProcessError(error));
    this.process.on('exit', (code, signal) => this._handleExit(code, signal));
  }

  async stop() {
    if (!this.process) {
      return;
    }
    if (!this.isRunning()) {
      this._cleanupReaders();
      this.process = null;
      this._setStatus({
        state: 'stopped',
        ready: false,
        pid: null,
        lastStoppedAt: new Date().toISOString(),
      });
      return;
    }
    this.expectedStop = true;
    this._setStatus({
      state: 'stopping',
      ready: false,
    });
    this.writeLog(`${this.name}.stop.start`, {
      pid: this.process.pid ?? null,
    });

    if (this.shutdownCommand) {
      try {
        await this.request(this.shutdownCommand, {}, { timeoutMs: 1500, ensureStarted: false });
      } catch (error) {
        this.writeLog(`${this.name}.stop.shutdown_failed`, {
          error: error instanceof Error ? error.message : String(error),
        });
      }
    }

    const process = this.process;
    if (!process) {
      return;
    }

    await new Promise((resolve) => {
      const timer = setTimeout(() => {
        try {
          process.kill();
        } catch {}
      }, 2000);

      process.once('exit', () => {
        clearTimeout(timer);
        resolve();
      });
    });
  }

  async request(command, payload = {}, options = {}) {
    if (options.ensureStarted !== false) {
      this.start();
    }
    if (!this.process || !this.process.stdin || !this.isRunning()) {
      throw new Error(`${this.name} process is not running`);
    }

    const requestId = randomUUID();
    const timeoutMs = options.timeoutMs ?? 6000;
    return new Promise((resolve, reject) => {
      const timeout = setTimeout(() => {
        this.pendingRequests.delete(requestId);
        this._updatePendingCount();
        const error = new Error(`${this.name} request timed out: ${command}`);
        this._setStatus({
          state: 'degraded',
          ready: false,
          lastError: error.message,
        });
        reject(error);
      }, timeoutMs);

      this.pendingRequests.set(requestId, {
        command,
        resolve,
        reject,
        timeout,
      });
      this._updatePendingCount();
      this.writeLog(`${this.name}.command.send`, {
        requestId,
        command,
      });

      this.process.stdin.write(`${JSON.stringify({
        request_id: requestId,
        command,
        payload,
      })}\n`, 'utf-8', (error) => {
        if (!error) {
          return;
        }
        clearTimeout(timeout);
        this.pendingRequests.delete(requestId);
        this._updatePendingCount();
        this._setStatus({
          state: 'failed',
          ready: false,
          lastError: error.message,
        });
        reject(error);
      });
    });
  }

  _handleStdout(line) {
    if (!line || !line.trim()) {
      return;
    }
    try {
      const response = JSON.parse(line);
      const requestId = response.request_id;
      if (!requestId || !this.pendingRequests.has(requestId)) {
        this.writeLog(`${this.name}.stdout.unmatched`, { line });
        return;
      }

      const pending = this.pendingRequests.get(requestId);
      clearTimeout(pending.timeout);
      this.pendingRequests.delete(requestId);
      this._updatePendingCount();
      this.writeLog(`${this.name}.command.response`, {
        requestId,
        command: pending.command,
        ok: Boolean(response.ok),
        error: response.error?.message ?? null,
      });

      if (response.ok) {
        this._setStatus({
          state: 'running',
          ready: true,
          lastError: null,
        });
      } else {
        this._setStatus({
          state: 'degraded',
          ready: false,
          lastError: response.error?.message ?? `${this.name} command failed`,
        });
      }
      pending.resolve(response);
    } catch (error) {
      this.writeLog(`${this.name}.stdout.parse_error`, {
        line,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  _handleStderr(line) {
    if (!line || !line.trim()) {
      return;
    }
    this.writeLog(`${this.name}.stderr`, { line });
  }

  _handleProcessError(error) {
    this.writeLog(`${this.name}.process_error`, {
      error: error instanceof Error ? error.message : String(error),
    });
    this._setStatus({
      state: 'failed',
      ready: false,
      lastError: error instanceof Error ? error.message : String(error),
    });
    this._rejectPending(new Error(`${this.name} process error`));
  }

  _handleExit(code, signal) {
    this.writeLog(`${this.name}.exit`, { code, signal });
    const errorMessage = `${this.name} exited: code=${code} signal=${signal}`;
    this._rejectPending(new Error(errorMessage));
    this._cleanupReaders();
    this.process = null;
    this._setStatus({
      state: this.expectedStop ? 'stopped' : 'failed',
      ready: false,
      pid: null,
      lastError: this.expectedStop ? null : errorMessage,
      lastStoppedAt: new Date().toISOString(),
      lastExitCode: typeof code === 'number' ? code : null,
    });
  }

  _rejectPending(error) {
    for (const [requestId, pending] of this.pendingRequests.entries()) {
      clearTimeout(pending.timeout);
      pending.reject(error);
      this.pendingRequests.delete(requestId);
    }
    this._updatePendingCount();
  }

  _cleanupReaders() {
    if (this.stdoutReader) {
      this.stdoutReader.removeAllListeners();
      this.stdoutReader.close();
      this.stdoutReader = null;
    }
    if (this.stderrReader) {
      this.stderrReader.removeAllListeners();
      this.stderrReader.close();
      this.stderrReader = null;
    }
  }
}

module.exports = {
  WorkerProcessClient,
};
