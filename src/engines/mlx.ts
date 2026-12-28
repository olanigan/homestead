import { spawn, execSync } from "node:child_process"
import { createInterface } from "node:readline"
import { existsSync, mkdirSync, readdirSync, readFileSync, unlinkSync, writeFileSync } from "node:fs"
import { homedir } from "node:os"
import { join, resolve } from "node:path"
import { createServer } from "node:net"
import type { ModelRecord, EngineAdapter, ServingProcess, EngineStatus, ServeOptions } from "../types.js"
import { globalEmitter } from "../observability/emitter.js"
import { addServer, removeServer } from "../core/server-state.js"
import { getProcessRssMb } from "../core/process-memory.js"
import { reusableServeOptions } from "../core/serve-defaults.js"
import { runningProcesses } from "./state.js"

const PID_DIR = join(homedir(), ".homestead")

function pidFilePathFor(modelId: string): string {
  const safe = modelId.replace(/[^a-zA-Z0-9._-]/g, "_")
  return join(PID_DIR, `mlx-server-${safe}.pid`)
}

export interface ResolvedMlxBin {
  bin: string
  args: string[]
}

export interface ResolveMlxBinDeps {
  which?: (name: string) => string | null
  exists?: (path: string) => boolean
  home?: string
  canImportMlx?: (pythonBin: string) => boolean
}

function defaultWhich(name: string): string | null {
  try {
    const resolved = execSync(`which ${name} 2>/dev/null`, { encoding: "utf8" }).trim()
    return resolved || null
  } catch {
    return null
  }
}

function defaultCanImportMlx(pythonBin: string): boolean {
  try {
    execSync(`"${pythonBin}" -c "import mlx_lm"`, {
      stdio: ["ignore", "ignore", "ignore"],
      timeout: 3000,
    })
    return true
  } catch {
    return false
  }
}

/**
 * Resolve the local `mlx_lm.server` entrypoint, preferring real local installs:
 *   1. `mlx_lm.server` on PATH
 *   2. `mlx_lm` on PATH (invoked as `mlx_lm server`)
 *   3. `~/.local/bin/mlx_lm.server`
 *   4. `~/.local/bin/mlx_lm` (invoked as `mlx_lm server`)
 *   5. `uvx` on PATH (invoked as `uvx --from mlx-lm mlx_lm.server`)
 *   6. `python3` on PATH when `import mlx_lm` succeeds (`python3 -m mlx_lm.server`)
 */
export function resolveMlxBin(deps: ResolveMlxBinDeps = {}): ResolvedMlxBin | null {
  const which = deps.which ?? defaultWhich
  const exists = deps.exists ?? existsSync
  const home = deps.home ?? homedir()
  const canImportMlx = deps.canImportMlx ?? defaultCanImportMlx

  const directServer = which("mlx_lm.server")
  if (directServer) return { bin: directServer, args: [] }

  const directCli = which("mlx_lm")
  if (directCli) return { bin: directCli, args: ["server"] }

  const localPaths: ResolvedMlxBin[] = [
    { bin: join(home, ".local", "bin", "mlx_lm.server"), args: [] },
    { bin: join(home, ".local", "bin", "mlx_lm"), args: ["server"] },
  ]
  for (const candidate of localPaths) {
    if (exists(candidate.bin)) return candidate
  }

  const uvx = which("uvx")
  if (uvx) return { bin: uvx, args: ["--from", "mlx-lm", "mlx_lm.server"] }

  const python3 = which("python3")
  if (python3 && canImportMlx(python3)) {
    return { bin: python3, args: ["-m", "mlx_lm.server"] }
  }

  return null
}

/**
 * Resolve an MLX model path for `mlx_lm.server --model <path>`.
 *
 * For HuggingFace hub cache directories (`~/.cache/huggingface/hub/models--...`),
 * resolves `refs/main` (or `refs/master`, or the first snapshot directory containing
 * `config.json`) to the actual snapshot directory so `mlx_lm.server` loads directly
 * from local weights without hitting the network.
 *
 * Direct directories containing `config.json` and non-existent paths (such as HF repo
 * IDs like `LiquidAI/LFM2.5-1.2B-Instruct-MLX-4bit`) are returned as-is.
 */
export function resolveMlxModelPath(modelPath: string): string {
  if (!modelPath || !existsSync(modelPath)) return modelPath

  if (existsSync(join(modelPath, "config.json"))) {
    return resolve(modelPath)
  }

  const refsDir = join(modelPath, "refs")
  if (existsSync(refsDir)) {
    for (const refName of ["main", "master"]) {
      try {
        const target = readFileSync(join(refsDir, refName), "utf8").trim()
        if (!target) continue
        const snapDir = join(modelPath, "snapshots", target)
        if (existsSync(join(snapDir, "config.json"))) {
          return resolve(snapDir)
        }
        if (existsSync(snapDir)) {
          return resolve(snapDir)
        }
      } catch {}
    }
  }

  const snapshotsDir = join(modelPath, "snapshots")
  if (existsSync(snapshotsDir)) {
    try {
      const snaps = readdirSync(snapshotsDir).filter((s) => s !== ".no_exist").sort()
      for (const snap of snaps) {
        const snapDir = join(snapshotsDir, snap)
        if (existsSync(join(snapDir, "config.json"))) {
          return resolve(snapDir)
        }
      }
      if (snaps[0]) {
        return resolve(join(snapshotsDir, snaps[0]))
      }
    } catch {}
  }

  return resolve(modelPath)
}

/**
 * Pure helper to construct CLI arguments for `mlx_lm.server`.
 * Only emits flags verified against `mlx_lm.server --help`.
 */
export function buildMlxArgs(
  binArgs: string[],
  _model: ModelRecord,
  modelPath: string,
  host: string,
  port: number,
  opts?: ServeOptions,
): { argv: string[] } {
  const argv: string[] = [
    ...binArgs,
    "--model", modelPath,
    "--host", host,
    "--port", String(port),
    "--log-level", "INFO",
  ]

  if (opts?.draftModel) {
    argv.push("--draft-model", resolveMlxModelPath(opts.draftModel))
    if (typeof opts.draftMax === "number" && opts.draftMax > 0) {
      argv.push("--num-draft-tokens", String(opts.draftMax))
    }
  }

  return { argv }
}

function findFreePort(start = 18766, end = 18800): number {
  for (let port = start; port <= end; port++) {
    const server = createServer()
    try {
      server.listen(port, "127.0.0.1")
      server.close()
      return port
    } catch {
      server.close()
    }
  }
  const server = createServer()
  server.listen(0, "127.0.0.1")
  const port = (server.address() as { port: number }).port
  server.close()
  return port
}

function pidAlive(pid: number): boolean {
  if (!(pid > 0)) return false
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}

function processNameMatches(pid: number, needle: string): boolean {
  try {
    const out = execSync(`ps -p ${pid} -o comm=`, { encoding: "utf8", timeout: 3000 }).trim().toLowerCase()
    return out.includes(needle.toLowerCase())
  } catch {
    return false
  }
}

function writePidFile(modelId: string, pid: number): void {
  mkdirSync(PID_DIR, { recursive: true })
  writeFileSync(pidFilePathFor(modelId), String(pid), "utf8")
}

function clearPidFile(modelId: string): void {
  try { unlinkSync(pidFilePathFor(modelId)) } catch {}
}

function cleanupStalePidFile(modelId: string): void {
  const pidFile = pidFilePathFor(modelId)
  try {
    if (!existsSync(pidFile)) return
    const raw = readFileSync(pidFile, "utf8").trim()
    if (!raw) { clearPidFile(modelId); return }
    const pid = parseInt(raw, 10)
    if (isNaN(pid)) { clearPidFile(modelId); return }
    if (!pidAlive(pid)) { clearPidFile(modelId); return }
    if (processNameMatches(pid, "mlx") || processNameMatches(pid, "python")) {
      try {
        process.kill(pid, "SIGTERM")
        const deadline = Date.now() + 2000
        while (Date.now() < deadline && pidAlive(pid)) {
          // Wait briefly for graceful exit
        }
        if (pidAlive(pid)) process.kill(pid, "SIGKILL")
      } catch {}
    }
    clearPidFile(modelId)
  } catch {}
}

interface MlxProcess {
  process: ReturnType<typeof spawn>
  port: number
  host: string
  model: ModelRecord
  modelPath: string
  lastStderr: string[]
}

export class MlxAdapter implements EngineAdapter {
  kind = "mlx" as const
  name = "MLX"
  priority = 25
  private binResolver: () => ResolvedMlxBin | null
  private resolved: ResolvedMlxBin | null
  private processes = new Map<string, MlxProcess>()
  private _watchdogInterval: ReturnType<typeof setInterval> | null = null

  constructor(binResolver: () => ResolvedMlxBin | null = () => resolveMlxBin()) {
    this.binResolver = binResolver
    this.resolved = this.binResolver()
  }

  get isAvailable(): boolean {
    return this.resolved !== null
  }

  get servedCount(): number {
    return this.processes.size
  }

  private endpointFor(entry: MlxProcess): string {
    return entry.port ? `http://${entry.host}:${entry.port}/v1` : ""
  }

  private isAliveEntry(entry: MlxProcess): boolean {
    return entry.process.exitCode === null
  }

  canHandle(model: ModelRecord): boolean {
    return model.format === "mlx" || model.engine === "mlx" || model.source === "mlx"
  }

  buildArgv(model: ModelRecord, port: number, opts?: ServeOptions, modelPathOverride?: string): string[] {
    const resolvedArgs = this.resolved?.args ?? []
    const host = "127.0.0.1"
    const modelPath = modelPathOverride ?? resolveMlxModelPath(model.path)
    return buildMlxArgs(resolvedArgs, model, modelPath, host, port, opts).argv
  }

  async serve(model: ModelRecord, port: number, opts?: ServeOptions): Promise<ServingProcess> {
    const existing = runningProcesses.get(model.id)
    if (existing) return existing

    const existingLocal = this.processes.get(model.id)
    if (existingLocal && this.isAliveEntry(existingLocal)) {
      return {
        modelId: model.id,
        engineKind: this.kind,
        pid: existingLocal.process.pid ?? 0,
        port: existingLocal.port,
        endpoint: this.endpointFor(existingLocal),
        startedAt: new Date().toISOString(),
      }
    }

    const resolved = this.binResolver()
    this.resolved = resolved ?? this.resolved
    if (!this.resolved) {
      throw new Error(
        "mlx_lm.server binary not found. Install via: uv tool install mlx-lm\n" +
        "Or: pip install mlx-lm"
      )
    }

    cleanupStalePidFile(model.id)

    const host = "127.0.0.1"
    const resolvedPort = port || findFreePort()
    const modelPath = resolveMlxModelPath(model.path)

    const { argv } = buildMlxArgs(
      this.resolved.args,
      model,
      modelPath,
      host,
      resolvedPort,
      opts,
    )

    const proc = spawn(this.resolved.bin, argv, opts?.detach ? { stdio: "ignore", detached: true } : { stdio: "pipe" })
    if (opts?.detach) proc.unref()

    const entry: MlxProcess = { process: proc, port: resolvedPort, host, model, modelPath, lastStderr: [] }
    this.processes.set(model.id, entry)
    writePidFile(model.id, proc.pid ?? 0)

    this.tailStderr(model.id, proc)

    if (typeof process !== "undefined") {
      const parentPid = parseInt(process.env.MINICPM_PARENT_PID ?? "", 10)
      if (parentPid > 0) {
        this.startWatchdog(parentPid)
      }
    }

    const sessionId = `mlx-${model.id}-${Date.now()}`
    const sp: ServingProcess = {
      modelId: model.id,
      engineKind: this.kind,
      pid: proc.pid ?? 0,
      port: resolvedPort,
      endpoint: this.endpointFor(entry),
      startedAt: new Date().toISOString(),
      serveOptions: reusableServeOptions(opts),
    }
    runningProcesses.set(model.id, sp)
    addServer(sp)

    globalEmitter.modelLoaded(sessionId, model.id, model.name, this.kind, {
      endpoint: sp.endpoint,
      port: sp.port,
      pid: sp.pid,
      format: model.format,
    })

    try {
      await this.waitForHealth(model.id, 120_000)
    } catch (err) {
      this.processes.delete(model.id)
      runningProcesses.delete(model.id)
      removeServer(model.id)
      globalEmitter.modelUnloaded(sessionId, model.id, model.name, this.kind, {
        reason: "health_timeout",
        duration_sec: 0,
        total_requests: 0,
      })
      throw err
    }

    proc.on("exit", () => {
      this.processes.delete(model.id)
      runningProcesses.delete(model.id)
      removeServer(model.id)
      clearPidFile(model.id)
      if (this.processes.size === 0) this.stopWatchdog()
      globalEmitter.modelUnloaded(sessionId, model.id, model.name, this.kind, {
        reason: "process_exit",
        duration_sec: (Date.now() - new Date(sp.startedAt).getTime()) / 1000,
        total_requests: 0,
      })
    })

    return sp
  }

  async stop(sp: ServingProcess): Promise<void> {
    const entry = this.processes.get(sp.modelId)
    if (entry) {
      this.processes.delete(sp.modelId)
      const proc = entry.process
      try { process.kill(proc.pid!, "SIGTERM") } catch {}
      const deadline = Date.now() + 5_000
      while (Date.now() < deadline && proc.exitCode === null) {
        await new Promise((r) => setTimeout(r, 100))
      }
      if (proc.exitCode === null) {
        try { process.kill(proc.pid!, "SIGKILL") } catch {}
      }
    } else if (sp.pid && sp.pid > 0) {
      try { process.kill(sp.pid, "SIGTERM") } catch {}
      const deadline = Date.now() + 5_000
      while (Date.now() < deadline && pidAlive(sp.pid)) {
        await new Promise((r) => setTimeout(r, 100))
      }
      if (pidAlive(sp.pid)) {
        try { process.kill(sp.pid, "SIGKILL") } catch {}
      }
    }
    clearPidFile(sp.modelId)
    removeServer(sp.modelId)
    runningProcesses.delete(sp.modelId)
    if (this.processes.size === 0) this.stopWatchdog()
    const sessionId = `mlx-${sp.modelId}-${new Date(sp.startedAt).getTime()}`
    globalEmitter.modelUnloaded(sessionId, sp.modelId, sp.modelId, this.kind, {
      reason: "user_stop",
      duration_sec: (Date.now() - new Date(sp.startedAt).getTime()) / 1000,
      total_requests: 0,
    })
  }

  async status(): Promise<EngineStatus> {
    const entries = [...this.processes.values()]
    const latest = entries[entries.length - 1]
    const targetPort = latest?.port || 8080
    let totalRssMb = 0
    let hasRss = false
    for (const entry of entries) {
      if (this.isAliveEntry(entry) && entry.process.pid) {
        const rss = getProcessRssMb(entry.process.pid)
        if (rss !== undefined) {
          totalRssMb += rss
          hasRss = true
        }
      }
    }
    const memoryMb = hasRss ? Math.round(totalRssMb * 10) / 10 : undefined
    try {
      const res = await fetch(`http://127.0.0.1:${targetPort}/v1/models`, { signal: AbortSignal.timeout(2000) })
      return {
        kind: this.kind,
        running: res.ok,
        modelsCount: this.processes.size,
        port: targetPort,
        version: null,
        healthy: res.ok,
        ...(memoryMb !== undefined ? { memoryMb } : {}),
      }
    } catch {
      return {
        kind: this.kind,
        running: false,
        modelsCount: this.processes.size,
        port: targetPort,
        version: null,
        healthy: false,
        ...(memoryMb !== undefined ? { memoryMb } : {}),
      }
    }
  }

  async discover(): Promise<ModelRecord[]> {
    const { scanMlx } = await import("../scanners/mlx.js")
    return scanMlx()
  }

  private tailStderr(modelId: string, proc: ReturnType<typeof spawn>): void {
    if (!proc.stderr) return
    const rl = createInterface({ input: proc.stderr })
    rl.on("line", (line) => {
      const entry = this.processes.get(modelId)
      if (!entry) return
      entry.lastStderr.push(line)
      if (entry.lastStderr.length > 80) entry.lastStderr.shift()
    })
  }

  private async waitForHealth(modelId: string, timeoutMs: number): Promise<void> {
    const deadline = Date.now() + timeoutMs
    let lastErr: unknown = null
    while (Date.now() < deadline) {
      const entry = this.processes.get(modelId)
      if (!entry) {
        throw new Error(`mlx_lm.server process for ${modelId} was removed before it became healthy`)
      }
      if (entry.process.exitCode !== null) {
        const code = entry.process.exitCode
        const tail = entry.lastStderr.slice(-30).join("\n") || "(no stderr)"
        clearPidFile(modelId)
        throw new Error(
          `mlx_lm.server exited early code=${code}\n----- stderr tail -----\n${tail}`
        )
      }
      try {
        const res = await fetch(`http://${entry.host}:${entry.port}/v1/models`, {
          signal: AbortSignal.timeout(2_000),
        })
        if (res.status === 200) return
      } catch (err) {
        lastErr = String(err)
      }
      await new Promise((r) => setTimeout(r, 400))
    }
    const entry = this.processes.get(modelId)
    const tail = entry?.lastStderr.slice(-30).join("\n") || "(no stderr)"
    clearPidFile(modelId)
    throw new Error(
      `mlx_lm.server did not become ready in ${(timeoutMs / 1000).toFixed(0)}s (last: ${lastErr})\n----- stderr tail -----\n${tail}`
    )
  }

  private startWatchdog(parentPid: number): void {
    if (this._watchdogInterval) return
    this._watchdogInterval = setInterval(() => {
      try {
        process.kill(parentPid, 0)
      } catch {
        for (const [, sp] of runningProcesses) {
          if (sp.engineKind === this.kind) {
            this.stop(sp)
          }
        }
      }
    }, 2_000)
  }

  private stopWatchdog(): void {
    if (this._watchdogInterval) {
      clearInterval(this._watchdogInterval)
      this._watchdogInterval = null
    }
  }
}
