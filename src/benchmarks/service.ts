import { resolveProxyUrl, extractTimings } from "../provider/proxy.js"

export type BenchTask = "chat" | "coding" | "long-ctx"

export interface BenchPreset {
  prompt: string
  maxTokens: number
  description: string
}

const CODING_PROMPT = `Refactor the following TypeScript TTL cache class to fix edge-case bugs and improve maintainability:

\`\`\`ts
export class TtlCache<V> {
  private store = new Map<string, { value: V; expiresAt: number }>()
  constructor(private defaultTtlMs: number, private maxEntries: number) {}

  get(key: string): V | undefined {
    const entry = this.store.get(key)
    if (!entry) return undefined
    if (Date.now() > entry.expiresAt) {
      this.store.delete(key)
      return undefined
    }
    return entry.value
  }

  set(key: string, value: V, ttlMs?: number): void {
    if (this.store.size >= this.maxEntries) {
      const oldest = this.store.keys().next().value
      if (oldest) this.store.delete(oldest)
    }
    this.store.set(key, { value, expiresAt: Date.now() + (ttlMs ?? this.defaultTtlMs) })
  }
}
\`\`\`

Requirements:
1. Fix all edge cases (updating an existing key when at capacity, non-positive TTL/maxEntries, LRU promotion on get/set, purging expired entries before evicting live entries, injectable clock for deterministic testing).
2. Return a clean, strongly typed TypeScript implementation.
3. Provide concise unit tests covering expiration, LRU eviction, capacity=1, and key overwrite.`

const LONG_CTX_PROMPT = `You are reviewing a multi-file TypeScript job scheduler and rate-limiter service. Read all four files carefully and answer the bug-finding question at the end.

=== FILE: src/scheduler/types.ts ===
export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled"

export interface JobSpec {
  id: string
  tenantId: string
  priority: number
  maxAttempts: number
  timeoutMs: number
  payload: Record<string, unknown>
}

export interface JobState extends JobSpec {
  status: JobStatus
  attempts: number
  createdAt: number
  startedAt?: number
  finishedAt?: number
  lastError?: string
}

export interface TenantQuota {
  tenantId: string
  maxConcurrent: number
  tokensPerSecond: number
  burstCapacity: number
}

export interface DispatchDecision {
  allowed: boolean
  reason?: "quota_concurrency" | "quota_rate_limit" | "duplicate_id"
  retryAfterMs?: number
}

=== FILE: src/scheduler/token-bucket.ts ===
export class TokenBucket {
  private tokens: number
  private lastRefillMs: number

  constructor(
    private readonly capacity: number,
    private readonly refillPerSecond: number,
    private readonly now: () => number = Date.now,
  ) {
    this.tokens = capacity
    this.lastRefillMs = now()
  }

  private refill(): void {
    const current = this.now()
    const elapsedSec = Math.max(0, (current - this.lastRefillMs) / 1000)
    if (elapsedSec <= 0) return
    this.tokens = Math.min(this.capacity, this.tokens + elapsedSec * this.refillPerSecond)
    this.lastRefillMs = current
  }

  tryConsume(cost = 1): { ok: boolean; retryAfterMs: number } {
    this.refill()
    if (this.tokens >= cost) {
      this.tokens -= cost
      return { ok: true, retryAfterMs: 0 }
    }
    const deficit = cost - this.tokens
    const retryAfterMs = Math.ceil((deficit / this.refillPerSecond) * 1000)
    return { ok: false, retryAfterMs }
  }

  available(): number {
    this.refill()
    return this.tokens
  }
}

=== FILE: src/scheduler/quota-manager.ts ===
import type { DispatchDecision, TenantQuota } from "./types.js"
import { TokenBucket } from "./token-bucket.js"

export class QuotaManager {
  private quotas = new Map<string, TenantQuota>()
  private buckets = new Map<string, TokenBucket>()
  private inFlight = new Map<string, number>()

  constructor(private readonly now: () => number = Date.now) {}

  registerTenant(quota: TenantQuota): void {
    this.quotas.set(quota.tenantId, quota)
    this.buckets.set(
      quota.tenantId,
      new TokenBucket(quota.burstCapacity, quota.tokensPerSecond, this.now),
    )
    if (!this.inFlight.has(quota.tenantId)) {
      this.inFlight.set(quota.tenantId, 0)
    }
  }

  acquire(tenantId: string): DispatchDecision {
    const quota = this.quotas.get(tenantId)
    if (!quota) return { allowed: true }

    const active = this.inFlight.get(tenantId) ?? 0
    if (active >= quota.maxConcurrent) {
      return { allowed: false, reason: "quota_concurrency", retryAfterMs: 250 }
    }

    const bucket = this.buckets.get(tenantId)!
    const rate = bucket.tryConsume(1)
    if (!rate.ok) {
      return { allowed: false, reason: "quota_rate_limit", retryAfterMs: rate.retryAfterMs }
    }

    this.inFlight.set(tenantId, active + 1)
    return { allowed: true }
  }

  release(tenantId: string): void {
    const active = this.inFlight.get(tenantId) ?? 0
    this.inFlight.set(tenantId, Math.max(0, active - 1))
  }

  getActiveCount(tenantId: string): number {
    return this.inFlight.get(tenantId) ?? 0
  }
}

=== FILE: src/scheduler/worker-pool.ts ===
import type { JobSpec, JobState } from "./types.js"
import type { QuotaManager } from "./quota-manager.js"

export type JobHandler = (job: JobState, signal: AbortSignal) => Promise<void>

export class WorkerPool {
  private jobs = new Map<string, JobState>()
  private queue: string[] = []
  private timers = new Map<string, ReturnType<typeof setTimeout>>()

  constructor(
    private readonly quotas: QuotaManager,
    private readonly handler: JobHandler,
    private readonly now: () => number = Date.now,
  ) {}

  enqueue(spec: JobSpec): JobState {
    if (this.jobs.has(spec.id)) {
      throw new Error(\`Duplicate job id: \${spec.id}\`)
    }
    const state: JobState = {
      ...spec,
      status: "queued",
      attempts: 0,
      createdAt: this.now(),
    }
    this.jobs.set(spec.id, state)
    this.queue.push(spec.id)
    this.queue.sort((a, b) => (this.jobs.get(b)?.priority ?? 0) - (this.jobs.get(a)?.priority ?? 0))
    return state
  }

  async drainOnce(): Promise<number> {
    let dispatched = 0
    const deferred: string[] = []

    while (this.queue.length > 0) {
      const jobId = this.queue.shift()!
      const job = this.jobs.get(jobId)
      if (!job || job.status !== "queued") continue

      const decision = this.quotas.acquire(job.tenantId)
      if (!decision.allowed) {
        deferred.push(jobId)
        continue
      }

      dispatched++
      this.runJob(job)
    }

    this.queue.unshift(...deferred)
    return dispatched
  }

  private async runJob(job: JobState): Promise<void> {
    job.status = "running"
    job.attempts += 1
    job.startedAt = this.now()

    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(new Error("timeout")), job.timeoutMs)
    this.timers.set(job.id, timer)

    try {
      await this.handler(job, controller.signal)
      job.status = "succeeded"
      job.finishedAt = this.now()
    } catch (err) {
      job.lastError = err instanceof Error ? err.message : String(err)
      if (job.attempts < job.maxAttempts) {
        job.status = "queued"
        this.queue.push(job.id)
        return
      }
      job.status = "failed"
      job.finishedAt = this.now()
    } finally {
      const t = this.timers.get(job.id)
      if (t) clearTimeout(t)
      this.timers.delete(job.id)
    }
    this.quotas.release(job.tenantId)
  }

  cancel(jobId: string): boolean {
    const job = this.jobs.get(jobId)
    if (!job || job.status === "succeeded" || job.status === "failed") return false
    job.status = "cancelled"
    job.finishedAt = this.now()
    return true
  }
}

=== QUESTION ===
Identify the concurrency/resource leak bug in \`WorkerPool.runJob\` when a job fails and is retried, explain why it causes tenant starvation, and show the exact minimal fix.`

export const BENCH_PRESETS: Record<BenchTask, BenchPreset> = {
  chat: {
    prompt: "Explain quantum computing in 3 simple paragraphs.",
    maxTokens: 128,
    description: "Short general chat prompt (128 output tokens)",
  },
  coding: {
    prompt: CODING_PROMPT,
    maxTokens: 512,
    description: "TypeScript refactoring, edge-case fixes, and unit tests (512 output tokens)",
  },
  "long-ctx": {
    prompt: LONG_CTX_PROMPT,
    maxTokens: 256,
    description: "Multi-file codebase context (~1.2k-1.5k prompt tokens) with bug analysis (256 output tokens)",
  },
}

export function isBenchTask(value: string): value is BenchTask {
  return value === "chat" || value === "coding" || value === "long-ctx"
}

export interface BenchmarkRunMetrics {
  ttftMs: number
  promptTps: number
  completionTps: number
  promptTokens: number
  completionTokens: number
  totalMs: number
  /** Present only when the server ran with a drafter. */
  draftTokens?: number
  draftAcceptedTokens?: number
}

export interface BenchmarkRunSummary {
  runs: BenchmarkRunMetrics[]
  avgTtftMs: number
  avgPromptTps: number
  avgCompletionTps: number
  avgTotalMs: number
  totalTokens: number
  /** Accepted / drafted tokens over all runs (0-1); absent when nothing was drafted. */
  draftAcceptanceRate?: number
}

export interface RunBenchmarkStreamOptions {
  endpoint: string
  modelName: string
  prompt: string
  maxTokens: number
  runs: number
  temperature?: number
  headers?: Record<string, string>
  onRunComplete?: (run: BenchmarkRunMetrics, runIndex: number, totalRuns: number) => void
}

function round2(n: number): number {
  return Number(n.toFixed(2))
}

export async function runBenchmarkStream(
  opts: RunBenchmarkStreamOptions,
): Promise<BenchmarkRunSummary> {
  const targetUrl = resolveProxyUrl(opts.endpoint, "/chat/completions")
  const totalRuns = Math.max(1, Math.floor(opts.runs))
  const temperature = opts.temperature ?? 0
  const runResults: BenchmarkRunMetrics[] = []

  for (let i = 1; i <= totalRuns; i++) {
    const startedAt = Date.now()
    const res = await fetch(targetUrl, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(opts.headers ?? {}),
      },
      body: JSON.stringify({
        model: opts.modelName,
        messages: [{ role: "user", content: opts.prompt }],
        max_tokens: opts.maxTokens,
        temperature,
        stream: true,
        stream_options: { include_usage: true },
      }),
    })

    if (!res.ok || !res.body) {
      throw new Error(`Inference request failed with HTTP ${res.status}: ${await res.text()}`)
    }

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let sseBuffer = ""
    let firstTokenTs = 0
    let streamedTokenChunks = 0
    let usagePromptTokens: number | undefined
    let usageCompletionTokens: number | undefined
    let serverPromptTps: number | undefined
    let serverCompletionTps: number | undefined
    let serverTtftMs: number | undefined
    let timingsPromptN: number | undefined
    let timingsPredictedN: number | undefined
    let draftTokens: number | undefined
    let draftAcceptedTokens: number | undefined

    const processLine = (rawLine: string): void => {
      const trimmed = rawLine.trim()
      if (!trimmed.startsWith("data:")) return
      const dataStr = trimmed.slice(5).trim()
      if (!dataStr || dataStr === "[DONE]") return
      try {
        const parsed = JSON.parse(dataStr) as {
          choices?: Array<{ delta?: { content?: unknown; reasoning_content?: unknown } }>
          usage?: { prompt_tokens?: number; completion_tokens?: number }
          timings?: Record<string, unknown>
        }
        const delta = parsed.choices?.[0]?.delta
        const hasContent = typeof delta?.content === "string" && delta.content.length > 0
        const hasReasoning = typeof delta?.reasoning_content === "string" && delta.reasoning_content.length > 0
        if (hasContent || hasReasoning) {
          if (!firstTokenTs) {
            firstTokenTs = Date.now()
          }
          streamedTokenChunks++
        }
        if (parsed.usage) {
          if (typeof parsed.usage.prompt_tokens === "number" && parsed.usage.prompt_tokens > 0) {
            usagePromptTokens = parsed.usage.prompt_tokens
          }
          if (typeof parsed.usage.completion_tokens === "number" && parsed.usage.completion_tokens > 0) {
            usageCompletionTokens = parsed.usage.completion_tokens
          }
        }
        const timings = extractTimings(parsed)
        if (timings) {
          if (typeof timings.prompt_per_second === "number" && timings.prompt_per_second > 0) {
            serverPromptTps = round2(timings.prompt_per_second)
          }
          if (typeof timings.predicted_per_second === "number" && timings.predicted_per_second > 0) {
            serverCompletionTps = round2(timings.predicted_per_second)
          }
          if (typeof timings.prompt_ms === "number" && timings.prompt_ms >= 0) {
            serverTtftMs = round2(timings.prompt_ms)
          }
          if (typeof timings.prompt_n === "number" && timings.prompt_n > 0) {
            timingsPromptN = timings.prompt_n
          }
          if (typeof timings.predicted_n === "number" && timings.predicted_n > 0) {
            timingsPredictedN = timings.predicted_n
          }
          if (typeof timings.draft_n === "number" && timings.draft_n > 0) {
            draftTokens = timings.draft_n
            draftAcceptedTokens = timings.draft_n_accepted ?? 0
          }
        }
      } catch {
        // Ignore malformed SSE lines
      }
    }

    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      sseBuffer += decoder.decode(value, { stream: true })
      const lines = sseBuffer.split("\n")
      sseBuffer = lines.pop() ?? ""
      for (const line of lines) {
        processLine(line)
      }
    }
    const flushed = decoder.decode()
    if (flushed) sseBuffer += flushed
    if (sseBuffer.trim().length > 0) {
      for (const line of sseBuffer.split("\n")) {
        processLine(line)
      }
    }

    const totalMs = Date.now() - startedAt
    const promptTokens = usagePromptTokens ?? timingsPromptN ?? Math.max(1, Math.round(opts.prompt.length / 4))
    const completionTokens = usageCompletionTokens ?? timingsPredictedN ?? streamedTokenChunks
    const measuredTtftMs = firstTokenTs ? firstTokenTs - startedAt : totalMs
    const ttftMs = serverTtftMs ?? measuredTtftMs
    const genMs = Math.max(1, totalMs - (firstTokenTs ? firstTokenTs - startedAt : 0))
    const promptTps = serverPromptTps ?? round2(promptTokens / (Math.max(1, ttftMs) / 1000))
    const completionTps = serverCompletionTps ?? round2(completionTokens / (genMs / 1000))

    const metrics: BenchmarkRunMetrics = {
      ttftMs,
      promptTps,
      completionTps,
      promptTokens,
      completionTokens,
      totalMs,
      ...(draftTokens !== undefined ? { draftTokens, draftAcceptedTokens } : {}),
    }
    runResults.push(metrics)
    opts.onRunComplete?.(metrics, i, totalRuns)
  }

  const avgTtftMs = round2(runResults.reduce((acc, r) => acc + r.ttftMs, 0) / runResults.length)
  const avgPromptTps = round2(runResults.reduce((acc, r) => acc + r.promptTps, 0) / runResults.length)
  const avgCompletionTps = round2(runResults.reduce((acc, r) => acc + r.completionTps, 0) / runResults.length)
  const avgTotalMs = round2(runResults.reduce((acc, r) => acc + r.totalMs, 0) / runResults.length)
  const totalTokens = runResults.reduce((acc, r) => acc + r.promptTokens + r.completionTokens, 0)

  const drafted = runResults.reduce((acc, r) => acc + (r.draftTokens ?? 0), 0)
  const accepted = runResults.reduce((acc, r) => acc + (r.draftAcceptedTokens ?? 0), 0)

  return {
    runs: runResults,
    avgTtftMs,
    avgPromptTps,
    avgCompletionTps,
    avgTotalMs,
    totalTokens,
    ...(drafted > 0 ? { draftAcceptanceRate: Number((accepted / drafted).toFixed(4)) } : {}),
  }
}
