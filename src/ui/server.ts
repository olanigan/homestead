import { Hono } from "hono"
import { serveStatic } from "hono/bun"
import { serve } from "bun"
import { join } from "node:path"
import type { Registry } from "../core/registry.js"
import { discoverAll } from "../core/scanner.js"
import { engineManager } from "../engines/index.js"
import { globalEmitter } from "../observability/emitter.js"
import { createProviderApp } from "../provider/homestead.js"
import { BENCH_PRESETS, isBenchTask, runBenchmarkStream, type BenchTask } from "../benchmarks/service.js"
import { getProcessRssMb } from "../core/process-memory.js"
import { withServeDefaults } from "../core/serve-defaults.js"
import type { ServeOptions } from "../types.js"
import type { BenchmarkRecord } from "../observability/types.js"

export async function serveUi(
  port: number,
  registry: Registry,
): Promise<void> {
  const app = new Hono()

  app.route("/v1", createProviderApp(registry))
  app.get("/health", (c) => {
    const stats = registry.stats()
    return c.json({
      status: "ok",
      models_available: stats.totalModels,
      models_serving: stats.servingCount,
    })
  })
  const uiDir = join(import.meta.dir, "../../dist/ui")

  app.get("/api/models", (c) => {
    const source = c.req.query("source")
    const models = source ? registry.list(source as any) : registry.list()
    return c.json(models)
  })

  app.get("/api/models/:id", (c) => {
    const model = registry.get(c.req.param("id"))
    if (!model) return c.json({ error: "not found" }, 404)
    return c.json(model)
  })

  app.post("/api/models/:id/serve", async (c) => {
    const model = registry.get(c.req.param("id"))
    if (!model) return c.json({ error: "not found" }, 404)
    const tags = (model.metadata?.tags as string[]) || []
    if (tags.includes("vocab")) return c.json({ error: "vocabulary-only file, not a model with weights" }, 400)
    if (tags.includes("cloud")) return c.json({ error: "cloud-only model, not available locally" }, 400)
    if (tags.includes("incomplete")) return c.json({ error: "download is incomplete, missing files" }, 400)
    const engine = engineManager.selectEngine(model)
    if (!engine) return c.json({ error: `no engine for format ${model.format}` }, 400)
    try {
      let serveOpts: ServeOptions | undefined
      let port = 8080
      try {
        const body = (await c.req.json()) as Record<string, unknown>
        if (body && typeof body === "object") {
          if (typeof body.port === "number") port = body.port
          serveOpts = {
            threads: typeof body.threads === "number" ? body.threads : undefined,
            gpuLayers: typeof body.gpuLayers === "number" ? body.gpuLayers : undefined,
            batchSize: typeof body.batchSize === "number" ? body.batchSize : undefined,
            ubatchSize: typeof body.ubatchSize === "number" ? body.ubatchSize : undefined,
            flashAttn: typeof body.flashAttn === "boolean" ? body.flashAttn : undefined,
            cacheTypeK: typeof body.cacheTypeK === "string" ? body.cacheTypeK : undefined,
            cacheTypeV: typeof body.cacheTypeV === "string" ? body.cacheTypeV : undefined,
            parallel: typeof body.parallel === "number" ? body.parallel : undefined,
            draftModel: typeof body.draftModel === "string" ? body.draftModel : undefined,
            draftMax: typeof body.draftMax === "number" ? body.draftMax : undefined,
          }
        }
      } catch {}
      const proc = await engine.serve(model, port, withServeDefaults(model.id, serveOpts))
      registry.updateStatus(model.id, "serving")
      return c.json(proc)
    } catch (err) {
      return c.json({ error: String(err) }, 500)
    }
  })

  app.post("/api/models/:id/bench", async (c) => {
    const model = registry.get(c.req.param("id"))
    if (!model) return c.json({ error: "not found" }, 404)
    const tags = (model.metadata?.tags as string[]) || []
    if (tags.includes("vocab")) return c.json({ error: "vocabulary-only file, not a model with weights" }, 400)
    if (tags.includes("cloud")) return c.json({ error: "cloud-only model, not available locally" }, 400)
    if (tags.includes("incomplete")) return c.json({ error: "download is incomplete, missing files" }, 400)
    const engine = engineManager.selectEngine(model)
    if (!engine) return c.json({ error: `no engine for format ${model.format}` }, 400)

    try {
      let body: any = {}
      try {
        body = (await c.req.json()) || {}
      } catch {}

      const task: BenchTask = typeof body.task === "string" && isBenchTask(body.task) ? body.task : "chat"
      const preset = BENCH_PRESETS[task]
      const prompt = body.prompt || preset.prompt
      const maxTokens = body.maxTokens || (body.task ? preset.maxTokens : 64)
      const runs = Math.max(1, body.runs || 2)
      const serveOpts: ServeOptions = {
        threads: body.threads !== undefined ? Number(body.threads) : undefined,
        gpuLayers: body.gpuLayers !== undefined ? Number(body.gpuLayers) : undefined,
        batchSize: body.batchSize !== undefined ? Number(body.batchSize) : undefined,
        ubatchSize: body.ubatchSize !== undefined ? Number(body.ubatchSize) : undefined,
        flashAttn: body.flashAttn !== undefined ? Boolean(body.flashAttn) : undefined,
        draftModel: typeof body.draftModel === "string" ? body.draftModel : undefined,
        draftMax: typeof body.draftMax === "number" ? body.draftMax : undefined,
      }

      const benchPort = 18800 + Math.floor(Math.random() * 80)
      const proc = await engine.serve(model, benchPort, serveOpts)

      let summary: Awaited<ReturnType<typeof runBenchmarkStream>>
      let memoryMb: number | undefined
      try {
        summary = await runBenchmarkStream({
          endpoint: proc.endpoint,
          modelName: model.name,
          prompt,
          maxTokens,
          runs,
        })
        memoryMb = proc.pid ? getProcessRssMb(proc.pid) : undefined
      } finally {
        await engine.stop(proc)
      }

      const lastRun = summary.runs[summary.runs.length - 1]

      const record: BenchmarkRecord = {
        id: `bench-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        suite: body.suite || "UI Studio",
        model_id: model.id,
        model_name: model.name,
        label: body.label || (runs === 1 ? `Single Run (${maxTokens} tokens)` : `${runs} Runs Avg (-t ${serveOpts.threads ?? "auto"})`),
        config: {
          ...serveOpts,
          ...(memoryMb !== undefined ? { memoryMb } : {}),
          ...(summary.draftAcceptanceRate !== undefined ? { draftAcceptanceRate: summary.draftAcceptanceRate } : {}),
        },
        workload: { task, promptLength: prompt.length, maxTokens, runs },
        prompt_tokens: lastRun?.promptTokens,
        output_tokens: lastRun?.completionTokens,
        total_tokens: (lastRun?.promptTokens ?? 0) + (lastRun?.completionTokens ?? 0),
        ttft_ms: summary.avgTtftMs,
        prompt_tps: summary.avgPromptTps,
        completion_tps: summary.avgCompletionTps,
        total_ms: summary.avgTotalMs,
        status: "completed",
        created_at: new Date().toISOString(),
      }

      globalEmitter.getDb().insertBenchmark(record)

      return c.json({
        record,
        runs: summary.runs,
        avgTtft: summary.avgTtftMs,
        avgPromptTps: summary.avgPromptTps,
        avgCompletionTps: summary.avgCompletionTps,
        avgTotalMs: summary.avgTotalMs,
        memoryMb: memoryMb ?? null,
      })
    } catch (err) {
      return c.json({ error: String(err) }, 500)
    }
  })

  app.post("/api/models/:id/stop", async (c) => {
    const model = registry.get(c.req.param("id"))
    if (!model) return c.json({ error: "not found" }, 404)
    const engine = engineManager.selectEngine(model)
    if (!engine) return c.json({ error: "no engine" }, 400)
    const processes = engineManager.getRunningProcesses().filter((p) => p.modelId === model.id)
    for (const p of processes) await engine.stop(p)
    registry.updateStatus(model.id, "stopped")
    return c.json({ stopped: true })
  })

  app.post("/api/discover", async (c) => {
    const result = await discoverAll(registry)
    return c.json(result)
  })

  app.get("/api/status", async (c) => {
    const statuses = await engineManager.allStatuses()
    const processes = engineManager.getRunningProcesses()
    const stats = registry.stats()
    return c.json({ engines: statuses, processes, stats })
  })

  app.get("/api/stats", (c) => {
    return c.json(registry.stats())
  })

  app.get("/api/obs/stats", (c) => {
    return c.json(globalEmitter.getDb().stats())
  })

  app.get("/api/obs/sessions", (c) => {
    const limit = parseInt(c.req.query("limit") || "50", 10)
    return c.json(globalEmitter.getDb().getSessions(limit))
  })

  app.get("/api/obs/events", (c) => {
    const sessionId = c.req.query("session_id")
    const since = c.req.query("since")
    if (sessionId) {
      return c.json(globalEmitter.getDb().getSessionEvents(sessionId, since))
    }
    return c.json(globalEmitter.getDb().getRecentEvents(100))
  })

  app.get("/api/benchmarks", (c) => {
    const suite = c.req.query("suite")
    const modelId = c.req.query("model_id")
    const limit = parseInt(c.req.query("limit") || "100", 10)
    return c.json(globalEmitter.getDb().getBenchmarks({ suite, model_id: modelId, limit }))
  })

  app.post("/api/benchmarks", async (c) => {
    try {
      const record = await c.req.json()
      const ok = globalEmitter.getDb().insertBenchmark(record)
      return c.json({ success: ok }, ok ? 201 : 400)
    } catch (err) {
      return c.json({ error: String(err) }, 400)
    }
  })

  app.delete("/api/benchmarks", (c) => {
    const suite = c.req.query("suite")
    globalEmitter.getDb().deleteBenchmarks(suite)
    return c.json({ deleted: true })
  })

  app.get("/api/obs/stream", (c) => {
    const filterPool = c.req.query("pool")
    const filterTag = c.req.query("tag")
    const filterSession = c.req.query("session_id")
    const stream = new ReadableStream({
      start(controller) {
        const unsub = globalEmitter.subscribe((event) => {
          if (filterPool && event.pool !== filterPool) return
          if (filterTag && !event.tags.includes(filterTag)) return
          if (filterSession && event.session_id !== filterSession) return
          const frame = `event: event\ndata: ${JSON.stringify(event)}\n\n`
          try { controller.enqueue(new TextEncoder().encode(frame)) } catch { unsub() }
        })
        c.req.raw.signal.addEventListener("abort", unsub)
      },
    })
    return new Response(stream, {
      headers: {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        Connection: "keep-alive",
      },
    })
  })

  try {
    const { readdirSync } = await import("node:fs")
    readdirSync(join(uiDir, "assets"))
    app.use("/*", serveStatic({ root: uiDir }))
  } catch {
    app.get("/*", (c) => c.text("Web UI not built. Run: cd src/ui/frontend && npm run build\n"))
  }

  const server = serve({
    fetch: app.fetch,
    port,
    // Bun's default idleTimeout is 10s. Local model auto-serve (cold-loading
    // a multi-GB GGUF on CPU) and long generations routinely exceed that,
    // which kills the connection mid-request and surfaces to clients (e.g.
    // Pi) as a generic "Connection error." with no indication why. This is
    // a localhost dev tool, not a public-facing server, so disable the
    // idle timeout rather than picking another arbitrary ceiling.
    idleTimeout: 0,
  })

  console.log(`  UI: http://localhost:${port}`)
  console.log(`  API: http://localhost:${port}/api/`)
  console.log(`  Provider: http://localhost:${port}/v1/`)

  process.on("SIGINT", () => {
    server.stop()
    process.exit(0)
  })
}
