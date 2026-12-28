import { existsSync, statSync } from "node:fs"
import { resolve } from "node:path"
import { Command } from "commander"
import type { ModelSource, ModelRecord, ServingProcess, ServeOptions } from "../types.js"
import { Registry } from "../core/registry.js"
import { discoverAll } from "../core/scanner.js"
import { engineManager, resolveCtxSize } from "../engines/index.js"
import { formatProfileSummary, isServeProfileName, resolveServeOptions } from "../core/profiles.js"
import { ObsDb } from "../observability/db.js"
import type { BenchmarkRecord } from "../observability/types.js"
import { BENCH_PRESETS, isBenchTask, runBenchmarkStream, type BenchTask } from "../benchmarks/service.js"
import { getProcessRssMb } from "../core/process-memory.js"
import { resolveProviderApiKey } from "../core/credentials.js"
import { formatBytes } from "../core/format.js"
import { clearServeDefaults, setServeDefaults, withServeDefaults } from "../core/serve-defaults.js"

interface ListOptions {
  source?: ModelSource
  format?: string
  tag?: string
  json?: boolean
}

export function registerCli(program: Command): void {


  const registry = new Registry()
  const logger = console

  program
    .name("homestead")
    .description("Your Local AI Harness")
    .version("0.0.5", "-v, --version", "Output the current version")
    .showHelpAfterError()

  program
    .command("version")
    .description("Show the version of Homestead")
    .action(() => {
      logger.log("0.0.5")
    })

  program
    .command("discover")
    .description("Scan all model sources and update the registry")
    .option("--json", "Emit JSON")
    .action(async (opts: { json?: boolean }) => {
      const result = await discoverAll(registry)
      if (opts.json) {
        logger.log(JSON.stringify(result, null, 2))
        return
      }
      logger.log("\n  Discovery complete")
      for (const s of result.discover.scanned) {
        logger.log(`  ${s}`)
      }
      logger.log(`\n  Total models in registry: ${result.models.length}`)
      logger.log(`  New models: ${result.discover.newModels}`)
      logger.log(`  Time: ${result.discover.elapsedMs}ms`)
      if (result.discover.failedScanners.length > 0) {
        logger.log(`  Failed scanners:`)
        for (const f of result.discover.failedScanners) {
          logger.log(`    ${f.name}: ${f.error}`)
        }
      }
    })

  program
    .command("list")
    .description("List all models in the registry")
    .option("--source <source>", "Filter by source (ollama, hf-hub, gguf-file, mlx)")
    .option("--format <format>", "Filter by format (gguf, safetensors, mlx)")
    .option("--tag <tag>", "Filter by tag (weights, vocab, cloud, incomplete, unknown)")
    .option("--json", "Emit JSON")
    .action(async (opts: ListOptions) => {
      let models = registry.list(opts.source)
      if (opts.format) {
        models = models.filter((m) => m.format === opts.format)
      }
      if (opts.tag) {
        const tag = opts.tag.toLowerCase()
        models = models.filter((m) => {
          const tags = (m.metadata?.tags as string[]) || []
          return tags.includes(tag)
        })
      }
      if (opts.json) {
        logger.log(JSON.stringify(models, null, 2))
        return
      }
      if (models.length === 0) {
        logger.log("No models found. Run `homestead discover` first.")
        return
      }
      const stats = registry.stats()
      logger.log(`\n  Registry: ${stats.totalModels} models (${formatBytes(stats.totalSizeBytes)})`)
      logger.log(`  Serving: ${stats.servingCount}  |  Incomplete: ${stats.incompleteCount}`)
      logger.log(`\n  ${"MODEL".padEnd(44)} ${"SOURCE".padEnd(12)} ${"FORMAT".padEnd(12)} ${"SIZE".padEnd(9)} ${"TAGS".padEnd(12)} ${"STATUS"}`)
      logger.log(`  ${"─".repeat(44)} ${"─".repeat(12)} ${"─".repeat(12)} ${"─".repeat(9)} ${"─".repeat(12)} ${"─".repeat(10)}`)
      for (const m of models) {
        const name = m.name.length > 42 ? m.name.slice(0, 39) + "..." : m.name
        const tags = ((m.metadata?.tags as string[]) || []).join(",")
        logger.log(`  ${name.padEnd(44)} ${m.source.padEnd(12)} ${m.format.padEnd(12)} ${formatBytes(m.sizeBytes).padEnd(9)} ${tags.padEnd(12)} ${m.status}`)
      }
    })

  program
    .command("inspect")
    .description("Show detailed metadata for a model")
    .argument("<name>", "Model name or ID")
    .option("--json", "Emit JSON")
    .action(async (name: string, opts: { json?: boolean }) => {
      const model = registry.get(name)
      if (!model) {
        logger.error(`Model not found: ${name}`)
        process.exit(1)
      }
      if (opts.json) {
        logger.log(JSON.stringify(model, null, 2))
        return
      }
      const tags = ((model.metadata?.tags as string[]) || []).join(", ")
      logger.log(`\n  ${model.name}`)
      logger.log(`  ${"─".repeat(Math.min(model.name.length, 50))}`)
      logger.log(`  ID:       ${model.id}`)
      logger.log(`  Source:   ${model.source}`)
      logger.log(`  Format:   ${model.format}`)
      logger.log(`  Size:     ${formatBytes(model.sizeBytes)}`)
      logger.log(`  Tags:     ${tags || "(none)"}`)
      logger.log(`  Status:   ${model.status}`)
      logger.log(`  Engine:   ${model.engine || "auto-detect"}`)
      if (model.quantization) logger.log(`  Quant:    ${model.quantization}`)
      logger.log(`  Path:     ${model.path}`)
      logger.log(`  Found:    ${model.discoveredAt}`)
    })

  async function resolveServableModel(name: string): Promise<{ model: ModelRecord; engine: NonNullable<ReturnType<typeof engineManager.selectEngine>> }> {
    let model = registry.get(name)
    if (!model) {
      if (existsSync(name)) {
        const stat = statSync(name)
        const fileName = name.split("/").pop()?.replace(/\.\w+$/, "") || "model"
        const isGguf = name.endsWith(".gguf")
        model = {
          id: `inline-${fileName.toLowerCase().replace(/[^a-zA-Z0-9_-]/g, "-")}`,
          name: fileName,
          source: "imported",
          sourceId: resolve(name),
          path: resolve(name),
          sizeBytes: stat.size,
          format: isGguf ? "gguf" : "unknown",
          quantization: null,
          engine: isGguf ? "llama.cpp" : null,
          status: "discovered",
          metadata: { tags: isGguf ? ["weights"] : ["unknown"] },
          discoveredAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
        }
      } else {
        logger.error(`Model not found: ${name}. Provide a valid model name or file path.`)
        process.exit(1)
      }
    }
    if (model.source === "hf-hub" && model.format === "gguf" && !/\.gguf$/i.test(model.path)) {
      const { resolveHfGgufPath } = await import("../scanners/hf-hub.js")
      const resolved = resolveHfGgufPath(model.path)
      if (resolved && resolved !== model.path) {
        model.path = resolved
        model.updatedAt = new Date().toISOString()
        registry.upsert(model)
        logger.log(`Resolved HF cache path to snapshot .gguf`)
      }
    }

    const tags = (model.metadata?.tags as string[]) || []
    if (tags.includes("vocab")) {
      logger.error(`Cannot serve model "${name}": this is a vocabulary-only file, not a model with weights`)
      process.exit(1)
    }
    if (tags.includes("cloud")) {
      logger.error(`Cannot serve model "${name}": this is a cloud-only model, not available locally`)
      process.exit(1)
    }
    if (tags.includes("incomplete")) {
      logger.error(`Cannot serve model "${name}": download is incomplete (missing files)`)
      process.exit(1)
    }

    const engine = engineManager.selectEngine(model)
    if (!engine) {
      logger.error(`No engine available for model ${name} (format: ${model.format})`)
      process.exit(1)
    }

    return { model, engine }
  }

  function applyDraftOptions(
    serveOpts: ServeOptions,
    opts: { draftModel?: string; draftMax?: string },
    engineKind: string,
  ): void {
    if (opts.draftModel !== undefined) {
      // MLX also accepts a HuggingFace repo id here; llama.cpp needs a file.
      if (engineKind === "llama.cpp" && !existsSync(opts.draftModel)) {
        logger.error(`Draft model not found: ${opts.draftModel}. Expected a path to a .gguf file.`)
        process.exit(1)
      }
      serveOpts.draftModel = resolveDraftPath(opts.draftModel)
    }
    if (opts.draftMax !== undefined) {
      const parsed = Number(opts.draftMax)
      if (!Number.isInteger(parsed) || parsed <= 0) {
        logger.error(`Invalid --draft-max "${opts.draftMax}". Expected a positive integer.`)
        process.exit(1)
      }
      serveOpts.draftMax = parsed
    }
  }

  // Saved options outlive the working directory, so store local paths as absolute.
  function resolveDraftPath(draftModel: string): string {
    return existsSync(draftModel) ? resolve(draftModel) : draftModel
  }

  program
    .command("serve")
    .description("Start serving a model")
    .argument("<name>", "Model name or ID")
    .option("-p, --port <port>", "Port to serve on", "8080")
    .option("-d, --detach", "Detach after the server is healthy and exit the CLI")
    .option("--profile <profile>", "Serving profile preset (default, coding, fast)")
    .option("-c, --ctx-size <tokens>", "Context window size in tokens")
    .option("--n-cpu-moe <layers>", "Number of MoE layers to keep on CPU (llama.cpp --n-cpu-moe)")
    .option("-t, --threads <threads>", "Number of CPU threads for inference")
    .option("--ngl, --gpu-layers <layers>", "Number of layers to offload to GPU/Metal")
    .option("-b, --batch-size <size>", "Prompt batch size")
    .option("--ub, --ubatch-size <size>", "Physical micro-batch size")
    .option("--fa, --flash-attn", "Enable Flash Attention")
    .option("--cache-type-k <type>", "KV cache quantization type for K (f16, q8_0, q4_0, etc.)")
    .option("--cache-type-v <type>", "KV cache quantization type for V (f16, q8_0, q4_0, etc.)")
    .option("--np, --parallel <parallel>", "Number of parallel request slots")
    .option("--draft-model <path>", "Path to draft model for speculative decoding")
    .option("--draft-max <tokens>", "Tokens to draft per step (e.g. 15 for DFlash2, 9 for DSpark; llama.cpp default 3)")
    .option("--save", "Remember these options for this model, including when an API request starts it")
    .option("--clear-saved", "Forget the options saved for this model and exit")
    .action(async (name: string, opts: {
      port: string
      detach?: boolean
      profile?: string
      ctxSize?: string
      nCpuMoe?: string
      threads?: string
      gpuLayers?: string
      ngl?: string
      batchSize?: string
      ubatchSize?: string
      ub?: string
      flashAttn?: boolean
      fa?: boolean
      cacheTypeK?: string
      cacheTypeV?: string
      parallel?: string
      np?: string
      draftModel?: string
      draftMax?: string
      save?: boolean
      clearSaved?: boolean
    }) => {
      const { model, engine } = await resolveServableModel(name)
      if (opts.clearSaved) {
        const cleared = clearServeDefaults(model.id)
        logger.log(cleared ? `Cleared saved options for ${model.name}` : `No saved options for ${model.name}`)
        return
      }
      const serveOpts: ServeOptions = {
        detach: opts.detach,
      }
      if (opts.profile !== undefined) {
        const normalizedProfile = opts.profile.toLowerCase()
        if (!isServeProfileName(normalizedProfile)) {
          logger.error(`Invalid --profile "${opts.profile}". Expected "default", "coding", or "fast".`)
          process.exit(1)
        }
        serveOpts.profile = normalizedProfile
      }
      if (opts.ctxSize !== undefined) {
        const parsedCtx = parseInt(opts.ctxSize, 10)
        if (!Number.isFinite(parsedCtx) || parsedCtx <= 0) {
          logger.error(`Invalid --ctx-size "${opts.ctxSize}". Expected a positive integer.`)
          process.exit(1)
        }
        serveOpts.ctxSize = parsedCtx
      }
      if (opts.nCpuMoe !== undefined) {
        const parsedMoe = parseInt(opts.nCpuMoe, 10)
        if (!Number.isFinite(parsedMoe) || parsedMoe < 0) {
          logger.error(`Invalid --n-cpu-moe "${opts.nCpuMoe}". Expected a non-negative integer.`)
          process.exit(1)
        }
        serveOpts.nCpuMoe = parsedMoe
      }
      if (opts.threads !== undefined) serveOpts.threads = parseInt(opts.threads, 10)
      const gpuLayersVal = opts.gpuLayers ?? opts.ngl
      if (gpuLayersVal !== undefined) {
        serveOpts.gpuLayers = gpuLayersVal.toLowerCase() === "all" ? "all" : parseInt(gpuLayersVal, 10)
      }
      if (opts.batchSize !== undefined) serveOpts.batchSize = parseInt(opts.batchSize, 10)
      const ubatchVal = opts.ubatchSize ?? opts.ub
      if (ubatchVal !== undefined) serveOpts.ubatchSize = parseInt(ubatchVal, 10)
      const faVal = opts.flashAttn ?? opts.fa
      if (faVal !== undefined) serveOpts.flashAttn = faVal
      if (opts.cacheTypeK !== undefined) serveOpts.cacheTypeK = opts.cacheTypeK
      if (opts.cacheTypeV !== undefined) serveOpts.cacheTypeV = opts.cacheTypeV
      const npVal = opts.parallel ?? opts.np
      if (npVal !== undefined) serveOpts.parallel = parseInt(npVal, 10)
      applyDraftOptions(serveOpts, opts, engine.kind)

      const requestedOpts = withServeDefaults(model.id, serveOpts)
      const finalServeOpts = requestedOpts.profile ? resolveServeOptions(model, requestedOpts) : requestedOpts
      logger.log(`Starting ${model.name} via ${engine.name} on port ${opts.port}...`)
      if (requestedOpts.profile) {
        const effectiveCtx = finalServeOpts.ctxSize ?? resolveCtxSize(model)
        logger.log(`  ${formatProfileSummary(finalServeOpts, effectiveCtx)}`)
      }
      if (finalServeOpts.draftModel) {
        logger.log(`  drafter=${finalServeOpts.draftModel} draft-max=${finalServeOpts.draftMax ?? "engine default"}`)
      }
      try {
        const proc = await engine.serve(model, parseInt(opts.port, 10), finalServeOpts)
        registry.updateStatus(model.id, "serving")
        logger.log(`  Serving at ${proc.endpoint}`)
        logger.log(`  PID: ${proc.pid}`)
        if (opts.save) {
          setServeDefaults(model.id, requestedOpts)
          logger.log("  Saved these options for this model.")
        }
        if (opts.detach) {
          logger.log(`  Detached. Use 'homestead stop ${name}' to stop.`)
          process.exit(0)
        }
      } catch (err) {
        logger.error(`Failed to serve model: ${err}`)
        process.exit(1)
      }
    })

  program
    .command("bench")
    .description("Benchmark model inference performance (TTFT, Prompt TPS, Completion TPS)")
    .argument("<name>", "Model name or GGUF file path")
    .option("-p, --port <port>", "Port to serve benchmark on", "18799")
    .option("--task <task>", "Benchmark task preset (chat, coding, long-ctx)", "chat")
    .option("--prompt <prompt>", "Custom prompt for benchmarking (overrides --task preset prompt)")
    .option("--max-tokens <tokens>", "Maximum tokens to generate (defaults to task preset)")
    .option("--runs <runs>", "Number of benchmark iterations", "3")
    .option("--profile <profile>", "Serving profile preset (default, coding, fast)")
    .option("-c, --ctx-size <tokens>", "Context window size in tokens")
    .option("--ngl, --gpu-layers <layers>", "Number of layers to offload to GPU/Metal")
    .option("--cache-type-k <type>", "KV cache quantization type for K (f16, q8_0, q4_0, etc.)")
    .option("--cache-type-v <type>", "KV cache quantization type for V (f16, q8_0, q4_0, etc.)")
    .option("--n-cpu-moe <layers>", "Number of MoE layers to keep on CPU (llama.cpp --n-cpu-moe)")
    .option("-t, --threads <threads>", "Number of CPU threads for inference")
    .option("-b, --batch-size <size>", "Prompt batch size")
    .option("--ub, --ubatch-size <size>", "Physical micro-batch size")
    .option("--fa, --flash-attn", "Enable Flash Attention")
    .option("--draft-model <path>", "Path to draft model for speculative decoding")
    .option("--draft-max <tokens>", "Tokens to draft per step (e.g. 15 for DFlash2, 9 for DSpark; llama.cpp default 3)")
    .option("--suite <suite>", "Suite name stored with the saved benchmark", "CLI Bench")
    .option("--label <label>", "Label stored with the saved benchmark")
    .option("--json", "Emit structured JSON output")
    .action(async (name: string, opts: {
      port: string
      task?: string
      prompt?: string
      maxTokens?: string
      runs: string
      profile?: string
      ctxSize?: string
      gpuLayers?: string
      ngl?: string
      cacheTypeK?: string
      cacheTypeV?: string
      nCpuMoe?: string
      threads?: string
      batchSize?: string
      ubatchSize?: string
      ub?: string
      flashAttn?: boolean
      fa?: boolean
      draftModel?: string
      draftMax?: string
      suite: string
      label?: string
      json?: boolean
    }) => {
      const taskRaw = (opts.task ?? "chat").toLowerCase()
      if (!isBenchTask(taskRaw)) {
        logger.error(`Invalid --task "${opts.task}". Expected "chat", "coding", or "long-ctx".`)
        process.exit(1)
      }
      const task: BenchTask = taskRaw
      const preset = BENCH_PRESETS[task]
      const prompt = opts.prompt ?? preset.prompt
      const maxTokens = opts.maxTokens !== undefined ? parseInt(opts.maxTokens, 10) : preset.maxTokens
      if (!Number.isFinite(maxTokens) || maxTokens <= 0) {
        logger.error(`Invalid --max-tokens "${opts.maxTokens}". Expected a positive integer.`)
        process.exit(1)
      }

      const { model, engine } = await resolveServableModel(name)
      const port = parseInt(opts.port, 10)
      const runsCount = Math.max(1, parseInt(opts.runs, 10) || 3)

      const serveOpts: ServeOptions = {}
      if (opts.profile !== undefined) {
        const normalizedProfile = opts.profile.toLowerCase()
        if (!isServeProfileName(normalizedProfile)) {
          logger.error(`Invalid --profile "${opts.profile}". Expected "default", "coding", or "fast".`)
          process.exit(1)
        }
        serveOpts.profile = normalizedProfile
      }
      if (opts.ctxSize !== undefined) {
        const parsedCtx = parseInt(opts.ctxSize, 10)
        if (!Number.isFinite(parsedCtx) || parsedCtx <= 0) {
          logger.error(`Invalid --ctx-size "${opts.ctxSize}". Expected a positive integer.`)
          process.exit(1)
        }
        serveOpts.ctxSize = parsedCtx
      }
      const gpuLayersVal = opts.gpuLayers ?? opts.ngl
      if (gpuLayersVal !== undefined) {
        serveOpts.gpuLayers = gpuLayersVal.toLowerCase() === "all" ? "all" : parseInt(gpuLayersVal, 10)
      }
      if (opts.cacheTypeK !== undefined) serveOpts.cacheTypeK = opts.cacheTypeK
      if (opts.cacheTypeV !== undefined) serveOpts.cacheTypeV = opts.cacheTypeV
      if (opts.nCpuMoe !== undefined) {
        const parsedMoe = parseInt(opts.nCpuMoe, 10)
        if (!Number.isFinite(parsedMoe) || parsedMoe < 0) {
          logger.error(`Invalid --n-cpu-moe "${opts.nCpuMoe}". Expected a non-negative integer.`)
          process.exit(1)
        }
        serveOpts.nCpuMoe = parsedMoe
      }
      if (opts.threads !== undefined) serveOpts.threads = parseInt(opts.threads, 10)
      if (opts.batchSize !== undefined) serveOpts.batchSize = parseInt(opts.batchSize, 10)
      const ubatchVal = opts.ubatchSize ?? opts.ub
      if (ubatchVal !== undefined) serveOpts.ubatchSize = parseInt(ubatchVal, 10)
      const faVal = opts.flashAttn ?? opts.fa
      if (faVal !== undefined) serveOpts.flashAttn = faVal
      applyDraftOptions(serveOpts, opts, engine.kind)

      const finalServeOpts = serveOpts.profile ? resolveServeOptions(model, serveOpts) : serveOpts
      if (!opts.json) {
        logger.log(`\nBenchmarking ${model.name} (task: ${task}, ${runsCount} runs, max_tokens: ${maxTokens})...`)
        if (serveOpts.profile) {
          const effectiveCtx = finalServeOpts.ctxSize ?? resolveCtxSize(model)
          logger.log(`  ${formatProfileSummary(finalServeOpts, effectiveCtx)}`)
        }
      }
      let proc: ServingProcess | null = null
      try {
        proc = await engine.serve(model, port, finalServeOpts)

        const benchHeaders: Record<string, string> = {}
        const isRemoteEngine =
          engine.kind === "modal" ||
          engine.kind === "remote" ||
          engine.kind === "deepseek" ||
          engine.kind === "openrouter"
        if (isRemoteEngine) {
          const metaKey =
            (typeof model.metadata?.apiKey === "string" && model.metadata.apiKey.trim()) ||
            (typeof model.metadata?.api_key === "string" && model.metadata.api_key.trim()) ||
            null
          const provider =
            engine.kind === "modal"
              ? "modal"
              : (typeof model.metadata?.provider === "string" && model.metadata.provider) ||
                model.source ||
                engine.kind
          const apiKey = metaKey || resolveProviderApiKey(provider)
          if (apiKey) {
            benchHeaders.Authorization = `Bearer ${apiKey}`
          }
        }

        const summary = await runBenchmarkStream({
          endpoint: proc.endpoint,
          modelName: model.name,
          prompt,
          maxTokens,
          runs: runsCount,
          headers: Object.keys(benchHeaders).length > 0 ? benchHeaders : undefined,
          onRunComplete: opts.json
            ? undefined
            : (r, idx, total) => {
                logger.log(
                  `  Run ${idx}/${total}: TTFT: ${r.ttftMs.toFixed(1)}ms | Prompt TPS: ${r.promptTps.toFixed(2)} | Completion TPS: ${r.completionTps.toFixed(2)} | Total: ${r.totalMs}ms (prompt: ${r.promptTokens} tok, completion: ${r.completionTokens} tok)`
                )
              },
        })

        const memoryMb = engine.kind !== "modal" && proc.pid && proc.pid > 0 ? getProcessRssMb(proc.pid) : undefined

        // Persist the run to the same SQLite store the UI and runner use,
        // so terminal benchmarks appear in the Benchmark Studio leaderboard.
        const lastRun = summary.runs[summary.runs.length - 1]
        const record: BenchmarkRecord = {
          id: `bench-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          suite: opts.suite || "CLI Bench",
          model_id: model.id,
          model_name: model.name,
          label: opts.label || `${summary.runs.length} Runs Avg (${task}, -t ${serveOpts.threads ?? "auto"})`,
          config: {
            ...finalServeOpts,
            ...(memoryMb !== undefined ? { memoryMb } : {}),
            ...(summary.draftAcceptanceRate !== undefined ? { draftAcceptanceRate: summary.draftAcceptanceRate } : {}),
          },
          workload: { task, promptLength: prompt.length, maxTokens, runs: runsCount },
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
        try {
          const db = new ObsDb()
          try {
            const saved = db.insertBenchmark(record)
            if (!opts.json) {
              if (saved) {
                logger.log(`Saved benchmark ${record.id} (suite: ${record.suite})`)
              } else {
                logger.error("Warning: benchmark was not saved to the database")
              }
            }
          } finally {
            db.close()
          }
        } catch (err) {
          if (!opts.json) {
            logger.error(`Warning: could not save benchmark: ${err instanceof Error ? err.message : String(err)}`)
          }
        }

        if (opts.json) {
          logger.log(
            JSON.stringify(
              {
                model: model.name,
                engine: engine.kind,
                profile: serveOpts.profile ?? null,
                serveOptions: finalServeOpts,
                task,
                memoryMb: memoryMb ?? null,
                results: summary,
              },
              null,
              2
            )
          )
        } else {
          logger.log(`\nBenchmark Summary for ${model.name}:`)
          logger.log(`  Task:           ${task}`)
          logger.log(`  Runs:           ${summary.runs.length}`)
          logger.log(`  Avg TTFT:       ${summary.avgTtftMs.toFixed(1)} ms`)
          logger.log(`  Avg Prompt TPS: ${summary.avgPromptTps.toFixed(2)} tok/s`)
          logger.log(`  Avg Output TPS: ${summary.avgCompletionTps.toFixed(2)} tok/s`)
          if (summary.draftAcceptanceRate !== undefined) {
            logger.log(`  Draft accepted: ${(summary.draftAcceptanceRate * 100).toFixed(1)}%`)
          }
          if (memoryMb !== undefined) {
            logger.log(`  Memory RSS:     ${memoryMb.toFixed(1)} MB`)
          }
          logger.log("")
        }
      } catch (err) {
        logger.error(`Benchmark failed: ${err instanceof Error ? err.message : String(err)}`)
        process.exit(1)
      } finally {
        if (proc) {
          await engine.stop(proc)
        }
      }
    })

  program
    .command("stop")
    .description("Stop a running model server")
    .argument("<name>", "Model name or ID")
    .action(async (name: string) => {
      const model = registry.get(name)
      if (!model) {
        logger.error(`Model not found: ${name}`)
        process.exit(1)
      }
      const engine = engineManager.selectEngine(model)
      if (!engine) {
        logger.error(`No engine found for model ${name}`)
        process.exit(1)
      }
      const processes = engineManager.getRunningProcesses().filter((p) => p.modelId === model.id)
      if (processes.length === 0) {
        if (engine.kind === "ollama") {
          const syntheticProc: ServingProcess = {
            modelId: model.id,
            engineKind: engine.kind,
            pid: 0,
            port: 11434,
            endpoint: model.path,
            startedAt: new Date().toISOString(),
          }
          await engine.stop(syntheticProc)
        } else {
          logger.log(`No active server for ${name}; nothing to stop`)
        }
        registry.updateStatus(model.id, "stopped")
        return
      }
      for (const proc of processes) {
        await engine.stop(proc)
      }
      registry.updateStatus(model.id, "stopped")
      logger.log(`Stopped ${name}`)
    })

  program
    .command("status")
    .description("Show running engines and serving models")
    .option("--json", "Emit JSON")
    .action(async (opts: { json?: boolean }) => {
      const statuses = await engineManager.allStatuses()
      const processes = engineManager.getRunningProcesses()
      if (opts.json) {
        logger.log(JSON.stringify({ engines: statuses, processes }, null, 2))
        return
      }
      logger.log("\n  Engines")
      logger.log(`  ${"─".repeat(40)}`)
      for (const s of statuses) {
        const icon = s.healthy ? "\u25CF" : "\u25CB"
        logger.log(`  ${icon} ${s.kind}${s.running ? ` (port ${s.port})` : ""}`)
      }
      logger.log(`\n  Active Servers`)
      logger.log(`  ${"─".repeat(40)}`)
      if (processes.length === 0) {
        logger.log("  (none)")
      } else {
        for (const p of processes) {
          logger.log(`  ${p.modelId} \u2192 ${p.endpoint} (pid ${p.pid})`)
        }
      }
    })

  program
    .command("fit")
    .description("Check hardware fit and recommend quantization for a model or HuggingFace repo")
    .argument("<target>", "Local model name/ID, .gguf path, or HuggingFace repo (hf://org/repo or org/repo)")
    .option("--ctx <tokens>", "Context window size in tokens (default: 65536 for coding, 32768 for chat)")
    .option("--kv-quant <quant>", "KV cache quantization: f16, q8_0, or q4_0 (default: q8_0 for coding, f16 for chat)")
    .option("--task <task>", "Target workload: coding or chat", "coding")
    .option("--json", "Emit JSON")
    .action(async (target: string, opts: { ctx?: string; kvQuant?: string; task?: string; json?: boolean }) => {
      const taskRaw = (opts.task ?? "coding").toLowerCase()
      if (taskRaw !== "coding" && taskRaw !== "chat") {
        logger.error(`Invalid --task "${opts.task}". Expected "coding" or "chat".`)
        process.exit(1)
      }
      const task = taskRaw as "coding" | "chat"

      const defaultCtx = task === "coding" ? 65536 : 32768
      const ctxSize = opts.ctx ? parseInt(opts.ctx, 10) : defaultCtx
      if (!Number.isFinite(ctxSize) || ctxSize <= 0) {
        logger.error(`Invalid --ctx "${opts.ctx}". Expected a positive integer.`)
        process.exit(1)
      }

      const defaultKvQuant = task === "coding" ? "q8_0" : "f16"
      const kvQuantRaw = (opts.kvQuant ?? defaultKvQuant).toLowerCase()
      if (kvQuantRaw !== "f16" && kvQuantRaw !== "q8_0" && kvQuantRaw !== "q4_0") {
        logger.error(`Invalid --kv-quant "${opts.kvQuant}". Expected "f16", "q8_0", or "q4_0".`)
        process.exit(1)
      }
      const kvQuant = kvQuantRaw as "f16" | "q8_0" | "q4_0"

      const { detectHardware } = await import("../core/hardware.js")
      const {
        archHintFromGguf,
        fetchHfArchHint,
        formatFitBadge,
        parseParameterCountB,
        rankVariantsForHardware,
      } = await import("../core/fit.js")

      const hw = detectHardware()
      const registered = registry.get(target)
      const isLocalFile = !registered && existsSync(target)
      const isHfTarget = !registered && !isLocalFile && (target.startsWith("hf://") || target.includes("/"))

      let variants: Array<{ name: string; weightsBytes: number; quant?: string | null; shardCount?: number }> = []
      let archHint = null
      let sourceKind: "hf" | "local" = "local"
      let hfRepo: string | null = null

      if (registered) {
        let modelPath = registered.path
        if (registered.source === "hf-hub" && registered.format === "gguf" && !/\.gguf$/i.test(modelPath)) {
          const { resolveHfGgufPath } = await import("../scanners/hf-hub.js")
          const resolved = resolveHfGgufPath(modelPath)
          if (resolved) modelPath = resolved
        }
        const { readGgufMetadata } = await import("../core/gguf.js")
        const meta = existsSync(modelPath) && /\.gguf$/i.test(modelPath) ? readGgufMetadata(modelPath) : null
        archHint = archHintFromGguf(meta, registered.name)
        variants = [
          {
            name: registered.name,
            weightsBytes: registered.sizeBytes,
            quant: registered.quantization,
          },
        ]
      } else if (isLocalFile) {
        const resolvedPath = resolve(target)
        const stat = statSync(resolvedPath)
        const baseName = resolvedPath.split("/").pop() || target
        const { readGgufMetadata } = await import("../core/gguf.js")
        const meta = /\.gguf$/i.test(resolvedPath) ? readGgufMetadata(resolvedPath) : null
        archHint = archHintFromGguf(meta, baseName)
        variants = [
          {
            name: baseName,
            weightsBytes: stat.size,
          },
        ]
      } else if (isHfTarget) {
        sourceKind = "hf"
        hfRepo = target.replace(/^hf:\/\//, "")
        const token = process.env.HF_TOKEN
        const { listGgufFiles, groupGgufVariants } = await import("../core/hf-download.js")
        const [files, fetchedArch] = await Promise.all([
          listGgufFiles(hfRepo, token),
          fetchHfArchHint(hfRepo, token),
        ])
        const grouped = groupGgufVariants(files)
        if (grouped.length === 0) {
          if (opts.json) {
            logger.log(JSON.stringify({ hardware: hw, target, ctxSize, kvQuant, task, variants: [], recommended: null }, null, 2))
            return
          }
          logger.log(`  No GGUF files found in ${hfRepo}.`)
          return
        }
        const paramB = parseParameterCountB(hfRepo)
        archHint = fetchedArch ?? (paramB !== undefined ? { parameterCountB: paramB } : null)
        variants = grouped.map((v) => ({
          name: v.name,
          weightsBytes: v.totalSize,
          shardCount: v.shardCount,
        }))
      } else {
        logger.error(`Target not found: ${target}. Provide a local model name/ID, .gguf path, or HF repo (org/repo).`)
        process.exit(1)
      }

      const assessments = rankVariantsForHardware(variants, hw, {
        arch: archHint,
        ctxSize,
        kvQuant,
        task,
      })

      const recommended =
        assessments.find((a) => a.verdict === "optimal") ??
        assessments.find((a) => a.verdict === "fits") ??
        assessments.find((a) => a.verdict === "tight") ??
        null

      if (opts.json) {
        logger.log(
          JSON.stringify(
            {
              hardware: hw,
              target,
              ctxSize,
              kvQuant,
              task,
              variants: assessments,
              recommended,
            },
            null,
            2
          )
        )
        return
      }

      const hwSummary = hw.unifiedMemory
        ? `${hw.cpuModel} (${hw.cpuCores} cores) · ${formatBytes(hw.totalRamBytes)} unified · ${formatBytes(hw.gpuBudgetBytes)} GPU budget`
        : hw.gpus.length > 0
          ? `${hw.gpus.map((g) => g.name).join(" + ")} · ${formatBytes(hw.gpuBudgetBytes)} VRAM budget · ${formatBytes(hw.totalRamBytes)} RAM`
          : `${hw.cpuModel} (${hw.cpuCores} cores) · CPU-only · ${formatBytes(hw.totalBudgetBytes)} RAM budget`

      logger.log(`\n  Hardware: ${hwSummary}`)
      logger.log(`  Target:   ${hfRepo ?? target} · ctx ${ctxSize} · kv ${kvQuant} · task ${task}\n`)

      logger.log(`  ${"QUANT".padEnd(16)} ${"SIZE".padEnd(10)} ${"EST RAM".padEnd(10)} ${"FIT".padEnd(11)} ${"NOTES"}`)
      logger.log(`  ${"─".repeat(16)} ${"─".repeat(10)} ${"─".repeat(10)} ${"─".repeat(11)} ${"─".repeat(36)}`)
      for (const a of assessments) {
        const quantLabel = a.quant ?? (a.name.split("/").pop() ?? a.name).slice(0, 14)
        const sizeStr = formatBytes(a.weightsBytes)
        const ramStr = formatBytes(a.totalRequiredBytes)
        const fitStr = formatFitBadge(a.verdict)
        const noteStr = a.notes.join("; ")
        logger.log(
          `  ${quantLabel.padEnd(16)} ${sizeStr.padEnd(10)} ${ramStr.padEnd(10)} ${fitStr.padEnd(11)} ${noteStr}`
        )
      }

      if (recommended) {
        const serveFlags: string[] = []
        if (task === "coding") {
          serveFlags.push("--profile", "coding")
        }
        const recFlags = recommended.recommendedFlags
        for (let i = 0; i < recFlags.length; i++) {
          const flag = recFlags[i]
          if (flag === "--flash-attn") {
            if (task !== "coding") serveFlags.push("--flash-attn")
          } else if (flag === "--kv-quant" && recFlags[i + 1]) {
            const kvVal = recFlags[++i]!
            if (task !== "coding" || kvVal !== "q8_0") {
              serveFlags.push("--cache-type-k", kvVal, "--cache-type-v", kvVal)
            }
          } else if (flag === "--ctx-size" && recFlags[i + 1]) {
            serveFlags.push("--ctx-size", recFlags[++i]!)
          } else if (flag === "--n-cpu-moe" && recFlags[i + 1]) {
            serveFlags.push("--n-cpu-moe", recFlags[++i]!)
          }
        }
        const serveFlagStr = serveFlags.length > 0 ? ` ${serveFlags.join(" ")}` : ""
        if (sourceKind === "hf" && hfRepo) {
          const filter = recommended.quant ?? (recommended.name.split("/").pop() ?? recommended.name)
          logger.log(`\n  Recommended: homestead pull hf://${hfRepo} --file "${filter}"`)
          if (serveFlags.length > 0) {
            logger.log(`  Serve with:  homestead serve <model>${serveFlagStr}`)
          }
        } else {
          logger.log(`\n  Recommended: homestead serve ${target}${serveFlagStr}`)
        }
      } else {
        logger.log(`\n  No variant fits in available memory (${formatBytes(hw.totalBudgetBytes)} total budget).`)
      }
    })

  program
    .command("pull")
    .description("Download a model from HuggingFace, Ollama, or URL")
    .argument("<uri>", "Model URI (hf://org/model, ollama://model, or http URL)")
    .option("--list", "List GGUF files only (HF repos)")
    .option("--file <glob>", "Download files matching glob (HF repos)")
    .action(async (uri: string, opts: { list?: boolean; file?: string }) => {
      if (uri.startsWith("ollama://")) {
        const modelName = uri.replace("ollama://", "")
        logger.log(`Pulling ${modelName} from Ollama...`)
        const { spawn } = await import("node:child_process")
        const proc = spawn("ollama", ["pull", modelName], { stdio: "inherit" })
        await new Promise<void>((resolve, reject) => {
          proc.on("exit", (code) => code === 0 ? resolve() : reject(new Error(`ollama pull exited ${code}`)))
          proc.on("error", reject)
        })
        logger.log("Done. Run `homestead discover` to register.")
      } else if (uri.startsWith("hf://")) {
        const repo = uri.replace("hf://", "")
        const { pullGguf } = await import("../core/hf-download.js")
        await pullGguf(repo, { listOnly: opts.list, file: opts.file })
      } else if (uri.startsWith("http")) {
        logger.log(`Downloading from ${uri}...`)
        const filename = uri.split("/").pop() || "model.gguf"
        const { spawn } = await import("node:child_process")
        const proc = spawn("curl", ["-L", "-o", filename, uri], { stdio: "inherit" })
        await new Promise<void>((resolve, reject) => {
          proc.on("exit", (code) => code === 0 ? resolve() : reject(new Error(`curl exited ${code}`)))
          proc.on("error", reject)
        })
        logger.log(`Downloaded to ${filename}. Run 'homestead import ${filename}' to register.`)
      } else {
        logger.error(`Unknown URI scheme: ${uri}. Use hf://, ollama://, or http(s)://`)
        process.exit(1)
      }
    })

  program
    .command("import")
    .description("Import a local model file into the registry")
    .argument("<path>", "Path to model file (GGUF, safetensors, etc.)")
    .action(async (filepath: string) => {
      const { existsSync, statSync } = await import("node:fs")
      if (!existsSync(filepath)) {
        logger.error(`File not found: ${filepath}`)
        process.exit(1)
      }
      const stat = statSync(filepath)
      const name = filepath.split("/").pop()?.replace(/\.\w+$/, "") || "imported-model"
      const isGguf = filepath.endsWith(".gguf")
      const now = new Date().toISOString()

      const tags: string[] = isGguf ? ["weights"] : ["unknown"]

      const model: ModelRecord = {
        id: `imported-${name.replace(/[^a-zA-Z0-9_-]/g, "-").toLowerCase()}`,
        name,
        source: "imported",
        sourceId: filepath,
        path: filepath,
        sizeBytes: stat.size,
        format: isGguf ? "gguf" : "unknown",
        quantization: null,
        engine: isGguf ? "llama.cpp" : null,
        status: "discovered",
        metadata: { filepath, importedAt: now, tags },
        discoveredAt: now,
        updatedAt: now,
      }
      registry.upsert(model)
      logger.log(`Imported ${name} (${formatBytes(stat.size)})`)
    })

  program
    .command("purge")
    .description("Remove stale HF cache blobs, dead registry rows and leftover state, or chosen models (--model / --select). Dry-run unless --yes")
    .option("--hf", "HF hub cache: incomplete downloads, unreferenced blobs, old xet logs")
    .option("--registry", "Registry rows whose file is gone, and duplicate rows for the same file")
    .option("--state", "Stale pid files and old registry backups")
    .option("-m, --model <name>", "Remove a specific model by name or id (repeatable; skips the stale-item scan)", (v: string, prev: string[] | undefined) => [...(prev ?? []), v])
    .option("-s, --select", "Pick models to remove from an interactive list")
    .option("--yes", "Actually delete (default is a dry-run)")
    .option("--json", "Emit JSON")
    .action(async (opts: { hf?: boolean; registry?: boolean; state?: boolean; model?: string[]; select?: boolean; yes?: boolean; json?: boolean }) => {
      if (opts.model?.length || opts.select) {
        const { purgeModels } = await import("./purge-models.js")
        await purgeModels(registry, opts, logger)
        return
      }
      const { planPurge, executePurge, PURGE_CATEGORIES } = await import("../core/purge.js")
      const { loadServers } = await import("../core/server-state.js")

      const selected = new Set<string>()
      if (opts.hf) ["hf-incomplete", "hf-orphan-blobs", "hf-xet-logs"].forEach((c) => selected.add(c))
      if (opts.registry) ["registry-missing", "registry-dup"].forEach((c) => selected.add(c))
      if (opts.state) selected.add("state")
      const categories = selected.size === 0 ? PURGE_CATEGORIES : PURGE_CATEGORIES.filter((c) => selected.has(c))

      const plan = planPurge(registry.list(), {
        categories,
        protectedModelIds: loadServers().map((s) => s.modelId),
      })

      if (opts.json && !opts.yes) {
        logger.log(JSON.stringify(plan, null, 2))
        return
      }

      if (plan.items.length === 0) {
        logger.log("\n  Nothing to purge.")
        return
      }

      const byCategory = new Map<string, typeof plan.items>()
      for (const item of plan.items) byCategory.set(item.category, [...(byCategory.get(item.category) ?? []), item])

      logger.log(`\n  ${opts.yes ? "Purging" : "Dry-run: would purge"} ${plan.items.length} item(s), ${formatBytes(plan.reclaimableBytes)} on disk`)
      for (const [category, group] of byCategory) {
        const bytes = group.reduce((sum, i) => sum + i.bytes, 0)
        logger.log(`\n  ${category} (${group.length}, ${formatBytes(bytes)})`)
        for (const item of group) {
          const size = item.kind === "registry" ? "row" : formatBytes(item.bytes)
          logger.log(`    ${size.padEnd(9)} ${item.target}`)
          logger.log(`              ${item.description}`)
        }
      }

      if (!opts.yes) {
        logger.log(`\n  Nothing deleted. Re-run with --yes to apply.`)
        return
      }

      const result = executePurge(plan, registry)
      if (opts.json) {
        logger.log(JSON.stringify(result, null, 2))
        return
      }
      logger.log(`\n  Removed ${result.removedPaths} path(s) and ${result.removedRegistryRows} registry row(s), freed ${formatBytes(result.freedBytes)}`)
      for (const e of result.errors) logger.error(`  Error: ${e.target}: ${e.error}`)
      if (result.errors.length > 0) process.exitCode = 1
    })

  program
    .command("obs")
    .description("Show observability stats for model serving")
    .option("--json", "Emit JSON")
    .action(async (opts: { json?: boolean }) => {
      const { globalEmitter } = await import("../observability/emitter.js")
      const db = globalEmitter.getDb()
      const stats = db.stats()
      const sessions = db.getSessions(10)
      if (opts.json) {
        logger.log(JSON.stringify({ stats, sessions }, null, 2))
        return
      }
      logger.log(`\n  Observability`)
      logger.log(`  ${"─".repeat(40)}`)
      logger.log(`  Sessions:  ${stats.total_sessions} (${stats.active_sessions} active)`)
      logger.log(`  Events:    ${stats.total_events}`)
      logger.log(`  Requests:  ${stats.total_requests}`)
      logger.log(`  Errors:    ${stats.total_errors}`)
      logger.log(`\n  Recent Sessions`)
      logger.log(`  ${"─".repeat(60)}`)
      for (const s of sessions) {
        const name = s.model_name.length > 36 ? s.model_name.slice(0, 33) + "..." : s.model_name
        logger.log(`  ${s.status === "active" ? "\u25CF" : "\u25CB"} ${name.padEnd(36)} ${s.engine_kind.padEnd(10)} ${s.event_count} events`)
      }
    })

  program
    .command("ui")
    .description("Launch the web dashboard")
    .option("-p, --port <port>", "Port for the UI server", "3030")
    .action(async (opts: { port: string }) => {
      logger.log(`Starting web dashboard on http://localhost:${opts.port}...`)
      const { serveUi } = await import("../ui/server.js")
      await serveUi(parseInt(opts.port), registry)
    })

  const providerCmd = program
    .command("provider")
    .description("Manage Homestead as a model provider for external tools")

  providerCmd
    .command("start")
    .description("Start the provider API server and print integration instructions")
    .option("-p, --port <port>", "Port for the provider API", "3030")
    .action(async (opts: { port: string }) => {
      const port = parseInt(opts.port)
      logger.log(`\n  Starting Homestead provider API on http://localhost:${port}/v1...`)
      logger.log(`  API:    http://localhost:${port}/v1`)
      logger.log(`  Health: http://localhost:${port}/v1/health`)
      logger.log(`  Models: http://localhost:${port}/v1/models\n`)
      const extPath = new URL("../../pi-extension", import.meta.url).pathname
      logger.log(`  Pi integration:`)
      logger.log(`    cp -r ${extPath} ~/.pi/agent/extensions/homestead`)
      logger.log(`    # Then restart Pi to pick up the extension\n`)
      const { serveUi } = await import("../ui/server.js")
      await serveUi(port, registry)
    })

  providerCmd
    .command("extension-path")
    .description("Print the path to the Pi extension directory")
    .action(() => {
      const extPath = new URL("../../pi-extension", import.meta.url).pathname
      logger.log(extPath)
    })
}
