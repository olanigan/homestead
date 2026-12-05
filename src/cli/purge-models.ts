import { createInterface } from "node:readline/promises"
import type { ModelRecord } from "../types.js"
import type { Registry } from "../core/registry.js"
import { formatBytes } from "../core/format.js"
import { loadServers } from "../core/server-state.js"
import { REMOTE_SOURCES, executeModelRemoval, planModelRemoval, removalBlocker } from "../core/model-remove.js"
import { selectModels } from "./select.js"
import type { SelectItem } from "./select.js"

export interface PurgeModelsOptions {
  model?: string[]
  select?: boolean
  yes?: boolean
  json?: boolean
}

type Logger = Pick<Console, "log" | "error">

/** Rows the user can pick from: everything with local files, with blocked ones shown disabled. */
export function selectableModels(models: ModelRecord[], protectedIds: Set<string>): SelectItem[] {
  return models
    .filter((m) => !REMOTE_SOURCES.has(m.source))
    .map((m) => ({
      id: m.id,
      label: m.name,
      detail: `${m.source.padEnd(10)} ${formatBytes(m.sizeBytes)}`,
      bytes: m.sizeBytes,
      disabledReason: removalBlocker(m, protectedIds) ?? undefined,
    }))
}

async function confirm(question: string): Promise<boolean> {
  const rl = createInterface({ input: process.stdin, output: process.stdout })
  try {
    return /^y(es)?$/i.test((await rl.question(question)).trim())
  } finally {
    rl.close()
  }
}

/** `homestead purge --model <name>` and `homestead purge --select`. */
export async function purgeModels(registry: Registry, opts: PurgeModelsOptions, logger: Logger): Promise<void> {
  const models = registry.list()
  const protectedIds = new Set(loadServers().map((s) => s.modelId))
  const names = [...(opts.model ?? [])]
  const interactive = Boolean(opts.select)

  if (interactive) {
    if (!process.stdin.isTTY || !process.stdout.isTTY) {
      logger.error("--select needs an interactive terminal. Use --model <name> instead.")
      process.exitCode = 1
      return
    }
    const items = selectableModels(models, protectedIds)
    if (!items.some((i) => !i.disabledReason)) {
      logger.log("\n  No removable models in the registry. Run `homestead discover` first.")
      return
    }
    const picked = await selectModels(items, { input: process.stdin, output: process.stdout, formatBytes })
    if (picked === null) {
      logger.log("\n  Cancelled. Nothing deleted.")
      return
    }
    names.push(...picked)
  }

  if (names.length === 0) {
    logger.log("\n  No models selected. Nothing deleted.")
    return
  }

  const { plan, errors } = planModelRemoval(models, [...new Set(names)], { protectedModelIds: [...protectedIds] })
  if (errors.length > 0) {
    for (const e of errors) logger.error(`  Error: ${e}`)
    logger.error("\n  Nothing deleted.")
    process.exitCode = 1
    return
  }

  if (opts.json && !opts.yes) {
    logger.log(JSON.stringify(plan, null, 2))
    return
  }

  logger.log(`\n  ${opts.yes || interactive ? "Will remove" : "Dry-run: would remove"} ${plan.items.length} item(s), ${formatBytes(plan.reclaimableBytes)} on disk`)
  for (const item of plan.items) {
    const size = item.kind === "registry" ? "row" : formatBytes(item.bytes)
    logger.log(`    ${size.padEnd(9)} ${item.target}`)
    logger.log(`              ${item.description}`)
  }

  if (!opts.yes) {
    if (!interactive) {
      logger.log(`\n  Nothing deleted. Re-run with --yes to apply.`)
      return
    }
    if (!(await confirm(`\n  Delete these permanently? [y/N] `))) {
      logger.log("  Cancelled. Nothing deleted.")
      return
    }
  }

  const result = await executeModelRemoval(plan, registry)
  if (opts.json) {
    logger.log(JSON.stringify(result, null, 2))
  } else {
    logger.log(
      `\n  Removed ${result.removedPaths} path(s), ${result.ollamaRemoved} ollama model(s) and ${result.removedRegistryRows} registry row(s), freed ${formatBytes(result.freedBytes)}`
    )
    for (const e of result.errors) logger.error(`  Error: ${e.target}: ${e.error}`)
  }
  if (result.errors.length > 0) process.exitCode = 1
}
