import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs"
import { homedir } from "node:os"
import { dirname, join } from "node:path"
import type { ServeOptions } from "../types.js"

/**
 * Per-model serving options saved with `homestead serve <model> --save`.
 *
 * Without these, a model started on demand by an API request always launched with
 * bare defaults, so tuning such as a speculative-decoding drafter was only ever
 * active for servers started by hand.
 */
function defaultFile(): string {
  return join(homedir(), ".homestead", "serve-defaults.json")
}

function load(file: string): Record<string, ServeOptions> {
  try {
    if (!existsSync(file)) return {}
    const parsed = JSON.parse(readFileSync(file, "utf8")) as unknown
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, ServeOptions>)
      : {}
  } catch {
    return {}
  }
}

function save(all: Record<string, ServeOptions>, file: string): void {
  mkdirSync(dirname(file), { recursive: true })
  const tmp = `${file}.tmp`
  writeFileSync(tmp, JSON.stringify(all, null, 2))
  renameSync(tmp, file)
}

/** Drops `detach` (describes one CLI call, not the model) and undefined values. */
export function reusableServeOptions(opts?: ServeOptions): ServeOptions {
  if (!opts) return {}
  return Object.fromEntries(
    Object.entries(opts).filter(([key, value]) => key !== "detach" && value !== undefined),
  ) as ServeOptions
}

export function getServeDefaults(modelId: string, file = defaultFile()): ServeOptions {
  const all = load(file)
  return Object.hasOwn(all, modelId) ? { ...all[modelId] } : {}
}

export function setServeDefaults(modelId: string, opts: ServeOptions, file = defaultFile()): void {
  save({ ...load(file), [modelId]: reusableServeOptions(opts) }, file)
}

export function clearServeDefaults(modelId: string, file = defaultFile()): boolean {
  const all = load(file)
  if (!Object.hasOwn(all, modelId)) return false
  delete all[modelId]
  save(all, file)
  return true
}

const PROFILE_KEYS = ["ctxSize", "gpuLayers", "flashAttn", "cacheTypeK", "cacheTypeV", "parallel"] as const

/** Saved options for a model, overridden by whatever the caller set explicitly. */
export function withServeDefaults(modelId: string, opts?: ServeOptions, file = defaultFile()): ServeOptions {
  const saved = getServeDefaults(modelId, file)
  if (opts?.profile !== undefined) {
    // A profile asked for now sets these itself; saved values must not override it.
    for (const key of PROFILE_KEYS) delete saved[key]
  }
  const merged: ServeOptions = { ...saved, ...reusableServeOptions(opts) }
  if (opts?.detach !== undefined) merged.detach = opts.detach
  return merged
}
