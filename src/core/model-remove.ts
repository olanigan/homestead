import { existsSync, readdirSync, rmSync, statSync } from "node:fs"
import { homedir } from "node:os"
import { dirname, join, resolve, sep } from "node:path"
import type { ModelRecord } from "../types.js"
import type { Registry } from "./registry.js"
import { LMSTUDIO_MODELS_DIR } from "../scanners/lm-studio.js"
import { executePurge, isInside, pathBytes } from "./purge.js"
import type { PurgeItem, PurgePlan, PurgeResult } from "./purge.js"

export interface RemovalOptions {
  hubDir?: string
  lmStudioDir?: string
  ollamaEndpoint?: string
  /** Model ids that must never be removed (e.g. backed by a live server). */
  protectedModelIds?: string[]
}

export interface RemovalDeps {
  fetch?: (url: string, init: RequestInit) => Promise<Response>
  lmStudioDir?: string
}

/** Sources with no local files; there is nothing on disk to remove. */
export const REMOTE_SOURCES = new Set(["remote", "modal", "deepseek", "openrouter", "hf-inference", "engine-probe"])

const isCompanionName = (file: string) => /^(mmproj|tokenizer)-/i.test(file)

/** Why a model can't be removed right now, or null if it can. */
export function removalBlocker(m: ModelRecord, protectedIds: Set<string>): string | null {
  if (REMOTE_SOURCES.has(m.source)) return "remote/cloud model, no local files to remove"
  if (m.status === "serving" || protectedIds.has(m.id)) return "currently serving; run `homestead stop` first"
  return null
}

function normalizeEndpoint(raw: string | undefined): string {
  const base = (raw && raw.trim()) || "http://127.0.0.1:11434"
  return (/^https?:\/\//i.test(base) ? base : `http://${base}`).replace(/\/+$/, "")
}

function resolveSelection(models: ModelRecord[], name: string): { model?: ModelRecord; error?: string } {
  const byId = models.filter((m) => m.id === name)
  const matches = byId.length === 1 ? byId : models.filter((m) => m.id === name || m.name === name)
  if (matches.length === 0) return { error: `No model matches "${name}". Run \`homestead list\` to see names.` }
  if (matches.length > 1) {
    return { error: `"${name}" is ambiguous: ${matches.map((m) => `${m.id} (${m.source})`).join(", ")}. Use the id.` }
  }
  return { model: matches[0] }
}

/**
 * Build a plan that removes the named models (by name or id) from disk and the registry.
 * Nothing is deleted here. Any entry in `errors` means the caller should not proceed.
 */
export function planModelRemoval(
  models: ModelRecord[],
  names: string[],
  opts: RemovalOptions = {}
): { plan: PurgePlan; errors: string[] } {
  const hubDir = resolve(opts.hubDir ?? join(homedir(), ".cache", "huggingface", "hub"))
  const lmDir = resolve(opts.lmStudioDir ?? LMSTUDIO_MODELS_DIR)
  const endpoint = normalizeEndpoint(opts.ollamaEndpoint ?? process.env.OLLAMA_HOST)
  const protectedIds = new Set<string>([...(opts.protectedModelIds ?? [])])
  for (const m of models) if (m.status === "serving") protectedIds.add(m.id)

  const errors: string[] = []
  const chosen = new Map<string, ModelRecord>()
  for (const name of names) {
    const { model, error } = resolveSelection(models, name)
    if (error) errors.push(error)
    else if (model) chosen.set(model.id, model)
  }
  const chosenPaths = new Set([...chosen.values()].filter((m) => m.path).map((m) => resolve(m.path)))

  const items = new Map<string, PurgeItem>()
  const roots = new Set<string>()

  for (const m of chosen.values()) {
    const blocked = removalBlocker(m, protectedIds)
    if (blocked) {
      errors.push(`${m.name}: ${blocked}`)
      continue
    }

    if (m.source === "ollama") {
      items.set(`ollama:${m.id}`, {
        category: "model",
        description: `ollama: DELETE ${endpoint}/api/delete`,
        target: m.name,
        kind: "ollama",
        endpoint,
        bytes: m.sizeBytes,
        registryIds: [m.id],
      })
      continue
    }

    const path = m.path ? resolve(m.path) : ""

    // HF cache: remove the whole repo dir (blobs, snapshots, refs) and its lock.
    if (path && isInside(hubDir, path)) {
      const repoName = path.slice(hubDir.length + 1).split(sep)[0] ?? ""
      if (!/^(models|datasets|spaces)--/.test(repoName)) {
        errors.push(`${m.name}: ${path} is not inside a Hugging Face repo folder; refusing`)
        continue
      }
      const repo = join(hubDir, repoName)
      const lock = join(hubDir, ".locks", repoName)
      const rows = models.filter((r) => r.path && (resolve(r.path) === repo || isInside(repo, resolve(r.path))))
      const busy = rows.find((r) => protectedIds.has(r.id))
      if (busy) {
        errors.push(`${m.name}: ${busy.name} in the same repo is serving; stop it first`)
        continue
      }
      items.set(`dir:${repo}`, {
        category: "model",
        description: "Hugging Face cache repo",
        target: repo,
        kind: "dir",
        bytes: pathBytes(repo),
        extraPaths: existsSync(lock) ? [lock] : undefined,
        registryIds: [...new Set([m.id, ...rows.map((r) => r.id)])],
      })
      roots.add(hubDir)
      continue
    }

    if (!path || !existsSync(path)) {
      items.set(`row:${m.id}`, {
        category: "model",
        description: `${m.source}: file already missing, removing the registry row only`,
        target: m.id,
        kind: "registry",
        bytes: 0,
      })
      continue
    }

    if (!statSync(path).isFile()) {
      errors.push(`${m.name}: ${path} is not a file; refusing`)
      continue
    }

    // LM Studio keeps <publisher>/<repo>/ folders. If no other model file remains in the
    // folder, remove it whole (companion mmproj/tokenizer files are useless without it).
    if (m.source === "lm-studio" && isInside(lmDir, path)) {
      const dir = dirname(path)
      if (isInside(lmDir, dir)) {
        const entries = readdirSync(dir)
        const otherModels = entries.filter(
          (f) => f.toLowerCase().endsWith(".gguf") && !isCompanionName(f) && !chosenPaths.has(join(dir, f)) && join(dir, f) !== path
        )
        if (otherModels.length === 0) {
          const rows = models.filter((r) => r.path && isInside(dir, resolve(r.path)))
          const busy = rows.find((r) => protectedIds.has(r.id))
          if (busy) {
            errors.push(`${m.name}: ${busy.name} in the same folder is serving; stop it first`)
            continue
          }
          const extras = entries.filter((f) => join(dir, f) !== path)
          items.set(`dir:${dir}`, {
            category: "model",
            description: `lm-studio model folder${extras.length ? ` (also removes ${extras.join(", ")})` : ""}`,
            target: dir,
            kind: "dir",
            bytes: pathBytes(dir),
            registryIds: [...new Set([m.id, ...rows.map((r) => r.id)])],
          })
          roots.add(lmDir)
          continue
        }
      }
    }

    items.set(`file:${path}`, {
      category: "model",
      description: `${m.source} model file`,
      target: path,
      kind: "file",
      bytes: statSync(path).size,
      registryIds: [m.id],
    })
    roots.add(m.source === "lm-studio" && isInside(lmDir, path) ? lmDir : dirname(path))
  }

  const list = [...items.values()]
  return {
    plan: {
      items: list,
      roots: [...roots],
      reclaimableBytes: list.reduce((sum, i) => sum + (i.kind === "registry" ? 0 : i.bytes), 0),
    },
    errors,
  }
}

function pruneEmptyParents(paths: string[], root: string): void {
  const rootAbs = resolve(root)
  for (const p of paths) {
    if (existsSync(p)) continue
    let d = dirname(p)
    while (isInside(rootAbs, d) && existsSync(d)) {
      if (readdirSync(d).some((n) => n !== ".DS_Store")) break
      rmSync(d, { recursive: true, force: true })
      d = dirname(d)
    }
  }
}

/** Apply a removal plan: Ollama models via its API, everything else via executePurge. */
export async function executeModelRemoval(plan: PurgePlan, registry: Registry, deps: RemovalDeps = {}): Promise<PurgeResult> {
  const doFetch = deps.fetch ?? ((url: string, init: RequestInit) => fetch(url, init))
  const lmDir = deps.lmStudioDir ?? LMSTUDIO_MODELS_DIR

  const result = executePurge({ ...plan, items: plan.items.filter((i) => i.kind !== "ollama") }, registry)

  for (const item of plan.items.filter((i) => i.kind === "ollama")) {
    try {
      const res = await doFetch(`${item.endpoint}/api/delete`, {
        method: "DELETE",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: item.target }),
        signal: AbortSignal.timeout(15000),
      })
      if (res.ok || res.status === 404) {
        result.ollamaRemoved++
        result.freedBytes += item.bytes
        for (const id of item.registryIds ?? []) if (registry.delete(id)) result.removedRegistryRows++
      } else {
        result.errors.push({ target: item.target, error: `ollama returned HTTP ${res.status}; registry row kept` })
      }
    } catch (err) {
      result.errors.push({ target: item.target, error: `could not reach ollama at ${item.endpoint}: ${String(err)}` })
    }
  }

  pruneEmptyParents(
    plan.items.filter((i) => i.kind === "file" || i.kind === "dir").map((i) => i.target).filter((t) => isInside(lmDir, t)),
    lmDir
  )
  return result
}
