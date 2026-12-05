import { existsSync, lstatSync, readdirSync, readFileSync, readlinkSync, realpathSync, rmSync, statSync } from "node:fs"
import { homedir } from "node:os"
import { join, resolve, sep, basename } from "node:path"
import type { ModelRecord } from "../types.js"
import type { Registry } from "./registry.js"

export type PurgeCategory = "model" | "hf-incomplete" | "hf-orphan-blobs" | "hf-xet-logs" | "registry-missing" | "registry-dup" | "state"

export const PURGE_CATEGORIES: PurgeCategory[] = [
  "hf-incomplete",
  "hf-orphan-blobs",
  "hf-xet-logs",
  "registry-missing",
  "registry-dup",
  "state",
]

export interface PurgeItem {
  category: PurgeCategory
  description: string
  /** Absolute path for file/dir items; registry model id for registry items. */
  target: string
  kind: "file" | "dir" | "registry" | "ollama"
  /** Ollama server base URL for kind "ollama" items. */
  endpoint?: string
  bytes: number
  /** Extra paths removed together with target (e.g. HF .locks entry). */
  extraPaths?: string[]
  /** Registry rows removed together with this item. */
  registryIds?: string[]
}

export interface PurgePlan {
  items: PurgeItem[]
  /** Directories that file/dir deletions must stay inside. */
  roots: string[]
  /** Bytes freed on disk by file/dir items (registry rows contribute 0). */
  reclaimableBytes: number
}

export interface PurgeOptions {
  categories?: PurgeCategory[]
  hubDir?: string
  xetLogsDir?: string
  stateDir?: string
  xetLogMaxAgeMs?: number
  /** Blobs/repos touched more recently than this may be a live download and are skipped. */
  activeWindowMs?: number
  /** Model ids that must never be removed (e.g. currently served). */
  protectedModelIds?: string[]
  now?: number
}

/** Sources whose rows point at real local files that discovery can verify. */
const FILE_SOURCES = new Set(["lm-studio", "gguf-file", "imported", "hf-hub", "llama-cpp", "mlx"])

/** When two rows point at the same file, keep the earliest source in this list. */
const SOURCE_PREFERENCE = ["lm-studio", "hf-hub", "mlx", "gguf-file", "llama-cpp", "imported"]

const HOUR_MS = 60 * 60 * 1000
const DAY_MS = 24 * HOUR_MS

function defaultHubDir(): string {
  return join(homedir(), ".cache", "huggingface", "hub")
}

export function isInside(root: string, path: string): boolean {
  const r = resolve(root)
  const t = resolve(path)
  return t !== r && t.startsWith(r + sep)
}

/** Recursive size without following symlinks. */
export function pathBytes(p: string): number {
  try {
    const st = lstatSync(p)
    if (st.isDirectory()) return readdirSync(p).reduce((sum, e) => sum + pathBytes(join(p, e)), 0)
    return st.size
  } catch {
    return 0
  }
}

function pidAlive(pid: number): boolean {
  if (!(pid > 0)) return false
  try {
    process.kill(pid, 0)
    return true
  } catch (err) {
    return (err as NodeJS.ErrnoException).code === "EPERM"
  }
}

/** Walk a snapshot dir; returns regular files (symlinks followed) and symlink targets' basenames. */
function scanSnapshots(snapshotsDir: string): { resolvable: number; referencedBlobs: Set<string> } {
  const referencedBlobs = new Set<string>()
  let resolvable = 0
  if (!existsSync(snapshotsDir)) return { resolvable, referencedBlobs }
  const walk = (dir: string, depth: number) => {
    if (depth > 6) return
    let entries: string[]
    try {
      entries = readdirSync(dir)
    } catch {
      return
    }
    for (const name of entries) {
      if (name === ".no_exist") continue
      const p = join(dir, name)
      let lst
      try {
        lst = lstatSync(p)
      } catch {
        continue
      }
      if (lst.isSymbolicLink()) {
        referencedBlobs.add(basename(readlinkSync(p)))
        try {
          if (statSync(p).isFile()) resolvable++
        } catch {
          /* dangling link */
        }
      } else if (lst.isDirectory()) {
        walk(p, depth + 1)
      } else if (lst.isFile()) {
        resolvable++
      }
    }
  }
  for (const snap of readdirSync(snapshotsDir)) {
    const p = join(snapshotsDir, snap)
    try {
      if (lstatSync(p).isDirectory()) walk(p, 0)
    } catch {
      /* ignore */
    }
  }
  return { resolvable, referencedBlobs }
}

function newestMtime(paths: string[]): number {
  let newest = 0
  for (const p of paths) {
    try {
      newest = Math.max(newest, lstatSync(p).mtimeMs)
    } catch {
      /* missing */
    }
  }
  return newest
}

export function planPurge(models: ModelRecord[], opts: PurgeOptions = {}): PurgePlan {
  const categories = new Set(opts.categories ?? PURGE_CATEGORIES)
  const hubDir = opts.hubDir ?? defaultHubDir()
  const xetLogsDir = opts.xetLogsDir ?? join(homedir(), ".cache", "huggingface", "xet", "logs")
  const stateDir = opts.stateDir ?? join(homedir(), ".homestead")
  const xetLogMaxAgeMs = opts.xetLogMaxAgeMs ?? 30 * DAY_MS
  const activeWindowMs = opts.activeWindowMs ?? HOUR_MS
  const now = opts.now ?? Date.now()

  const protectedIds = new Set<string>([
    ...(opts.protectedModelIds ?? []),
    ...models.filter((m) => m.status === "serving").map((m) => m.id),
  ])
  const claimedRegistryIds = new Set<string>()
  const items: PurgeItem[] = []
  const roots = [hubDir, xetLogsDir, stateDir]

  const claim = (ids: string[]) => ids.forEach((id) => claimedRegistryIds.add(id))

  // ── HF hub cache ────────────────────────────────────────────────────────
  if (categories.has("hf-incomplete") || categories.has("hf-orphan-blobs")) {
    const repoDirs = existsSync(hubDir)
      ? readdirSync(hubDir).filter((n) => /^(models|datasets|spaces)--/.test(n))
      : []

    for (const repoName of repoDirs) {
      const repo = join(hubDir, repoName)
      const blobsDir = join(repo, "blobs")
      const blobNames = existsSync(blobsDir) ? readdirSync(blobsDir) : []
      const blobPaths = blobNames.map((b) => join(blobsDir, b))
      const incompleteBlobs = blobPaths.filter((p) => p.endsWith(".incomplete"))
      const { resolvable, referencedBlobs } = scanSnapshots(join(repo, "snapshots"))

      const rows = models.filter((m) => m.path && (m.path === repo || isInside(repo, m.path)))
      const rowIds = rows.map((m) => m.id)
      if (rowIds.some((id) => protectedIds.has(id))) continue
      // Anything written very recently may be a live download; leave the whole repo alone.
      if (now - newestMtime([repo, ...blobPaths]) < activeWindowMs) continue

      if (resolvable === 0 && categories.has("hf-incomplete")) {
        const lock = join(hubDir, ".locks", repoName)
        items.push({
          category: "hf-incomplete",
          description: `incomplete HF download (no usable files): ${repoName}`,
          target: repo,
          kind: "dir",
          bytes: pathBytes(repo),
          extraPaths: existsSync(lock) ? [lock] : undefined,
          registryIds: rowIds.length ? rowIds : undefined,
        })
        claim(rowIds)
        continue
      }

      if (categories.has("hf-incomplete")) {
        for (const blob of incompleteBlobs) {
          items.push({
            category: "hf-incomplete",
            description: `partial blob in ${repoName}`,
            target: blob,
            kind: "file",
            bytes: pathBytes(blob),
          })
        }
      }

      if (categories.has("hf-orphan-blobs") && resolvable > 0) {
        for (const blob of blobPaths) {
          if (blob.endsWith(".incomplete") || blob.endsWith(".lock")) continue
          if (referencedBlobs.has(basename(blob))) continue
          items.push({
            category: "hf-orphan-blobs",
            description: `blob not referenced by any snapshot: ${repoName}`,
            target: blob,
            kind: "file",
            bytes: pathBytes(blob),
          })
        }
      }
    }
  }

  if (categories.has("hf-xet-logs") && existsSync(xetLogsDir)) {
    for (const name of readdirSync(xetLogsDir)) {
      const p = join(xetLogsDir, name)
      try {
        const st = lstatSync(p)
        if (st.isFile() && now - st.mtimeMs > xetLogMaxAgeMs) {
          items.push({ category: "hf-xet-logs", description: "old xet transfer log", target: p, kind: "file", bytes: st.size })
        }
      } catch {
        /* ignore */
      }
    }
  }

  // ── Registry rows ───────────────────────────────────────────────────────
  if (categories.has("registry-missing")) {
    for (const m of models) {
      if (!FILE_SOURCES.has(m.source) || !m.path) continue
      if (claimedRegistryIds.has(m.id) || protectedIds.has(m.id)) continue
      if (existsSync(m.path)) continue
      items.push({ category: "registry-missing", description: `file missing on disk (${m.source})`, target: m.id, kind: "registry", bytes: 0 })
      claimedRegistryIds.add(m.id)
    }
  }

  if (categories.has("registry-dup")) {
    const groups = new Map<string, ModelRecord[]>()
    for (const m of models) {
      if (!FILE_SOURCES.has(m.source) || !m.path || !existsSync(m.path)) continue
      let real: string
      try {
        real = realpathSync(m.path)
      } catch {
        continue
      }
      groups.set(real, [...(groups.get(real) ?? []), m])
    }
    const rank = (m: ModelRecord) => {
      const i = SOURCE_PREFERENCE.indexOf(m.source)
      return i === -1 ? SOURCE_PREFERENCE.length : i
    }
    for (const group of groups.values()) {
      if (group.length < 2) continue
      const sorted = [...group].sort((a, b) => {
        const pa = protectedIds.has(a.id) ? 0 : 1
        const pb = protectedIds.has(b.id) ? 0 : 1
        return pa - pb || rank(a) - rank(b)
      })
      const keeper = sorted[0]!
      for (const dup of sorted.slice(1)) {
        if (protectedIds.has(dup.id) || claimedRegistryIds.has(dup.id)) continue
        items.push({
          category: "registry-dup",
          description: `duplicate of ${keeper.source} row ${keeper.id}`,
          target: dup.id,
          kind: "registry",
          bytes: 0,
        })
        claimedRegistryIds.add(dup.id)
      }
    }
  }

  // ── Local state ─────────────────────────────────────────────────────────
  if (categories.has("state") && existsSync(stateDir)) {
    for (const name of readdirSync(stateDir)) {
      if (!name.endsWith(".pid")) continue
      const p = join(stateDir, name)
      const pid = parseInt(readFileSync(p, "utf8").trim(), 10)
      if (!pidAlive(pid)) {
        items.push({ category: "state", description: `stale pid file (pid ${pid || "?"} not running)`, target: p, kind: "file", bytes: pathBytes(p) })
      }
    }
    const backups = readdirSync(stateDir)
      .filter((n) => /^models\.db\.bak-\d+$/.test(n))
      .sort((a, b) => Number(b.split("-").pop()) - Number(a.split("-").pop()))
    for (const name of backups.slice(1)) {
      const p = join(stateDir, name)
      items.push({ category: "state", description: "old registry backup (newer one kept)", target: p, kind: "file", bytes: pathBytes(p) })
    }
  }

  const reclaimableBytes = items.reduce((sum, i) => sum + (i.kind === "registry" ? 0 : i.bytes), 0)
  return { items, roots, reclaimableBytes }
}

export interface PurgeResult {
  removedPaths: number
  removedRegistryRows: number
  ollamaRemoved: number
  freedBytes: number
  errors: { target: string; error: string }[]
}

/** Apply a plan. Every filesystem path is re-checked against the plan's roots before deletion. */
export function executePurge(plan: PurgePlan, registry: Registry): PurgeResult {
  const result: PurgeResult = { removedPaths: 0, removedRegistryRows: 0, ollamaRemoved: 0, freedBytes: 0, errors: [] }
  const allowed = (p: string) => plan.roots.some((r) => isInside(r, p))
  const seenRegistry = new Set<string>()

  const removeRegistry = (id: string) => {
    if (seenRegistry.has(id)) return
    seenRegistry.add(id)
    if (registry.delete(id)) result.removedRegistryRows++
  }

  for (const item of plan.items) {
    if (item.kind === "ollama") continue // handled asynchronously by executeModelRemoval
    if (item.kind === "registry") {
      removeRegistry(item.target)
      continue
    }
    const targets = [item.target, ...(item.extraPaths ?? [])]
    const bad = targets.find((t) => !allowed(t))
    if (bad) {
      result.errors.push({ target: bad, error: "outside purge roots; skipped" })
      continue
    }
    try {
      for (const t of targets) rmSync(t, { recursive: item.kind === "dir", force: true })
      result.removedPaths++
      result.freedBytes += item.bytes
      for (const id of item.registryIds ?? []) removeRegistry(id)
    } catch (err) {
      result.errors.push({ target: item.target, error: String(err) })
    }
  }
  return result
}
