import { describe, test, expect, beforeEach, afterEach } from "bun:test"
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, utimesSync, writeFileSync, existsSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { Registry } from "../../src/core/registry.js"
import { planPurge, executePurge, isInside } from "../../src/core/purge.js"
import type { ModelRecord } from "../../src/types.js"

const OLD = new Date(Date.now() - 3 * 24 * 60 * 60 * 1000)

function touchOld(path: string) {
  utimesSync(path, OLD, OLD)
}

function file(path: string, bytes = 10) {
  mkdirSync(join(path, ".."), { recursive: true })
  writeFileSync(path, Buffer.alloc(bytes, 1))
  touchOld(path)
}

function model(overrides: Partial<ModelRecord>): ModelRecord {
  const now = new Date().toISOString()
  return {
    id: "m",
    name: "m",
    source: "lm-studio",
    sourceId: "m",
    path: "/nonexistent/m.gguf",
    sizeBytes: 0,
    format: "gguf",
    quantization: null,
    engine: "llama.cpp",
    status: "discovered",
    metadata: { tags: ["weights"] },
    discoveredAt: now,
    updatedAt: now,
    ...overrides,
  }
}

describe("purge", () => {
  let root: string
  let hub: string
  let xet: string
  let state: string
  let registry: Registry

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), "homestead-purge-"))
    hub = join(root, "hub")
    xet = join(root, "xet", "logs")
    state = join(root, "state")
    mkdirSync(hub, { recursive: true })
    mkdirSync(xet, { recursive: true })
    mkdirSync(state, { recursive: true })
    registry = new Registry(join(root, "models.db"))

    // Complete repo: one referenced blob (kept), one unreferenced blob (orphan).
    const done = join(hub, "models--org--done")
    file(join(done, "blobs", "keep"), 100)
    file(join(done, "blobs", "orphan"), 50)
    mkdirSync(join(done, "snapshots", "abc"), { recursive: true })
    symlinkSync(join("..", "..", "blobs", "keep"), join(done, "snapshots", "abc", "model.gguf"))
    file(join(done, "refs", "main"), 3)

    // Partial repo: only an .incomplete blob and an empty snapshot dir.
    const partial = join(hub, "models--org--partial")
    file(join(partial, "blobs", "bbb.incomplete"), 40)
    mkdirSync(join(partial, "snapshots", "def"), { recursive: true })
    file(join(hub, ".locks", "models--org--partial", "bbb.lock"), 0)

    // Old xet log and state files.
    file(join(xet, "xet_old.log"), 5)
    file(join(state, "llama-server-dead.pid"), 0)
    writeFileSync(join(state, "llama-server-dead.pid"), "999999")
    touchOld(join(state, "llama-server-dead.pid"))
    file(join(state, "models.db.bak-1000"), 7)
    file(join(state, "models.db.bak-2000"), 7)

    // Directory mtimes are set by the writes above; age them explicitly so the
    // "recently written" guard never depends on clock granularity.
    for (const d of [
      join(hub, "models--org--done"),
      join(hub, "models--org--done", "blobs"),
      join(hub, "models--org--done", "snapshots"),
      join(hub, "models--org--done", "snapshots", "abc"),
      join(hub, "models--org--partial"),
      join(hub, "models--org--partial", "blobs"),
      join(hub, "models--org--partial", "snapshots"),
      join(hub, "models--org--partial", "snapshots", "def"),
      join(hub, ".locks", "models--org--partial"),
      join(hub, ".locks"),
      hub,
    ]) {
      touchOld(d)
    }
  })

  afterEach(() => {
    registry.close()
    rmSync(root, { recursive: true, force: true })
  })

  const opts = () => ({ hubDir: hub, xetLogsDir: xet, stateDir: state, activeWindowMs: 0, xetLogMaxAgeMs: 24 * 60 * 60 * 1000 })

  test("finds partial downloads, orphan blobs, old logs and stale state", () => {
    const plan = planPurge([], opts())
    const targets = plan.items.map((i) => i.target)

    expect(targets).toContain(join(hub, "models--org--partial"))
    expect(targets).toContain(join(hub, "models--org--done", "blobs", "orphan"))
    expect(targets).toContain(join(xet, "xet_old.log"))
    expect(targets).toContain(join(state, "llama-server-dead.pid"))
    expect(targets).toContain(join(state, "models.db.bak-1000"))
    // Referenced blob and newest backup must survive.
    expect(targets).not.toContain(join(hub, "models--org--done", "blobs", "keep"))
    expect(targets).not.toContain(join(state, "models.db.bak-2000"))
  })

  test("dry-run plan deletes nothing", () => {
    planPurge([], opts())
    expect(existsSync(join(hub, "models--org--partial"))).toBe(true)
    expect(existsSync(join(hub, "models--org--done", "blobs", "orphan"))).toBe(true)
  })

  test("execute removes planned paths and their lock, keeps referenced blobs", () => {
    const plan = planPurge([], opts())
    const result = executePurge(plan, registry)

    expect(result.errors).toEqual([])
    expect(existsSync(join(hub, "models--org--partial"))).toBe(false)
    expect(existsSync(join(hub, ".locks", "models--org--partial"))).toBe(false)
    expect(existsSync(join(hub, "models--org--done", "blobs", "orphan"))).toBe(false)
    expect(existsSync(join(hub, "models--org--done", "blobs", "keep"))).toBe(true)
    expect(existsSync(join(hub, "models--org--done", "snapshots", "abc", "model.gguf"))).toBe(true)
    expect(result.freedBytes).toBeGreaterThan(0)
  })

  test("registry rows whose files are gone are removed; serving rows are protected", () => {
    registry.upsert(model({ id: "gone", sourceId: "gone", path: join(root, "nope.gguf") }))
    registry.upsert(model({ id: "serving-gone", sourceId: "sg", status: "serving", path: join(root, "also-nope.gguf") }))
    registry.upsert(model({ id: "cloud", source: "deepseek", sourceId: "c", path: "", engine: "remote" }))

    const plan = planPurge(registry.list(), opts())
    const registryTargets = plan.items.filter((i) => i.kind === "registry").map((i) => i.target)
    expect(registryTargets).toContain("gone")
    expect(registryTargets).not.toContain("serving-gone")
    expect(registryTargets).not.toContain("cloud")

    executePurge(plan, registry)
    const remaining = registry.list().map((m) => m.id)
    expect(remaining).not.toContain("gone")
    expect(remaining).toContain("serving-gone")
    expect(remaining).toContain("cloud")
  })

  test("duplicate rows for one file keep the preferred source and never touch the file", () => {
    const real = join(root, "model.gguf")
    file(real, 20)
    registry.upsert(model({ id: "lm", source: "lm-studio", sourceId: "lm", path: real }))
    registry.upsert(model({ id: "gf", source: "gguf-file", sourceId: "gf", path: real }))

    const plan = planPurge(registry.list(), { ...opts(), categories: ["registry-dup"] })
    expect(plan.items.map((i) => i.target)).toEqual(["gf"])

    executePurge(plan, registry)
    expect(registry.list().map((m) => m.id)).toEqual(["lm"])
    expect(existsSync(real)).toBe(true)
  })

  test("a served model's partial repo is left alone", () => {
    registry.upsert(
      model({ id: "hf-org-partial", source: "hf-hub", sourceId: "x", path: join(hub, "models--org--partial"), status: "serving" })
    )
    const plan = planPurge(registry.list(), { ...opts(), categories: ["hf-incomplete"] })
    expect(plan.items.map((i) => i.target)).not.toContain(join(hub, "models--org--partial"))
  })

  test("recently touched blobs are treated as a live download and skipped", () => {
    const plan = planPurge([], { ...opts(), activeWindowMs: 10 * 24 * 60 * 60 * 1000, categories: ["hf-incomplete", "hf-orphan-blobs"] })
    expect(plan.items.length).toBe(0)
  })

  test("executor refuses paths outside the plan roots", () => {
    const outside = join(root, "outside.txt")
    file(outside, 4)
    const result = executePurge(
      {
        roots: [hub],
        reclaimableBytes: 4,
        items: [{ category: "state", description: "bogus", target: outside, kind: "file", bytes: 4 }],
      },
      registry
    )
    expect(result.errors.length).toBe(1)
    expect(existsSync(outside)).toBe(true)
  })

  test("isInside rejects the root itself and sibling-prefix tricks", () => {
    expect(isInside("/a/hub", "/a/hub")).toBe(false)
    expect(isInside("/a/hub", "/a/hub/x")).toBe(true)
    expect(isInside("/a/hub", "/a/hub2/x")).toBe(false)
    expect(isInside("/a/hub", "/a/hub/../etc")).toBe(false)
  })
})
