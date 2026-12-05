import { describe, test, expect, beforeEach, afterEach } from "bun:test"
import { mkdtempSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { Registry } from "../../src/core/registry.js"
import type { ModelRecord } from "../../src/types.js"

function model(overrides: Partial<ModelRecord>): ModelRecord {
  const now = new Date().toISOString()
  return {
    id: "m1",
    name: "m1",
    source: "lm-studio",
    sourceId: "/x/m1.gguf",
    path: "/x/m1.gguf",
    sizeBytes: 1,
    format: "gguf",
    quantization: null,
    engine: "llama.cpp",
    status: "discovered",
    metadata: {},
    discoveredAt: now,
    updatedAt: now,
    ...overrides,
  }
}

describe("registry status", () => {
  let dir: string
  let registry: Registry

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "homestead-status-"))
    registry = new Registry(join(dir, "models.db"))
  })

  afterEach(() => {
    registry.close()
    rmSync(dir, { recursive: true, force: true })
  })

  test("re-scan keeps a serving row serving", () => {
    registry.upsertMany([model({ status: "serving" })])
    registry.upsertMany([model({ status: "discovered" })])
    expect(registry.get("m1")!.status).toBe("serving")
  })

  test("re-scan still updates status for non-serving rows", () => {
    registry.upsertMany([model({ status: "stopped" })])
    registry.upsertMany([model({ status: "incomplete" })])
    expect(registry.get("m1")!.status).toBe("incomplete")
  })

  test("deleteBySourceExcept removes only rows the scanner no longer reports", () => {
    registry.upsertMany([
      model({ id: "keep", sourceId: "/x/keep.gguf", path: "/x/keep.gguf" }),
      model({ id: "gone", sourceId: "/x/gone.gguf", path: "/x/gone.gguf" }),
      model({ id: "other", source: "ollama", sourceId: "o", path: "o" }),
    ])
    expect(registry.deleteBySourceExcept("lm-studio", ["keep"])).toBe(1)
    const ids = registry.list().map((m) => m.id).sort()
    expect(ids).toEqual(["keep", "other"])
  })

  test("reconcileServing stops serving rows with no live process", () => {
    registry.upsertMany([
      model({ id: "live", sourceId: "a", path: "a", status: "serving" }),
      model({ id: "dead", sourceId: "b", path: "b", status: "serving" }),
    ])
    registry.reconcileServing(["live"])
    expect(registry.get("live")!.status).toBe("serving")
    expect(registry.get("dead")!.status).toBe("stopped")
  })

  test("reconcileServing marks a row with a live process as serving", () => {
    registry.upsertMany([model({ id: "running", sourceId: "c", path: "c", status: "discovered" })])
    expect(registry.reconcileServing(["running"])).toBe(1)
    expect(registry.get("running")!.status).toBe("serving")
  })

  test("reconcileServing leaves error and downloading rows alone", () => {
    registry.upsertMany([model({ id: "bad", sourceId: "d", path: "d", status: "error" })])
    registry.reconcileServing([])
    expect(registry.get("bad")!.status).toBe("error")
  })
})
