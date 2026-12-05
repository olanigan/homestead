import { describe, test, expect, beforeEach, afterEach } from "bun:test"
import { mkdirSync, mkdtempSync, rmSync, writeFileSync, existsSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { Registry } from "../../src/core/registry.js"
import { planModelRemoval, executeModelRemoval } from "../../src/core/model-remove.js"
import type { ModelRecord } from "../../src/types.js"

function model(overrides: Partial<ModelRecord>): ModelRecord {
  const now = new Date().toISOString()
  return {
    id: "m",
    name: "m",
    source: "lm-studio",
    sourceId: "m",
    path: "",
    sizeBytes: 0,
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

function file(path: string, bytes: number) {
  mkdirSync(join(path, ".."), { recursive: true })
  writeFileSync(path, Buffer.alloc(bytes, 1))
}

describe("model removal", () => {
  let root: string
  let lm: string
  let hub: string
  let registry: Registry

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), "homestead-remove-"))
    lm = join(root, "lmstudio", "models")
    hub = join(root, "hub")
    mkdirSync(lm, { recursive: true })
    mkdirSync(hub, { recursive: true })
    registry = new Registry(join(root, "models.db"))
  })

  afterEach(() => {
    registry.close()
    rmSync(root, { recursive: true, force: true })
  })

  const opts = () => ({ lmStudioDir: lm, hubDir: hub, ollamaEndpoint: "http://ollama.test:11434" })

  function lmModel(id: string, name: string, publisher: string, repo: string, bytes = 100): ModelRecord {
    const path = join(lm, publisher, repo, `${name}.gguf`)
    file(path, bytes)
    const m = model({ id, name, path, sourceId: path, sizeBytes: bytes })
    registry.upsert(m)
    return m
  }

  test("removes an LM Studio model folder with its companion and prunes the empty publisher dir", async () => {
    const m = lmModel("lm-a", "Alpha", "pub", "Alpha-GGUF", 100)
    file(join(lm, "pub", "Alpha-GGUF", "mmproj-A.gguf"), 20)
    const companion = model({ id: "lm-mm", name: "mmproj-A", path: join(lm, "pub", "Alpha-GGUF", "mmproj-A.gguf"), sourceId: "mm" })
    registry.upsert(companion)

    const { plan, errors } = planModelRemoval(registry.list(), ["Alpha"], opts())
    expect(errors).toEqual([])
    expect(plan.items).toHaveLength(1)
    expect(plan.items[0]!.kind).toBe("dir")
    expect(plan.items[0]!.description).toContain("mmproj-A.gguf")
    expect(plan.reclaimableBytes).toBe(120)
    expect(existsSync(m.path)).toBe(true) // planning deletes nothing

    const result = await executeModelRemoval(plan, registry, { lmStudioDir: lm })
    expect(result.errors).toEqual([])
    expect(existsSync(join(lm, "pub"))).toBe(false)
    expect(existsSync(lm)).toBe(true)
    expect(registry.list()).toEqual([])
  })

  test("keeps the folder and companions when another model still lives there", async () => {
    lmModel("lm-a", "Alpha", "pub", "Shared-GGUF")
    lmModel("lm-b", "Beta", "pub", "Shared-GGUF")
    file(join(lm, "pub", "Shared-GGUF", "mmproj-S.gguf"), 5)

    const { plan } = planModelRemoval(registry.list(), ["Alpha"], opts())
    expect(plan.items[0]!.kind).toBe("file")
    await executeModelRemoval(plan, registry, { lmStudioDir: lm })

    expect(existsSync(join(lm, "pub", "Shared-GGUF", "Alpha.gguf"))).toBe(false)
    expect(existsSync(join(lm, "pub", "Shared-GGUF", "Beta.gguf"))).toBe(true)
    expect(existsSync(join(lm, "pub", "Shared-GGUF", "mmproj-S.gguf"))).toBe(true)
    expect(registry.list().map((m) => m.id)).toEqual(["lm-b"])
  })

  test("removing both models that share a folder removes the folder", async () => {
    lmModel("lm-a", "Alpha", "pub", "Shared-GGUF")
    lmModel("lm-b", "Beta", "pub", "Shared-GGUF")
    const { plan } = planModelRemoval(registry.list(), ["Alpha", "Beta"], opts())
    expect(plan.items).toHaveLength(1)
    await executeModelRemoval(plan, registry, { lmStudioDir: lm })
    expect(existsSync(join(lm, "pub"))).toBe(false)
  })

  test("a publisher dir holding another repo is left alone", async () => {
    lmModel("lm-a", "Alpha", "pub", "Alpha-GGUF")
    lmModel("lm-b", "Beta", "pub", "Beta-GGUF")
    const { plan } = planModelRemoval(registry.list(), ["Alpha"], opts())
    await executeModelRemoval(plan, registry, { lmStudioDir: lm })
    expect(existsSync(join(lm, "pub", "Beta-GGUF", "Beta.gguf"))).toBe(true)
  })

  test("ollama models are removed through the API and the row is dropped", async () => {
    registry.upsert(model({ id: "ollama-gemma", name: "gemma4:12b", source: "ollama", sourceId: "digest", path: "http://x/v1", sizeBytes: 7000 }))
    const { plan, errors } = planModelRemoval(registry.list(), ["gemma4:12b"], opts())
    expect(errors).toEqual([])
    expect(plan.items[0]).toMatchObject({ kind: "ollama", endpoint: "http://ollama.test:11434", target: "gemma4:12b" })

    const calls: { url: string; method?: string; body?: unknown }[] = []
    const fetchFake = async (url: string, init: RequestInit) => {
      calls.push({ url, method: init.method, body: JSON.parse(String(init.body)) })
      return new Response(null, { status: 200 })
    }
    const result = await executeModelRemoval(plan, registry, { fetch: fetchFake, lmStudioDir: lm })
    expect(calls).toEqual([{ url: "http://ollama.test:11434/api/delete", method: "DELETE", body: { model: "gemma4:12b" } }])
    expect(result.ollamaRemoved).toBe(1)
    expect(registry.list()).toEqual([])
  })

  test("a failed ollama delete reports an error and keeps the row", async () => {
    registry.upsert(model({ id: "ollama-gemma", name: "gemma4:12b", source: "ollama", sourceId: "digest", path: "http://x/v1", sizeBytes: 7000 }))
    const { plan } = planModelRemoval(registry.list(), ["gemma4:12b"], opts())
    const result = await executeModelRemoval(plan, registry, { fetch: async () => new Response("boom", { status: 500 }), lmStudioDir: lm })
    expect(result.errors).toHaveLength(1)
    expect(result.ollamaRemoved).toBe(0)
    expect(registry.list()).toHaveLength(1)
  })

  test("an unreachable ollama server is an error, not a crash", async () => {
    registry.upsert(model({ id: "ollama-gemma", name: "gemma4:12b", source: "ollama", sourceId: "digest", path: "http://x/v1" }))
    const { plan } = planModelRemoval(registry.list(), ["gemma4:12b"], opts())
    const result = await executeModelRemoval(plan, registry, {
      fetch: async () => {
        throw new Error("connection refused")
      },
      lmStudioDir: lm,
    })
    expect(result.errors[0]!.error).toContain("connection refused")
    expect(registry.list()).toHaveLength(1)
  })

  test("serving, remote, unknown and ambiguous selections are errors", () => {
    lmModel("lm-run", "Runner", "pub", "Runner-GGUF")
    registry.updateStatus("lm-run", "serving")
    registry.upsert(model({ id: "cloud", name: "deepseek-v3", source: "remote", sourceId: "c", path: "" }))
    registry.upsert(model({ id: "dup1", name: "Same", source: "gguf-file", sourceId: "d1", path: "" }))
    registry.upsert(model({ id: "dup2", name: "Same", source: "imported", sourceId: "d2", path: "" }))

    const { plan, errors } = planModelRemoval(registry.list(), ["Runner", "deepseek-v3", "nope", "Same"], opts())
    expect(plan.items).toEqual([])
    expect(errors).toHaveLength(4)
    expect(errors.join("\n")).toContain("serving")
    expect(errors.join("\n")).toContain("remote/cloud")
    expect(errors.join("\n")).toContain("No model matches")
    expect(errors.join("\n")).toContain("ambiguous")
  })

  test("a live-server model is protected even if its status is not serving", () => {
    lmModel("lm-a", "Alpha", "pub", "Alpha-GGUF")
    const { errors } = planModelRemoval(registry.list(), ["Alpha"], { ...opts(), protectedModelIds: ["lm-a"] })
    expect(errors[0]).toContain("serving")
  })

  test("a row whose file is already gone is removed as a registry-only item", async () => {
    registry.upsert(model({ id: "ghost", name: "Ghost", path: join(lm, "pub", "gone.gguf"), sourceId: "g" }))
    const { plan } = planModelRemoval(registry.list(), ["Ghost"], opts())
    expect(plan.items[0]!.kind).toBe("registry")
    await executeModelRemoval(plan, registry, { lmStudioDir: lm })
    expect(registry.list()).toEqual([])
  })

  test("an hf-hub model removes its whole repo dir and lock", async () => {
    const repo = join(hub, "models--org--thing")
    file(join(repo, "blobs", "abc"), 30)
    file(join(hub, ".locks", "models--org--thing", "abc.lock"), 0)
    const snap = join(repo, "snapshots", "rev", "w.gguf")
    file(snap, 1)
    registry.upsert(model({ id: "hf-org-thing", name: "org/thing", source: "hf-hub", path: snap, sourceId: "h" }))

    const { plan, errors } = planModelRemoval(registry.list(), ["org/thing"], opts())
    expect(errors).toEqual([])
    await executeModelRemoval(plan, registry, { lmStudioDir: lm })
    expect(existsSync(repo)).toBe(false)
    expect(existsSync(join(hub, ".locks", "models--org--thing"))).toBe(false)
    expect(registry.list()).toEqual([])
  })

  test("a standalone gguf file is removed alone, never its folder", async () => {
    const dir = join(root, "mymodels")
    const path = join(dir, "x.gguf")
    file(path, 10)
    file(join(dir, "keep.txt"), 1)
    registry.upsert(model({ id: "gf", name: "x", source: "gguf-file", path, sourceId: path }))
    const { plan } = planModelRemoval(registry.list(), ["x"], opts())
    await executeModelRemoval(plan, registry, { lmStudioDir: lm })
    expect(existsSync(path)).toBe(false)
    expect(existsSync(join(dir, "keep.txt"))).toBe(true)
  })
})
