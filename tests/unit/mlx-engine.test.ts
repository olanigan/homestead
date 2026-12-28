import { describe, test, expect, afterEach } from "bun:test"
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join, resolve } from "node:path"
import {
  MlxAdapter,
  resolveMlxBin,
  resolveMlxModelPath,
  buildMlxArgs,
} from "../../src/engines/mlx.js"
import { EngineManager } from "../../src/engines/index.js"
import type { ModelRecord } from "../../src/types.js"

const tempDirs: string[] = []

function makeTempDir(prefix = "homestead-mlx-test-"): string {
  const dir = mkdtempSync(join(tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    try {
      rmSync(dir, { recursive: true, force: true })
    } catch {}
  }
})

function makeModel(overrides: Partial<ModelRecord> = {}): ModelRecord {
  const now = new Date().toISOString()
  return {
    id: "hf-liquidai-lfm2.5-1.2b-instruct-mlx-4bit",
    name: "LiquidAI/LFM2.5-1.2B-Instruct-MLX-4bit",
    source: "hf-hub",
    sourceId: "huggingface/LiquidAI/LFM2.5-1.2B-Instruct-MLX-4bit",
    path: "/tmp/models--LiquidAI--LFM2.5-1.2B-Instruct-MLX-4bit",
    sizeBytes: 720_000_000,
    format: "mlx",
    quantization: null,
    engine: "mlx",
    status: "discovered",
    metadata: { tags: ["weights"] },
    discoveredAt: now,
    updatedAt: now,
    ...overrides,
  }
}

describe("MlxAdapter.canHandle", () => {
  const adapter = new MlxAdapter(() => null)

  test("handles models with format: mlx", () => {
    expect(adapter.canHandle(makeModel({ format: "mlx", engine: null, source: "hf-hub" }))).toBe(true)
  })

  test("handles models with engine: mlx", () => {
    expect(adapter.canHandle(makeModel({ format: "safetensors", engine: "mlx", source: "hf-hub" }))).toBe(true)
  })

  test("handles models with source: mlx", () => {
    expect(adapter.canHandle(makeModel({ format: "unknown", engine: null, source: "mlx" }))).toBe(true)
  })

  test("rejects non-mlx models (gguf, safetensors, ollama)", () => {
    expect(adapter.canHandle(makeModel({ format: "gguf", engine: "llama.cpp", source: "hf-hub" }))).toBe(false)
    expect(adapter.canHandle(makeModel({ format: "safetensors", engine: "hf-transformers", source: "hf-hub" }))).toBe(false)
    expect(adapter.canHandle(makeModel({ format: "gguf", engine: "ollama", source: "ollama" }))).toBe(false)
  })
})

describe("resolveMlxBin", () => {
  test("prefers mlx_lm.server on PATH first", () => {
    const res = resolveMlxBin({
      which: (name) => (name === "mlx_lm.server" ? "/usr/local/bin/mlx_lm.server" : "/usr/local/bin/mlx_lm"),
      exists: () => false,
      home: "/Users/test",
    })
    expect(res).toEqual({ bin: "/usr/local/bin/mlx_lm.server", args: [] })
  })

  test("falls back to mlx_lm on PATH with server subcommand", () => {
    const res = resolveMlxBin({
      which: (name) => (name === "mlx_lm" ? "/opt/homebrew/bin/mlx_lm" : null),
      exists: () => false,
      home: "/Users/test",
    })
    expect(res).toEqual({ bin: "/opt/homebrew/bin/mlx_lm", args: ["server"] })
  })

  test("falls back to ~/.local/bin/mlx_lm.server before ~/.local/bin/mlx_lm", () => {
    const res = resolveMlxBin({
      which: () => null,
      exists: (p) => p === "/Users/test/.local/bin/mlx_lm.server" || p === "/Users/test/.local/bin/mlx_lm",
      home: "/Users/test",
    })
    expect(res).toEqual({ bin: "/Users/test/.local/bin/mlx_lm.server", args: [] })
  })

  test("falls back to ~/.local/bin/mlx_lm with server subcommand", () => {
    const res = resolveMlxBin({
      which: () => null,
      exists: (p) => p === "/Users/test/.local/bin/mlx_lm",
      home: "/Users/test",
    })
    expect(res).toEqual({ bin: "/Users/test/.local/bin/mlx_lm", args: ["server"] })
  })

  test("falls back to uvx --from mlx-lm mlx_lm.server", () => {
    const res = resolveMlxBin({
      which: (name) => (name === "uvx" ? "/Users/test/.local/bin/uvx" : null),
      exists: () => false,
      home: "/Users/test",
    })
    expect(res).toEqual({
      bin: "/Users/test/.local/bin/uvx",
      args: ["--from", "mlx-lm", "mlx_lm.server"],
    })
  })

  test("falls back to python3 -m mlx_lm.server when mlx_lm is importable", () => {
    const res = resolveMlxBin({
      which: (name) => (name === "python3" ? "/opt/homebrew/bin/python3" : null),
      exists: () => false,
      home: "/Users/test",
      canImportMlx: () => true,
    })
    expect(res).toEqual({
      bin: "/opt/homebrew/bin/python3",
      args: ["-m", "mlx_lm.server"],
    })
  })

  test("returns null when no mlx_lm runtime is available", () => {
    const res = resolveMlxBin({
      which: (name) => (name === "python3" ? "/usr/bin/python3" : null),
      exists: () => false,
      home: "/Users/test",
      canImportMlx: () => false,
    })
    expect(res).toBeNull()
  })
})

describe("resolveMlxModelPath", () => {
  test("returns direct model directory when config.json is present", () => {
    const dir = makeTempDir()
    writeFileSync(join(dir, "config.json"), "{}")
    expect(resolveMlxModelPath(dir)).toBe(resolve(dir))
  })

  test("resolves HF cache directory via refs/main to snapshot directory", () => {
    const dir = makeTempDir()
    const hash = "abc123def456"
    const snapDir = join(dir, "snapshots", hash)
    mkdirSync(join(dir, "refs"), { recursive: true })
    mkdirSync(snapDir, { recursive: true })
    writeFileSync(join(dir, "refs", "main"), `${hash}\n`)
    writeFileSync(join(snapDir, "config.json"), "{}")
    writeFileSync(join(snapDir, "model.safetensors"), "")

    expect(resolveMlxModelPath(dir)).toBe(resolve(snapDir))
  })

  test("falls back to refs/master when refs/main is absent", () => {
    const dir = makeTempDir()
    const hash = "master999"
    const snapDir = join(dir, "snapshots", hash)
    mkdirSync(join(dir, "refs"), { recursive: true })
    mkdirSync(snapDir, { recursive: true })
    writeFileSync(join(dir, "refs", "master"), hash)
    writeFileSync(join(snapDir, "config.json"), "{}")

    expect(resolveMlxModelPath(dir)).toBe(resolve(snapDir))
  })

  test("falls back to first snapshot containing config.json when refs/ is missing", () => {
    const dir = makeTempDir()
    const snapA = join(dir, "snapshots", "aaa-empty")
    const snapB = join(dir, "snapshots", "bbb-valid")
    mkdirSync(snapA, { recursive: true })
    mkdirSync(snapB, { recursive: true })
    writeFileSync(join(snapB, "config.json"), "{}")

    expect(resolveMlxModelPath(dir)).toBe(resolve(snapB))
  })

  test("passes through HF repo IDs and non-existent paths unchanged", () => {
    expect(resolveMlxModelPath("LiquidAI/LFM2.5-1.2B-Instruct-MLX-4bit")).toBe(
      "LiquidAI/LFM2.5-1.2B-Instruct-MLX-4bit",
    )
  })
})

describe("buildMlxArgs", () => {
  const model = makeModel()

  test("builds standard mlx_lm.server arguments", () => {
    const { argv } = buildMlxArgs([], model, "/models/lfm2-mlx", "127.0.0.1", 18799)
    expect(argv).toEqual([
      "--model", "/models/lfm2-mlx",
      "--host", "127.0.0.1",
      "--port", "18799",
      "--log-level", "INFO",
    ])
  })

  test("prepends binArgs (e.g. subcommand or uvx prefix)", () => {
    const { argv } = buildMlxArgs(
      ["--from", "mlx-lm", "mlx_lm.server"],
      model,
      "/models/lfm2-mlx",
      "127.0.0.1",
      18800,
    )
    expect(argv.slice(0, 3)).toEqual(["--from", "mlx-lm", "mlx_lm.server"])
    expect(argv).toContain("--model")
    expect(argv).toContain("/models/lfm2-mlx")
    expect(argv).toContain("--port")
    expect(argv).toContain("18800")
  })

  test("supports --draft-model and omits unsupported llama.cpp flags", () => {
    const { argv } = buildMlxArgs(["server"], model, "/models/lfm2-mlx", "127.0.0.1", 18801, {
      ctxSize: 8192,
      threads: 8,
      gpuLayers: "all",
      flashAttn: true,
      draftModel: "LiquidAI/LFM2-350M-MLX-4bit",
      draftMax: 4,
    })
    expect(argv).toContain("--draft-model")
    expect(argv[argv.indexOf("--num-draft-tokens") + 1]).toBe("4")
    expect(argv).toContain("LiquidAI/LFM2-350M-MLX-4bit")
    expect(argv).not.toContain("--ctx-size")
    expect(argv).not.toContain("--threads")
    expect(argv).not.toContain("-ngl")
    expect(argv).not.toContain("--flash-attn")
  })
})

describe("EngineManager selects MlxAdapter", () => {
  test("selects MlxAdapter (priority 25) for format: mlx models", () => {
    const mgr = new EngineManager()
    const selected = mgr.selectEngine(makeModel({ format: "mlx", engine: "mlx" }))
    expect(selected).not.toBeNull()
    expect(selected?.kind).toBe("mlx")
    expect(selected?.priority).toBe(25)
  })

  test("still selects LlamaCppAdapter for gguf models", () => {
    const mgr = new EngineManager()
    const selected = mgr.selectEngine(makeModel({ format: "gguf", engine: "llama.cpp", source: "hf-hub" }))
    expect(selected?.kind).toBe("llama.cpp")
  })
})
