import { describe, test, expect } from "bun:test"
import {
  archHintFromModel,
  formatProfileSummary,
  resolveServeOptions,
} from "../../src/core/profiles.js"
import type { HardwareProfile } from "../../src/core/hardware.js"
import type { ModelRecord } from "../../src/types.js"

const GIB = 1024 * 1024 * 1024

function makeMacHw(totalRamGb: number): HardwareProfile {
  const totalRamBytes = totalRamGb * GIB
  const ratio = totalRamGb <= 64 ? 0.75 : 0.80
  const gpuBudgetBytes = Math.min(Math.floor(totalRamBytes * ratio), Math.max(0, totalRamBytes - 4 * GIB))
  const totalBudgetBytes = Math.max(gpuBudgetBytes, Math.max(0, totalRamBytes - 4 * GIB))
  return {
    platform: "darwin",
    arch: "arm64",
    cpuModel: "Apple M3 Max",
    cpuCores: 16,
    totalRamBytes,
    freeRamBytes: Math.floor(totalRamBytes * 0.7),
    unifiedMemory: true,
    gpuBudgetBytes,
    totalBudgetBytes,
    gpus: [{ name: "Apple M3 Max GPU", vramBytes: gpuBudgetBytes, vendor: "apple" }],
    notes: [],
  }
}

function makeCpuOnlyHw(totalRamGb: number): HardwareProfile {
  const totalRamBytes = totalRamGb * GIB
  return {
    platform: "linux",
    arch: "x64",
    cpuModel: "AMD EPYC",
    cpuCores: 16,
    totalRamBytes,
    freeRamBytes: Math.floor(totalRamBytes * 0.8),
    unifiedMemory: false,
    gpuBudgetBytes: 0,
    totalBudgetBytes: Math.floor(totalRamBytes * 0.8),
    gpus: [],
    notes: ["No GPU detected; running CPU-only"],
  }
}

function makeModel(overrides: Partial<ModelRecord> = {}): ModelRecord {
  const now = new Date().toISOString()
  return {
    id: "qwen3-coder-35b-a3b-q4",
    name: "Qwen3-35B-A3B-Q4_K_M",
    source: "hf-hub",
    sourceId: "unsloth/Qwen3-35B-A3B-GGUF",
    path: "/tmp/qwen3-35b-a3b-q4.gguf",
    sizeBytes: Math.round(21 * GIB),
    format: "gguf",
    quantization: "Q4_K_M",
    engine: "llama.cpp",
    status: "discovered",
    metadata: {
      context_length: 262144,
      block_count: 40,
      head_count: 32,
      head_count_kv: 4,
      key_length: 128,
      value_length: 128,
      expert_count: 128,
      expert_used_count: 8,
    },
    discoveredAt: now,
    updatedAt: now,
    ...overrides,
  }
}

describe("resolveServeOptions", () => {
  test("default profile (or omitted) returns explicit options unchanged", () => {
    const model = makeModel()
    expect(resolveServeOptions(model)).toEqual({})
    expect(resolveServeOptions(model, { profile: "default", threads: 8 })).toEqual({
      profile: "default",
      threads: 8,
    })
  })

  test("coding profile sets flashAttn, q8_0 KV cache, parallel=1, gpuLayers=all, and 65536 ctx on 64GB Mac", () => {
    const hw64 = makeMacHw(64)
    const model = makeModel()
    const resolved = resolveServeOptions(model, { profile: "coding" }, hw64)

    expect(resolved.profile).toBe("coding")
    expect(resolved.flashAttn).toBe(true)
    expect(resolved.cacheTypeK).toBe("q8_0")
    expect(resolved.cacheTypeV).toBe("q8_0")
    expect(resolved.parallel).toBe(1)
    expect(resolved.gpuLayers).toBe("all")
    expect(resolved.ctxSize).toBe(65536)
  })

  test("coding profile scales ctxSize down cleanly on tighter hardware to stay within budget", () => {
    // 32GB Mac => 24GB GPU budget; 0.95 * 24GB = 22.8GB
    // Dense 32B model with 18.5GB weights + ~1.24GB overhead => ~3.06GB left for KV
    // With 64 layers, 8 kv heads, 128 head_dim, q8_0 (~1.0625 B/elem):
    // KV per token = 64 * 8 * 256 * 1.0625 = 139,264 bytes (~136 KiB/tok)
    // 32768 => ~4.25 GiB (too big), 16384 => ~2.13 GiB (fits!)
    const hw32 = makeMacHw(32)
    const dense32b = makeModel({
      id: "qwen2.5-coder-32b",
      name: "Qwen2.5-Coder-32B-Q4_K_M",
      sizeBytes: Math.round(18.5 * GIB),
      metadata: {
        context_length: 131072,
        block_count: 64,
        head_count: 40,
        head_count_kv: 8,
        key_length: 128,
        value_length: 128,
      },
    })

    const resolved32 = resolveServeOptions(dense32b, { profile: "coding" }, hw32)
    expect(resolved32.ctxSize).toBe(16384)

    // 24GB Mac => 18GB GPU budget; 18.5GB weights alone exceed budget => falls back to 4096
    const hw24 = makeMacHw(24)
    const resolved24 = resolveServeOptions(dense32b, { profile: "coding" }, hw24)
    expect(resolved24.ctxSize).toBe(4096)
  })

  test("coding profile caps ctxSize to model native context_length when smaller than 65536", () => {
    const hw64 = makeMacHw(64)
    const model = makeModel({
      sizeBytes: Math.round(5 * GIB),
      metadata: { context_length: 32768 },
    })
    const resolved = resolveServeOptions(model, { profile: "coding" }, hw64)
    expect(resolved.ctxSize).toBe(32768)
  })

  test("coding profile uses totalBudgetBytes on CPU-only hardware", () => {
    const cpuHw = makeCpuOnlyHw(32) // 25.6 GiB totalBudgetBytes
    const smallModel = makeModel({
      name: "Qwen2.5-Coder-7B-Q4_K_M",
      sizeBytes: Math.round(4.5 * GIB),
      metadata: { context_length: 65536, block_count: 28, head_count: 28, head_count_kv: 4, key_length: 128, value_length: 128 },
    })
    const resolved = resolveServeOptions(smallModel, { profile: "coding" }, cpuHw)
    expect(resolved.ctxSize).toBe(65536)
  })

  test("explicit flags always override profile defaults", () => {
    const hw64 = makeMacHw(64)
    const model = makeModel()
    const resolved = resolveServeOptions(
      model,
      {
        profile: "coding",
        ctxSize: 24576,
        flashAttn: false,
        cacheTypeK: "f16",
        cacheTypeV: "q4_0",
        parallel: 4,
        gpuLayers: 32,
        nCpuMoe: 12,
      },
      hw64,
    )

    expect(resolved.ctxSize).toBe(24576)
    expect(resolved.flashAttn).toBe(false)
    expect(resolved.cacheTypeK).toBe("f16")
    expect(resolved.cacheTypeV).toBe("q4_0")
    expect(resolved.parallel).toBe(4)
    expect(resolved.gpuLayers).toBe(32)
    expect(resolved.nCpuMoe).toBe(12)
  })

  test("fast profile sets lean KV cache and caps ctxSize at 16384", () => {
    const bigCtxModel = makeModel({ metadata: { context_length: 131072 } })
    const resolvedBig = resolveServeOptions(bigCtxModel, { profile: "fast" })
    expect(resolvedBig.profile).toBe("fast")
    expect(resolvedBig.flashAttn).toBe(true)
    expect(resolvedBig.cacheTypeK).toBe("q8_0")
    expect(resolvedBig.cacheTypeV).toBe("q8_0")
    expect(resolvedBig.parallel).toBe(1)
    expect(resolvedBig.gpuLayers).toBe("all")
    expect(resolvedBig.ctxSize).toBe(16384)

    const smallCtxModel = makeModel({ metadata: { context_length: 8192 } })
    const resolvedSmall = resolveServeOptions(smallCtxModel, { profile: "fast" })
    expect(resolvedSmall.ctxSize).toBe(8192)
  })

  test("archHintFromModel extracts GGUF metadata and parameter count", () => {
    const model = makeModel()
    const hint = archHintFromModel(model)
    expect(hint.blockCount).toBe(40)
    expect(hint.headCountKv).toBe(4)
    expect(hint.expertCount).toBe(128)
    expect(hint.parameterCountB).toBe(35)
  })

  test("formatProfileSummary formats concise 1-line summary", () => {
    const summary = formatProfileSummary(
      {
        profile: "coding",
        flashAttn: true,
        cacheTypeK: "q8_0",
        cacheTypeV: "q8_0",
        parallel: 1,
        nCpuMoe: 8,
      },
      65536,
    )
    expect(summary).toBe("profile=coding ctx=65536 fa=on kv=q8_0 parallel=1 n-cpu-moe=8")
  })
})
