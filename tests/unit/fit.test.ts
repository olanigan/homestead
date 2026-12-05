import { describe, test, expect } from "bun:test"
import {
  estimateKvCacheBytes,
  evaluateFit,
  fetchHfArchHint,
  rankVariantsForHardware,
  type ModelArchHint,
} from "../../src/core/fit.js"
import type { HardwareProfile } from "../../src/core/hardware.js"

const KIB = 1024
const GIB = 1024 * 1024 * 1024

function makeMac(ramGb: number): HardwareProfile {
  const totalRamBytes = ramGb * GIB
  const ratio = ramGb <= 64 ? 0.75 : 0.8
  const gpuBudgetBytes = Math.min(Math.floor(totalRamBytes * ratio), totalRamBytes - 4 * GIB)
  const totalBudgetBytes = Math.max(gpuBudgetBytes, totalRamBytes - 4 * GIB)
  return {
    platform: "darwin",
    arch: "arm64",
    cpuModel: `Apple M-Series ${ramGb}GB`,
    cpuCores: 16,
    totalRamBytes,
    freeRamBytes: Math.floor(totalRamBytes * 0.6),
    unifiedMemory: true,
    gpuBudgetBytes,
    totalBudgetBytes,
    gpus: [{ name: "Apple Silicon GPU", vramBytes: gpuBudgetBytes, vendor: "apple" }],
    notes: [],
  }
}

// Qwen 35B-A3B style MoE architecture
const QWEN_35B_MOE_ARCH: ModelArchHint = {
  blockCount: 40,
  headCount: 16,
  headCountKv: 2,
  keyLength: 256,
  valueLength: 256,
  embeddingLength: 2048,
  contextLength: 262144,
  expertCount: 256,
  expertUsedCount: 8,
  parameterCountB: 35,
}

describe("estimateKvCacheBytes", () => {
  test("computes exact KV cache bytes for Qwen 35B-A3B MoE architecture", () => {
    const ctx = 65536
    // 40 layers * 2 kv_heads * (256 + 256) * 65536 = 2,684,354,560 elements
    const elements = 40 * 2 * (256 + 256) * ctx

    const f16 = estimateKvCacheBytes(QWEN_35B_MOE_ARCH, ctx, "f16")
    expect(f16.exact).toBe(true)
    expect(f16.bytes).toBe(Math.ceil(elements * 2.0))

    const q8 = estimateKvCacheBytes(QWEN_35B_MOE_ARCH, ctx, "q8_0")
    expect(q8.exact).toBe(true)
    expect(q8.bytes).toBe(Math.ceil(elements * 1.0625))

    const q4 = estimateKvCacheBytes(QWEN_35B_MOE_ARCH, ctx, "q4_0")
    expect(q4.exact).toBe(true)
    expect(q4.bytes).toBe(Math.ceil(elements * 0.5625))

    expect(q8.bytes).toBeLessThan(f16.bytes)
    expect(q4.bytes).toBeLessThan(q8.bytes)
  })

  test("derives head dim from embeddingLength / headCount when keyLength is omitted", () => {
    const arch: ModelArchHint = {
      blockCount: 32,
      headCount: 32,
      headCountKv: 8,
      embeddingLength: 4096, // headDim = 128
    }
    const res = estimateKvCacheBytes(arch, 8192, "f16")
    expect(res.exact).toBe(true)
    expect(res.bytes).toBe(32 * 8 * (128 + 128) * 8192 * 2)
  })

  test("uses parameter-scale fallback when architecture metadata is missing", () => {
    const small = estimateKvCacheBytes({ parameterCountB: 3 }, 1000, "f16")
    const med = estimateKvCacheBytes({ parameterCountB: 12 }, 1000, "f16")
    const large = estimateKvCacheBytes({ parameterCountB: 32 }, 1000, "f16")
    const xl = estimateKvCacheBytes({ parameterCountB: 70 }, 1000, "f16")

    expect(small.exact).toBe(false)
    expect(small.bytes).toBe(64 * KIB * 1000)
    expect(med.bytes).toBe(128 * KIB * 1000)
    expect(large.bytes).toBe(192 * KIB * 1000)
    expect(xl.bytes).toBe(256 * KIB * 1000)

    const largeQ8 = estimateKvCacheBytes({ parameterCountB: 32 }, 1000, "q8_0")
    expect(largeQ8.exact).toBe(false)
    expect(largeQ8.bytes).toBe(Math.ceil(192 * KIB * (1.0625 / 2.0) * 1000))
  })
})

describe("evaluateFit", () => {
  test("classifies comfortable fit, tight KV-downgrade, hybrid MoE offload, and OOM", () => {
    const mac36 = makeMac(36) // 27 GiB GPU budget, 32 GiB total budget

    // Comfortable fit: 18 GiB weights + ~2.66 GiB KV (q8_0 @ 65k) + ~1.22 GiB overhead = ~21.9 GiB <= 85% of 27 GiB (22.95)
    const fits = evaluateFit(
      {
        name: "Qwen3-35B-A3B-IQ4_XS.gguf",
        weightsBytes: 18 * GIB,
        arch: QWEN_35B_MOE_ARCH,
        ctxSize: 65536,
        kvQuant: "q8_0",
        task: "coding",
      },
      mac36
    )
    expect(fits.verdict).toBe("fits")
    expect(fits.offloadMode).toBe("gpu")
    expect(fits.kvExact).toBe(true)

    // Tight via KV downgrade: 21.5 GiB weights + 5.0 GiB f16 KV + 1.36 GiB overhead = 27.86 GiB (> 96% of 27 GiB),
    // but with q8_0 KV (2.66 GiB) -> 25.52 GiB <= 95% of 27 GiB (25.65 GiB)
    const tightKv = evaluateFit(
      {
        name: "Qwen3-35B-A3B-Q4_K_M.gguf",
        weightsBytes: 21.5 * GIB,
        arch: QWEN_35B_MOE_ARCH,
        ctxSize: 65536,
        kvQuant: "f16",
        task: "coding",
      },
      mac36
    )
    expect(tightKv.verdict).toBe("tight")
    expect(tightKv.recommendedFlags).toContain("--kv-quant")
    expect(tightKv.recommendedFlags).toContain("q8_0")

    // Tight via hybrid MoE offload: 26 GiB weights + 2.66 GiB q8_0 KV + 1.54 GiB overhead = 30.2 GiB
    // (> 27 GiB GPU budget even with q4_0 KV, but <= 32 GiB total budget)
    const tightHybrid = evaluateFit(
      {
        name: "Qwen3-35B-A3B-Q5_K_M.gguf",
        weightsBytes: 26 * GIB,
        arch: QWEN_35B_MOE_ARCH,
        ctxSize: 65536,
        kvQuant: "q8_0",
        task: "coding",
      },
      mac36
    )
    expect(tightHybrid.verdict).toBe("tight")
    expect(tightHybrid.offloadMode).toBe("hybrid")
    expect(tightHybrid.recommendedFlags).toContain("--n-cpu-moe")

    // OOM: 38 GiB weights on 36 GB Mac
    const oom = evaluateFit(
      {
        name: "Qwen3-35B-A3B-Q8_0.gguf",
        weightsBytes: 38 * GIB,
        arch: QWEN_35B_MOE_ARCH,
        ctxSize: 65536,
        kvQuant: "q8_0",
        task: "coding",
      },
      mac36
    )
    expect(oom.verdict).toBe("oom")
  })
})

describe("rankVariantsForHardware", () => {
  const qwenVariants = [
    { name: "Qwen3-35B-A3B-Q8_0.gguf", weightsBytes: 37 * GIB },
    { name: "Qwen3-35B-A3B-Q6_K.gguf", weightsBytes: 29 * GIB },
    { name: "Qwen3-35B-A3B-Q5_K_M.gguf", weightsBytes: 25 * GIB },
    { name: "Qwen3-35B-A3B-UD-Q4_K_XL.gguf", weightsBytes: 22 * GIB },
    { name: "Qwen3-35B-A3B-Q4_K_M.gguf", weightsBytes: 20.5 * GIB },
    { name: "Qwen3-35B-A3B-IQ3_XXS.gguf", weightsBytes: 14.5 * GIB },
    { name: "Qwen3-35B-A3B-Q2_K.gguf", weightsBytes: 13 * GIB },
  ]

  test("128GB Mac picks Q8_0 as optimal", () => {
    const ranked = rankVariantsForHardware(qwenVariants, makeMac(128), {
      arch: QWEN_35B_MOE_ARCH,
      ctxSize: 65536,
      kvQuant: "q8_0",
      task: "coding",
    })
    expect(ranked[0]?.verdict).toBe("optimal")
    expect(ranked[0]?.quant).toBe("Q8_0")
  })

  test("64GB Mac picks Q6_K as optimal over lower quants and over tight/near-limit Q8_0", () => {
    const ranked = rankVariantsForHardware(qwenVariants, makeMac(64), {
      arch: QWEN_35B_MOE_ARCH,
      ctxSize: 65536,
      kvQuant: "q8_0",
      task: "coding",
    })
    expect(ranked[0]?.verdict).toBe("optimal")
    expect(ranked[0]?.quant).toBe("Q6_K")
  })

  test("36GB Mac prefers Q4_K_M/UD-Q4_K_XL over IQ3_XXS and Q2_K for coding", () => {
    const ranked = rankVariantsForHardware(qwenVariants, makeMac(36), {
      arch: QWEN_35B_MOE_ARCH,
      ctxSize: 65536,
      kvQuant: "q8_0",
      task: "coding",
    })
    const optimal = ranked.find((r) => r.verdict === "optimal")
    expect(optimal).toBeDefined()
    expect(["UD-Q4_K_XL", "Q4_K_M"]).toContain(optimal!.quant!)
    // Q8_0 should be OOM on 36GB Mac
    const q8 = ranked.find((r) => r.quant === "Q8_0")
    expect(q8?.verdict).toBe("oom")
  })

  test("24GB Mac marks 4-bit 35B variants as OOM and warns on degraded <4 bpw variants", () => {
    const ranked = rankVariantsForHardware(qwenVariants, makeMac(24), {
      arch: QWEN_35B_MOE_ARCH,
      ctxSize: 32768,
      kvQuant: "q8_0",
      task: "coding",
    })
    const q4 = ranked.find((r) => r.quant === "Q4_K_M")
    expect(q4?.verdict).toBe("oom")

    const iq3 = ranked.find((r) => r.quant === "IQ3_XXS")
    expect(iq3?.notes.some((n) => n.toLowerCase().includes("degraded"))).toBe(true)
  })
})

describe("fetchHfArchHint", () => {
  test("parses standard HF config.json", async () => {
    const mockFetch = (async () =>
      new Response(
        JSON.stringify({
          num_hidden_layers: 40,
          num_attention_heads: 16,
          num_key_value_heads: 2,
          head_dim: 256,
          hidden_size: 2048,
          max_position_embeddings: 262144,
          num_experts: 256,
          num_experts_per_tok: 8,
        }),
        { status: 200 }
      )) as unknown as typeof fetch

    const hint = await fetchHfArchHint("Qwen/Qwen3-35B-A3B", undefined, mockFetch)
    expect(hint).toEqual({
      blockCount: 40,
      headCount: 16,
      headCountKv: 2,
      keyLength: 256,
      valueLength: 256,
      embeddingLength: 2048,
      contextLength: 262144,
      expertCount: 256,
      expertUsedCount: 8,
      parameterCountB: 35,
    })
  })

  test("returns null gracefully on 404 or network failure", async () => {
    const notFoundFetch = (async () => new Response("Not Found", { status: 404 })) as unknown as typeof fetch
    expect(await fetchHfArchHint("org/missing-config", undefined, notFoundFetch)).toBeNull()

    const errorFetch = (async () => {
      throw new Error("network down")
    }) as unknown as typeof fetch
    expect(await fetchHfArchHint("org/offline", undefined, errorFetch)).toBeNull()
  })
})
