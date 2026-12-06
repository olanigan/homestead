import { describe, test, expect } from "bun:test"
import { buildLlamaArgs } from "../../src/engines/index.js"
import type { ModelRecord } from "../../src/types.js"

function makeModel(quantization: string | null, metadata: Record<string, unknown> = {}): ModelRecord {
  const now = new Date().toISOString()
  return {
    id: "test-model",
    name: "Test Model",
    source: "hf-hub",
    sourceId: "huggingface/test/model",
    path: "/tmp/model.gguf",
    sizeBytes: 4_000_000_000,
    format: "gguf",
    quantization,
    engine: "llama.cpp",
    status: "discovered",
    metadata,
    discoveredAt: now,
    updatedAt: now,
  }
}

function getFlagValue(argv: string[], flag: string): string | undefined {
  const idx = argv.indexOf(flag)
  return idx >= 0 ? argv[idx + 1] : undefined
}

describe("buildLlamaArgs", () => {
  test("defaults -ngl to 99 regardless of model quantization (never parses quant digits)", () => {
    for (const quant of ["Q4_K_M", "IQ4_XS", "Q6_K", "UD-Q4_K_XL", "Q8_0", null]) {
      const { argv } = buildLlamaArgs([], makeModel(quant), "/tmp/m.gguf", "127.0.0.1", 18766)
      expect(getFlagValue(argv, "-ngl")).toBe("99")
    }
  })

  test("honors explicit numeric gpuLayers including 0", () => {
    const cpuOnly = buildLlamaArgs([], makeModel("Q4_K_M"), "/tmp/m.gguf", "127.0.0.1", 18766, {
      gpuLayers: 0,
    })
    expect(getFlagValue(cpuOnly.argv, "-ngl")).toBe("0")

    const partial = buildLlamaArgs([], makeModel("Q4_K_M"), "/tmp/m.gguf", "127.0.0.1", 18766, {
      gpuLayers: 40,
    })
    expect(getFlagValue(partial.argv, "-ngl")).toBe("40")
  })

  test('maps gpuLayers: "all" to -ngl 99', () => {
    const { argv } = buildLlamaArgs([], makeModel("Q4_K_M"), "/tmp/m.gguf", "127.0.0.1", 18766, {
      gpuLayers: "all",
    })
    expect(getFlagValue(argv, "-ngl")).toBe("99")
  })

  test("prepends binArgs and includes model, host, port, ctx-size, jinja, and no-webui", () => {
    const { argv, ctxSize } = buildLlamaArgs(
      ["serve"],
      makeModel("Q4_K_M", { context_length: 16384 }),
      "/models/coder.gguf",
      "127.0.0.1",
      18770,
    )
    expect(ctxSize).toBe(16384)
    expect(argv[0]).toBe("serve")
    expect(getFlagValue(argv, "--model")).toBe("/models/coder.gguf")
    expect(getFlagValue(argv, "--host")).toBe("127.0.0.1")
    expect(getFlagValue(argv, "--port")).toBe("18770")
    expect(getFlagValue(argv, "--ctx-size")).toBe("16384")
    expect(argv).toContain("--jinja")
    expect(argv).toContain("--no-webui")
  })

  test("honors explicit ctxSize override over model metadata", () => {
    const { argv, ctxSize } = buildLlamaArgs(
      [],
      makeModel("Q4_K_M", { context_length: 16384 }),
      "/models/coder.gguf",
      "127.0.0.1",
      18770,
      { ctxSize: 65536 },
    )
    expect(ctxSize).toBe(65536)
    expect(getFlagValue(argv, "--ctx-size")).toBe("65536")
  })

  test("emits --n-cpu-moe only when nCpuMoe is a positive number", () => {
    const withMoe = buildLlamaArgs([], makeModel("Q4_K_M"), "/tmp/m.gguf", "127.0.0.1", 18766, {
      nCpuMoe: 12,
    })
    expect(getFlagValue(withMoe.argv, "--n-cpu-moe")).toBe("12")

    const withZero = buildLlamaArgs([], makeModel("Q4_K_M"), "/tmp/m.gguf", "127.0.0.1", 18766, {
      nCpuMoe: 0,
    })
    expect(withZero.argv).not.toContain("--n-cpu-moe")

    const withoutMoe = buildLlamaArgs([], makeModel("Q4_K_M"), "/tmp/m.gguf", "127.0.0.1", 18766)
    expect(withoutMoe.argv).not.toContain("--n-cpu-moe")
  })

  test("resolves profile defaults when profile is provided", () => {
    const { argv, ctxSize } = buildLlamaArgs(
      [],
      makeModel("Q4_K_M", { context_length: 65536 }),
      "/models/coder.gguf",
      "127.0.0.1",
      18770,
      { profile: "fast" },
    )
    expect(ctxSize).toBe(16384)
    expect(getFlagValue(argv, "--ctx-size")).toBe("16384")
    expect(getFlagValue(argv, "--flash-attn")).toBe("on")
    expect(getFlagValue(argv, "--cache-type-k")).toBe("q8_0")
    expect(getFlagValue(argv, "--cache-type-v")).toBe("q8_0")
    expect(getFlagValue(argv, "--parallel")).toBe("1")
    expect(getFlagValue(argv, "-ngl")).toBe("99")
  })
})
