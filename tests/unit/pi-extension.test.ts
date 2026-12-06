import { describe, test, expect } from "bun:test"
import {
  DEFAULT_MAX_TOKENS,
  isReasoningModel,
  toProviderModels,
  type HomesteadModel,
} from "../../pi-extension/index.js"

function makeHomesteadModel(
  id: string,
  overrides: Partial<HomesteadModel["homestead_metadata"]> = {},
): HomesteadModel {
  return {
    id,
    object: "model",
    created: 1700000000,
    owned_by: "homestead",
    homestead_metadata: {
      source: "hf-hub",
      format: "gguf",
      quantization: "Q4_K_M",
      size_bytes: 10_000_000_000,
      engine: "llama.cpp",
      status: "discovered",
      context_length: 32768,
      parameter_count: "32B",
      architecture: null,
      file_type: null,
      ...overrides,
    },
  }
}

describe("pi-extension helpers", () => {
  test("DEFAULT_MAX_TOKENS is raised to 16384", () => {
    expect(DEFAULT_MAX_TOKENS).toBe(16384)
  })

  test("isReasoningModel detects reasoning/thinking model families by id or architecture", () => {
    const reasoningIds = [
      "qwen3-32b-q4_k_m",
      "Qwen3.5-35B-A3B",
      "qwen4-72b",
      "qwq-32b-preview",
      "deepseek-r1-distill-qwen-14b",
      "DeepSeek-R1",
      "kimi-k2-thinking",
      "deepseek-reasoner",
      "phi-4-reasoning",
      "o1-mini",
      "o3-mini",
      "gpt-oss-20b",
    ]
    for (const id of reasoningIds) {
      expect(isReasoningModel(makeHomesteadModel(id))).toBe(true)
    }

    // Detected via architecture even if ID doesn't contain the family name
    expect(isReasoningModel(makeHomesteadModel("custom-local-coder", { architecture: "qwen3moe" }))).toBe(true)

    const nonReasoningIds = [
      "llama-3.1-8b-instruct",
      "qwen2.5-coder-32b-instruct",
      "gemma-3-27b-it",
      "mistral-small-24b",
      "codestral-22b",
    ]
    for (const id of nonReasoningIds) {
      expect(isReasoningModel(makeHomesteadModel(id))).toBe(false)
    }
  })

  test("toProviderModels sets reasoning and bounds maxTokens to contextWindow", () => {
    const models = toProviderModels([
      makeHomesteadModel("qwen3-coder-30b", { context_length: 65536 }),
      makeHomesteadModel("llama-3.1-8b", { context_length: 4096 }),
      makeHomesteadModel("gemma-3-4b", { context_length: null }),
    ])

    expect(models[0]?.reasoning).toBe(true)
    expect(models[0]?.contextWindow).toBe(65536)
    expect(models[0]?.maxTokens).toBe(16384)

    expect(models[1]?.reasoning).toBe(false)
    expect(models[1]?.contextWindow).toBe(4096)
    expect(models[1]?.maxTokens).toBe(4096)

    expect(models[2]?.reasoning).toBe(false)
    expect(models[2]?.contextWindow).toBe(8192)
    expect(models[2]?.maxTokens).toBe(8192)
  })
})
