import { describe, test, expect } from "bun:test"
import { detectQuant, getQuantInfo } from "../../src/core/quant.js"

describe("detectQuant", () => {
  test("detects Unsloth dynamic quants (UD-*)", () => {
    expect(detectQuant("Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf")).toBe("UD-Q4_K_XL")
    expect(detectQuant("DeepSeek-R1-UD-IQ4_XS-00001-of-00003.gguf")).toBe("UD-IQ4_XS")
    expect(detectQuant("model-ud-iq3_xxs.gguf")).toBe("UD-IQ3_XXS")
    expect(detectQuant("Qwen3-235B-UD-Q6_K_XL-00001-of-00005.gguf")).toBe("UD-Q6_K_XL")
    expect(detectQuant("model-UD-Q8_K_XL.gguf")).toBe("UD-Q8_K_XL")
    expect(detectQuant("DeepSeek-R1-UD-IQ1_S.gguf")).toBe("UD-IQ1_S")
  })

  test("detects importance quants (IQ*)", () => {
    expect(detectQuant("Llama-3.3-70B-Instruct-IQ4_XS.gguf")).toBe("IQ4_XS")
    expect(detectQuant("Llama-3.3-70B-Instruct-IQ4_NL.gguf")).toBe("IQ4_NL")
    expect(detectQuant("model-iq3_xxs.gguf")).toBe("IQ3_XXS")
    expect(detectQuant("model-IQ3_XS.gguf")).toBe("IQ3_XS")
    expect(detectQuant("model-IQ3_S.gguf")).toBe("IQ3_S")
    expect(detectQuant("model-IQ3_M.gguf")).toBe("IQ3_M")
    expect(detectQuant("model-IQ2_XXS.gguf")).toBe("IQ2_XXS")
    expect(detectQuant("model-IQ2_XS.gguf")).toBe("IQ2_XS")
    expect(detectQuant("model-IQ2_S.gguf")).toBe("IQ2_S")
    expect(detectQuant("model-IQ2_M.gguf")).toBe("IQ2_M")
    expect(detectQuant("model-IQ1_S.gguf")).toBe("IQ1_S")
    expect(detectQuant("model-IQ1_M.gguf")).toBe("IQ1_M")
  })

  test("detects standard K/0/1 quants", () => {
    expect(detectQuant("qwen2.5-coder-7b-instruct-q4_k_m.gguf")).toBe("Q4_K_M")
    expect(detectQuant("model-Q4_K_S.gguf")).toBe("Q4_K_S")
    expect(detectQuant("model-Q4_K_L.gguf")).toBe("Q4_K_L")
    expect(detectQuant("gemma-4-12B-it-QAT-Q4_0.gguf")).toBe("Q4_0")
    expect(detectQuant("model-Q4_1.gguf")).toBe("Q4_1")
    expect(detectQuant("model-Q8_0.gguf")).toBe("Q8_0")
    expect(detectQuant("model-Q6_K.gguf")).toBe("Q6_K")
    expect(detectQuant("model-Q6_K_L.gguf")).toBe("Q6_K_L")
    expect(detectQuant("model-Q5_K_M.gguf")).toBe("Q5_K_M")
    expect(detectQuant("model-Q5_K_S.gguf")).toBe("Q5_K_S")
    expect(detectQuant("model-Q5_0.gguf")).toBe("Q5_0")
    expect(detectQuant("model-Q5_1.gguf")).toBe("Q5_1")
    expect(detectQuant("model-Q3_K_L.gguf")).toBe("Q3_K_L")
    expect(detectQuant("model-Q3_K_M.gguf")).toBe("Q3_K_M")
    expect(detectQuant("model-Q3_K_S.gguf")).toBe("Q3_K_S")
    expect(detectQuant("model-Q2_K.gguf")).toBe("Q2_K")
    expect(detectQuant("model-Q2_K_L.gguf")).toBe("Q2_K_L")
    expect(detectQuant("model-Q2_K_S.gguf")).toBe("Q2_K_S")
  })

  test("detects floating and MX formats", () => {
    expect(detectQuant("gpt-oss-20b-MXFP4.gguf")).toBe("MXFP4")
    expect(detectQuant("gpt-oss-120b-mxfp4_moe.gguf")).toBe("MXFP4_MOE")
    expect(detectQuant("model-BF16.gguf")).toBe("BF16")
    expect(detectQuant("model-f16.gguf")).toBe("F16")
    expect(detectQuant("model-FP16.gguf")).toBe("FP16")
    expect(detectQuant("model-f32.gguf")).toBe("F32")
    expect(detectQuant("model-fp32.gguf")).toBe("FP32")
  })

  test("prefers basename over parent directory when both contain quants", () => {
    expect(detectQuant("/models/Q4_K_M/model-IQ4_XS.gguf")).toBe("IQ4_XS")
    expect(detectQuant("/models/UD-Q4_K_XL/model-00001-of-00002.gguf")).toBe("UD-Q4_K_XL")
  })

  test("returns null when no quant is present", () => {
    expect(detectQuant("")).toBeNull()
    expect(detectQuant("Qwen2.5-7B-Instruct.gguf")).toBeNull()
    expect(detectQuant("mmproj-model.gguf")).toBeNull()
  })
})

describe("getQuantInfo", () => {
  test("returns expected metadata and monotonic quality ranking", () => {
    const f16 = getQuantInfo("F16")
    const q8 = getQuantInfo("Q8_0")
    const q6 = getQuantInfo("Q6_K")
    const udQ4 = getQuantInfo("UD-Q4_K_XL")
    const q4km = getQuantInfo("q4_k_m")
    const iq4xs = getQuantInfo("IQ4_XS")
    const q3km = getQuantInfo("Q3_K_M")
    const q2k = getQuantInfo("Q2_K")
    const iq1s = getQuantInfo("IQ1_S")

    expect(q4km.name).toBe("Q4_K_M")
    expect(q4km.codingQuality).toBe("good")
    expect(q8.codingQuality).toBe("high")
    expect(udQ4.codingQuality).toBe("high")
    expect(q3km.codingQuality).toBe("degraded")
    expect(q2k.codingQuality).toBe("lossy")
    expect(iq1s.codingQuality).toBe("lossy")

    expect(f16.qualityRank).toBeGreaterThan(q8.qualityRank)
    expect(q8.qualityRank).toBeGreaterThan(q6.qualityRank)
    expect(q6.qualityRank).toBeGreaterThan(udQ4.qualityRank)
    expect(udQ4.qualityRank).toBeGreaterThan(q4km.qualityRank)
    expect(q4km.qualityRank).toBeGreaterThan(iq4xs.qualityRank)
    expect(iq4xs.qualityRank).toBeGreaterThan(q3km.qualityRank)
    expect(q3km.qualityRank).toBeGreaterThan(q2k.qualityRank)
    expect(q2k.qualityRank).toBeGreaterThan(iq1s.qualityRank)
  })

  test("handles MXFP4 and dynamic UD-* fallback", () => {
    const mxfp4 = getQuantInfo("MXFP4")
    expect(mxfp4.codingQuality).toBe("good")
    expect(mxfp4.bpw).toBeGreaterThan(4)

    const customUd = getQuantInfo("UD-Q4_K_M")
    const baseQ4 = getQuantInfo("Q4_K_M")
    expect(customUd.name).toBe("UD-Q4_K_M")
    expect(customUd.qualityRank).toBeGreaterThan(baseQ4.qualityRank)
  })
})
