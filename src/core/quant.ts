export type CodingQuality = "high" | "good" | "degraded" | "lossy"

export interface QuantInfo {
  name: string
  bpw: number
  codingQuality: CodingQuality
  qualityRank: number
}

// Ordered from most-specific to least-specific so prefixes like UD-Q4_K_XL,
// MXFP4_MOE, IQ4_XS, and Q6_K_L match before shorter substrings.
const QUANT_PATTERNS: RegExp[] = [
  /(?<![A-Za-z0-9])(UD-(?:IQ|Q)\d+_[A-Z0-9_]+)(?![A-Za-z0-9])/i,
  /(?<![A-Za-z0-9])(MXFP4_MOE|MXFP4)(?![A-Za-z0-9])/i,
  /(?<![A-Za-z0-9])(IQ4_XS|IQ4_NL|IQ3_XXS|IQ3_XS|IQ3_S|IQ3_M|IQ2_XXS|IQ2_XS|IQ2_S|IQ2_M|IQ1_S|IQ1_M)(?![A-Za-z0-9])/i,
  /(?<![A-Za-z0-9])(Q8_K_XL|Q8_0|Q6_K_XL|Q6_K_L|Q6_K|Q5_K_XL|Q5_K_L|Q5_K_M|Q5_K_S|Q5_K|Q5_1|Q5_0|Q4_K_XL|Q4_K_L|Q4_K_M|Q4_K_S|Q4_K|Q4_1|Q4_0|Q3_K_XL|Q3_K_L|Q3_K_M|Q3_K_S|Q3_K|Q2_K_XL|Q2_K_L|Q2_K_S|Q2_K)(?![A-Za-z0-9])/i,
  /(?<![A-Za-z0-9])(BF16|FP16|F16|FP32|F32)(?![A-Za-z0-9])/i,
]

function matchQuant(text: string): string | null {
  for (const pattern of QUANT_PATTERNS) {
    const match = text.match(pattern)
    if (match?.[1]) return match[1].toUpperCase()
  }
  return null
}

/**
 * Detect a GGUF quantization label from a filename, path, or model name.
 * Case-insensitive; returns the normalized uppercase token or null.
 */
export function detectQuant(input: string): string | null {
  if (!input) return null
  if (input.includes("/")) {
    const base = input.split("/").pop() ?? ""
    const fromBase = matchQuant(base)
    if (fromBase) return fromBase
  }
  return matchQuant(input)
}

const QUANT_TABLE: Record<string, Omit<QuantInfo, "name">> = {
  // Floating point
  F32: { bpw: 32.0, codingQuality: "high", qualityRank: 100 },
  FP32: { bpw: 32.0, codingQuality: "high", qualityRank: 100 },
  BF16: { bpw: 16.0, codingQuality: "high", qualityRank: 95 },
  F16: { bpw: 16.0, codingQuality: "high", qualityRank: 95 },
  FP16: { bpw: 16.0, codingQuality: "high", qualityRank: 95 },

  // 8-bit
  "UD-Q8_K_XL": { bpw: 8.5, codingQuality: "high", qualityRank: 91 },
  Q8_K_XL: { bpw: 8.5, codingQuality: "high", qualityRank: 90 },
  Q8_0: { bpw: 8.5, codingQuality: "high", qualityRank: 90 },

  // 6-bit
  "UD-Q6_K_XL": { bpw: 6.7, codingQuality: "high", qualityRank: 86 },
  Q6_K_XL: { bpw: 6.7, codingQuality: "high", qualityRank: 85 },
  Q6_K_L: { bpw: 6.6, codingQuality: "high", qualityRank: 85 },
  Q6_K: { bpw: 6.56, codingQuality: "high", qualityRank: 84 },

  // 5-bit
  "UD-Q5_K_XL": { bpw: 5.8, codingQuality: "high", qualityRank: 80 },
  Q5_K_XL: { bpw: 5.8, codingQuality: "high", qualityRank: 79 },
  Q5_K_L: { bpw: 5.75, codingQuality: "high", qualityRank: 79 },
  Q5_K_M: { bpw: 5.68, codingQuality: "high", qualityRank: 78 },
  Q5_1: { bpw: 6.0, codingQuality: "high", qualityRank: 76 },
  Q5_K_S: { bpw: 5.54, codingQuality: "high", qualityRank: 75 },
  Q5_K: { bpw: 5.6, codingQuality: "high", qualityRank: 75 },
  Q5_0: { bpw: 5.5, codingQuality: "good", qualityRank: 72 },

  // 4-bit
  "UD-Q4_K_XL": { bpw: 5.0, codingQuality: "high", qualityRank: 74 },
  Q4_K_XL: { bpw: 5.0, codingQuality: "good", qualityRank: 71 },
  Q4_K_L: { bpw: 4.95, codingQuality: "good", qualityRank: 70 },
  Q4_K_M: { bpw: 4.85, codingQuality: "good", qualityRank: 68 },
  Q4_K: { bpw: 4.8, codingQuality: "good", qualityRank: 67 },
  Q4_K_S: { bpw: 4.58, codingQuality: "good", qualityRank: 65 },
  "UD-IQ4_XS": { bpw: 4.5, codingQuality: "good", qualityRank: 64 },
  MXFP4_MOE: { bpw: 4.5, codingQuality: "good", qualityRank: 63 },
  MXFP4: { bpw: 4.5, codingQuality: "good", qualityRank: 63 },
  IQ4_NL: { bpw: 4.5, codingQuality: "good", qualityRank: 62 },
  IQ4_XS: { bpw: 4.25, codingQuality: "good", qualityRank: 60 },
  Q4_1: { bpw: 5.0, codingQuality: "good", qualityRank: 58 },
  Q4_0: { bpw: 4.5, codingQuality: "good", qualityRank: 55 },

  // 3-bit
  "UD-Q3_K_XL": { bpw: 4.1, codingQuality: "degraded", qualityRank: 50 },
  Q3_K_XL: { bpw: 4.1, codingQuality: "degraded", qualityRank: 49 },
  Q3_K_L: { bpw: 4.27, codingQuality: "degraded", qualityRank: 48 },
  Q3_K_M: { bpw: 3.91, codingQuality: "degraded", qualityRank: 45 },
  Q3_K: { bpw: 3.9, codingQuality: "degraded", qualityRank: 44 },
  IQ3_M: { bpw: 3.7, codingQuality: "degraded", qualityRank: 42 },
  Q3_K_S: { bpw: 3.5, codingQuality: "degraded", qualityRank: 40 },
  IQ3_S: { bpw: 3.5, codingQuality: "degraded", qualityRank: 38 },
  IQ3_XS: { bpw: 3.3, codingQuality: "degraded", qualityRank: 36 },
  "UD-IQ3_XXS": { bpw: 3.2, codingQuality: "degraded", qualityRank: 35 },
  IQ3_XXS: { bpw: 3.06, codingQuality: "degraded", qualityRank: 34 },

  // 2-bit
  "UD-Q2_K_XL": { bpw: 3.1, codingQuality: "lossy", qualityRank: 28 },
  Q2_K_XL: { bpw: 3.1, codingQuality: "lossy", qualityRank: 27 },
  Q2_K_L: { bpw: 3.35, codingQuality: "lossy", qualityRank: 26 },
  Q2_K: { bpw: 3.0, codingQuality: "lossy", qualityRank: 24 },
  Q2_K_S: { bpw: 2.8, codingQuality: "lossy", qualityRank: 22 },
  IQ2_M: { bpw: 2.7, codingQuality: "lossy", qualityRank: 20 },
  IQ2_S: { bpw: 2.5, codingQuality: "lossy", qualityRank: 18 },
  IQ2_XS: { bpw: 2.31, codingQuality: "lossy", qualityRank: 16 },
  "UD-IQ2_XXS": { bpw: 2.2, codingQuality: "lossy", qualityRank: 15 },
  IQ2_XXS: { bpw: 2.06, codingQuality: "lossy", qualityRank: 14 },

  // 1-bit
  "UD-IQ1_M": { bpw: 1.8, codingQuality: "lossy", qualityRank: 11 },
  IQ1_M: { bpw: 1.75, codingQuality: "lossy", qualityRank: 10 },
  "UD-IQ1_S": { bpw: 1.6, codingQuality: "lossy", qualityRank: 9 },
  IQ1_S: { bpw: 1.56, codingQuality: "lossy", qualityRank: 8 },
}

export function getQuantInfo(quant: string): QuantInfo {
  const normalized = quant.trim().toUpperCase()
  const direct = QUANT_TABLE[normalized]
  if (direct) {
    return { name: normalized, ...direct }
  }

  // Unsloth dynamic variants not explicitly listed inherit from their base quant with a small boost.
  if (normalized.startsWith("UD-")) {
    const base = QUANT_TABLE[normalized.slice(3)]
    if (base) {
      return {
        name: normalized,
        bpw: Number((base.bpw + 0.15).toFixed(2)),
        codingQuality: base.codingQuality,
        qualityRank: base.qualityRank + 2,
      }
    }
  }

  // Fallback estimate from bit width if recognizable (e.g. Q4_*, IQ3_*).
  const bitMatch = normalized.match(/(?:IQ|Q)(\d+)/)
  if (bitMatch?.[1]) {
    const bits = parseInt(bitMatch[1], 10)
    if (bits >= 6) return { name: normalized, bpw: bits + 0.5, codingQuality: "high", qualityRank: 80 }
    if (bits >= 4) return { name: normalized, bpw: bits + 0.5, codingQuality: "good", qualityRank: 60 }
    if (bits === 3) return { name: normalized, bpw: 3.5, codingQuality: "degraded", qualityRank: 38 }
    return { name: normalized, bpw: Math.max(1.5, bits + 0.5), codingQuality: "lossy", qualityRank: 15 }
  }

  return {
    name: normalized,
    bpw: 4.85,
    codingQuality: "good",
    qualityRank: 50,
  }
}
