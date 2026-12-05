import { estimateParameterCount, type GgufMetadata } from "./gguf.js"
import type { HardwareProfile } from "./hardware.js"
import { detectQuant, getQuantInfo, type CodingQuality } from "./quant.js"

export type KvQuant = "f16" | "q8_0" | "q4_0"
export type FitTask = "coding" | "chat"
export type FitVerdict = "optimal" | "fits" | "tight" | "oom"

export interface ModelArchHint {
  blockCount?: number
  headCount?: number
  headCountKv?: number
  keyLength?: number
  valueLength?: number
  embeddingLength?: number
  contextLength?: number
  expertCount?: number
  expertUsedCount?: number
  parameterCountB?: number
}

export interface FitInput {
  name: string
  weightsBytes: number
  quant?: string | null
  arch?: ModelArchHint | null
  ctxSize: number
  kvQuant: KvQuant
  task?: FitTask
}

export interface FitAssessment {
  name: string
  quant: string | null
  codingQuality: CodingQuality | null
  qualityRank: number
  weightsBytes: number
  kvCacheBytes: number
  kvExact: boolean
  overheadBytes: number
  totalRequiredBytes: number
  budgetBytes: number
  utilization: number
  verdict: FitVerdict
  offloadMode: "gpu" | "hybrid" | "cpu"
  recommendedFlags: string[]
  notes: string[]
}

export interface FitVariantInput {
  name: string
  weightsBytes: number
  quant?: string | null
  shardCount?: number
}

export interface RankVariantsOptions {
  arch?: ModelArchHint | null
  ctxSize: number
  kvQuant: KvQuant
  task: FitTask
}

const KIB = 1024
const GIB = 1024 * 1024 * 1024

const KV_BYTES_PER_ELEM: Record<KvQuant, number> = {
  f16: 2.0,
  q8_0: 1.0625,
  q4_0: 0.5625,
}

export function parseParameterCountB(name: string): number | undefined {
  const token = estimateParameterCount(name)
  if (!token) return undefined
  const num = parseFloat(token.slice(0, -1))
  if (!Number.isFinite(num) || num <= 0) return undefined
  const unit = token.slice(-1).toUpperCase()
  return unit === "M" ? num / 1000 : num
}

export function archHintFromGguf(
  meta: GgufMetadata | null | undefined,
  nameHint?: string
): ModelArchHint {
  const hint: ModelArchHint = {}
  if (meta) {
    if (meta.block_count !== undefined) hint.blockCount = meta.block_count
    if (meta.head_count !== undefined) hint.headCount = meta.head_count
    if (meta.head_count_kv !== undefined) hint.headCountKv = meta.head_count_kv
    if (meta.key_length !== undefined) hint.keyLength = meta.key_length
    if (meta.value_length !== undefined) hint.valueLength = meta.value_length
    if (meta.embedding_length !== undefined) hint.embeddingLength = meta.embedding_length
    if (meta.context_length !== undefined) hint.contextLength = meta.context_length
    if (meta.expert_count !== undefined) hint.expertCount = meta.expert_count
    if (meta.expert_used_count !== undefined) hint.expertUsedCount = meta.expert_used_count
  }
  const paramSource = nameHint ?? meta?.name
  if (paramSource) {
    const paramB = parseParameterCountB(paramSource)
    if (paramB !== undefined) hint.parameterCountB = paramB
  }
  return hint
}

export function estimateKvCacheBytes(
  arch: ModelArchHint,
  ctxSize: number,
  kvQuant: KvQuant
): { bytes: number; exact: boolean } {
  const safeCtx = Math.max(0, Math.floor(ctxSize))
  if (safeCtx === 0) {
    return { bytes: 0, exact: Boolean(arch.blockCount && arch.headCountKv) }
  }

  const bytesPerElem = KV_BYTES_PER_ELEM[kvQuant]

  if (arch.blockCount && arch.blockCount > 0 && arch.headCountKv && arch.headCountKv > 0) {
    const keyDim =
      arch.keyLength && arch.keyLength > 0
        ? arch.keyLength
        : arch.embeddingLength && arch.headCount && arch.headCount > 0
          ? Math.floor(arch.embeddingLength / arch.headCount)
          : 128
    const valDim = arch.valueLength && arch.valueLength > 0 ? arch.valueLength : keyDim
    const bytes = Math.ceil(
      arch.blockCount * arch.headCountKv * (keyDim + valDim) * safeCtx * bytesPerElem
    )
    return { bytes, exact: true }
  }

  // Fallback estimate using parameter scale for modern GQA models (at f16)
  const paramsB = arch.parameterCountB
  let f16BytesPerTok: number
  if (paramsB !== undefined && paramsB > 0) {
    if (paramsB <= 4) f16BytesPerTok = 64 * KIB
    else if (paramsB <= 14) f16BytesPerTok = 128 * KIB
    else if (paramsB <= 40) f16BytesPerTok = 192 * KIB
    else f16BytesPerTok = 256 * KIB
  } else {
    f16BytesPerTok = 128 * KIB
  }

  const bytes = Math.ceil(f16BytesPerTok * (bytesPerElem / 2.0) * safeCtx)
  return { bytes, exact: false }
}

function estimateOverheadBytes(weightsBytes: number): number {
  const raw = 0.5 * GIB + weightsBytes * 0.04
  return Math.round(Math.min(2.0 * GIB, Math.max(0.5 * GIB, raw)))
}

export function evaluateFit(input: FitInput, hw: HardwareProfile): FitAssessment {
  const quant = input.quant !== undefined ? input.quant : detectQuant(input.name)
  const quantInfo = quant ? getQuantInfo(quant) : null
  const arch: ModelArchHint = { ...(input.arch ?? {}) }
  if (arch.parameterCountB === undefined) {
    const inferredB = parseParameterCountB(input.name)
    if (inferredB !== undefined) arch.parameterCountB = inferredB
  }

  const kv = estimateKvCacheBytes(arch, input.ctxSize, input.kvQuant)
  const overheadBytes = estimateOverheadBytes(input.weightsBytes)
  const totalRequiredBytes = input.weightsBytes + kv.bytes + overheadBytes

  const isCpuOnly = hw.gpuBudgetBytes <= 0
  const primaryBudget = isCpuOnly ? hw.totalBudgetBytes : hw.gpuBudgetBytes
  const utilization = primaryBudget > 0 ? totalRequiredBytes / primaryBudget : Infinity

  const recommendedFlags: string[] = []
  const notes: string[] = []
  let verdict: FitVerdict
  let offloadMode: "gpu" | "hybrid" | "cpu" = isCpuOnly ? "cpu" : "gpu"

  if (primaryBudget > 0 && totalRequiredBytes <= primaryBudget * 0.85) {
    verdict = "fits"
    if (isCpuOnly) {
      notes.push("CPU-only execution")
    }
  } else if (primaryBudget > 0 && totalRequiredBytes <= primaryBudget * 0.96) {
    verdict = "fits"
    if (input.kvQuant === "f16") {
      recommendedFlags.push("--flash-attn", "--kv-quant", "q8_0")
      notes.push("Near memory limit; consider --flash-attn and --kv-quant q8_0")
    } else {
      recommendedFlags.push("--flash-attn")
      notes.push("Near memory limit; enable --flash-attn")
    }
  } else {
    // Exceeds 96% of primary budget: test KV quantization, hybrid offload, or shorter context
    const kvQ8 = input.kvQuant === "f16" ? estimateKvCacheBytes(arch, input.ctxSize, "q8_0").bytes : null
    const kvQ4 = input.kvQuant !== "q4_0" ? estimateKvCacheBytes(arch, input.ctxSize, "q4_0").bytes : null

    if (kvQ8 !== null && primaryBudget > 0 && input.weightsBytes + kvQ8 + overheadBytes <= primaryBudget * 0.95) {
      verdict = "tight"
      recommendedFlags.push("--flash-attn", "--kv-quant", "q8_0")
      notes.push("Fits with --kv-quant q8_0")
    } else if (kvQ4 !== null && primaryBudget > 0 && input.weightsBytes + kvQ4 + overheadBytes <= primaryBudget * 0.95) {
      verdict = "tight"
      recommendedFlags.push("--flash-attn", "--kv-quant", "q4_0")
      notes.push("Fits with --kv-quant q4_0")
    } else if (!isCpuOnly && totalRequiredBytes <= hw.totalBudgetBytes) {
      verdict = "tight"
      offloadMode = "hybrid"
      if (arch.expertCount && arch.expertCount > 1 && arch.blockCount && arch.blockCount > 0) {
        const excessBytes = Math.max(0, totalRequiredBytes - Math.floor(hw.gpuBudgetBytes * 0.92))
        const bytesPerLayer = input.weightsBytes / arch.blockCount
        const cpuMoeLayers = Math.min(
          arch.blockCount,
          Math.max(1, Math.ceil(excessBytes / Math.max(1, bytesPerLayer)))
        )
        recommendedFlags.push("--n-cpu-moe", String(cpuMoeLayers))
        notes.push(`Hybrid CPU MoE offload (--n-cpu-moe ${cpuMoeLayers})`)
      } else {
        notes.push("Requires hybrid CPU offload")
      }
    } else if (
      primaryBudget > 0 &&
      input.ctxSize > 4096 &&
      kv.bytes > 0 &&
      input.weightsBytes + overheadBytes < primaryBudget * 0.95
    ) {
      const availableForKv = primaryBudget * 0.95 - input.weightsBytes - overheadBytes
      const bytesPerTok = kv.bytes / input.ctxSize
      const rawMaxCtx = Math.floor(availableForKv / Math.max(1, bytesPerTok))
      const roundedCtx = Math.floor(rawMaxCtx / 4096) * 4096
      if (roundedCtx >= 4096) {
        verdict = "tight"
        recommendedFlags.push("--ctx-size", String(roundedCtx))
        notes.push(`Fits with shorter context (--ctx-size ${roundedCtx})`)
      } else {
        verdict = "oom"
        notes.push("Exceeds available memory")
      }
    } else {
      verdict = "oom"
      notes.push("Exceeds available memory")
    }
  }

  if (
    input.task === "coding" &&
    quantInfo &&
    (quantInfo.codingQuality === "degraded" || quantInfo.codingQuality === "lossy")
  ) {
    notes.push("Low bpw (<4); degraded coding accuracy")
  }

  return {
    name: input.name,
    quant,
    codingQuality: quantInfo?.codingQuality ?? null,
    qualityRank: quantInfo?.qualityRank ?? 50,
    weightsBytes: input.weightsBytes,
    kvCacheBytes: kv.bytes,
    kvExact: kv.exact,
    overheadBytes,
    totalRequiredBytes,
    budgetBytes: primaryBudget,
    utilization,
    verdict,
    offloadMode,
    recommendedFlags,
    notes,
  }
}

function qualityTier(assessment: FitAssessment, task: FitTask): number {
  const qInfo = assessment.quant ? getQuantInfo(assessment.quant) : null
  const bpw = qInfo?.bpw ?? 4.85
  const cq = assessment.codingQuality

  if (task === "coding") {
    if (cq === "high" && bpw <= 9) return 4
    if (cq === "good") return 3
    if (cq === "high" && bpw > 9) return 2 // FP16/BF16/F32: huge memory bandwidth cost vs Q8/Q6
    if (cq === "degraded") return 1
    if (cq === "lossy") return 0
    return 2
  }

  // chat
  if (cq === "high" && bpw <= 9) return 4
  if (cq === "good") return 3
  if (cq === "high" && bpw > 9) return 2
  if (cq === "degraded") return 1
  if (cq === "lossy") return 0
  return 2
}

const VERDICT_ORDER: Record<FitVerdict, number> = {
  optimal: 0,
  fits: 1,
  tight: 2,
  oom: 3,
}

export function rankVariantsForHardware(
  variants: FitVariantInput[],
  hw: HardwareProfile,
  opts: RankVariantsOptions
): FitAssessment[] {
  const assessments = variants.map((v) =>
    evaluateFit(
      {
        name: v.name,
        weightsBytes: v.weightsBytes,
        quant: v.quant,
        arch: opts.arch,
        ctxSize: opts.ctxSize,
        kvQuant: opts.kvQuant,
        task: opts.task,
      },
      hw
    )
  )

  const fitting = assessments.filter((a) => a.verdict === "fits")
  if (fitting.length > 0) {
    // Score candidates to promote the single best variant to "optimal".
    // For coding, strongly prefer high/good coding quality over degraded/lossy (<4 bpw),
    // and prefer comfortable headroom (<= 85%) over near-limit fits.
    const sortedCandidates = [...fitting].sort((a, b) => {
      const aGood = a.codingQuality === "high" || a.codingQuality === "good" ? 1 : 0
      const bGood = b.codingQuality === "high" || b.codingQuality === "good" ? 1 : 0
      if (opts.task === "coding" && aGood !== bGood) {
        return bGood - aGood
      }

      const aComfortable = a.utilization <= 0.85 ? 1 : 0
      const bComfortable = b.utilization <= 0.85 ? 1 : 0
      if (aComfortable !== bComfortable) {
        return bComfortable - aComfortable
      }

      const tierDiff = qualityTier(b, opts.task) - qualityTier(a, opts.task)
      if (tierDiff !== 0) return tierDiff

      if (b.qualityRank !== a.qualityRank) {
        return b.qualityRank - a.qualityRank
      }

      return a.totalRequiredBytes - b.totalRequiredBytes
    })

    const winner = sortedCandidates[0]
    if (winner) {
      winner.verdict = "optimal"
    }
  }

  assessments.sort((a, b) => {
    const vDiff = VERDICT_ORDER[a.verdict] - VERDICT_ORDER[b.verdict]
    if (vDiff !== 0) return vDiff
    if (a.verdict === "oom") {
      return a.totalRequiredBytes - b.totalRequiredBytes
    }
    const tierDiff = qualityTier(b, opts.task) - qualityTier(a, opts.task)
    if (tierDiff !== 0) return tierDiff
    if (b.qualityRank !== a.qualityRank) {
      return b.qualityRank - a.qualityRank
    }
    return a.totalRequiredBytes - b.totalRequiredBytes
  })

  return assessments
}

export function formatFitBadge(verdict: FitVerdict): string {
  switch (verdict) {
    case "optimal":
      return "★ Optimal"
    case "fits":
      return "✓ Fits"
    case "tight":
      return "~ Tight"
    case "oom":
      return "✗ OOM"
  }
}

function asPositiveNumber(val: unknown): number | undefined {
  return typeof val === "number" && Number.isFinite(val) && val > 0 ? val : undefined
}

export async function fetchHfArchHint(
  repo: string,
  token?: string,
  fetchFn: typeof fetch = globalThis.fetch
): Promise<ModelArchHint | null> {
  try {
    const url = `https://huggingface.co/${repo}/raw/main/config.json`
    const headers: Record<string, string> = {}
    if (token) headers.Authorization = `Bearer ${token}`

    const res = await fetchFn(url, {
      headers,
      signal: AbortSignal.timeout(4000),
    })
    if (!res.ok) return null

    const raw = (await res.json()) as Record<string, unknown>
    if (!raw || typeof raw !== "object") return null

    // Multimodal models (Qwen-VL, Gemma-3, etc.) often nest LLM config under text_config
    const cfg =
      raw.text_config && typeof raw.text_config === "object"
        ? (raw.text_config as Record<string, unknown>)
        : raw

    const hint: ModelArchHint = {}
    const blockCount = asPositiveNumber(cfg.num_hidden_layers)
    const headCount = asPositiveNumber(cfg.num_attention_heads)
    const headCountKv = asPositiveNumber(cfg.num_key_value_heads) ?? headCount
    const headDim = asPositiveNumber(cfg.head_dim)
    const embeddingLength = asPositiveNumber(cfg.hidden_size)
    const contextLength = asPositiveNumber(cfg.max_position_embeddings)
    const expertCount =
      asPositiveNumber(cfg.num_experts) ??
      asPositiveNumber(cfg.n_routed_experts) ??
      asPositiveNumber(cfg.num_local_experts)
    const expertUsedCount = asPositiveNumber(cfg.num_experts_per_tok)

    if (blockCount !== undefined) hint.blockCount = blockCount
    if (headCount !== undefined) hint.headCount = headCount
    if (headCountKv !== undefined) hint.headCountKv = headCountKv
    if (headDim !== undefined) {
      hint.keyLength = headDim
      hint.valueLength = headDim
    }
    if (embeddingLength !== undefined) hint.embeddingLength = embeddingLength
    if (contextLength !== undefined) hint.contextLength = contextLength
    if (expertCount !== undefined) hint.expertCount = expertCount
    if (expertUsedCount !== undefined) hint.expertUsedCount = expertUsedCount

    const paramB = parseParameterCountB(repo)
    if (paramB !== undefined) hint.parameterCountB = paramB

    return Object.keys(hint).length > 0 ? hint : null
  } catch {
    return null
  }
}
