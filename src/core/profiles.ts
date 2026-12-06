import type { ModelRecord, ServeOptions, ServeProfileName } from "../types.js"
import { detectHardware, type HardwareProfile } from "./hardware.js"
import {
  archHintFromGguf,
  evaluateFit,
  parseParameterCountB,
  type KvQuant,
  type ModelArchHint,
} from "./fit.js"
import type { GgufMetadata } from "./gguf.js"

export type { ServeProfileName }

export const VALID_SERVE_PROFILES: readonly ServeProfileName[] = ["default", "coding", "fast"]

const DEFAULT_CTX_FALLBACK = 4096
const DEFAULT_CTX_CAP = 32768
const CODING_CTX_CAP = 65536
const FAST_CTX_CAP = 16384

const CODING_CANDIDATES_KNOWN_NATIVE = [65536, 49152, 32768, 16384, 8192, 4096]
const CODING_CANDIDATES_UNKNOWN_NATIVE = [65536, 32768, 16384, 8192, 4096]

export function isServeProfileName(value: string): value is ServeProfileName {
  return value === "default" || value === "coding" || value === "fast"
}

function asPositiveNumber(val: unknown): number | undefined {
  return typeof val === "number" && Number.isFinite(val) && val > 0 ? val : undefined
}

function defaultModelCtxSize(model: ModelRecord): number {
  const metaCtx = asPositiveNumber(model.metadata?.context_length)
  if (metaCtx !== undefined) {
    return Math.min(metaCtx, DEFAULT_CTX_CAP)
  }
  return DEFAULT_CTX_FALLBACK
}

export function archHintFromModel(model: ModelRecord): ModelArchHint {
  const meta = (model.metadata ?? {}) as Record<string, unknown>
  const ggufMeta: GgufMetadata = {
    context_length: asPositiveNumber(meta.context_length),
    block_count: asPositiveNumber(meta.block_count),
    head_count: asPositiveNumber(meta.head_count),
    head_count_kv: asPositiveNumber(meta.head_count_kv),
    key_length: asPositiveNumber(meta.key_length),
    value_length: asPositiveNumber(meta.value_length),
    embedding_length: asPositiveNumber(meta.embedding_length),
    expert_count: asPositiveNumber(meta.expert_count),
    expert_used_count: asPositiveNumber(meta.expert_used_count),
    name: typeof meta.name === "string" ? meta.name : undefined,
  }
  const hint = archHintFromGguf(ggufMeta, model.name)
  if (hint.parameterCountB === undefined) {
    const fromId = parseParameterCountB(model.id)
    if (fromId !== undefined) {
      hint.parameterCountB = fromId
    } else if (typeof meta.parameter_count === "string") {
      const fromMeta = parseParameterCountB(meta.parameter_count)
      if (fromMeta !== undefined) hint.parameterCountB = fromMeta
    }
  }
  return hint
}

function toKvQuant(cacheType?: string): KvQuant {
  const normalized = cacheType?.toLowerCase()
  if (normalized === "f16" || normalized === "q8_0" || normalized === "q4_0") {
    return normalized
  }
  return "q8_0"
}

function pickCodingCtxSize(
  model: ModelRecord,
  kvQuant: KvQuant,
  hw: HardwareProfile,
): number {
  const arch = archHintFromModel(model)
  const rawNative = asPositiveNumber(model.metadata?.context_length)
  const nativeCap = rawNative !== undefined ? Math.min(rawNative, CODING_CTX_CAP) : null

  const candidates =
    nativeCap !== null
      ? CODING_CANDIDATES_KNOWN_NATIVE.filter((c) => c <= nativeCap)
      : CODING_CANDIDATES_UNKNOWN_NATIVE

  const budget = hw.gpuBudgetBytes > 0 ? hw.gpuBudgetBytes : hw.totalBudgetBytes
  const maxAllowed = budget * 0.95

  if (budget > 0) {
    for (const candidate of candidates) {
      const fit = evaluateFit(
        {
          name: model.name,
          weightsBytes: model.sizeBytes,
          quant: model.quantization,
          arch,
          ctxSize: candidate,
          kvQuant,
          task: "coding",
        },
        hw,
      )
      if (fit.totalRequiredBytes <= maxAllowed) {
        return candidate
      }
    }
  }

  return nativeCap !== null ? Math.min(DEFAULT_CTX_FALLBACK, nativeCap) : DEFAULT_CTX_FALLBACK
}

export function resolveServeOptions(
  model: ModelRecord,
  explicitOpts?: ServeOptions,
  hw?: HardwareProfile,
): ServeOptions {
  const opts: ServeOptions = explicitOpts ? { ...explicitOpts } : {}
  const profile = opts.profile ?? "default"

  if (profile === "default") {
    return opts
  }

  if (profile === "coding") {
    const cacheTypeK = opts.cacheTypeK ?? "q8_0"
    const cacheTypeV = opts.cacheTypeV ?? "q8_0"
    const ctxSize =
      opts.ctxSize !== undefined && opts.ctxSize > 0
        ? opts.ctxSize
        : pickCodingCtxSize(model, toKvQuant(opts.cacheTypeK ?? opts.cacheTypeV ?? cacheTypeK), hw ?? detectHardware())

    return {
      ...opts,
      profile: "coding",
      flashAttn: opts.flashAttn ?? true,
      cacheTypeK,
      cacheTypeV,
      parallel: opts.parallel ?? 1,
      gpuLayers: opts.gpuLayers ?? "all",
      ctxSize,
    }
  }

  // "fast" profile: lean KV cache for maximum tok/s
  const ctxSize =
    opts.ctxSize !== undefined && opts.ctxSize > 0
      ? opts.ctxSize
      : Math.min(defaultModelCtxSize(model), FAST_CTX_CAP)

  return {
    ...opts,
    profile: "fast",
    flashAttn: opts.flashAttn ?? true,
    cacheTypeK: opts.cacheTypeK ?? "q8_0",
    cacheTypeV: opts.cacheTypeV ?? "q8_0",
    parallel: opts.parallel ?? 1,
    gpuLayers: opts.gpuLayers ?? "all",
    ctxSize,
  }
}

export function formatProfileSummary(resolvedOpts: ServeOptions, effectiveCtxSize: number): string {
  const parts: string[] = [
    `profile=${resolvedOpts.profile ?? "default"}`,
    `ctx=${effectiveCtxSize}`,
  ]
  if (resolvedOpts.flashAttn !== undefined) {
    parts.push(`fa=${resolvedOpts.flashAttn ? "on" : "off"}`)
  }
  if (resolvedOpts.cacheTypeK || resolvedOpts.cacheTypeV) {
    const k = resolvedOpts.cacheTypeK ?? "f16"
    const v = resolvedOpts.cacheTypeV ?? "f16"
    parts.push(k === v ? `kv=${k}` : `kv=${k}/${v}`)
  }
  if (resolvedOpts.parallel !== undefined) {
    parts.push(`parallel=${resolvedOpts.parallel}`)
  }
  if (typeof resolvedOpts.nCpuMoe === "number" && resolvedOpts.nCpuMoe > 0) {
    parts.push(`n-cpu-moe=${resolvedOpts.nCpuMoe}`)
  }
  return parts.join(" ")
}
