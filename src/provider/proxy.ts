import { randomUUID } from "node:crypto"
import { globalEmitter } from "../observability/emitter.js"
import type { RequestPayload, ResponsePayload } from "../observability/types.js"

export interface ProxyToEngineOptions {
  endpoint: string
  path: string
  body: unknown
  modelId: string
  modelName: string
  engineKind: string
  clientHeader?: string
  headers?: Record<string, string>
  sessionId?: string
}

export function resolveProxyUrl(endpoint: string, path: string): string {
  const cleanEndpoint = endpoint.replace(/\/+$/, "")
  const cleanPath = path.startsWith("/") ? path : `/${path}`

  if (cleanEndpoint.endsWith("/v1") && cleanPath.startsWith("/v1/")) {
    return `${cleanEndpoint}${cleanPath.slice(3)}`
  }
  if (cleanEndpoint.endsWith("/v1") && cleanPath === "/v1") {
    return cleanEndpoint
  }
  return `${cleanEndpoint}${cleanPath}`
}

// OpenAI-compatible engines echo token counts back in a top-level `usage`
// object for non-streaming responses and in the final SSE chunk for streaming.
interface UsageLike {
  prompt_tokens?: number
  completion_tokens?: number
  total_tokens?: number
}

export interface EngineTimings {
  prompt_per_second?: number
  predicted_per_second?: number
  prompt_ms?: number
  predicted_ms?: number
  predicted_n?: number
  prompt_n?: number
  draft_n?: number
  draft_n_accepted?: number
}

/**
 * Returns true if the given SSE chunk/line (or raw JSON payload) contains at least one
 * non-empty `choices[].delta.content` or `choices[].delta.reasoning_content` string.
 * Empty/role-only deltas such as `{ role: "assistant" }` or `{}` return false.
 */
export function hasTokenDelta(chunkText: string): boolean {
  if (!chunkText) return false
  const lines = chunkText.split("\n")
  for (const rawLine of lines) {
    const trimmed = rawLine.trim()
    if (!trimmed) continue
    let payload: string
    if (trimmed.startsWith("data:")) {
      payload = trimmed.slice(5).trim()
    } else if (trimmed.startsWith("{")) {
      payload = trimmed
    } else {
      continue
    }
    if (!payload || payload === "[DONE]") continue
    try {
      const parsed = JSON.parse(payload) as {
        choices?: Array<{ delta?: { content?: unknown; reasoning_content?: unknown } }>
      }
      if (!Array.isArray(parsed.choices)) continue
      for (const choice of parsed.choices) {
        const delta = choice?.delta
        if (!delta) continue
        if (typeof delta.content === "string" && delta.content.length > 0) return true
        if (typeof delta.reasoning_content === "string" && delta.reasoning_content.length > 0) return true
      }
    } catch {
      // Ignore malformed/partial JSON lines
    }
  }
  return false
}

/**
 * Extracts a llama-server `timings` object from either a parsed response JSON object
 * or an accumulated SSE stream tail string.
 */
export function extractTimings(dataOrTail: unknown): EngineTimings | undefined {
  if (typeof dataOrTail === "object" && dataOrTail !== null) {
    if ("timings" in dataOrTail) {
      const timings = (dataOrTail as { timings?: unknown }).timings
      if (timings && typeof timings === "object") {
        return timings as EngineTimings
      }
    }
    return undefined
  }
  if (typeof dataOrTail !== "string") return undefined

  const idx = dataOrTail.lastIndexOf('"timings"')
  if (idx === -1) return undefined
  const open = dataOrTail.indexOf("{", idx)
  if (open === -1) return undefined

  let depth = 0
  let close = -1
  for (let i = open; i < dataOrTail.length; i++) {
    const ch = dataOrTail[i]
    if (ch === "{") depth++
    else if (ch === "}") {
      depth--
      if (depth === 0) {
        close = i
        break
      }
    }
  }
  if (close === -1) return undefined

  try {
    const parsed = JSON.parse(dataOrTail.slice(open, close + 1)) as unknown
    if (parsed && typeof parsed === "object") {
      return parsed as EngineTimings
    }
  } catch {
    return undefined
  }
  return undefined
}

function extractUsage(data: unknown): UsageLike | undefined {
  if (typeof data === "object" && data !== null && "usage" in data) {
    const usage = (data as { usage?: UsageLike }).usage
    if (usage && typeof usage === "object") return usage
  }
  return undefined
}

function extractStreamUsage(accumulated: string): UsageLike | undefined {
  const idx = accumulated.lastIndexOf('"usage"')
  if (idx === -1) return undefined
  const open = accumulated.indexOf("{", idx)
  if (open === -1) return undefined
  const close = accumulated.indexOf("}", open)
  if (close === -1) return undefined
  try {
    return JSON.parse(accumulated.slice(open, close + 1)) as UsageLike
  } catch {
    return undefined
  }
}

export async function proxyToEngine(
  optsOrEndpoint: ProxyToEngineOptions | string,
  pathArg?: string,
  bodyArg?: unknown,
  customHeadersArg?: Record<string, string>,
  ctxArg?: { sessionId?: string; modelId?: string; modelName?: string; engineKind?: string; clientHeader?: string }
): Promise<Response> {
  let opts: ProxyToEngineOptions
  if (typeof optsOrEndpoint === "string") {
    opts = {
      endpoint: optsOrEndpoint,
      path: pathArg ?? "/chat/completions",
      body: bodyArg,
      headers: customHeadersArg,
      modelId: ctxArg?.modelId ?? "unknown",
      modelName: ctxArg?.modelName ?? "unknown",
      engineKind: ctxArg?.engineKind ?? "homestead",
      clientHeader: ctxArg?.clientHeader,
      sessionId: ctxArg?.sessionId,
    }
  } else {
    opts = optsOrEndpoint
  }

  const { endpoint, path, body, modelId, modelName, engineKind, clientHeader, headers: customHeaders, sessionId: customSessionId } = opts
  const url = resolveProxyUrl(endpoint, path)
  const isStream = typeof body === "object" && body !== null && (body as Record<string, unknown>).stream === true
  const requestId = randomUUID()
  const startedAt = Date.now()

  let sessionId = customSessionId
  if (!sessionId) {
    const activeSession = globalEmitter.getDb().getActiveSessionByModel(modelId)
    sessionId = activeSession?.session_id ?? `${engineKind}-${modelId}-${Date.now()}`
  }

  let inputTokens: number | undefined
  if (typeof body === "object" && body !== null) {
    const b = body as Record<string, unknown>
    if (typeof b.prompt === "string") {
      inputTokens = Math.ceil(b.prompt.length / 4)
    } else if (Array.isArray(b.messages)) {
      const charCount = (b.messages as Array<{ content?: string }>).reduce(
        (acc: number, m) => acc + (typeof m.content === "string" ? m.content.length : 0),
        0
      )
      inputTokens = Math.ceil(charCount / 4)
    }
  }

  const requestPayload: RequestPayload = {
    request_id: requestId,
    method: "POST",
    path,
    model: modelName,
    client: clientHeader ?? "unknown",
    input_tokens: inputTokens,
    max_tokens: typeof body === "object" && body !== null ? (body as Record<string, unknown>).max_tokens as number : undefined,
    temperature: typeof body === "object" && body !== null ? (body as Record<string, unknown>).temperature as number : undefined,
  }
  globalEmitter.request(sessionId, modelId, modelName, engineKind, requestPayload)

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(customHeaders ?? {}),
  }
  if (clientHeader) headers["X-Homestead-Client"] = clientHeader

  try {
    const response = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
    })

    const emitResponse = (payload: ResponsePayload): void => {
      globalEmitter.response(sessionId, modelId, modelName, engineKind, {
        ...payload,
        client: clientHeader ?? "unknown",
      })
    }

    if (!response.ok) {
      const text = await response.text()
      emitResponse({ request_id: requestId, latency_ms: Date.now() - startedAt, status: response.status })
      globalEmitter.error(sessionId, modelId, modelName, engineKind, {
        request_id: requestId,
        message: text.slice(0, 500),
        code: `engine_http_${response.status}`,
      })
      return new Response(text, { status: response.status, headers: { "Content-Type": "application/json" } })
    }

    if (isStream) {
      const reader = response.body!.getReader()
      const decoder = new TextDecoder()
      let tail = ""
      let sseBuffer = ""
      let firstTokenTs: number | undefined
      let firstChunkTs: number | undefined
      const stream = new ReadableStream<Uint8Array>({
        async pull(controller) {
          const { done, value } = await reader.read()
          if (done) {
            controller.close()
            const flushed = decoder.decode()
            if (flushed) {
              tail += flushed
              if (tail.length > 16_384) tail = tail.slice(-16_384)
              sseBuffer += flushed
            }
            if (!firstTokenTs && sseBuffer.length > 0 && hasTokenDelta(sseBuffer)) {
              firstTokenTs = Date.now()
            }

            const now = Date.now()
            const totalMs = now - startedAt
            const effectiveFirstTokenTs = firstTokenTs ?? firstChunkTs
            const usage = extractStreamUsage(tail)
            const timings = extractTimings(tail)

            const ttftMs =
              effectiveFirstTokenTs !== undefined
                ? effectiveFirstTokenTs - startedAt
                : typeof timings?.prompt_ms === "number" && timings.prompt_ms >= 0
                  ? Number(timings.prompt_ms.toFixed(2))
                  : undefined
            const genMs = effectiveFirstTokenTs !== undefined ? Math.max(1, now - effectiveFirstTokenTs) : Math.max(1, totalMs)

            const inTokens = usage?.prompt_tokens ?? timings?.prompt_n ?? inputTokens
            const outTokens = usage?.completion_tokens ?? timings?.predicted_n
            const totalTokens =
              usage?.total_tokens ?? (inTokens !== undefined && outTokens !== undefined ? inTokens + outTokens : undefined)

            const wallPromptTps =
              inTokens && ttftMs !== undefined
                ? Number(((inTokens / Math.max(1, ttftMs)) * 1000).toFixed(2))
                : undefined
            const wallCompletionTps =
              outTokens && genMs > 0
                ? Number(((outTokens / genMs) * 1000).toFixed(2))
                : undefined

            const promptTps =
              typeof timings?.prompt_per_second === "number" && timings.prompt_per_second > 0
                ? Number(timings.prompt_per_second.toFixed(2))
                : wallPromptTps
            const completionTps =
              typeof timings?.predicted_per_second === "number" && timings.predicted_per_second > 0
                ? Number(timings.predicted_per_second.toFixed(2))
                : wallCompletionTps

            emitResponse({
              request_id: requestId,
              latency_ms: totalMs,
              status: 200,
              input_tokens: inTokens,
              output_tokens: outTokens,
              total_tokens: totalTokens,
              ttft_ms: ttftMs,
              prompt_tps: promptTps,
              completion_tps: completionTps,
              draft_tokens: timings?.draft_n,
              draft_accepted_tokens: timings?.draft_n_accepted,
            })
            return
          }
          const chunkText = decoder.decode(value, { stream: true })
          if (!firstChunkTs && chunkText.length > 0) {
            firstChunkTs = Date.now()
          }
          tail += chunkText
          if (tail.length > 16_384) tail = tail.slice(-16_384)
          if (!firstTokenTs) {
            sseBuffer += chunkText
            const lines = sseBuffer.split("\n")
            sseBuffer = lines.pop() ?? ""
            for (const line of lines) {
              if (hasTokenDelta(line)) {
                firstTokenTs = Date.now()
                sseBuffer = ""
                break
              }
            }
          }
          controller.enqueue(value)
        },
        cancel() {
          emitResponse({ request_id: requestId, latency_ms: Date.now() - startedAt, status: 499 })
        },
      })
      return new Response(stream, {
        headers: {
          "Content-Type": "text/event-stream",
          "Cache-Control": "no-cache",
          Connection: "keep-alive",
        },
      })
    }

    const data = (await response.json()) as Record<string, unknown>
    const usage = extractUsage(data)
    const timings = extractTimings(data)
    const totalMs = Date.now() - startedAt
    const inTokens = usage?.prompt_tokens ?? timings?.prompt_n ?? inputTokens
    const outTokens = usage?.completion_tokens ?? timings?.predicted_n
    const totalTokens =
      usage?.total_tokens ?? (inTokens !== undefined && outTokens !== undefined ? inTokens + outTokens : undefined)
    const ttftMs =
      typeof timings?.prompt_ms === "number" && timings.prompt_ms >= 0
        ? Number(timings.prompt_ms.toFixed(2))
        : undefined
    const promptTps =
      typeof timings?.prompt_per_second === "number" && timings.prompt_per_second > 0
        ? Number(timings.prompt_per_second.toFixed(2))
        : undefined
    const completionTps =
      typeof timings?.predicted_per_second === "number" && timings.predicted_per_second > 0
        ? Number(timings.predicted_per_second.toFixed(2))
        : outTokens
          ? Number(((outTokens / Math.max(1, totalMs)) * 1000).toFixed(2))
          : undefined

    emitResponse({
      request_id: requestId,
      latency_ms: totalMs,
      status: 200,
      input_tokens: inTokens,
      output_tokens: outTokens,
      total_tokens: totalTokens,
      ttft_ms: ttftMs,
      prompt_tps: promptTps,
      completion_tps: completionTps,
      draft_tokens: timings?.draft_n,
      draft_accepted_tokens: timings?.draft_n_accepted,
    })
    return new Response(JSON.stringify(data), {
      headers: { "Content-Type": "application/json" },
    })
  } catch (err) {
    globalEmitter.error(sessionId, modelId, modelName, engineKind, {
      request_id: requestId,
      message: `Failed to proxy request to ${url}: ${err instanceof Error ? err.message : String(err)}`,
      code: "engine_unreachable",
    })
    return new Response(
      JSON.stringify({
        error: {
          message: `Failed to proxy request to ${url}: ${err instanceof Error ? err.message : String(err)}`,
          type: "proxy_error",
          code: "engine_unreachable",
        },
      }),
      { status: 502, headers: { "Content-Type": "application/json" } }
    )
  }
}
