import type { ExtensionAPI } from "@earendil-works/pi-coding-agent"

const BASE_URL = "http://localhost:3030/v1"
export const DEFAULT_CONTEXT_WINDOW = 8192
export const DEFAULT_MAX_TOKENS = 16384

export interface HomesteadModel {
  id: string
  object: string
  created: number
  owned_by: string
  homestead_metadata: {
    source: string
    format: string
    quantization: string | null
    size_bytes: number
    engine: string | null
    status: string
    context_length: number | null
    parameter_count: string | null
    architecture: string | null
    file_type: number | null
  }
}

const REASONING_PATTERNS = [
  /(?:^|[^a-z0-9])qwen[34](?:[^0-9]|$)/i,
  /(?:^|[^a-z0-9])qwq(?:[^a-z0-9]|$)/i,
  /(?:^|[^a-z0-9])deepseek[-_]?r1(?:[^a-z0-9]|$)/i,
  /(?:^|[^a-z0-9])r1(?:[^a-z0-9]|$)/i,
  /(?:^|[^a-z0-9])(thinking|reasoner|reasoning)(?:[^a-z0-9]|$)/i,
  /(?:^|[^a-z0-9])o[13](?:[^a-z0-9]|$)/i,
  /(?:^|[^a-z0-9])gpt[-_]?oss(?:[^a-z0-9]|$)/i,
]

export function isReasoningModel(model: HomesteadModel): boolean {
  const fields = [model.id, model.homestead_metadata?.architecture ?? ""]
  return fields.some((field) => field.length > 0 && REASONING_PATTERNS.some((re) => re.test(field)))
}

async function fetchModels(): Promise<HomesteadModel[]> {
  try {
    const res = await fetch(`${BASE_URL}/models`, {
      signal: AbortSignal.timeout(3000),
    })
    if (!res.ok) return []
    const { data } = await res.json() as { data: HomesteadModel[] }
    return data ?? []
  } catch {
    return []
  }
}

export function toProviderModels(models: HomesteadModel[]) {
  return models.map((m) => {
    const hm = m.homestead_metadata
    const contextWindow = hm.context_length ?? DEFAULT_CONTEXT_WINDOW
    return {
      id: m.id,
      name: m.id,
      reasoning: isReasoningModel(m),
      input: ["text"] as ("text" | "image")[],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow,
      maxTokens: Math.min(DEFAULT_MAX_TOKENS, contextWindow),
    }
  })
}

export default async function (pi: ExtensionAPI) {
  const models = await fetchModels()
  if (models.length > 0) {
    pi.registerProvider("homestead", {
      name: "Homestead (local)",
      baseUrl: BASE_URL,
      api: "openai-completions",
      apiKey: "homestead",
      headers: { "X-Homestead-Client": "pi" },
      models: toProviderModels(models),
    })
  }

  pi.on("session_start", async () => {
    const refreshed = await fetchModels()
    if (refreshed.length > 0) {
      pi.registerProvider("homestead", {
        name: "Homestead (local)",
        baseUrl: BASE_URL,
        api: "openai-completions",
        apiKey: "homestead",
        headers: { "X-Homestead-Client": "pi" },
        models: toProviderModels(refreshed),
      })
    }
  })
}
