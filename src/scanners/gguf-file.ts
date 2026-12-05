import { readdirSync, existsSync, statSync } from "node:fs"
import { homedir } from "node:os"
import { join } from "node:path"
import type { ModelRecord } from "../types.js"
import { readGgufHeader, readGgufMetadata, estimateParameterCount } from "../core/gguf.js"
import { detectQuant } from "../core/quant.js"

interface SearchPath {
  path: string
  source: ModelRecord["source"]
  glob: string
}

const searchPaths: SearchPath[] = [
  { path: join(homedir(), ".unsloth"), source: "gguf-file", glob: "*.gguf" },
  { path: join(homedir(), ".ollama", "models", ".studio_links"), source: "ollama", glob: "*.gguf" },
  { path: join(homedir(), "models"), source: "gguf-file", glob: "*.gguf" },
  { path: "/usr/local/models", source: "gguf-file", glob: "*.gguf" },
]

export function findGgufFiles(dir: string, maxDepth = 3): string[] {
  if (!existsSync(dir)) return []
  try {
    const results: string[] = []
    const entries = readdirSync(dir, { withFileTypes: true })
    for (const entry of entries) {
      const fullPath = join(dir, entry.name)
      if (entry.isDirectory() && maxDepth > 0) {
        results.push(...findGgufFiles(fullPath, maxDepth - 1))
      } else if (entry.isFile() && entry.name.endsWith(".gguf")) {
        results.push(fullPath)
      }
    }
    return results
  } catch {
    return []
  }
}

export function detectQuantFromPath(filepath: string): string | null {
  return detectQuant(filepath)
}

function nameFromPath(filepath: string): string {
  const basename = filepath.split("/").pop() || "unknown"
  return basename.replace(/\.gguf$/i, "")
}

export async function scanGgufFiles(): Promise<ModelRecord[]> {
  const models: ModelRecord[] = []
  const seen = new Set<string>()
  const now = new Date().toISOString()

  for (const sp of searchPaths) {
    const files = findGgufFiles(sp.path)
    for (const filepath of files) {
      if (seen.has(filepath)) continue
      seen.add(filepath)
      let stat: { size: number }
      try {
        const s = statSync(filepath)
        stat = { size: s.size }
      } catch {
        stat = { size: 0 }
      }

      const name = nameFromPath(filepath)
      if (name.toLowerCase().startsWith("mmproj-") || name.toLowerCase().startsWith("tokenizer-")) continue

      const id = `gguf-${name.replace(/[^a-zA-Z0-9_-]/g, "-").toLowerCase()}`
      const header = readGgufHeader(filepath)
      const isVocab = header !== null && header.tensorCount === 0
      if (isVocab) continue

      const tags: string[] = ["weights"]
      const meta = readGgufMetadata(filepath)
      const parameterCount = estimateParameterCount(meta?.name ?? name)

      models.push({
        id,
        name,
        source: "gguf-file",
        sourceId: filepath,
        path: filepath,
        sizeBytes: stat.size,
        format: "gguf",
        quantization: detectQuantFromPath(filepath),
        engine: "llama.cpp",
        status: "discovered",
        metadata: {
          filepath,
          searchSource: sp.source,
          tags,
          ...(meta?.context_length != null && { context_length: meta.context_length }),
          ...(meta?.architecture != null && { architecture: meta.architecture }),
          ...(meta?.file_type != null && { file_type: meta.file_type }),
          ...(meta?.name != null && { gguf_name: meta.name }),
          ...(meta?.block_count != null && { block_count: meta.block_count }),
          ...(meta?.head_count != null && { head_count: meta.head_count }),
          ...(meta?.head_count_kv != null && { head_count_kv: meta.head_count_kv }),
          ...(meta?.key_length != null && { key_length: meta.key_length }),
          ...(meta?.value_length != null && { value_length: meta.value_length }),
          ...(meta?.embedding_length != null && { embedding_length: meta.embedding_length }),
          ...(meta?.expert_count != null && { expert_count: meta.expert_count }),
          ...(meta?.expert_used_count != null && { expert_used_count: meta.expert_used_count }),
          ...(parameterCount != null && { parameter_count: parameterCount }),
        },
        discoveredAt: now,
        updatedAt: now,
      })
    }
  }

  return models
}
