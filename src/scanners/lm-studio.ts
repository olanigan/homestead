import { statSync } from "node:fs"
import { homedir } from "node:os"
import { join } from "node:path"
import type { ModelRecord } from "../types.js"
import { findGgufFiles } from "./gguf-file.js"
import { detectQuant } from "../core/quant.js"

/** LM Studio's model store: <publisher>/<repo>/<file>.gguf */
export const LMSTUDIO_MODELS_DIR = join(homedir(), ".lmstudio", "models")

export async function scanLmStudio(dir: string = LMSTUDIO_MODELS_DIR): Promise<ModelRecord[]> {
  const models: ModelRecord[] = []
  const now = new Date().toISOString()

  for (const filepath of findGgufFiles(dir)) {
    let size: number
    try {
      size = statSync(filepath).size
    } catch {
      continue
    }
    const name = (filepath.split("/").pop() || "unknown").replace(/\.gguf$/i, "")
    const slug = name.replace(/[^a-zA-Z0-9_-]/g, "-").toLowerCase()

    models.push({
      id: `lm-studio-file-${slug}`,
      name,
      source: "lm-studio",
      sourceId: filepath,
      path: filepath,
      sizeBytes: size,
      format: "gguf",
      quantization: detectQuant(filepath),
      engine: "llama.cpp",
      status: "discovered",
      metadata: {
        filepath,
        searchSource: "lm-studio",
        engineName: "LM Studio",
        tags: ["weights"],
      },
      discoveredAt: now,
      updatedAt: now,
    })
  }
  return models
}
