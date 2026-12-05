import { describe, test, expect, beforeAll, afterAll } from "bun:test"
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { scanLmStudio } from "../../src/scanners/lm-studio.js"
import { scanGgufFiles } from "../../src/scanners/gguf-file.js"

describe("scanLmStudio", () => {
  let dir: string

  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), "homestead-lmstudio-"))
    mkdirSync(join(dir, "lmstudio-community", "gemma-GGUF"), { recursive: true })
    writeFileSync(join(dir, "lmstudio-community", "gemma-GGUF", "gemma-4-12B-it-QAT-Q4_0.gguf"), Buffer.alloc(64))
    writeFileSync(join(dir, "lmstudio-community", "gemma-GGUF", "mmproj-gemma.gguf"), Buffer.alloc(8))
    writeFileSync(join(dir, "lmstudio-community", "gemma-GGUF", "README.md"), "not a model")
  })

  afterAll(() => {
    rmSync(dir, { recursive: true, force: true })
  })

  test("emits one row per gguf file in the same shape as existing lm-studio rows", async () => {
    const models = await scanLmStudio(dir)
    expect(models.map((m) => m.id).sort()).toEqual(["lm-studio-file-gemma-4-12b-it-qat-q4_0", "lm-studio-file-mmproj-gemma"])

    const main = models.find((m) => m.name === "gemma-4-12B-it-QAT-Q4_0")!
    expect(main.source).toBe("lm-studio")
    expect(main.format).toBe("gguf")
    expect(main.engine).toBe("llama.cpp")
    expect(main.sizeBytes).toBe(64)
    expect(main.path).toBe(join(dir, "lmstudio-community", "gemma-GGUF", "gemma-4-12B-it-QAT-Q4_0.gguf"))
    expect(main.quantization).toBe("Q4_0")
    expect(main.metadata.tags).toEqual(["weights"])
  })

  test("returns nothing for a missing directory", async () => {
    expect(await scanLmStudio(join(dir, "nope"))).toEqual([])
  })
})

describe("gguf-file scanner after LM Studio split", () => {
  test("does not report anything under ~/.lmstudio/models", async () => {
    const models = await scanGgufFiles()
    const lmPaths = models.filter((m) => m.path.includes("/.lmstudio/models/"))
    expect(lmPaths).toEqual([])
  })
})
