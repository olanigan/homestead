import { describe, test, expect } from "bun:test"
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { autoSelectMmproj, groupGgufVariants, type GgufFile } from "../../src/core/hf-download.js"
import { resolveHfGgufPath } from "../../src/scanners/hf-hub.js"

function gguf(path: string, size = 100): GgufFile {
  return { path, size, isMmproj: path.split("/").pop()?.startsWith("mmproj-") ?? false }
}

describe("autoSelectMmproj", () => {
  test("adds a matching mmproj for a selected base file", () => {
    const all = [
      gguf("model/model.gguf"),
      gguf("model/mmproj-model.gguf"),
    ]
    const result = autoSelectMmproj([all[0]!], all)
    expect(result).toHaveLength(2)
    expect(result[1]?.path).toBe("model/mmproj-model.gguf")
  })

  test("does not duplicate an mmproj already selected", () => {
    const all = [
      gguf("model/model.gguf"),
      gguf("model/mmproj-model.gguf"),
    ]
    const result = autoSelectMmproj([all[0]!, all[1]!], all)
    expect(result).toHaveLength(2)
  })

  test("leaves selection unchanged when no mmproj exists", () => {
    const all = [gguf("model/model.gguf")]
    const result = autoSelectMmproj([all[0]!], all)
    expect(result).toHaveLength(1)
    expect(result[0]?.path).toBe("model/model.gguf")
  })

  test("ignores existing mmproj-only selections", () => {
    const all = [
      gguf("model/model.gguf"),
      gguf("model/mmproj-model.gguf"),
    ]
    const result = autoSelectMmproj([all[1]!], all)
    expect(result).toHaveLength(1)
    expect(result[0]?.isMmproj).toBe(true)
  })

  test("pairs mmproj with a sharded variant when mmproj matches the unsharded base name", () => {
    const all = [
      gguf("UD-Q4_K_XL/model-UD-Q4_K_XL-00001-of-00002.gguf", 500),
      gguf("UD-Q4_K_XL/model-UD-Q4_K_XL-00002-of-00002.gguf", 400),
      gguf("mmproj-model-UD-Q4_K_XL.gguf", 50),
    ]
    const variants = groupGgufVariants(all)
    expect(variants).toHaveLength(1)
    const result = autoSelectMmproj(variants[0]!.files, all)
    expect(result.map((f) => f.path)).toEqual([
      "UD-Q4_K_XL/model-UD-Q4_K_XL-00001-of-00002.gguf",
      "UD-Q4_K_XL/model-UD-Q4_K_XL-00002-of-00002.gguf",
      "mmproj-model-UD-Q4_K_XL.gguf",
    ])
  })
})

describe("groupGgufVariants", () => {
  test("groups sharded GGUFs by prefix, sorts shards by index, and sums totalSize", () => {
    const files = [
      gguf("UD-Q4_K_XL/Qwen3-UD-Q4_K_XL-00003-of-00003.gguf", 300),
      gguf("UD-Q4_K_XL/Qwen3-UD-Q4_K_XL-00001-of-00003.gguf", 100),
      gguf("UD-Q4_K_XL/Qwen3-UD-Q4_K_XL-00002-of-00003.gguf", 200),
      gguf("Qwen3-Q4_K_M.gguf", 450),
      gguf("mmproj-Qwen3-F16.gguf", 50),
    ]
    const variants = groupGgufVariants(files)
    expect(variants).toHaveLength(2)

    const sharded = variants[0]!
    expect(sharded.name).toBe("UD-Q4_K_XL/Qwen3-UD-Q4_K_XL.gguf")
    expect(sharded.shardCount).toBe(3)
    expect(sharded.totalSize).toBe(600)
    expect(sharded.files.map((f) => f.path)).toEqual([
      "UD-Q4_K_XL/Qwen3-UD-Q4_K_XL-00001-of-00003.gguf",
      "UD-Q4_K_XL/Qwen3-UD-Q4_K_XL-00002-of-00003.gguf",
      "UD-Q4_K_XL/Qwen3-UD-Q4_K_XL-00003-of-00003.gguf",
    ])

    const single = variants[1]!
    expect(single.name).toBe("Qwen3-Q4_K_M.gguf")
    expect(single.shardCount).toBe(1)
    expect(single.totalSize).toBe(450)
    expect(single.files).toHaveLength(1)
  })

  test("preserves directory prefixes when grouping identical basenames in different folders", () => {
    const files = [
      gguf("Q4_K_M/model-00001-of-00002.gguf", 100),
      gguf("Q4_K_M/model-00002-of-00002.gguf", 100),
      gguf("Q8_0/model-00001-of-00002.gguf", 200),
      gguf("Q8_0/model-00002-of-00002.gguf", 200),
    ]
    const variants = groupGgufVariants(files)
    expect(variants).toHaveLength(2)
    expect(variants[0]!.name).toBe("Q4_K_M/model.gguf")
    expect(variants[0]!.totalSize).toBe(200)
    expect(variants[1]!.name).toBe("Q8_0/model.gguf")
    expect(variants[1]!.totalSize).toBe(400)
  })

  test("excludes auxiliary MTP draft heads, mmproj, and vocab files from runnable variants", () => {
    const files = [
      gguf("MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", 200),
      gguf("Qwen4-35B-A3B-mmproj-F16.gguf", 100),
      gguf("tokenizer-Qwen4.gguf", 50),
      gguf("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M.gguf", 32000),
    ]
    const variants = groupGgufVariants(files)
    expect(variants).toHaveLength(1)
    expect(variants[0]!.name).toBe("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M.gguf")
  })
})

describe("resolveHfGgufPath shard ordering", () => {
  test("picks shard 00001 first when a snapshot contains sharded GGUFs", () => {
    const dir = mkdtempSync(join(tmpdir(), "homestead-hf-shards-"))
    try {
      const snap = join(dir, "snapshots", "abc123")
      mkdirSync(snap, { recursive: true })
      mkdirSync(join(dir, "refs"), { recursive: true })
      writeFileSync(join(dir, "refs", "main"), "abc123")
      writeFileSync(join(snap, "model-Q4_K_M-00003-of-00003.gguf"), Buffer.alloc(16))
      writeFileSync(join(snap, "model-Q4_K_M-00002-of-00003.gguf"), Buffer.alloc(16))
      writeFileSync(join(snap, "model-Q4_K_M-00001-of-00003.gguf"), Buffer.alloc(16))
      writeFileSync(join(snap, "mmproj-model.gguf"), Buffer.alloc(8))

      const resolved = resolveHfGgufPath(dir)
      expect(resolved).toBe(join(snap, "model-Q4_K_M-00001-of-00003.gguf"))
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })
})
