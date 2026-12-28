import { afterEach, beforeEach, describe, expect, test } from "bun:test"
import { mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import {
  clearServeDefaults,
  getServeDefaults,
  setServeDefaults,
  withServeDefaults,
} from "../../src/core/serve-defaults.js"

describe("serve defaults", () => {
  let dir: string
  let file: string

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "homestead-serve-defaults-"))
    file = join(dir, "nested", "serve-defaults.json")
  })
  afterEach(() => rmSync(dir, { recursive: true, force: true }))

  test("round-trips options per model without persisting detach", () => {
    setServeDefaults("a", { draftModel: "/m/d.gguf", draftMax: 15, detach: true, threads: undefined }, file)
    setServeDefaults("b", { ctxSize: 8192 }, file)
    expect(getServeDefaults("a", file)).toEqual({ draftModel: "/m/d.gguf", draftMax: 15 })
    expect(getServeDefaults("b", file)).toEqual({ ctxSize: 8192 })
    expect(getServeDefaults("missing", file)).toEqual({})
  })

  test("explicit options win, and undefined ones do not erase saved values", () => {
    setServeDefaults("a", { draftModel: "/m/d.gguf", draftMax: 15 }, file)
    expect(withServeDefaults("a", { draftMax: 4, draftModel: undefined, detach: true }, file)).toEqual({
      draftModel: "/m/d.gguf",
      draftMax: 4,
      detach: true,
    })
  })

  test("an explicit profile replaces saved tuning but keeps the drafter", () => {
    setServeDefaults("a", { draftModel: "/m/d.gguf", ctxSize: 8192, cacheTypeK: "f16" }, file)
    expect(withServeDefaults("a", { profile: "coding" }, file)).toEqual({ draftModel: "/m/d.gguf", profile: "coding" })
  })

  test("clears one model only", () => {
    setServeDefaults("a", { draftMax: 15 }, file)
    setServeDefaults("b", { draftMax: 9 }, file)
    expect(clearServeDefaults("a", file)).toBe(true)
    expect(clearServeDefaults("a", file)).toBe(false)
    expect(getServeDefaults("b", file)).toEqual({ draftMax: 9 })
  })

  test("treats a corrupt file as empty", () => {
    const corrupt = join(dir, "corrupt.json")
    writeFileSync(corrupt, "{not json")
    expect(getServeDefaults("a", corrupt)).toEqual({})
  })
})
