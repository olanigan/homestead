import { describe, it, expect, beforeEach, afterEach } from "bun:test"
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { Registry } from "../../src/core/registry.js"
import { createUiApp } from "../../src/ui/server.js"

let dir: string
let previousCwd: string
let registry: Registry

beforeEach(() => {
  previousCwd = process.cwd()
  dir = mkdtempSync(join(tmpdir(), "homestead-ui-telemetry-"))
  process.chdir(dir)
  registry = new Registry(join(dir, "models.db"))
})

afterEach(() => {
  registry.close()
  process.chdir(previousCwd)
  rmSync(dir, { recursive: true, force: true })
})

const post = async () => {
  const app = await createUiApp(registry)
  return app.request("/v1/telemetry/discrepancies", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt: "which tool?" }),
  })
}

describe("discrepancy telemetry under `homestead ui`", () => {
  it("saves the event posted by the arena", async () => {
    expect((await post()).status).toBe(200)
    const saved = readFileSync(join(dir, "data/discrepancies/arena_divergences.jsonl"), "utf-8")
    expect(JSON.parse(saved.trim()).prompt).toBe("which tool?")
  })

  it("does not claim success when the event cannot be written", async () => {
    writeFileSync(join(dir, "data"), "a file where the folder should be")
    expect((await post()).status).toBe(500)
  })
})
