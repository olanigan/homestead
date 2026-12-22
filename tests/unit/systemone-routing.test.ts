import { describe, it, expect, beforeAll, afterAll, beforeEach, afterEach } from "bun:test"
import { mkdtempSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { serve } from "bun"
import { Registry } from "../../src/core/registry.js"
import { createProviderApp } from "../../src/provider/homestead.js"
import { resolveModelManifest, resolveTargetOllamaModel } from "../../src/provider/systemone.js"

// A fake Ollama records what Homestead sends upstream and answers with fixed numbers.
let sent: any[] = []
let noulValue = 0.6
let fake: ReturnType<typeof serve>
let previousHost: string | undefined
let tmpDir: string
let registry: Registry
let app: ReturnType<typeof createProviderApp>

beforeAll(() => {
  fake = serve({
    port: 0,
    async fetch(req) {
      const body = (await req.json()) as any
      sent.push(body)
      const answers: Record<string, unknown> = {}
      for (const [key, q] of Object.entries<any>(body.questions)) {
        if (q.type === "noul") answers[key] = { type: "noul", noul: noulValue }
        else if (q.type === "score") answers[key] = { type: "score", score: 1, probabilities: { "0": 0, "1": 1 } }
        else {
          const keys = Object.keys(q.criteria)
          answers[key] = {
            type: "choice",
            choice: keys[0],
            probabilities: Object.fromEntries(keys.map((k, i) => [k, i === 0 ? 1 : 0])),
          }
        }
      }
      return Response.json({ model: body.model, answers, usage: { input_tokens: 10, output_tokens: 1 } })
    },
  })
  previousHost = process.env.OLLAMA_HOST
  process.env.OLLAMA_HOST = `http://127.0.0.1:${fake.port}`
})

afterAll(() => {
  fake.stop(true)
  if (previousHost === undefined) delete process.env.OLLAMA_HOST
  else process.env.OLLAMA_HOST = previousHost
})

beforeEach(() => {
  sent = []
  noulValue = 0.6
  tmpDir = mkdtempSync(join(tmpdir(), "homestead-s1-routing-"))
  registry = new Registry(join(tmpDir, "models.db"))
  app = createProviderApp(registry)
})

afterEach(() => {
  registry.close()
  rmSync(tmpDir, { recursive: true, force: true })
})

async function post(model: string, questions: unknown, state = "cat server.log") {
  const res = await app.fetch(
    new Request("http://localhost/v1/systemone", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model, state, questions }),
    }),
  )
  return { status: res.status, data: (await res.json()) as any }
}

const options = (n: number) => Object.fromEntries(Array.from({ length: n }, (_, i) => [`o${i}`, `option ${i}`]))
const pick = (n: number) => ({ q: { type: "choice", criteria: options(n) } })
const target = (model: string, state = "hello") => resolveTargetOllamaModel(model, state, resolveModelManifest(model))

describe("model selection", () => {
  it("sends unlisted names exactly as requested", () => {
    for (const name of [
      "olanigan/HomeRouter-S1",
      "devstral-small",
      "acme/support-bot",
      "my-homerouter",
      "homerouter-s1",
      "tev1:0.8b",
    ]) {
      expect(target(name)).toBe(name)
    }
  })

  it("keeps the listed aliases", () => {
    for (const name of ["s1-homerouter-agentic-laya", "s1-homerouter-agentic-laya-v1.2", "s1-homerouter-agentic-10ep"]) {
      expect(target(name)).toBe("s1/homerouter-agentic-420m")
    }
    expect(target("s1-homerouter-service-420m")).toBe("s1/homerouter-service-420m")
    expect(target("homerouter-420M", "cat server.log")).toBe("s1/homerouter-agentic-420m")
    expect(target("homerouter-420M", "where is my parcel")).toBe("s1/homerouter-service-420m")
    expect(target("homerouter-420M-v1.1", "run bun test")).toBe("s1/homerouter-agentic-420m")
  })

  it("reports the model that ran", async () => {
    const { data } = await post("homerouter-420M", pick(2))
    expect(data.model).toBe("homerouter-420M")
    expect(data.served_model).toBe("s1/homerouter-agentic-420m")
    expect(sent[0].model).toBe(data.served_model)
  })
})

describe("manifests", () => {
  it("claims no calibration, size or options for an unknown model", () => {
    const manifest = resolveModelManifest("acme/support-bot")
    expect(manifest.calibration).toBeUndefined()
    expect(manifest.num_parameters).toBeUndefined()
    expect(manifest.options ?? []).toEqual([])
  })

  it("describes HomeRouter-S1 with its own card values", () => {
    const manifest = resolveModelManifest("olanigan/HomeRouter-S1")
    expect(manifest.num_parameters).toBe(120000000)
    expect(manifest.calibration?.temperature).toBe(1.0618)
    expect(manifest.options).toHaveLength(10)
  })

  it("rejects a choice with no options for an unknown model", async () => {
    const { status, data } = await post("acme/support-bot", { q: { type: "choice" } })
    expect(status).toBe(400)
    expect(data.error.code).toBe("missing_criteria")
    expect(sent).toHaveLength(0)
  })
})

describe("option limits", () => {
  it("accepts 2 and 26 choices", async () => {
    for (const n of [2, 26]) expect((await post("tev1:0.8b", pick(n))).status).toBe(200)
    expect(Object.keys(sent[1].questions.q.criteria)).toHaveLength(26)
  })

  it("rejects 1 or 27 choices without calling the model", async () => {
    for (const n of [1, 27]) {
      const { status, data } = await post("tev1:0.8b", pick(n))
      expect(status).toBe(400)
      expect(data.error.code).toBe("invalid_option_count")
    }
    expect(sent).toHaveLength(0)
  })

  it("rejects score rubrics outside 2 to 10 levels", async () => {
    for (const n of [1, 11]) {
      const { status, data } = await post("tev1:0.8b", {
        q: { type: "score", criteria: Array.from({ length: n }, (_, i) => `level ${i}`) },
      })
      expect(status).toBe(400)
      expect(data.error.code).toBe("invalid_option_count")
    }
    expect(sent).toHaveLength(0)
  })
})

describe("noul verdict", () => {
  it("is true from 0.5, whatever the manifest gate is", async () => {
    const question = { q: { type: "noul" } }
    expect((await post("homerouter-420M", question)).data.answers.q.verdict).toBe(true)
    noulValue = 0.49
    expect((await post("homerouter-420M", question)).data.answers.q.verdict).toBe(false)
  })
})
