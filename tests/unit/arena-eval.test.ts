import { describe, it, expect } from "bun:test"
import { evaluateLive, recordDiscrepancy } from "../../src/ui/frontend/src/components/arenaEval.js"

const keys = ["read", "bash"]
const reply = (status: number, body: unknown) =>
  (async () => new Response(typeof body === "string" ? body : JSON.stringify(body), { status })) as unknown as typeof fetch
const run = (fetchImpl: typeof fetch) => evaluateLive("http://x/v1/systemone", {}, keys, fetchImpl)
const answer = (eval_choice: unknown) => ({ answers: { eval_choice }, latency_ms: 12 })

describe("arena live evaluation", () => {
  it("returns what the server answered", async () => {
    const out = await run(
      reply(200, answer({ choice: "bash", confidence: 0.7, probabilities: { read: 0.1, bash: 0.9 } })),
    )
    expect(out.ok && out.answer).toMatchObject({ winner: "bash", probability: 0.9, confidence: 0.7, latencyMs: 12 })
  })

  it("reports the server's message on an HTTP error", async () => {
    const out = await run(reply(400, { error: { message: "too many options" } }))
    expect(out).toEqual({ ok: false, error: "HTTP 400: too many options" })
  })

  it("fails on an HTTP error without a JSON body", async () => {
    const out = await run(reply(502, "<html>bad gateway</html>"))
    expect(out.ok).toBe(false)
    expect(!out.ok && out.error).toStartWith("HTTP 502")
  })

  it("fails when the server cannot be reached", async () => {
    const out = await run((async () => {
      throw new Error("connection refused")
    }) as unknown as typeof fetch)
    expect(out).toEqual({ ok: false, error: "Could not reach the server: connection refused" })
  })

  it("never fills in a missing or unknown answer", async () => {
    for (const body of [
      {},
      "not json",
      answer({}),
      answer({ choice: "delete", confidence: 1, probabilities: { delete: 1 } }),
      answer({ choice: "read", confidence: 0.9 }),
      answer({ choice: "read", probabilities: { read: 1 } }),
    ]) {
      expect((await run(reply(200, body))).ok).toBe(false)
    }
  })
})

describe("arena discrepancy telemetry", () => {
  it("reports why an event was not saved", async () => {
    expect(await recordDiscrepancy("http://x", {}, reply(200, {}))).toBeNull()
    expect(await recordDiscrepancy("http://x", {}, reply(404, "not found"))).toBe("HTTP 404")
    const down = (async () => {
      throw new Error("connection refused")
    }) as unknown as typeof fetch
    expect(await recordDiscrepancy("http://x", {}, down)).toBe("connection refused")
  })
})
