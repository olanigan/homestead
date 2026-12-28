import { describe, it, expect, afterAll } from "bun:test"
import { BENCH_PRESETS, isBenchTask, runBenchmarkStream } from "../../src/benchmarks/service.js"

describe("Benchmark Service", () => {
  describe("BENCH_PRESETS", () => {
    it("defines chat, coding, and long-ctx presets with expected sizing", () => {
      expect(isBenchTask("chat")).toBe(true)
      expect(isBenchTask("coding")).toBe(true)
      expect(isBenchTask("long-ctx")).toBe(true)
      expect(isBenchTask("other")).toBe(false)

      expect(BENCH_PRESETS.chat.prompt).toBe("Explain quantum computing in 3 simple paragraphs.")
      expect(BENCH_PRESETS.chat.maxTokens).toBe(128)
      expect(BENCH_PRESETS.chat.description.length).toBeGreaterThan(0)

      expect(BENCH_PRESETS.coding.maxTokens).toBe(512)
      expect(BENCH_PRESETS.coding.prompt).toContain("TtlCache")
      expect(BENCH_PRESETS.coding.prompt).toContain("unit tests")

      expect(BENCH_PRESETS["long-ctx"].maxTokens).toBe(256)
      expect(BENCH_PRESETS["long-ctx"].prompt.length).toBeGreaterThanOrEqual(4000)
      expect(BENCH_PRESETS["long-ctx"].prompt.length).toBeLessThanOrEqual(7000)
      expect(BENCH_PRESETS["long-ctx"].prompt).toContain("WorkerPool")
    })
  })

  describe("runBenchmarkStream", () => {
    const servers: Array<ReturnType<typeof Bun.serve>> = []

    afterAll(() => {
      for (const s of servers) {
        s.stop(true)
      }
    })

    it("ignores role-only and empty SSE deltas for TTFT and counts reasoning_content + content", async () => {
      const server = Bun.serve({
        port: 0,
        fetch(req) {
          const url = new URL(req.url)
          if (url.pathname !== "/v1/chat/completions") {
            return new Response("Not Found", { status: 404 })
          }
          const encoder = new TextEncoder()
          const stream = new ReadableStream<Uint8Array>({
            async start(controller) {
              // Immediate role-only and empty deltas must NOT trigger TTFT
              controller.enqueue(
                encoder.encode(
                  `data: ${JSON.stringify({ id: "c0", choices: [{ delta: { role: "assistant" } }] })}\n\n`
                )
              )
              controller.enqueue(
                encoder.encode(
                  `data: ${JSON.stringify({ id: "c1", choices: [{ delta: {} }] })}\n\n`
                )
              )
              // Delay before first real token (reasoning_content)
              await Bun.sleep(40)
              controller.enqueue(
                encoder.encode(
                  `data: ${JSON.stringify({ id: "c2", choices: [{ delta: { reasoning_content: "Thinking..." } }] })}\n\n`
                )
              )
              await Bun.sleep(15)
              controller.enqueue(
                encoder.encode(
                  `data: ${JSON.stringify({ id: "c3", choices: [{ delta: { content: "Answer" } }] })}\n\n`
                )
              )
              controller.enqueue(
                encoder.encode(
                  `data: ${JSON.stringify({
                    id: "c4",
                    choices: [],
                    usage: { prompt_tokens: 20, completion_tokens: 10, total_tokens: 30 },
                  })}\n\n`
                )
              )
              controller.enqueue(encoder.encode("data: [DONE]\n\n"))
              controller.close()
            },
          })
          return new Response(stream, {
            headers: { "Content-Type": "text/event-stream" },
          })
        },
      })
      servers.push(server)

      const summary = await runBenchmarkStream({
        endpoint: `http://127.0.0.1:${server.port}/v1`,
        modelName: "test-reasoning-model",
        prompt: "Test reasoning prompt",
        maxTokens: 32,
        runs: 2,
      })

      expect(summary.runs).toHaveLength(2)
      for (const run of summary.runs) {
        // Must wait for the 40ms delayed reasoning_content chunk, not the immediate role-only chunk
        expect(run.ttftMs).toBeGreaterThanOrEqual(30)
        expect(run.promptTokens).toBe(20)
        expect(run.completionTokens).toBe(10)
        expect(run.promptTps).toBeGreaterThan(0)
        expect(run.completionTps).toBeGreaterThan(0)
      }
      expect(summary.avgTtftMs).toBeGreaterThanOrEqual(30)
      expect(summary.totalTokens).toBe(60)
    })

    it("prefers llama-server timings over wall-clock estimates when present", async () => {
      const server = Bun.serve({
        port: 0,
        fetch() {
          const encoder = new TextEncoder()
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(
                encoder.encode(
                  `data: ${JSON.stringify({ id: "c1", choices: [{ delta: { content: "Hello" } }] })}\n\n`
                )
              )
              controller.enqueue(
                encoder.encode(
                  `data: ${JSON.stringify({
                    id: "c2",
                    choices: [],
                    timings: {
                      prompt_n: 128,
                      prompt_ms: 14.5,
                      prompt_per_second: 8827.59,
                      predicted_n: 64,
                      predicted_per_second: 142.35,
                      draft_n: 80,
                      draft_n_accepted: 60,
                    },
                  })}\n\n`
                )
              )
              controller.enqueue(encoder.encode("data: [DONE]\n\n"))
              controller.close()
            },
          })
          return new Response(stream, {
            headers: { "Content-Type": "text/event-stream" },
          })
        },
      })
      servers.push(server)

      const summary = await runBenchmarkStream({
        endpoint: `http://127.0.0.1:${server.port}/v1`,
        modelName: "llama-cpp-test",
        prompt: "Benchmark with timings",
        maxTokens: 64,
        runs: 1,
      })

      expect(summary.runs).toHaveLength(1)
      expect(summary.runs[0]!.ttftMs).toBe(14.5)
      expect(summary.runs[0]!.promptTps).toBe(8827.59)
      expect(summary.runs[0]!.completionTps).toBe(142.35)
      expect(summary.runs[0]!.promptTokens).toBe(128)
      expect(summary.runs[0]!.completionTokens).toBe(64)
      expect(summary.avgPromptTps).toBe(8827.59)
      expect(summary.avgCompletionTps).toBe(142.35)
      expect(summary.totalTokens).toBe(192)
      expect(summary.runs[0]!.draftTokens).toBe(80)
      expect(summary.runs[0]!.draftAcceptedTokens).toBe(60)
      expect(summary.draftAcceptanceRate).toBe(0.75)
    })
  })
})
