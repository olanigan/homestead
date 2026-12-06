import { describe, it, expect } from "bun:test"
import { getProcessRssMb } from "../../src/core/process-memory.js"

describe("getProcessRssMb", () => {
  it("converts ps KB output into MB rounded to one decimal place", () => {
    expect(getProcessRssMb(1234, () => "1048576\n")).toBe(1024)
    expect(getProcessRssMb(1234, () => "  512512  \n")).toBe(500.5)
    expect(getProcessRssMb(1234, () => "  262144\n")).toBe(256)
  })

  it("passes the expected ps command with the target PID", () => {
    let seenCmd = ""
    const rss = getProcessRssMb(4242, (cmd) => {
      seenCmd = cmd
      return "204800\n"
    })
    expect(seenCmd).toBe("ps -o rss= -p 4242")
    expect(rss).toBe(200)
  })

  it("returns undefined for invalid PIDs without invoking exec", () => {
    let called = false
    const exec = () => {
      called = true
      return "1024"
    }
    expect(getProcessRssMb(0, exec)).toBeUndefined()
    expect(getProcessRssMb(-42, exec)).toBeUndefined()
    expect(getProcessRssMb(12.5, exec)).toBeUndefined()
    expect(getProcessRssMb(Number.NaN, exec)).toBeUndefined()
    expect(called).toBe(false)
  })

  it("returns undefined when process is dead, output is empty, or ps throws", () => {
    expect(getProcessRssMb(999999, () => "")).toBeUndefined()
    expect(getProcessRssMb(999999, () => "   \n")).toBeUndefined()
    expect(getProcessRssMb(999999, () => "not-a-number")).toBeUndefined()
    expect(getProcessRssMb(999999, () => "0")).toBeUndefined()
    expect(
      getProcessRssMb(999999, () => {
        throw new Error("ps failed")
      })
    ).toBeUndefined()
  })
})
