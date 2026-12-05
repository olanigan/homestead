import { describe, test, expect } from "bun:test"
import { PassThrough } from "node:stream"
import { initialSelectState, reduceSelect, renderSelect, selectModels } from "../../src/cli/select.js"
import type { SelectItem } from "../../src/cli/select.js"

const items: SelectItem[] = [
  { id: "a", label: "Alpha", detail: "lm-studio 10 B", bytes: 10 },
  { id: "b", label: "Busy", detail: "lm-studio 20 B", bytes: 20, disabledReason: "currently serving" },
  { id: "c", label: "Gamma", detail: "ollama 30 B", bytes: 30 },
]
const fmt = (n: number) => `${n} B`
const tick = () => new Promise((r) => setTimeout(r, 5))

describe("select reducer", () => {
  test("cursor starts on the first selectable row and skips disabled rows", () => {
    let s = initialSelectState(items)
    expect(s.cursor).toBe(0)
    s = reduceSelect(s, items, "down").state
    expect(s.cursor).toBe(2)
    s = reduceSelect(s, items, "down").state
    expect(s.cursor).toBe(0) // wraps
    s = reduceSelect(s, items, "up").state
    expect(s.cursor).toBe(2)
  })

  test("toggle, all and none ignore disabled rows", () => {
    let s = initialSelectState(items)
    s = reduceSelect(s, items, "toggle").state
    expect([...s.selected]).toEqual(["a"])
    s = reduceSelect(s, items, "toggle").state
    expect(s.selected.size).toBe(0)
    s = reduceSelect(s, items, "all").state
    expect([...s.selected].sort()).toEqual(["a", "c"])
    s = reduceSelect(s, items, "none").state
    expect(s.selected.size).toBe(0)
  })

  test("confirm and cancel report done", () => {
    const s = initialSelectState(items)
    expect(reduceSelect(s, items, "confirm").done).toBe("confirm")
    expect(reduceSelect(s, items, "cancel").done).toBe("cancel")
    expect(reduceSelect(s, items, "down").done).toBeNull()
  })

  test("an empty list never crashes", () => {
    const s = initialSelectState([])
    expect(reduceSelect(s, [], "down").state.cursor).toBe(0)
    expect(reduceSelect(s, [], "toggle").state.selected.size).toBe(0)
  })
})

describe("select render", () => {
  test("shows checkboxes, the disabled reason and a running total", () => {
    let s = initialSelectState(items)
    s = reduceSelect(s, items, "toggle").state
    const text = renderSelect(items, s, { formatBytes: fmt }).join("\n")
    expect(text).toContain("> [x] Alpha")
    expect(text).toContain("[-] Busy")
    expect(text).toContain("(currently serving)")
    expect(text).toContain("Selected: 1 (10 B)")
  })

  test("long lists scroll around the cursor", () => {
    const many: SelectItem[] = Array.from({ length: 40 }, (_, i) => ({ id: `m${i}`, label: `Model ${i}`, detail: "x", bytes: 1 }))
    let s = initialSelectState(many)
    for (let i = 0; i < 30; i++) s = reduceSelect(s, many, "down").state
    const text = renderSelect(many, s, { rows: 20, formatBytes: fmt }).join("\n")
    expect(text).toContain("Model 30")
    expect(text).not.toContain("Model 0 ")
    expect(text).toContain("of 40")
  })
})

describe("selectModels terminal flow", () => {
  function setup() {
    const input = new PassThrough()
    const output = new PassThrough()
    output.resume()
    return { input, output }
  }

  test("space toggles, enter returns the chosen ids", async () => {
    const { input, output } = setup()
    const pending = selectModels(items, { input, output, formatBytes: fmt })
    await tick()
    input.write(" ") // select Alpha
    await tick()
    input.write("j") // move to Gamma (skips disabled Busy)
    await tick()
    input.write(" ") // select Gamma
    await tick()
    input.write("\r")
    expect(await pending).toEqual(["a", "c"])
  })

  test("q cancels with null", async () => {
    const { input, output } = setup()
    const pending = selectModels(items, { input, output, formatBytes: fmt })
    await tick()
    input.write(" ")
    await tick()
    input.write("q")
    expect(await pending).toBeNull()
  })

  test("a selects everything selectable", async () => {
    const { input, output } = setup()
    const pending = selectModels(items, { input, output, formatBytes: fmt })
    await tick()
    input.write("a")
    await tick()
    input.write("\r")
    expect(await pending).toEqual(["a", "c"])
  })
})
