import readline from "node:readline"
import type { Readable, Writable } from "node:stream"

export interface SelectItem {
  id: string
  label: string
  detail: string
  bytes: number
  /** When set the row is shown but can't be selected. */
  disabledReason?: string
}

export interface SelectState {
  cursor: number
  selected: Set<string>
}

export type SelectKey = "up" | "down" | "toggle" | "all" | "none" | "confirm" | "cancel"

export function initialSelectState(items: SelectItem[]): SelectState {
  return { cursor: Math.max(items.findIndex((i) => !i.disabledReason), 0), selected: new Set() }
}

export function reduceSelect(
  state: SelectState,
  items: SelectItem[],
  key: SelectKey
): { state: SelectState; done: "confirm" | "cancel" | null } {
  const selected = new Set(state.selected)
  let cursor = state.cursor
  const n = items.length

  const step = (dir: 1 | -1) => {
    for (let i = 1; i <= n; i++) {
      const idx = (cursor + dir * i + n * i) % n
      if (!items[idx]!.disabledReason) {
        cursor = idx
        return
      }
    }
  }

  switch (key) {
    case "up":
      if (n) step(-1)
      break
    case "down":
      if (n) step(1)
      break
    case "toggle": {
      const item = items[cursor]
      if (item && !item.disabledReason) {
        if (!selected.delete(item.id)) selected.add(item.id)
      }
      break
    }
    case "all":
      for (const i of items) if (!i.disabledReason) selected.add(i.id)
      break
    case "none":
      selected.clear()
      break
    case "confirm":
      return { state: { cursor, selected }, done: "confirm" }
    case "cancel":
      return { state: { cursor, selected }, done: "cancel" }
  }
  return { state: { cursor, selected }, done: null }
}

export function renderSelect(
  items: SelectItem[],
  state: SelectState,
  opts: { rows?: number; formatBytes: (n: number) => string }
): string[] {
  const visible = Math.max(5, (opts.rows ?? 24) - 7)
  const start = Math.min(Math.max(0, state.cursor - Math.floor(visible / 2)), Math.max(0, items.length - visible))
  const end = Math.min(items.length, start + visible)
  const width = Math.min(44, Math.max(10, ...items.map((i) => i.label.length)))

  const lines = ["", "  Select models to remove", "  up/down move  space toggle  a all  n none  enter confirm  q cancel", ""]
  for (let idx = start; idx < end; idx++) {
    const item = items[idx]!
    const pointer = idx === state.cursor ? ">" : " "
    const box = item.disabledReason ? "[-]" : state.selected.has(item.id) ? "[x]" : "[ ]"
    const label = item.label.length > width ? item.label.slice(0, width - 3) + "..." : item.label
    const note = item.disabledReason ? `  (${item.disabledReason})` : ""
    lines.push(`  ${pointer} ${box} ${label.padEnd(width)}  ${item.detail}${note}`)
  }
  if (items.length > visible) lines.push(`  (${start + 1}-${end} of ${items.length})`)

  const picked = items.filter((i) => state.selected.has(i.id))
  lines.push("", `  Selected: ${picked.length} (${opts.formatBytes(picked.reduce((s, i) => s + i.bytes, 0))})`)
  return lines
}

function mapKey(key: readline.Key | undefined): SelectKey | null {
  if (!key) return null
  if (key.ctrl && key.name === "c") return "cancel"
  switch (key.name) {
    case "up":
    case "k":
      return "up"
    case "down":
    case "j":
      return "down"
    case "space":
      return "toggle"
    case "a":
      return "all"
    case "n":
      return "none"
    case "return":
    case "enter":
      return "confirm"
    case "escape":
    case "q":
      return "cancel"
    default:
      return null
  }
}

export interface SelectIo {
  input: Readable & { setRawMode?: (mode: boolean) => unknown }
  output: Writable & { rows?: number }
  formatBytes: (n: number) => string
}

/** Interactive multi-select. Resolves to the chosen ids, or null if cancelled. */
export function selectModels(items: SelectItem[], io: SelectIo): Promise<string[] | null> {
  return new Promise((resolve) => {
    const { input, output } = io
    let state = initialSelectState(items)
    let drawn = 0

    const draw = () => {
      if (drawn > 0) output.write(`\x1b[${drawn}A\x1b[J`)
      const lines = renderSelect(items, state, { rows: output.rows, formatBytes: io.formatBytes })
      output.write(lines.join("\n") + "\n")
      drawn = lines.length
    }

    const finish = (result: string[] | null) => {
      input.off("keypress", onKey)
      input.setRawMode?.(false)
      input.pause()
      if (drawn > 0) output.write(`\x1b[${drawn}A\x1b[J`)
      output.write("\x1b[?25h")
      resolve(result)
    }

    const onKey = (_str: string | undefined, key: readline.Key | undefined) => {
      const mapped = mapKey(key)
      if (!mapped) return
      const next = reduceSelect(state, items, mapped)
      state = next.state
      if (next.done === "cancel") return finish(null)
      if (next.done === "confirm") return finish(items.filter((i) => state.selected.has(i.id)).map((i) => i.id))
      draw()
    }

    readline.emitKeypressEvents(input)
    input.setRawMode?.(true)
    input.resume()
    input.on("keypress", onKey)
    output.write("\x1b[?25l")
    draw()
  })
}
