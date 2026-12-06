import { listFiles, downloadFileToCacheDir } from "@huggingface/hub"
import type { AccessToken, RepoDesignation } from "@huggingface/hub"
import { existsSync } from "node:fs"
import { spawn } from "node:child_process"
import { createInterface } from "node:readline"
import { detectHardware } from "./hardware.js"
import { formatFitBadge, parseParameterCountB, rankVariantsForHardware } from "./fit.js"

export interface GgufFile {
  path: string
  size: number
  isMmproj: boolean
}

export interface GgufVariant {
  name: string
  files: GgufFile[]
  totalSize: number
  shardCount: number
}

const SHARD_PATTERN = /^(.+)-(\d{5})-of-(\d{5})\.gguf$/i

/**
 * Auxiliary GGUF files (vision projectors, MTP draft heads, vocab-only files)
 * are companion assets, not standalone runnable model variants.
 */
export function isAuxiliaryGguf(filePath: string): boolean {
  const lower = filePath.toLowerCase()
  const base = lower.split("/").pop() ?? lower
  if (base.startsWith("mmproj-") || base.includes("-mmproj") || lower.includes("/mmproj/")) return true
  if (base.startsWith("mtp-") || lower.startsWith("mtp/") || lower.includes("/mtp/")) return true
  if (base.startsWith("tokenizer-") || base.startsWith("vocab-")) return true
  return false
}

export function groupGgufVariants(files: GgufFile[]): GgufVariant[] {
  const baseFiles = files.filter((f) => !f.isMmproj && !isAuxiliaryGguf(f.path))
  const shardGroups = new Map<string, Array<{ file: GgufFile; index: number }>>()
  const variants: GgufVariant[] = []
  const order: Array<{ kind: "shard"; key: string } | { kind: "single"; file: GgufFile }> = []

  for (const file of baseFiles) {
    const match = file.path.match(SHARD_PATTERN)
    if (match) {
      const prefix = match[1]!
      const index = parseInt(match[2]!, 10)
      let group = shardGroups.get(prefix)
      if (!group) {
        group = []
        shardGroups.set(prefix, group)
        order.push({ kind: "shard", key: prefix })
      }
      group.push({ file, index })
    } else {
      order.push({ kind: "single", file })
    }
  }

  for (const item of order) {
    if (item.kind === "single") {
      variants.push({
        name: item.file.path,
        files: [item.file],
        totalSize: item.file.size,
        shardCount: 1,
      })
    } else {
      const group = shardGroups.get(item.key)!
      group.sort((a, b) => a.index - b.index)
      const sortedFiles = group.map((g) => g.file)
      const totalSize = sortedFiles.reduce((sum, f) => sum + f.size, 0)
      variants.push({
        name: `${item.key}.gguf`,
        files: sortedFiles,
        totalSize,
        shardCount: sortedFiles.length,
      })
    }
  }

  return variants
}

export async function listGgufFiles(
  repo: string,
  token?: string
): Promise<GgufFile[]> {
  const auth = token ? { accessToken: token as AccessToken } : {}

  const files: GgufFile[] = []
  for await (const entry of listFiles({
    repo: repo as RepoDesignation,
    recursive: true,
    ...auth,
  })) {
    if (entry.type !== "file") continue
    if (!entry.path.endsWith(".gguf")) continue
    files.push({
      path: entry.path,
      size: entry.size,
      isMmproj: entry.path.split("/").pop()?.startsWith("mmproj-") ?? false,
    })
  }
  return files
}

export function autoSelectMmproj(
  selected: GgufFile[],
  all: GgufFile[]
): GgufFile[] {
  const result = [...selected]
  const selectedNames = new Set(selected.map((f) => f.path.split("/").pop()))

  for (const f of selected) {
    if (f.isMmproj) continue
    const baseName = f.path.split("/").pop() ?? ""
    const candidateNames = [`mmproj-${baseName}`]
    const shardMatch = baseName.match(SHARD_PATTERN)
    if (shardMatch) {
      candidateNames.push(`mmproj-${shardMatch[1]!}.gguf`)
    }
    for (const mmprojName of candidateNames) {
      if (selectedNames.has(mmprojName)) continue
      const match = all.find((a) => a.path.split("/").pop() === mmprojName)
      if (match) {
        result.push(match)
        selectedNames.add(mmprojName)
      }
    }
  }
  return result
}

async function downloadViaJsSdk(
  repo: string,
  filePath: string,
  token?: string
): Promise<string> {
  const auth = token ? { accessToken: token as AccessToken } : {}
  return downloadFileToCacheDir({
    repo,
    path: filePath,
    ...auth,
  })
}

async function downloadViaCli(
  cmd: string,
  repo: string,
  files: string[]
): Promise<void> {
  return new Promise((resolve, reject) => {
    const args = ["download", repo, ...files]
    const proc = spawn(cmd, args, { stdio: "inherit" })
    proc.on("exit", (code) =>
      code === 0 ? resolve() : reject(new Error(`${cmd} exited ${code}`))
    )
    proc.on("error", reject)
  })
}

export async function downloadFiles(
  repo: string,
  paths: string[],
  token?: string
): Promise<void> {
  for (const p of paths) {
    try {
      await downloadViaJsSdk(repo, p, token)
      continue
    } catch (err) {
      if (existsSync(String(err))) continue
      // JS SDK not available or failed, try CLI fallback
    }

    for (const cmd of ["hf", "huggingface-cli"]) {
      try {
        await downloadViaCli(cmd, repo, [p])
        break
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code !== "ENOENT") throw err
      }
    }
  }
}

export async function pullGguf(
  repo: string,
  opts?: { token?: string; dest?: string; listOnly?: boolean; file?: string }
): Promise<void> {
  const token = opts?.token ?? process.env.HF_TOKEN

  const files = await listGgufFiles(repo, token)
  if (files.length === 0) {
    console.log("  No GGUF files found in this repo.")
    return
  }

  const variants = groupGgufVariants(files)
  const mmprojFiles = files.filter((f) => f.isMmproj)

  const fitByVariant = new Map<string, string>()
  try {
    const hw = detectHardware()
    const paramB = parseParameterCountB(repo)
    const assessments = rankVariantsForHardware(
      variants.map((v) => ({
        name: v.name,
        weightsBytes: v.totalSize,
        shardCount: v.shardCount,
      })),
      hw,
      {
        arch: paramB !== undefined ? { parameterCountB: paramB } : null,
        ctxSize: 32768,
        kvQuant: "q8_0",
        task: "coding",
      }
    )
    for (const a of assessments) {
      fitByVariant.set(a.name, formatFitBadge(a.verdict))
    }
  } catch {
    // Hardware probe is best-effort and non-fatal
  }

  const showFit = fitByVariant.size > 0
  const nameWidth = showFit ? 56 : 60
  const sizeWidth = showFit ? 11 : 12

  console.log(`\n  GGUF files in ${repo}:\n`)
  if (showFit) {
    console.log(`  ${"FILE".padEnd(nameWidth)} ${"SIZE".padEnd(sizeWidth)} ${"FIT"}`)
    console.log(`  ${"─".repeat(nameWidth)} ${"─".repeat(sizeWidth)} ${"─".repeat(10)}`)
  } else {
    console.log(`  ${"FILE".padEnd(nameWidth)} ${"SIZE".padEnd(sizeWidth)}`)
    console.log(`  ${"─".repeat(nameWidth)} ${"─".repeat(sizeWidth)}`)
  }

  for (const v of variants) {
    const base = v.name.split("/").pop() ?? v.name
    const label = v.shardCount > 1 ? `${base} (${v.shardCount} shards)` : base
    const maxLen = nameWidth - 2
    const displayName = label.length > maxLen ? label.slice(0, maxLen - 3) + "..." : label
    const sizeStr = formatBytes(v.totalSize)
    if (showFit) {
      const fit = fitByVariant.get(v.name) ?? ""
      console.log(`  ${displayName.padEnd(nameWidth)} ${sizeStr.padEnd(sizeWidth)} ${fit}`)
    } else {
      console.log(`  ${displayName.padEnd(nameWidth)} ${sizeStr.padEnd(sizeWidth)}`)
    }
  }
  for (const f of mmprojFiles) {
    const name = f.path.split("/").pop() ?? f.path
    const maxLen = nameWidth - 2
    const displayName = name.length > maxLen ? name.slice(0, maxLen - 3) + "..." : name
    const sizeStr = formatBytes(f.size)
    console.log(`  ${displayName.padEnd(nameWidth)} ${sizeStr.padEnd(sizeWidth)}`)
  }

  if (opts?.listOnly) return

  let selected: GgufFile[]

  if (opts?.file) {
    const pattern = opts.file.toLowerCase()
    const needle = pattern.includes("*")
      ? pattern.replace(/\*/g, "").replace(/\.(gguf)$/g, "")
      : pattern
    const matchedVariants = variants.filter((v) => {
      const variantName = (v.name.split("/").pop() ?? "").toLowerCase()
      if (variantName.includes(needle)) return true
      return v.files.some((f) => (f.path.split("/").pop() ?? "").toLowerCase().includes(needle))
    })
    selected = matchedVariants.flatMap((v) => v.files)
    if (selected.length === 0) {
      console.log(`  No files matched "${opts.file}".`)
      return
    }
  } else if (variants.length === 1) {
    selected = variants[0]!.files
  } else {
    console.log()
    for (let i = 0; i < variants.length; i++) {
      const v = variants[i]!
      const name = v.name.split("/").pop() ?? v.name
      const shardSuffix = v.shardCount > 1 ? ` (${v.shardCount} shards)` : ""
      const fitBadge = fitByVariant.get(v.name)
      const fitSuffix = fitBadge ? `  [${fitBadge}]` : ""
      console.log(`  [${i + 1}] ${name}${shardSuffix} (${formatBytes(v.totalSize)})${fitSuffix}`)
    }
    const choice = await prompt(`  Select file [1-${variants.length}]: `)
    const idx = parseInt(choice, 10) - 1
    if (isNaN(idx) || idx < 0 || idx >= variants.length) {
      console.log("  Invalid selection.")
      return
    }
    selected = variants[idx]!.files
  }

  const downloadList = autoSelectMmproj(selected, files)

  console.log(`\n  Downloading ${downloadList.length} file(s)...`)
  await downloadFiles(
    repo,
    downloadList.map((f) => f.path),
    token
  )
  console.log("\n  Done. Run `homestead discover` to register.")
}

function prompt(question: string): Promise<string> {
  const rl = createInterface({ input: process.stdin, output: process.stdout })
  return new Promise((resolve) => {
    rl.question(question, (answer) => {
      rl.close()
      resolve(answer.trim())
    })
  })
}

function formatBytes(bytes: number): string {
  if (bytes === 0) return "0 B"
  const units = ["B", "KB", "MB", "GB", "TB"]
  const i = Math.floor(Math.log(bytes) / Math.log(1024))
  return `${(bytes / Math.pow(1024, i)).toFixed(1)} ${units[i]}`
}
