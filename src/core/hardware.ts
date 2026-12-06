import { execSync as nodeExecSync } from "node:child_process"
import { cpus as nodeCpus, freemem as nodeFreemem, totalmem as nodeTotalmem } from "node:os"

export interface GpuInfo {
  name: string
  vramBytes: number
  freeVramBytes?: number
  vendor: "apple" | "nvidia" | "amd" | "unknown"
}

export interface HardwareProfile {
  platform: NodeJS.Platform
  arch: string
  cpuModel: string
  cpuCores: number
  totalRamBytes: number
  freeRamBytes: number
  unifiedMemory: boolean
  gpuBudgetBytes: number      // effective usable GPU/Metal memory for model + KV
  totalBudgetBytes: number    // max usable memory including hybrid CPU offload
  gpus: GpuInfo[]
  notes: string[]
}

export interface HardwareProbeDeps {
  execSync?: (cmd: string) => string
  platform?: NodeJS.Platform
  arch?: string
  totalmem?: () => number
  freemem?: () => number
  cpus?: () => Array<{ model: string }>
}

const MIB = 1024 * 1024
const GIB = 1024 * 1024 * 1024

function defaultExec(cmd: string): string {
  return nodeExecSync(cmd, {
    encoding: "utf-8",
    stdio: ["ignore", "pipe", "ignore"],
    timeout: 3000,
  })
}

function safeExec(execFn: (cmd: string) => string, cmd: string): string | null {
  try {
    const out = execFn(cmd)
    if (typeof out !== "string") return null
    const trimmed = out.trim()
    return trimmed.length > 0 ? trimmed : null
  } catch {
    return null
  }
}

function parseNvidiaSmi(output: string): GpuInfo[] {
  const gpus: GpuInfo[] = []
  for (const rawLine of output.split(/\r?\n/)) {
    const line = rawLine.trim()
    if (!line) continue
    const parts = line.split(",").map((p) => p.trim())
    if (parts.length < 2) continue
    const name = parts[0] || "NVIDIA GPU"
    const totalMiB = Number(parts[1])
    if (!Number.isFinite(totalMiB) || totalMiB <= 0) continue
    const freeMiB = parts.length >= 3 ? Number(parts[2]) : NaN
    const gpu: GpuInfo = {
      name,
      vramBytes: Math.round(totalMiB * MIB),
      vendor: "nvidia",
    }
    if (Number.isFinite(freeMiB) && freeMiB >= 0) {
      gpu.freeVramBytes = Math.round(freeMiB * MIB)
    }
    gpus.push(gpu)
  }
  return gpus
}

function parseRocmSmi(output: string): GpuInfo[] {
  try {
    const parsed = JSON.parse(output) as Record<string, Record<string, unknown>>
    if (!parsed || typeof parsed !== "object") return []
    const gpus: GpuInfo[] = []
    for (const [cardKey, info] of Object.entries(parsed)) {
      if (!info || typeof info !== "object") continue
      let totalBytes = 0
      let usedBytes: number | undefined
      for (const [k, v] of Object.entries(info)) {
        const lower = k.toLowerCase()
        const num = Number(v)
        if (!Number.isFinite(num) || num < 0) continue
        if (lower.includes("vram") && lower.includes("total") && !lower.includes("used")) {
          totalBytes = num
        } else if (lower.includes("vram") && lower.includes("used")) {
          usedBytes = num
        }
      }
      if (totalBytes > 0) {
        const gpu: GpuInfo = {
          name: `AMD GPU (${cardKey})`,
          vramBytes: Math.round(totalBytes),
          vendor: "amd",
        }
        if (usedBytes !== undefined) {
          gpu.freeVramBytes = Math.max(0, Math.round(totalBytes - usedBytes))
        }
        gpus.push(gpu)
      }
    }
    return gpus
  } catch {
    return []
  }
}

export function detectHardware(deps?: HardwareProbeDeps): HardwareProfile {
  const execFn = deps?.execSync ?? defaultExec
  const platform = deps?.platform ?? process.platform
  const arch = deps?.arch ?? process.arch
  const totalmemFn = deps?.totalmem ?? nodeTotalmem
  const freememFn = deps?.freemem ?? nodeFreemem
  const cpusFn = deps?.cpus ?? nodeCpus

  const cpuList = cpusFn()
  const cpuCores = cpuList.length || 1
  let cpuModel = cpuList[0]?.model?.trim() || "Unknown CPU"
  let totalRamBytes = totalmemFn()
  const freeRamBytes = freememFn()
  const notes: string[] = []

  if (platform === "darwin") {
    const memsizeOut = safeExec(execFn, "sysctl -n hw.memsize")
    if (memsizeOut) {
      const parsedMem = Number(memsizeOut)
      if (Number.isFinite(parsedMem) && parsedMem > 0) {
        totalRamBytes = parsedMem
      }
    }

    const brandOut = safeExec(execFn, "sysctl -n machdep.cpu.brand_string")
    if (brandOut) {
      cpuModel = brandOut
    }

    const isAppleSilicon = arch === "arm64" || cpuModel.toLowerCase().includes("apple")
    if (isAppleSilicon) {
      const wiredLimitOut = safeExec(execFn, "sysctl -n iogpu.wired_limit_mb")
      const wiredLimitMb = wiredLimitOut ? Number(wiredLimitOut) : 0

      let gpuBudgetBytes: number
      if (Number.isFinite(wiredLimitMb) && wiredLimitMb > 0) {
        gpuBudgetBytes = Math.min(Math.floor(wiredLimitMb * MIB), totalRamBytes)
        notes.push(`Using iogpu.wired_limit_mb override (${Math.round(wiredLimitMb)} MB)`)
      } else {
        const ratio = totalRamBytes <= 64 * GIB ? 0.75 : 0.80
        const defaultMetalLimit = Math.floor(totalRamBytes * ratio)
        const osReserveCap = Math.max(0, totalRamBytes - 4 * GIB)
        gpuBudgetBytes = Math.min(defaultMetalLimit, osReserveCap)
      }

      const totalBudgetBytes = Math.max(gpuBudgetBytes, Math.max(0, totalRamBytes - 4 * GIB))
      const gpuName = cpuModel.toLowerCase().includes("apple")
        ? `${cpuModel} GPU`
        : "Apple Silicon GPU"

      return {
        platform,
        arch,
        cpuModel,
        cpuCores,
        totalRamBytes,
        freeRamBytes,
        unifiedMemory: true,
        gpuBudgetBytes,
        totalBudgetBytes,
        gpus: [
          {
            name: gpuName,
            vramBytes: gpuBudgetBytes,
            vendor: "apple",
          },
        ],
        notes,
      }
    }
  }

  // Linux, Windows, or Intel Mac: probe discrete GPUs
  let gpus: GpuInfo[] = []
  const nvidiaOut = safeExec(
    execFn,
    "nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits"
  )
  if (nvidiaOut) {
    gpus = parseNvidiaSmi(nvidiaOut)
  }

  if (gpus.length === 0) {
    const rocmOut = safeExec(execFn, "rocm-smi --showmeminfo vram --json")
    if (rocmOut) {
      gpus = parseRocmSmi(rocmOut)
    }
  }

  if (gpus.length > 0) {
    const totalVram = gpus.reduce((sum, g) => sum + g.vramBytes, 0)
    const gpuBudgetBytes = Math.floor(totalVram * 0.92)
    const totalBudgetBytes = gpuBudgetBytes + Math.max(0, Math.floor(totalRamBytes * 0.75))
    if (gpus.length > 1) {
      notes.push(`Detected ${gpus.length} discrete GPUs (combined VRAM)`)
    }
    return {
      platform,
      arch,
      cpuModel,
      cpuCores,
      totalRamBytes,
      freeRamBytes,
      unifiedMemory: false,
      gpuBudgetBytes,
      totalBudgetBytes,
      gpus,
      notes,
    }
  }

  // CPU-only fallback
  notes.push("No GPU detected; running CPU-only")
  return {
    platform,
    arch,
    cpuModel,
    cpuCores,
    totalRamBytes,
    freeRamBytes,
    unifiedMemory: false,
    gpuBudgetBytes: 0,
    totalBudgetBytes: Math.max(0, Math.floor(totalRamBytes * 0.80)),
    gpus: [],
    notes,
  }
}
