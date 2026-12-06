import { describe, test, expect } from "bun:test"
import { detectHardware, type HardwareProbeDeps } from "../../src/core/hardware.js"

const MIB = 1024 * 1024
const GIB = 1024 * 1024 * 1024

function makeAppleSiliconDeps(ramGb: number, wiredLimitMb = 0, brand = "Apple M3 Max"): HardwareProbeDeps {
  const ramBytes = ramGb * GIB
  return {
    platform: "darwin",
    arch: "arm64",
    totalmem: () => ramBytes,
    freemem: () => Math.floor(ramBytes * 0.5),
    cpus: () => Array.from({ length: 16 }, () => ({ model: brand })),
    execSync: (cmd: string) => {
      if (cmd === "sysctl -n hw.memsize") return String(ramBytes)
      if (cmd === "sysctl -n machdep.cpu.brand_string") return brand
      if (cmd === "sysctl -n iogpu.wired_limit_mb") return String(wiredLimitMb)
      throw new Error(`Unexpected command: ${cmd}`)
    },
  }
}

describe("detectHardware", () => {
  test("Apple Silicon 32GB uses ~75% Metal working set", () => {
    const hw = detectHardware(makeAppleSiliconDeps(32, 0, "Apple M2 Pro"))
    expect(hw.platform).toBe("darwin")
    expect(hw.unifiedMemory).toBe(true)
    expect(hw.cpuModel).toBe("Apple M2 Pro")
    expect(hw.cpuCores).toBe(16)
    expect(hw.totalRamBytes).toBe(32 * GIB)
    expect(hw.gpuBudgetBytes).toBe(24 * GIB)
    expect(hw.totalBudgetBytes).toBe(28 * GIB)
    expect(hw.gpus).toHaveLength(1)
    expect(hw.gpus[0]?.vendor).toBe("apple")
  })

  test("Apple Silicon 64GB uses ~75% Metal working set", () => {
    const hw = detectHardware(makeAppleSiliconDeps(64))
    expect(hw.unifiedMemory).toBe(true)
    expect(hw.gpuBudgetBytes).toBe(48 * GIB)
    expect(hw.totalBudgetBytes).toBe(60 * GIB)
  })

  test("Apple Silicon 128GB uses ~80% Metal working set", () => {
    const hw = detectHardware(makeAppleSiliconDeps(128, 0, "Apple M4 Max"))
    expect(hw.unifiedMemory).toBe(true)
    expect(hw.gpuBudgetBytes).toBe(Math.floor(128 * GIB * 0.8))
    expect(hw.totalBudgetBytes).toBe(124 * GIB)
  })

  test("Apple Silicon 8GB caps GPU budget to leave at least 4GB for macOS", () => {
    const hw = detectHardware(makeAppleSiliconDeps(8, 0, "Apple M1"))
    expect(hw.unifiedMemory).toBe(true)
    expect(hw.gpuBudgetBytes).toBe(4 * GIB)
    expect(hw.totalBudgetBytes).toBe(4 * GIB)
  })

  test("Apple Silicon respects iogpu.wired_limit_mb override when > 0", () => {
    const hw = detectHardware(makeAppleSiliconDeps(64, 56000))
    expect(hw.unifiedMemory).toBe(true)
    expect(hw.gpuBudgetBytes).toBe(56000 * MIB)
    expect(hw.totalBudgetBytes).toBe(60 * GIB)
    expect(hw.notes.some((n) => n.includes("iogpu.wired_limit_mb"))).toBe(true)
  })

  test("Linux NVIDIA multi-GPU sums VRAM across GPUs with 92% GPU budget", () => {
    const ramBytes = 64 * GIB
    const hw = detectHardware({
      platform: "linux",
      arch: "x64",
      totalmem: () => ramBytes,
      freemem: () => 40 * GIB,
      cpus: () => Array.from({ length: 32 }, () => ({ model: "AMD Ryzen 9 7950X" })),
      execSync: (cmd: string) => {
        if (cmd.startsWith("nvidia-smi")) {
          return [
            "NVIDIA GeForce RTX 4090, 24564, 23000",
            "NVIDIA GeForce RTX 4090, 24564, 24000",
          ].join("\n")
        }
        throw new Error(`Command not found: ${cmd}`)
      },
    })

    const expectedVram = 2 * 24564 * MIB
    const expectedGpuBudget = Math.floor(expectedVram * 0.92)
    const expectedTotalBudget = expectedGpuBudget + Math.floor(ramBytes * 0.75)

    expect(hw.unifiedMemory).toBe(false)
    expect(hw.gpus).toHaveLength(2)
    expect(hw.gpus[0]?.vendor).toBe("nvidia")
    expect(hw.gpus[0]?.name).toBe("NVIDIA GeForce RTX 4090")
    expect(hw.gpus[0]?.freeVramBytes).toBe(23000 * MIB)
    expect(hw.gpuBudgetBytes).toBe(expectedGpuBudget)
    expect(hw.totalBudgetBytes).toBe(expectedTotalBudget)
  })

  test("Linux AMD ROCm fallback parses rocm-smi JSON", () => {
    const ramBytes = 32 * GIB
    const vramTotal = 24 * GIB
    const vramUsed = 2 * GIB
    const hw = detectHardware({
      platform: "linux",
      arch: "x64",
      totalmem: () => ramBytes,
      freemem: () => 20 * GIB,
      cpus: () => Array.from({ length: 16 }, () => ({ model: "AMD EPYC" })),
      execSync: (cmd: string) => {
        if (cmd.startsWith("nvidia-smi")) throw new Error("not found")
        if (cmd.startsWith("rocm-smi")) {
          return JSON.stringify({
            card0: {
              "VRAM Total Memory (B)": String(vramTotal),
              "VRAM Total Used Memory (B)": String(vramUsed),
            },
          })
        }
        throw new Error(`Unexpected command: ${cmd}`)
      },
    })

    expect(hw.unifiedMemory).toBe(false)
    expect(hw.gpus).toHaveLength(1)
    expect(hw.gpus[0]?.vendor).toBe("amd")
    expect(hw.gpus[0]?.vramBytes).toBe(vramTotal)
    expect(hw.gpus[0]?.freeVramBytes).toBe(vramTotal - vramUsed)
    expect(hw.gpuBudgetBytes).toBe(Math.floor(vramTotal * 0.92))
  })

  test("CPU-only Linux sets gpuBudgetBytes to 0 and totalBudgetBytes to 80% of RAM", () => {
    const ramBytes = 32 * GIB
    const hw = detectHardware({
      platform: "linux",
      arch: "x64",
      totalmem: () => ramBytes,
      freemem: () => 24 * GIB,
      cpus: () => Array.from({ length: 8 }, () => ({ model: "Intel Xeon" })),
      execSync: () => {
        throw new Error("no gpu tools")
      },
    })

    expect(hw.unifiedMemory).toBe(false)
    expect(hw.gpus).toHaveLength(0)
    expect(hw.gpuBudgetBytes).toBe(0)
    expect(hw.totalBudgetBytes).toBe(Math.floor(ramBytes * 0.8))
    expect(hw.notes.some((n) => n.toLowerCase().includes("cpu-only"))).toBe(true)
  })
})
