import { execSync } from "node:child_process"

export type ProcessMemoryExec = (cmd: string) => string

function defaultExec(cmd: string): string {
  return execSync(cmd, {
    encoding: "utf8",
    timeout: 2000,
    stdio: ["ignore", "pipe", "ignore"],
  })
}

/**
 * Return the resident set size (RSS) of a live process in megabytes,
 * rounded to one decimal place, or `undefined` if the PID is invalid
 * or cannot be inspected.
 */
export function getProcessRssMb(
  pid: number,
  exec: ProcessMemoryExec = defaultExec,
): number | undefined {
  if (!Number.isInteger(pid) || pid <= 0) return undefined
  try {
    const raw = exec(`ps -o rss= -p ${pid}`).trim()
    if (!raw) return undefined
    const token = raw.split(/\s+/)[0]
    if (!token || !/^\d+$/.test(token)) return undefined
    const kb = Number.parseInt(token, 10)
    if (!Number.isFinite(kb) || kb <= 0) return undefined
    return Math.round((kb / 1024) * 10) / 10
  } catch {
    return undefined
  }
}
