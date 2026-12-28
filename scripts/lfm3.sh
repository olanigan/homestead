#!/usr/bin/env bash
# Run Liquid AI's LFM3 1.7B with a speculative-decoding drafter through Homestead.
# Usually called through make: `make help`. Background: docs/lfm3-drafters.md
#
# Written for the bash 3.2 that ships with macOS: no associative arrays, no mapfile.
# shellcheck disable=SC2016  # the ${} in the bun snippets below is JavaScript
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TARGET="${TARGET:-q4}"         # q4 (1.0 GB) | f16 (3.5 GB)
DRAFTER="${DRAFTER:-auto}"     # auto | dflash2 | dspark | none
PORT="${PORT:-9101}"           # model server
API_PORT="${API_PORT:-18765}"  # Homestead API
RUNS="${RUNS:-3}"
TASK="${TASK:-coding}"         # chat | coding | long-ctx
MODELS_DIR="$HOME/models"      # one of the folders `homestead discover` scans

HF=https://huggingface.co/LiquidAI

say()  { printf '%s\n' "$*"; }
ok()   { printf '  ok    %s\n' "$*"; }
warn() { printf '  warn  %s\n' "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }

homestead() { bun src/homestead.ts "$@"; }

# --- what to run -------------------------------------------------------------

chip() {
  if [ "$(uname -s)" = Darwin ]; then
    sysctl -n machdep.cpu.brand_string
  else
    uname -sm
  fi
}

# Liquid recommends DFlash2 for M5 and newer, DSpark for chips with less spare compute.
resolve_drafter() {
  [ "$DRAFTER" = auto ] || return 0
  local gen
  gen="$(chip | sed -n 's/^Apple M\([0-9][0-9]*\).*/\1/p')"
  if [ -n "$gen" ] && [ "$gen" -ge 5 ]; then DRAFTER=dflash2; else DRAFTER=dspark; fi
}

# Files are pinned to a revision and checksum so results stay reproducible.
select_files() {
  resolve_drafter
  case "$TARGET" in
    q4)  TARGET_FILE=LFM3-1.7B-QAD-Q4_0.gguf
         TARGET_SHA=43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452 ;;
    f16) TARGET_FILE=LFM3-1.7B-F16.gguf
         TARGET_SHA=b7ab8b69a85e4dfbf62cdfd0e02d7d051ed09f2c5b84c701771dddb073b85970 ;;
    *)   die "TARGET must be q4 or f16 (got '$TARGET')" ;;
  esac
  TARGET_URL="$HF/LFM3-1.7B-GGUF/resolve/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/$TARGET_FILE"
  MODEL="${TARGET_FILE%.gguf}"

  case "$DRAFTER" in
    dflash2) DRAFT_FILE=LFM3-1.7B-DFlash2-Q4_0.gguf
             DRAFT_SHA=21f902addbb3c402f022a63fc2b06f94393eccc091de3c9da7f61451ddd63707
             DRAFT_URL="$HF/LFM3-1.7B-DFlash2-GGUF/resolve/d061c25fbbc1c516a1e0ff077e0195bf860d2277/$DRAFT_FILE"
             DRAFT_MAX="${DRAFT_MAX:-15}" ;;
    dspark)  DRAFT_FILE=LFM3-1.7B-DSpark-Q4_0.gguf
             DRAFT_SHA=808008c748bb4f50b29c455ea4320cab1de84a5bda283e0c16d3a415161a4710
             DRAFT_URL="$HF/LFM3-1.7B-DSpark-GGUF/resolve/b97c93b75ee67b3dc0d59aa81f30026581e99475/$DRAFT_FILE"
             DRAFT_MAX="${DRAFT_MAX:-9}" ;;
    none)    DRAFT_FILE= ;;
    *)       die "DRAFTER must be auto, dflash2, dspark or none (got '$DRAFTER')" ;;
  esac
}

# --- checks ------------------------------------------------------------------

# Same lookup order as resolveLlamaBin() in src/engines/index.ts.
llama_help() {
  if command -v llama >/dev/null 2>&1; then llama serve --help 2>&1
  elif command -v llama-server >/dev/null 2>&1; then llama-server --help 2>&1
  else return 1
  fi
}

doctor() {
  local bad=0 help
  say "Checking this machine"
  ok "chip: $(chip)"
  if [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" != arm64 ]; then
    warn "not running natively on Apple silicon; expect slow inference"
  fi
  if command -v bun >/dev/null 2>&1; then ok "bun $(bun --version)"
  else warn "bun is missing (make lfm3-setup installs it)"; bad=1; fi

  if help="$(llama_help)"; then
    case "$help" in
      *draft-dflash2*) ok "llama.cpp supports DFlash2 and DSpark drafters" ;;
      *) warn "llama.cpp is too old for these drafters; need 1.2.0+: brew upgrade llama.cpp"; bad=1 ;;
    esac
  else
    warn "llama.cpp is missing (make lfm3-setup installs it)"; bad=1
  fi

  select_files
  ok "will use $MODEL with drafter: ${DRAFT_FILE:-none}"
  return "$bad"
}

# --- setup -------------------------------------------------------------------

sha256() {
  if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1"; else sha256sum "$1"; fi | cut -d' ' -f1
}

fetch() { # url file sha256
  local url="$1" dest="$MODELS_DIR/$2" want="$3"
  if [ -f "$dest" ]; then
    [ "$(sha256 "$dest")" = "$want" ] || die "$dest does not match the pinned checksum; move it away and rerun"
    ok "$2 already downloaded"
    return 0
  fi
  mkdir -p "$MODELS_DIR"
  # A finished .part (e.g. interrupted before the rename) must not be resumed: the server rejects it.
  if [ ! -f "$dest.part" ] || [ "$(sha256 "$dest.part")" != "$want" ]; then
    say "Downloading $2"
    curl -fL --retry 3 -C - -o "$dest.part" "$url"
  fi
  if [ "$(sha256 "$dest.part")" != "$want" ]; then
    rm -f "$dest.part"
    die "checksum mismatch for $2; the download was removed, please rerun"
  fi
  mv "$dest.part" "$dest"
  ok "$2 downloaded and verified"
}

fetch_selected() {
  select_files
  fetch "$TARGET_URL" "$TARGET_FILE" "$TARGET_SHA"
  [ -z "$DRAFT_FILE" ] || fetch "$DRAFT_URL" "$DRAFT_FILE" "$DRAFT_SHA"
}

brew_install() { # command formula
  command -v "$1" >/dev/null 2>&1 && return 0
  command -v brew >/dev/null 2>&1 || die "$1 is missing and Homebrew was not found; install it, then rerun"
  say "Installing $2 with Homebrew"
  brew install "$2"
}

setup() {
  brew_install bun oven-sh/bun/bun
  llama_help >/dev/null || brew_install llama llama.cpp
  doctor || die "fix the warnings above, then rerun make lfm3-setup"
  bun install --frozen-lockfile
  fetch_selected
  homestead discover >/dev/null
  homestead inspect "$MODEL" >/dev/null || die "Homestead did not register $MODEL"
  say "Ready. Next: make lfm3-serve"
}

# --- run ---------------------------------------------------------------------

need_files() {
  select_files
  [ -f "$MODELS_DIR/$TARGET_FILE" ] || die "$TARGET_FILE is missing; run: make lfm3-setup TARGET=$TARGET DRAFTER=$DRAFTER"
  [ -z "$DRAFT_FILE" ] || [ -f "$MODELS_DIR/$DRAFT_FILE" ] ||
    die "$DRAFT_FILE is missing; run: make lfm3-setup TARGET=$TARGET DRAFTER=$DRAFTER"
}

serving() { curl -fs -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; }

serve() {
  need_files
  ! serving || die "port $PORT is already serving a model; run make lfm3-stop, or set PORT"
  set -- "$MODEL" --port "$PORT" --detach --save
  [ -z "$DRAFT_FILE" ] || set -- "$@" --draft-model "$MODELS_DIR/$DRAFT_FILE" --draft-max "$DRAFT_MAX"
  [ -z "${CTX:-}" ] || set -- "$@" --ctx-size "$CTX"
  # Saved options merge with new ones, so start clean: DRAFTER=none must really mean none.
  homestead serve "$MODEL" --clear-saved >/dev/null
  homestead serve "$@"
}

api() {
  say "Homestead API: http://127.0.0.1:$API_PORT/v1   (Ctrl-C to stop)"
  homestead provider start --port "$API_PORT"
}

smoke() {
  select_files
  curl -fsS -m 300 "http://127.0.0.1:$API_PORT/v1/chat/completions" \
    -H 'content-type: application/json' \
    -d "{\"model\":\"$MODEL\",\"temperature\":0,\"max_tokens\":200,\"messages\":[{\"role\":\"user\",\"content\":\"Write a Python function that merges two sorted lists.\"}]}" |
    bun -e '
      const r = JSON.parse(await Bun.stdin.text()), t = r.timings ?? {}, m = r.choices[0].message
      console.log((m.content || m.reasoning_content || "").slice(0, 300).trim() + "\n")
      console.log(`speed:   ${t.predicted_per_second?.toFixed(1)} tok/s`)
      console.log(t.draft_n ? `drafter: active, ${t.draft_n_accepted}/${t.draft_n} drafted tokens accepted` : "drafter: NOT active")
    ' || die "no answer from the API on port $API_PORT; is make lfm3-api running?"
}

compare() {
  need_files
  [ -n "$DRAFT_FILE" ] || die "nothing to compare with DRAFTER=none"
  # `bench` starts its own server and replaces a running one for the same model.
  ! serving || die "stop the running model first: make lfm3-stop"
  out="$(mktemp -d)" # global: the EXIT trap runs after this function returns
  trap 'rm -rf "$out"' EXIT
  say "$MODEL on $(chip): $RUNS runs each, task '$TASK'"
  homestead bench "$MODEL" --task "$TASK" --runs "$RUNS" --json \
    --suite "LFM3 drafters" --label "no drafter" >"$out/plain.json"
  homestead bench "$MODEL" --task "$TASK" --runs "$RUNS" --json \
    --suite "LFM3 drafters" --label "$DRAFTER max=$DRAFT_MAX" \
    --draft-model "$MODELS_DIR/$DRAFT_FILE" --draft-max "$DRAFT_MAX" >"$out/draft.json"
  OUT="$out" NAME="$DRAFTER" bun -e '
    const read = async (f) => (await Bun.file(`${process.env.OUT}/${f}.json`).json()).results
    const [p, d] = [await read("plain"), await read("draft")]
    const row = (a, b, c) => console.log(`  ${a.padEnd(12)}${b.padStart(12)}${c.padStart(12)}`)
    row("", "tok/s", "accepted")
    row("no drafter", p.avgCompletionTps.toFixed(1), "-")
    row(process.env.NAME, d.avgCompletionTps.toFixed(1), d.draftAcceptanceRate === undefined ? "none" : `${(d.draftAcceptanceRate * 100).toFixed(0)}%`)
    const x = d.avgCompletionTps / p.avgCompletionTps
    console.log(`\n  ${x.toFixed(2)}x ${x > 1.05 ? "- the drafter helps here" : x < 0.95 ? "- the drafter is slower here; use DRAFTER=none" : "- no real difference here"}`)
  '
}

stop() {
  select_files
  homestead stop "$MODEL"
}

case "${1:-}" in
  doctor|setup|serve|api|smoke|compare|stop) "$1" ;;
  *) die "usage: scripts/lfm3.sh doctor|setup|serve|api|smoke|compare|stop" ;;
esac
