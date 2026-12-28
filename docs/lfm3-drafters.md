# LFM3 1.7B with speculative-decoding drafters

How to run Liquid AI's LFM3 1.7B with a drafter through Homestead, what was verified, and what is still open. Researched 27 December 2026; versions and vendor claims below date from then.

**Status:** works through llama.cpp 1.2.0 or later. Verified on Linux CPU. **Not yet run on a Mac**, so whether a drafter speeds up your MacBook is still an open question. `make lfm3-compare` answers it.

## Run it on a Mac

```bash
make lfm3-doctor    # check chip, bun, llama.cpp; changes nothing
make lfm3-setup     # install what is missing, download about 1.3 GB, verify checksums
make lfm3-compare   # speed with and without the drafter
make lfm3-serve     # start in the background, remember the options
make lfm3-api       # OpenAI-compatible API on :18765 (keeps the terminal)
make lfm3-smoke     # second terminal: one request; says whether the drafter was used
make lfm3-stop
```

Point agents at `http://127.0.0.1:18765/v1` with model `LFM3-1.7B-QAD-Q4_0`.

| Option | Values | Default |
|---|---|---|
| `TARGET` | `q4` (1.0 GB), `f16` (3.5 GB) | `q4` |
| `DRAFTER` | `auto`, `dflash2`, `dspark`, `none` | `auto`: DFlash2 on M5 and newer, otherwise DSpark |
| `DRAFT_MAX` | tokens drafted per step | 15 for DFlash2, 9 for DSpark |
| `CTX` | context size | Homestead's default, 32768 |
| `TASK`, `RUNS` | `chat`, `coding`, `long-ctx`; a count | `coding`, 3 |

Use the same `TARGET` and `DRAFTER` for setup, compare and serve. If compare shows the drafter is slower, serve with `DRAFTER=none`.

## Which engine can do what

```
LFM3 1.7B + drafter on Apple silicon
├─ llama.cpp >= 1.2.0   model yes, drafter yes   <- what Homestead uses
├─ mlx-lm               model no                 <- Homestead's MlxAdapter runs this
├─ mlx-vlm 0.8.6        model yes, drafter no
└─ lfm3-metal           model yes, drafter yes; M5+ only, no HTTP server documented
```

- **mlx-lm** 0.32.2 has no `lfm3` model file. Liquid's docs point to ml-explore/mlx-lm#2016.
- **mlx-vlm** 0.8.6 has an `lfm3` model and a `dflash2` drafter module, but its loader only recognises the architecture `DFlash2DraftModel`. Liquid's checkpoint declares `DFlash2DraftLfm3`. Liquid's docs list text drafters as unsupported there. This was read from source, not run.
- **lfm3-metal** is Liquid's own engine and the source of its headline speeds. Its only documented Mac entry point is `chat.py`.

## Expected speed

| Setup | Without | With | Source |
|---|---|---|---|
| lfm3-metal, M5 Max, 4-bit, DFlash2 | 400 tok/s | 1,353 tok/s | Liquid, reported by GazeWire |
| llama.cpp, M5 Max, F16, DSpark | 128 | 239 | Liquid's DSpark GGUF card |
| llama.cpp, M5 Max, Q4_0, DSpark | - | no speedup | same card |
| DGX Spark, DFlash2 | 103 | 170 | @JRB_AI on X; engine not seen |
| llama.cpp, 2-core Linux VM, Q4_0, DFlash2 | 9.5 | 5.0 | measured here, one run |
| llama.cpp, 2-core Linux VM, Q4_0, DSpark | 9.6 | 6.5 | measured here, one run |

llama.cpp checks one chain of drafted tokens; Liquid's engine checks a tree and accepts more per step. Do not expect lfm3-metal numbers from llama.cpp. The VM rows only show that a drafter can cost more than it saves when compute is scarce.

A higher F16 speedup does not make F16 the faster choice: compare absolute tok/s against Q4_0 without a drafter.

## What this change added

| Behaviour | Where |
|---|---|
| `--draft-max` on `serve` and `bench`; `--draft-model` on `bench` | `src/cli/index.ts`, `applyDraftOptions` |
| llama.cpp `--spec-draft-n-max`, mlx-lm `--num-draft-tokens` | `buildLlamaArgs` in `src/engines/index.ts`, `buildMlxArgs` in `src/engines/mlx.ts` |
| A running server records its launch options; a respawn reuses them | `ServingProcess.serveOptions`, `src/provider/serve-model.ts` |
| A chosen context size or profile no longer counts as drift | `isStaleProcess` in `src/engines/index.ts` |
| `serve --save` / `--clear-saved`, also used when an API request starts the model | `src/core/serve-defaults.ts`, stored in `~/.homestead/serve-defaults.json` |
| Drafted and accepted token counts in response events and benchmarks | `src/provider/proxy.ts`, `src/benchmarks/service.ts` |

Precedence: options typed now, then saved options. An explicit `--profile` also replaces the saved context size, cache types, flash attention, GPU layers and parallel slots. `bench` ignores saved options so that a run measures exactly what its flags say.

**The bug this fixed:** the first API request to a model served with `--ctx-size 8192` or `--profile coding` restarted it with bare defaults, dropping the drafter without any message. Models started by an API request never had a drafter at all.

## Things that are easy to get wrong

- **Drafter type:** llama.cpp 1.2.0 detects DFlash2 or DSpark from the file, so Homestead passes no `--spec-type`. Older builds reject these drafters.
- **Draft length:** llama.cpp defaults to 3. DFlash2 is trained for 15, DSpark for 9.
- **Pairing:** a drafter only works with the model it was trained for. These two are for LFM3 1.7B only.
- **`bench` replaces a running server** for the same model, because PID files are keyed by model.
- **`~/models` must hold real files.** The GGUF scanner skips symlinks.
- **Several quantizations in one Hugging Face cache repo** share one registry entry, and the alphabetically first file is served. The script downloads to `~/models` to avoid this.
- **`bun test` needs the project scripts.** Plain `bun test tests/e2e` hits bun's 5-second limit; `bun run test:e2e` does not. E2E tests run `dist/`, so run `bun run build:ts` first.

## Next steps

1. **Measure on the MacBook.** Run `make lfm3-compare` for `TARGET=q4` and `TARGET=f16`, with both drafters. Record chip, macOS version and results in the table above. *Done when* the `auto` choice in `scripts/lfm3.sh` is backed by our own numbers.
2. **Mark drafters as drafters.** `discover` lists them as normal models and `/v1/models` offers them to agents; serving one crashes. Their GGUF architecture is `dflash`, already in `metadata.architecture`. *Done when* they carry a `drafter` tag, `serve` refuses them with a clear message, and `/v1/models` hides them.
3. **Show errors from detached servers.** With `--detach`, output is discarded, so a crash reports `(no stderr)`. *Done when* it goes to a log file under `~/.homestead` and its tail appears in the error.
4. **Accept a model name for `--draft-model`**, resolved through the registry. Today llama.cpp needs a file path.
5. **Default the draft length from the file.** The GGUF stores the trained block size as `dflash.block_size`. Check how it maps to draft length: DFlash2's block is 16, including one verified token.
6. **Add drafter fields to the web UI.** The server already accepts `draftModel` and `draftMax` for serve and bench; the forms do not send them.
7. **MLX, once upstream supports it.** Recheck mlx-lm#2016 and the mlx-vlm loader. mlx-vlm's server has `--draft-model`, `--draft-kind` and `--draft-block-size`.
8. **lfm3-metal adapter**, only if the Mac is an M5 or newer and step 1 shows llama.cpp is not fast enough. It would need its own HTTP server.

## Branches checked

There were no open pull requests on 27 December 2026. Branches with commits not on `main`:

| Branch | Relevance |
|---|---|
| `feat/inference-tps-benchmarking` | Adds `draft_model` to the Homesteadfile format. The only unmerged drafter work; 24 commits behind |
| `feat/tps-optimization-and-benchmarking` | Its drafter flag is already on `main` |
| `feat/s1-systemone-adapters` | Unrelated; contained in the first branch |
| `ccr-0f9f99c8-jjgv4a` | Unrelated: SystemOne and arena fixes, up to date with `main` |

## How it was verified

Homestead ran llama.cpp 1.2.0 (commit `7b923e6`) with the real weights:

- DFlash2 and DSpark both loaded. On one 200-token greedy prompt, output was identical with no drafter, DFlash2 and DSpark.
- The drafter stayed active through the API after a custom context size, after `--profile coding`, and when an API request started the model.
- `scripts/lfm3.sh` ran under bash 3.2.57, the version macOS ships, with faked M1 to M10 chip names. Homebrew installs and Metal were not exercised.

## Sources

- [LFM3-1.7B docs](https://docs.liquid.ai/lfm/models/lfm3-1.7b), [speculative decoding](https://docs.liquid.ai/lfm/key-concepts/speculative-decoding), [MLX guide](https://docs.liquid.ai/deployment/on-device/mlx)
- Model files: [GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF), [DFlash2 drafter](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF), [DSpark drafter](https://huggingface.co/LiquidAI/LFM3-1.7B-DSpark-GGUF). License: LFM Open License v1.0; check its terms before commercial use.
- [lfm3-metal](https://github.com/Liquid4All/lfm3-metal), [llama.cpp speculative decoding](https://github.com/ggml-org/llama.cpp/blob/v1.2.0/docs/speculative.md)
- [GazeWire on the DFlash2 release](https://gazewire.com/technology-innovation/liquid-ai-ships-dflash2-drafters-claiming-4-5x-faster-lfm3-on-phones)
