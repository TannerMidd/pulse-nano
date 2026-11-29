# Pulse Nano

A tiny, optional, offline **INT8 ONNX + FP32 multi-head** orchestration classifier for [Pi Pocket](https://github.com/TannerMidd/pi-pocket).

## v0.2.0 Highlights (`jhu-clsp/ettin-encoder-68m`)

- **Six built-in orchestration heads in one shared encoder:**
  - `run_outcome`: `completed` | `needs_input` | `blocked` | `unclear`
  - `stall_verdict`: `progressing` | `looping` | `stuck`
  - `relay_inbound`: `question` | `bug` | `feature` | `chat` | `spam` | `injection`
  - `relay_outbound`: `clean` | `secret`
  - `memory_worthy`: `yes` | `no`
  - `session_route`: pairwise relevance score in `[0, 1]`
- **Distilled from TypeSafe Jev** (`openrouter/~typesafe/jev-latest`) over 4,566 deduplicated examples (2,786 real redacted Pi Pocket session traces + 1,780 adversarial/edge-case examples) with KL soft-label distillation and post-hoc per-head temperature calibration.
- **Selective Dynamic INT8 quantization** (embeddings + `Wqkv` + `Wi` in INT8; GeGLU `Wo`, attention MatMuls, and all 6 heads in FP32):
  - **FP32 PyTorch ↔ INT8 ONNX parity:** `0.99614` cosine
  - **Node CPU latency (4 threads, uncached):** P50 **24.8 ms** (~36.5 q/s), P95 **47.7 ms**
  - **Total verified bundle size:** **117.26 MB** (`backbone.int8.onnx` 101.74 MB + `heads.fp32.bin` 12.09 MB + tokenizer)
  - **Golden suite:** **14 / 14 PASS**

## Usage in Pi Pocket

Open **Menu → Providers → Classifier model** and click **Download (~117 MB)** under **Pulse Nano (Local CPU)**. Pi Pocket downloads the files from GitHub Releases into `~/.pi-pocket/models/pulse-nano/`, verifies every file against `manifest.json` SHA-256 digests, and runs inference locally on CPU with zero network calls.
