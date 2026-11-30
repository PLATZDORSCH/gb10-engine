# gb10-engine

A purpose-built LLM inference engine for the **NVIDIA GB10 (DGX Spark)**, written in **Zig** with hand-written **CUDA kernels** and an **OpenAI-compatible HTTP server**. Optimized for single-request latency.

It supports three models: **Qwen3.5-9B**, **Bonsai 2 27B** (ternary) and **Inkling-2-Mini** (MoE with looped layers). Compared with vLLM or the llama.cpp fork it is on par to 20 % faster, depending on the model. See [Results](#5-results).

**Contents**

- [Quick start](#quick-start)
- [Requirements](#requirements)
- [Installation](#installation)
- [Supported models and where they live](#supported-models-and-where-they-live)
- [Starting the server](#starting-the-server)
- [Using the API](#using-the-api)
- [All server options](#all-server-options)
- [Environment variables](#environment-variables)
- [Other commands](#other-commands)
- [Tests](#tests)
- [Running the benchmarks yourself](#running-the-benchmarks-yourself)
- [Project layout](#project-layout)
- [Design, results and lessons learned](#design-results-and-lessons-learned)

---

## Quick start

```bash
cd gb10-engine
zig build                                    # builds zig-out/bin/gb10-engine (kernels included)
export MODELS=/path/to/models                # see "Supported models"

# Qwen3.5-9B, fastest mode (FP8 + MTP)
./zig-out/bin/gb10-engine serve --model-dir $MODELS/Qwen3.5-9B --weights fp8

# in a second terminal
curl -s http://127.0.0.1:8042/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-9b","messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'
```

After about 15 s the server prints `serving qwen3.5-9b on http://127.0.0.1:8042`.

---

## Requirements

| | Version | Notes |
|---|---|---|
| GPU | NVIDIA GB10 (`sm_121a`) | The kernels are built for this architecture only. |
| Operating system | Linux (aarch64) | tested on DGX OS / Ubuntu |
| NVIDIA driver | 580.x | tested with 580.178 |
| CUDA Toolkit | 13.0 | `nvcc` at `/usr/local/cuda/bin/nvcc`, and cuBLAS 13 |
| Zig | **0.17.1** | exactly this version (`minimum_zig_version` in `build.zig.zon`) |
| Python 3 | optional | only for benchmarks, reference data and the end-to-end test |

No external Zig packages are needed. At run time the binary loads only `libcuda` (driver) and `libcublas`.

**Memory:** the models need roughly 7 GB (Bonsai) to 20 GB (Inkling, 9B in bf16) of GPU memory plus caches; the 9B adds a 16 GiB prefix cache by default. Stop other large GPU processes (for example a vLLM container) first, otherwise memory runs out and measurements are distorted.

---

## Installation

```bash
# 1. Install Zig 0.17.1 (for example: unpack the archive and add it to PATH)
#    https://ziglang.org/download/
zig version          # must print 0.17.1

# 2. Check CUDA 13
/usr/local/cuda/bin/nvcc --version
nvidia-smi

# 3. Build
cd gb10-engine
zig build                        # default: optimized (-Ofast)
# zig build -Doptimize=safe      # with runtime safety checks, for debugging
```

The result is `zig-out/bin/gb10-engine`. The build compiles all kernels in `kernels/` with
`nvcc -arch=sm_121a --fmad=false -O3 -cubin` and embeds the `cubin` in the binary. If `nvcc` lives elsewhere, adjust its path in `build.zig`.

---

## Supported models and where they live

The models can live in any directory; this guide calls it `$MODELS`. Download them with the Hugging Face client (`pip install -U huggingface_hub`):

```bash
export MODELS=/path/to/models
hf download Qwen/Qwen3.5-9B                       --local-dir $MODELS/Qwen3.5-9B
hf download thinkingmachines/Inkling-2-Mini       --local-dir $MODELS/Inkling-2-Mini
hf download ProCreations/Ternary-Bonsai-2-27B-MTP --local-dir $MODELS/Bonsai-2-27B-MTP
```

For Bonsai, the GGUF file `Ternary-Bonsai-2-27B-PQ2_0-MTP-Q8_0.gguf` is all you need. The base model is from [prism-ml](https://huggingface.co/prism-ml); the MTP head is from the community repository [ProCreations/Ternary-Bonsai-2-27B-MTP](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-MTP). The engine does not use the repository's other files (Windows runtime, reports).

The model is chosen with `--model-dir`; the engine recognizes it from the directory's contents:

- A `config.json` with `model_type: qwen3_5` means **Qwen3.5**.
- No `config.json` but a GGUF file means **Bonsai**.
- Any other `config.json` is treated as **Inkling-2**.

| Model | Directory (example) | Required files | Served name |
|---|---|---|---|
| **Qwen3.5-9B** | `$MODELS/Qwen3.5-9B` | `config.json`, `model.safetensors-*-of-*.safetensors` + `model.safetensors.index.json` (bf16, includes the MTP head), `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` | `qwen3.5-9b` |
| **Bonsai 2 27B** | `$MODELS/Bonsai-2-27B-MTP` | one GGUF file, preferably with "MTP" in its name: `Ternary-Bonsai-2-27B-PQ2_0-MTP-Q8_0.gguf` (contains weights, MTP head, tokenizer and Hadamard signs) | `bonsai-2-27b` |
| **Inkling-2-Mini** | `$MODELS/Inkling-2-Mini` | `config.json`, `model-00001-of-00001.safetensors`, `mtp.safetensors` (DSpark drafter), `tokenizer.json`, `tiktoken/tokenizer.model`, `tokenizer_config.json` | `inkling-2-mini` |

Model details:

| | Qwen3.5-9B | Bonsai 2 27B | Inkling-2-Mini |
|---|---|---|---|
| Architecture | 32 layers, Gated DeltaNet + full attention in every 4th layer | like Qwen3.5, 64 layers, larger dimensions (Qwen3.8-27B) | 24 layers, layers 6–17 run three times (48 visits), MoE with 128 experts / top-8 |
| Weights | bf16; optionally FP8 (E4M3, one scale per 128 weights), created at load time | ternary PQ2_0 (2.13 bits), MTP head Q8_0 | experts NVFP4 (layers 0–19) and MXFP8 (20–23), everything else bf16 |
| Drafter | the model's MTP head | MTP head (Q8_0) | DSpark (3 layers, block size 8, Markov RNN head) |
| Prefix cache | yes | yes | no |
| CUDA graphs | yes | yes | no (PDL yes) |

Without `--model-dir`, `serve` uses the path compiled into the code, `/opt/vllm/models/Inkling-2-Mini` (the location on the development machine). On other systems, always pass `--model-dir`. Tests that need a model read their paths from build options: `zig build test -Dmodel-dir=$MODELS/Inkling-2-Mini -Dqwen-model-dir=$MODELS/Qwen3.5-9B`.

Other models are not supported: the kernels are tailored to the dimensions and formats of these three models. Qwen3.5 and Bonsai share one code base, parameterized by model dimensions.

---

## Starting the server

```bash
# Inkling-2-Mini
./zig-out/bin/gb10-engine serve --model-dir $MODELS/Inkling-2-Mini

# Qwen3.5-9B, exact (bf16) or fast (fp8)
./zig-out/bin/gb10-engine serve --model-dir $MODELS/Qwen3.5-9B
./zig-out/bin/gb10-engine serve --model-dir $MODELS/Qwen3.5-9B --weights fp8

# Bonsai 2 27B
./zig-out/bin/gb10-engine serve --model-dir $MODELS/Bonsai-2-27B-MTP

# Reachable from other machines, different port
./zig-out/bin/gb10-engine serve --model-dir $MODELS/Qwen3.5-9B --weights fp8 --host 0.0.0.0 --port 8090

# Without the drafter (plain decoding)
./zig-out/bin/gb10-engine serve --model-dir $MODELS/Bonsai-2-27B-MTP --draft-tokens 0
```

Time until ready: Inkling ~13–16 s, Qwen3.5-9B ~13–15 s, Bonsai ~14–19 s (5 s for the weights, then setting up caches and graphs). The engine serves requests one at a time: one active request, the others wait in a queue.

---

## Using the API

Endpoints: `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `POST /tokenize`, `POST /detokenize`, `GET /health`, `GET /metrics`.

**Chat:**

```bash
curl -s http://127.0.0.1:8042/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini",
  "messages": [{"role": "user", "content": "Explain speculative decoding in three sentences."}],
  "max_tokens": 300,
  "temperature": 0.7
}'
```

For reasoning models, the response returns the reasoning separately in `reasoning_content` and the answer in `content`.

**Streaming:**

```bash
curl -N http://127.0.0.1:8042/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3.5-9b", "stream": true,
  "messages": [{"role": "user", "content": "Count to ten."}]
}'
```

**With the official OpenAI client (Python):**

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8042/v1", api_key="unused")
r = client.chat.completions.create(
    model="bonsai-2-27b",
    messages=[{"role": "user", "content": "Write a haiku about memory bandwidth."}],
    max_tokens=200,
)
print(r.choices[0].message.content)
```

Supported parameters include `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `seed`, `stop`, `max_tokens`, `logprobs`/`top_logprobs`, `tools` (tool calls) and the reasoning controls of the chat templates. Missing sampling parameters fall back to the model's defaults (for Bonsai, for example, temperature 1.0, top_p 0.95, top_k 20).

---

## All server options

`./zig-out/bin/gb10-engine serve --help` shows the current list.

| Option | Default | Effect |
|---|---|---|
| `--host ADDR` | `127.0.0.1` | address the server listens on |
| `--port N` | `8042` | port |
| `--model-dir DIR` | `/opt/vllm/models/Inkling-2-Mini` | model directory, selects the model (always pass it, see above) |
| `--model-name NAME` | per model | name under which the model appears in the API |
| `--default-max-tokens N` | `8192` | `max_tokens` for requests that give none |
| `--max-context N` | `262144` | context window in tokens |
| `--draft-tokens N` | 3 (Qwen, Bonsai) / 7 (Inkling) | most drafts per cycle, `0` disables the drafter; Inkling allows at most 7 |
| `--fixed-draft` | off | always draft `--draft-tokens` tokens instead of adapting the length |
| `--prefix-cache-mib N` | `16384` | Qwen/Bonsai: memory for reusing earlier prompt prefixes, `0` = off |
| `--weights bf16\|fp8` | `bf16` | Qwen3.5-9B: FP8 copies of the weights for decoding (faster, slightly approximate); no effect for Bonsai and Inkling |
| `--activations int8\|f32` | `int8` | Bonsai: int8 activations as in the llama.cpp fork, or fp32 |
| `--prefill-chunk N` | 1024 / 8192 / 2048 | prompt tokens per forward pass (Qwen / Bonsai / Inkling) |
| `--no-graphs` | off | Qwen/Bonsai: launch kernels one by one instead of using CUDA graphs |
| `--fake-engine`, `--fake-script`, `--fake-delay-ms`, `--fake-loop` | – | test mode without a model: replays given token sequences |

---

## Environment variables

For comparisons and debugging; not needed in normal operation.

| Variable | Effect |
|---|---|
| `QWEN_NO_PDL=1` | Qwen/Bonsai: disable Programmatic Dependent Launch |
| `QWEN_OLD_ATTN=1` | Qwen/Bonsai: previous attention prefill kernel |
| `INK_NO_PDL=1` | Inkling server: disable PDL |
| `INK_SPLIT_PREFILL=1` | Inkling: prefill attention on the reference-faithful split kernels instead of `attn_prefill` (slower, but in vLLM's summation order) |
| `INK_MOE_UNTILED=1` | Inkling: previous, untiled expert kernels for prefill |
| `INK_EXACT_LINEAR=1` | Inkling: decode projections with the exact reference summation chain instead of a split K sum |

---

## Other commands

```
gb10-engine <command>

  serve        OpenAI-compatible HTTP server
  tokenize     print the token ids of a text, or check the tokenizer against golden files
  qwen-gen     Qwen/Bonsai: generate from recorded prompts (speed, drafting)
  qwen-check   Qwen/Bonsai: compare with recorded reference outputs
  check        Inkling: compare with recorded reference outputs (--profile for per-stage times)
  bonsai-test  Bonsai: check the ternary kernels against fp64 references, --profile / --bench
  attn-test    Inkling: attention against the reference, consistency, benchmark
  moe-test     Inkling: check the MoE path; "moe-test bench" measures 1 to 2048 tokens
  trunk-test   Inkling: trunk kernels against the reference
  dspark-test  Inkling: drafter and sampler against the reference; "dspark-test bench"
  lin-test     bf16 projection on files; "lin-test --bench <w.bin>" times the decode shapes
  weights      inspect a safetensors file
  gguf         inspect a GGUF file, --sums checks the device copies
  probe        measure chip properties (FP4 MMA layout, read rate)
```

Examples:

```bash
# Qwen 9B: accuracy against vLLM references, with FP8
./zig-out/bin/gb10-engine qwen-check $MODELS/Qwen3.5-9B tests/golden/qwen_vllm/medium_600.json --fp8

# Bonsai: greedy with 0 and 2 drafts, compared with the fork's golden outputs
./zig-out/bin/gb10-engine qwen-gen $MODELS/Bonsai-2-27B-MTP/Ternary-Bonsai-2-27B-PQ2_0-MTP-Q8_0.gguf \
  tests/golden/bonsai_llamacpp/code.json --max-tokens 64 --draft 0,2

# Inkling: accuracy and time per stage
./zig-out/bin/gb10-engine check $MODELS/Inkling-2-Mini tests/golden/model/medium_600.json --profile
```

---

## Tests

```bash
zig build test                      # unit tests (tokenizer, chat templates, parsers, sampler, ...)
zig build test-e2e                  # HTTP server end to end with the fake engine (Python 3)
./zig-out/bin/gb10-engine attn-test
./zig-out/bin/gb10-engine trunk-test
./zig-out/bin/gb10-engine dspark-test
./zig-out/bin/gb10-engine moe-test
./zig-out/bin/gb10-engine bonsai-test $MODELS/Bonsai-2-27B-MTP/Ternary-Bonsai-2-27B-PQ2_0-MTP-Q8_0.gguf
```

Reference data lives in `tests/golden/`. The scripts in `tools/` create it from the original implementations: Python with `torch`, `transformers`, `tokenizers` and `safetensors`, and vLLM and the llama.cpp fork.

Known deviation: `moe-test` reports 12 values in the MoE activation quantization that differ from the reference. This predates all optimizations described here.

---

## Running the benchmarks yourself

```bash
# start the server (see above), then:
python3 tools/bench_openai.py http://127.0.0.1:8042 --model qwen3.5-9b --runs 3 --json bench/my_run.json
```

The script measures four cases with 512 output tokens each: an essay (temperature 0), code (temperature 0), an essay (temperature 1) and a long prompt (~4500 tokens). It reports time to first token, generation tokens/s and total tokens/s. The same command works against any OpenAI-compatible server (vLLM, llama.cpp), which is how the comparisons below were made.

```bash
# multi-turn chat (prefix cache): time to first token per turn
python3 tools/bench_turns.py http://127.0.0.1:8042 --model bonsai-2-27b --no-think
```

For clean measurements:

- No other requests on the same GPU; with shared containers, check their logs.
- Wait a moment after stopping large GPU processes.
- Compare several runs: the draft acceptance rate varies with the generated text by more than 10 %.

Saved results are in `bench/`.

---

## Project layout

```
build.zig, build.zig.zon     build (Zig + nvcc), no external packages
kernels/                     CUDA kernels (one translation unit, kernels.cu)
  common.cuh                 PDL macros, FP4 MMA, helpers
  qwen.cu, qwen_dims.cuh     Qwen3.5/Bonsai: template, included twice with different dimensions
  bonsai.cu                  ternary kernels (GEMV, int8, prefill GEMM, Hadamard)
  attention.cu, trunk.cu,    Inkling: attention, mixes/controllers,
  moe.cu, dspark.cu          experts, drafter
src/
  main.zig, frontend_cli.zig commands and server startup
  http.zig, openai.zig       HTTP server and OpenAI API
  engine.zig                 engine for Inkling (scheduler, drafting, draft-length control)
  model/                     Inkling model (attention, MoE, projections, weights)
  dspark.zig                 Inkling drafter
  qwen/                      Qwen3.5/Bonsai: engine, model, MTP, CUDA graphs, prefix cache, chat
  chat/                      chat format, rendering, response parsers
  tokenizer/                 tokenizer (BPE, Unicode)
  sampler.zig                sampling and verification on the GPU
  safetensors.zig, gguf.zig  model loaders
  cuda.zig, cublas.zig       CUDA driver API and cuBLAS from Zig
tests/golden/                reference data
tools/                       benchmarks, golden-data generation (Python)
bench/                       saved benchmark results
```

---

# Design, results and lessons learned

As of November 30, 2026. All numbers were measured on a single NVIDIA GB10 (DGX Spark), with the same benchmark script for every engine, for a single request (single-user latency, not batch throughput).

---

## 1. What this is about

This is a custom LLM inference engine tailored to exactly one piece of hardware and a few models, instead of doing everything a little. The goal was to be faster than the standard engines (vLLM, llama.cpp) for a single request, through an OpenAI-compatible endpoint so that every existing client works.

The engine runs three very different models:

| Model | Type | Weights | Special features |
|---|---|---|---|
| **Qwen3.5-9B** | dense, hybrid of Gated DeltaNet (linear attention) and full attention | bf16 (~17 GB) or FP8 | built-in MTP head for speculative decoding |
| **Bonsai 2 27B** | Qwen3.8-27B, trained ternary | PQ2_0, 2.13 bits per weight (6.65 GB) + Q8_0 MTP head | Hadamard-rotated weights, GGUF format |
| **Inkling-2-Mini** | mixture of experts with looped layers | experts NVFP4/MXFP8, rest bf16 (19.5 GB) | 48 layer passes per token, its own drafter (DSpark) |

---

## 2. The hardware: NVIDIA GB10

- 48 streaming multiprocessors, architecture `sm_121a` (Blackwell)
- 128 GB of memory shared by CPU and GPU (unified memory, LPDDR5X)
- Practically achievable memory bandwidth: ~240–250 GB/s
- Native tensor-core instructions for bf16, FP8, MXFP8 and NVFP4 (block-scaled FP4)

The defining property: **bandwidth is scarce relative to compute.** When generating (decode), every active weight must be read from memory once per token. Speed is therefore almost entirely determined by "bytes per token ÷ 240 GB/s". Nearly every optimization is about either reading fewer bytes or truly saturating the available bandwidth.

---

## 3. Technology stack and packages

### At run time

| Component | Version | Used for |
|---|---|---|
| **Zig** | 0.17.1 | the whole engine: server, scheduler, model logic, loaders, tokenizer, sampler, chat templates |
| **Zig standard library** | – | HTTP, JSON, threads, files. **No external Zig packages** (`build.zig.zon` has no dependencies) |
| **CUDA Driver API** (`libcuda`) | driver 580.178 | loading and launching kernels, memory, streams, CUDA graphs. Called directly from Zig, without the CUDA runtime |
| **cuBLAS** (`libcublas`) | CUDA 13.0 | only for large matrix products in prefill (long prompts), where it is measurably faster than custom kernels |
| **Custom CUDA kernels** | nvcc 13.0, `-arch=sm_121a` | all decode kernels, attention, MoE, quantization, sampling. Compiled into a `cubin` and embedded in the Zig binary |

**Not** used at run time: Python, PyTorch, Triton, FlashAttention, TensorRT, CUTLASS, Transformers, Jinja. The result is **a single binary** that dynamically loads only the CUDA driver and cuBLAS.

### Only for tests and reference data (not at run time)

- **Python** with `torch`, `numpy`, `transformers`, `tokenizers`, `safetensors`: produce reference values (golden data) from the original implementations.
- **vLLM** (in the Docker image `vllm/vllm-openai:inkling-2-mini`) as reference and benchmark opponent for Inkling and Qwen.
- **llama.cpp fork** (from the Bonsai demo package) as reference and opponent for Bonsai.
- **Nsight Systems** (`nsys`) for kernel profiles.

### Size

- ~27,700 lines of Zig (including tests and tools)
- ~6,200 lines of CUDA in custom kernels
- Load time: Inkling is ready after ~13–16 s (vLLM needed ~95 s for the weights alone), the 9B after ~13 s.

---

## 4. What the engine does

### Server and API
- **OpenAI-compatible HTTP server** (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/health`, `/metrics`) with streaming (SSE), logprobs and top logprobs.
- **Tool calls and reasoning output** parsed natively per model (own parsers for the Qwen and Inkling formats).
- **Chat templates re-implemented natively in Zig** instead of executing Jinja, including reasoning levels and tool arguments, checked against the original templates with golden tests (for example 89 cases for the Qwen3.8 variant).
- **Own tokenizer** (BPE including Unicode normalization and pre-tokenizer), token ids identical to the original.

### Loading models
- **safetensors loader** with parallel `O_DIRECT` reads straight into GPU-addressable memory.
- **GGUF loader** for Bonsai, including metadata (Hadamard signs, tokenizer) and repacking of the ternary weights for the custom kernels.
- Weights are stored aligned to 256 bytes (see lesson 3).

### Generation
- **Speculative decoding with exact verification**: a small drafter proposes several tokens, the large model checks them all in one step. The verification rule guarantees that the output has **exactly the same distribution** as without the drafter, also at temperature > 0. With greedy decoding the output is identical token for token, with and without drafts.
  - Qwen and Bonsai: the model's MTP (multi-token prediction) head.
  - Inkling: DSpark, a dedicated 3-layer block drafter with a Markov RNN head that reads hidden states from four points of the target model.
- **Adaptive draft length**: the engine keeps measuring how often drafts are accepted and what a cycle costs, and picks the draft length with the most expected tokens per second at each step.
- **Prefix caching**: shared conversation prefixes (system prompt, earlier turns) are reused. In multi-turn chat the first token arrives after ~0.2 s from the second turn on.
- **Sampling on the GPU**: temperature, top-k, top-p, min-p, repetition/frequency/presence penalties; a candidate fast path instead of sorting the whole vocabulary (verify 0.09 instead of 3.1 ms).

### Execution on the GPU
- **Custom GEMV kernels for decoding** (matrix × few vectors), designed for maximum memory bandwidth.
- **Tensor-core kernels for every format**: bf16, FP8, NVFP4 (the GB10's native block-scaled FP4 MMA), MXFP8, ternary PQ2_0.
- **CUDA graphs** (Qwen/Bonsai): a decode step is recorded once and then replayed as a whole; positions live in device memory so the graph can be reused.
- **Programmatic Dependent Launch (PDL)**: the next kernel starts while the previous one is finishing and can, for example, already prefetch weights.
- **Kernel fusion**: for example norm + Hadamard rotation + quantization in one kernel; several projections with the same input in one launch.
- **Custom prefill kernels**: a flash-attention-style kernel for long prompts, a tensor-core kernel for ternary weights, a tiled FP4 expert kernel.

### Verification
- **Golden tests** against the original implementations at every level: single kernels against fp64 or scalar computation, whole layers against recorded intermediate values of the reference, whole models against the reference's logprobs.
- **Bit-identity regression**: after every change the 9B must produce byte-for-byte the same outputs as the stored baseline.
- **Invariance tests**: the same bits regardless of how many rows are computed together (otherwise speculative decoding would change the output).

---

## 5. Results

### 5.1 Qwen3.5-9B vs. vLLM

Tokens/s, 512 output tokens, median of 3 runs. Cases: essay (temperature 0), code (temperature 0), essay (temperature 1), long prompt (4426 tokens).

| Mode | vLLM | this engine | Difference |
|---|---|---|---|
| bf16, no MTP | 12.6 / 12.6 / 12.6 / 12.5 | 14.2 / 14.2 / 14.3 / 14.0 | **+13 %** |
| FP8, no MTP | 22.2 / 22.2 / 22.1 / 21.8 | 26.7 / 26.6 / 26.8 / 25.8 | **+20 %** |
| bf16 with MTP | 21.5 / 29.5 / 20.7 / 20.7 | 23.6 / 27.3 / 22.3 / 22.7 | +8 to +10 %, code −7 % |
| FP8 with MTP | not measured | 39.6 / 43.5 / 39.0 / 39.1 | – |

| Time to first token, 4426 tokens | vLLM | this engine |
|---|---|---|
| bf16 | 1.04 s | 1.00 s |
| FP8 | **0.84 s** | 1.00 s (prefill runs in bf16 here) |

This engine's 9B decode runs at the chip's bandwidth limit (~250 GB/s).

### 5.2 Bonsai 2 27B (ternary) vs. the llama.cpp fork

vLLM does not support the ternary format; the comparison is with the fork that ships with the model. This engine uses int8 activations, as the fork does. Tokens/s.

| | Fork | this engine | Difference |
|---|---|---|---|
| No MTP: essay | 28.8 | 27.9 | −3 % |
| No MTP: code | 28.7 | 27.9 | −3 % |
| No MTP: essay, temperature 1 | 28.7 | 27.9 | −3 % |
| No MTP: long prompt | 27.4 | 26.4 | −4 % |
| With MTP: essay | 39.8 | **43.0** | +8 % |
| With MTP: code | 42.0 | **45.4** | +8 % |
| With MTP: essay, temperature 1 | 34.2 | **42.3** | +24 % |
| With MTP: long prompt | 39.4 | 39.4 | equal |
| Time to first token, short prompt | 0.26–0.30 s | **0.19 s** | −30 % |
| Time to first token, 4466 tokens | 4.7 s | **3.98 s** | −15 % |
| Multi-turn chat, turns 2–4 | up to 1.35 s | **~0.2 s** | prefix cache |

Notably, a 27B model with MTP runs faster than the 9B in bf16, because only ~6.3 GB have to be read per token. The greedy outputs are identical to the fork's.

### 5.3 Inkling-2-Mini vs. vLLM

Direct comparison on November 30: vLLM with no other requests, this engine right after. Tokens/s.

| | vLLM | this engine | Difference |
|---|---|---|---|
| Essay, temperature 0 | 31.8 | 31.5 | −1 % |
| Code, temperature 0 | 52.5 | **54.2** | +3 % |
| Essay, temperature 1 | 31.1 | **32.8** | +5 % |
| Long prompt (4778) | **39.8** | 38.5 | −3 % |
| Time to first token, short | 0.16–0.23 s | 0.20–0.21 s | equal |
| Time to first token, 4778 tokens | **1.64 s** | 1.70 s | +4 % |

Result: **on par**; all differences are within the run-to-run variation.

**One day of optimization** (this engine, Inkling):

| | morning | evening |
|---|---|---|
| Essay / code / essay T 1 / long (tokens/s) | 25.3 / 35 / 25.5 / 28–32 | 31.5 / 54.2 / 32.8 / 38.5 |
| Time to first token, 4778 tokens | 3.5 s | 1.7 s |
| One decode step (1 row) | 41 ms | 36 ms |
| One verify step (8 rows) | 68.6 ms | 59.6 ms |

### 5.4 Summary

| Model | Opponent | Gap |
|---|---|---|
| Qwen3.5-9B | vLLM (generic path) | **+10 to +20 %** |
| Bonsai 27B | llama.cpp fork (built specifically for the model) | without MTP −3 %, **with MTP +8 to +24 %**, much faster in chat |
| Inkling-2-Mini | vLLM (built specifically for the model) | **on par** |

Against a generic engine a clear lead is possible. Against an engine the model makers tuned for their own model, the result is a tie once both run at the bandwidth limit.

---

## 6. Lessons learned

### 1. Bandwidth is the hard limit, so compute it first
Before any optimization, do the math: "bytes per token ÷ bandwidth". For the 9B in bf16 (~17 GB per token) that gives at most ~14 tokens/s, and that is exactly where the engine lands. For the ternary Bonsai it is ~6.3 GB per token, hence ~28 tokens/s without MTP, for both engines. Once you are at this limit, the only remaining gains are fewer bytes (quantization) or more tokens per byte read (speculative decoding).

### 2. The biggest win was not in a kernel
For Inkling, fixing the **adaptive draft length** brought more than any kernel optimization. The controller judged never-measured draft lengths by stale starting values and therefore got stuck at 7 drafts for essays, although usually only 1–2 are accepted there. With an MoE model that is expensive, because every additional row reads different experts. A second bug showed up later: a single disturbed measurement "stuck" to one draft length, because a length was only re-measured when it was chosen. The fix was a linear cost model that every cycle updates and that forgets old values. Without this fix the engine measured 25 instead of 31.5 tokens/s in one run.

### 3. Memory alignment cost up to 40 %
The weights sat in memory exactly as in the file, offset by 32 or 96 bytes from the 128-byte cache lines. An isolated test with the same kernel showed 4.0 ms for aligned data and 6.8 ms for misaligned data. Since every tensor is aligned to 256 bytes, this is fixed. No profiler chart shows this cause; you only find it through targeted cross-checks.

### 4. A kernel can be fast in isolation and slow in the model
The new projection kernel was 40 % faster than the old one in an isolated test, but not at all faster in the model. Only comparing the same matrix in the model and in isolation led to the cause (see lesson 3). Rule of thumb: always reproduce microbenchmarks with the real data, sizes and memory addresses.

### 5. Measuring is harder than optimizing
- **Shared hardware**: one vLLM measurement accidentally ran while other users sent 1–3 requests at the same time; the numbers were up to 50 % too low. Since then, the logs are checked to confirm the measurement ran alone.
- **Profiler and PDL**: with Programmatic Dependent Launch, Nsight counts the time spent waiting for the previous kernel as kernel runtime. One kernel looked 4 times slower than it was.
- **Memory pressure**: right after stopping a large container, the first requests ran disturbed (swap, memory reshuffling) and skewed both the numbers and the adaptive controller.
- **Variation from text**: since every benchmark run generates different text, the draft acceptance rate, and with it the speed, varies by more than 10 %. Single runs say little.

### 6. Bit-exactness is both a tool and a cost
Many kernels reproduce the reference's summation order exactly. That makes it possible to find bugs layer by layer, because every deviation is a bug rather than rounding noise. For speed you sometimes have to give up that order, for example by splitting a sum across several warps. This was decided deliberately and verified: against an fp32 computation the new kernels are as accurate as the old ones, but they produce different bits. The outputs still do not depend on how many rows are computed together, so speculative decoding stays exact.

### 7. Small kernels are a problem of their own
Inkling runs ~1,400 kernels per token. With a single row, many of them use just one block on one of 48 multiprocessors and spend almost all their time waiting for memory. One example: normalizing the query heads ran with one thread per head over 128 values. With one warp per head it takes 6 instead of 25 µs, with exactly the same result, because the reference's summation order can be rebuilt precisely with warp shuffles.

### 8. Prefill and decode need different kernels
Decode is limited by bandwidth, prefill by compute. Kernels that are ideal for decode (few rows, many memory accesses in flight) are poor for long prompts, and vice versa. Switching to cuBLAS for large prefill projections alone cut a 512-token chunk from 927 to 377 ms. A custom flash-attention-style kernel halved the attention time (151 → 74 ms per 2048 tokens). A tiled FP4 expert kernel with shared memory brought 8.65 → 4.9 ms per layer, with bit-identical results.

### 9. Speculative decoding behaves differently with MoE
For dense models, a verify step with 8 rows costs hardly more than one with 1 row, because the weights are read once. With mixture of experts, every row reads different experts: for Inkling a step with 1 row costs 36 ms, with 8 rows 60 ms. The best draft length therefore depends strongly on how predictable the text is: code ~4–6 drafts, prose ~1–3.

### 10. Old bugs surface when something shifts
A crash on the first request turned out to be an old bug: a struct was returned by value while other parts kept pointers into its old stack copy. That worked for a long time, until two new fields shifted the memory layout.

---

## 7. Deliberately not implemented

These ideas were proposed for Inkling, examined and rejected:

- **Keeping the looped layers' weights in on-chip memory**: the 12 looped layers have ~7 GB of weights together; the L2 cache has 24 MB.
- **Sharing the KV cache between loop passes**: the model was trained with separate caches per pass; sharing would change the output.
- **Exiting the loop early** for easy tokens: the model was not trained for variable depth (`is_varloop: false`); this would change the output.
- **"Natively fusing" NVFP4**: already implemented. The expert kernels compute directly with the FP4 tensor-core instruction including block scales, without unpacking to memory.

A related idea is sensible and still open: proposing **text from the prompt as additional drafts** (helps with code edits, not with prose).

---

## 8. Open items

- Inkling: the tiled MXFP8 expert kernel for smaller prefill chunks too, and a faster activation quantization between the two expert products.
- Inkling: CUDA graphs for decoding (already active for Qwen and Bonsai).
- Bonsai: decoding without MTP is 3 % behind the fork.
- 9B: prefill in FP8 to match vLLM on time to first token.
