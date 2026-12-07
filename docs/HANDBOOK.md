# ModelStudio IDE — Complete Support & Training Documentation

> Built-in offline handbook for creating, tokenizing, training, quantizing, merging, and publishing LLMs with ModelStudio IDE.

## Zero-to-GGUF Quick Start (5 Minutes)

*Create a brand-new transformer from scratch, train a lossless C# BPE tokenizer, pack .bin shards, train natively on CPU or GPU/TPU, chat in pure C#, and export valid GGUF v3 + SafeTensors.*

### Step 1 — Design Your Blueprint & Initialize Project

Pick a project folder and click a Model Size Preset pill. For your first smoke test on CPU (zero Python required), pick Tiny (131K • CPU) or Nano (5.5M). Review the live parameter count, F32/F16/Q8_0 disk footprints, and VRAM budget on the right, then click 'Create Project & Initialize Scratch Model'.

ModelStudio immediately writes modelstudio.project.json, emits a ready-to-run train_llm_kernel.py GPU/TPU script, and (for models ≤ 80M params) initializes valid GGUF v3 + SafeTensors weights natively in C#.

> **Tip:** Tip: You can drag and drop any existing .gguf, .safetensors, modelstudio.project.json, or raw corpus folder directly onto the ModelStudio IDE window at any time.

### Step 2 — Curate Corpus & Train Native Byte-Level BPE

Switch to Step 2 (Corpus & BPE Tokenizer). Select a folder or single file of .txt, .md, .jsonl, .json, .csv, or source code — or click 'Generate Starter Sample Corpus' to test the entire pipeline right away.

Set your Target BPE Vocab Size (512–4096 for Tiny/Nano, 8192–32768 for Micro–1B+) and click 'Train Native BPE & Build .bin Shards'. ModelStudio trains a 100% lossless UTF-8 Byte-Level BPE tokenizer in pure C#, deduplicates documents with SHA-256, splits train/validation sets, and packs constant-RAM uint32 .bin shards.

> **Tip:** Verify your tokenizer right away in the right-hand Live BPE Tester — it confirms lossless round-trip encoding on ChatML special tokens (<|im_start|>, <|im_end|>), code, and Unicode/emoji.

### Step 3 — Train on Native C# CPU or Scale to CUDA GPU / Cloud TPU

Switch to Step 3 (Train & Export Studio). Pick 'Native C# SIMD CPU Trainer' to train Tiny/Nano models immediately with zero Python setup, or pick 'GPU / Cloud TPU Python Kernel' to run BF16 Flash SDPA or LoRA on CUDA, Apple MPS, or Google Cloud TPU (torch_xla).

Watch live train loss drop on the vector Loss Curve alongside throughput (tok/s) and live sample generations. When finished, pick Q8_0, F16, or F32 and click 'Export GGUF v3 + SafeTensors'.

> **Tip:** Click 'Open Model in IDE Inspector' right after export to inspect every tensor, view the 2D Architecture Canvas, check Perplexity, or publish straight to Ollama.

### Step 4 — Test Live in Native C# SIMD Chat

Switch to Step 4 (Native C# Chat & Test) to run KV-cached autoregressive text generation directly on your .gguf or .safetensors checkpoint in 100% pure C# — no Ollama, llama.cpp, or Python runtime required.

#### End-to-End 4-Command CLI Smoke Test (Zero Python)

Run directly from the model-studio-ide root folder to create, tokenize, train on CPU, and generate text:

```bash
dotnet run -- init ./demo_llm --name demo-tiny --preset tiny
dotnet run -- curate ./my_corpus ./demo_llm --vocab 512
dotnet run -- train ./demo_llm --engine cpu --steps 40
dotnet run -- generate ./demo_llm/out/demo-tiny-q8_0.gguf ./demo_llm/out/tokenizer.json --prompt "Hello"
```

---

## How to Get & Format Training Data

*Curated open-license datasets (TinyStories, FineWeb-Edu, Cosmopedia, OpenHermes, UltraChat, Dolly, GSM8K), supported file formats, JSONL schemas, and how much data each model size needs.*

### Supported Input Formats (Automatic Detection)

ModelStudio's TextCorpusFoundry recursively scans any folder or file you point it at and automatically normalizes:
• Plain Text & Markdown (.txt, .md) — great for pretraining on books, articles, notes, and documentation.
• OpenAI / ChatML Messages JSONL (.jsonl) — {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}. Automatically wrapped in <|im_start|>role ... <|im_end|> chat turns.
• Alpaca Instruction JSONL (.jsonl) — {"instruction": "...", "input": "...", "output": "..."}.
• Prompt / Completion JSONL (.jsonl) — {"prompt": "...", "completion": "..."} or {"text": "..."}.
• Source Code & CSV (.cs, .py, .cpp, .ts, .js, .rs, .go, .csv) — ingested cleanly with UTF-8 lossless BPE.

> **Tip:** Automatic Hygiene: Every document is normalized and SHA-256 deduplicated before sharding, and automatically split into train_*.bin and val_*.bin so validation loss stays honest.

### How Much Training Data Do You Need? (Token Budgeting)

A rough rule of thumb is 1 MB of clean English text ≈ 250,000 tokens (≈ 4 characters/token). Chinchilla compute-optimal pretraining uses ~20 tokens per parameter, while small models benefit from overtraining (50–200 tokens/param) and SFT/LoRA needs far less:

• Tiny (131K params)   → 1–10 MB text (250K–2.5M tokens) — great for instant CPU pipeline tests.
• Nano (5.5M params)   → 20–150 MB text (5M–40M tokens) — e.g. TinyStories subset or domain docs.
• Micro (34M params)   → 150 MB–1 GB text (40M–250M tokens) — coherent story/domain model on 1 GPU.
• Small (101M params)  → 1–8 GB text (250M–2B tokens) — FineWeb-Edu / Cosmopedia subset.
• Medium (320M params) → 6–25 GB text (1.5B–6B tokens) — strong general small LLM.
• 1B – 7B params       → 20B–150B+ tokens for pretraining, OR just 5K–50K high-quality JSONL conversations for SFT / LoRA fine-tuning!

> **Tip:** Quality beats raw quantity every time: 20,000 clean, deduplicated ChatML examples outperform 500,000 noisy web scrapes.

### Two-Stage Recipe: Pretrain First, Then Chat SFT

If you are training a model completely from scratch:
1. Stage 1 (Pretrain From Scratch): Train on clean prose/knowledge (TinyStories, FineWeb-Edu, Cosmopedia, Wikipedia, or your domain docs) so the model learns grammar, facts, and world structure.
2. Stage 2 (Supervised Fine-Tune / SFT): Switch Step 3 Training Mode to 'Supervised Fine-Tune (SFT)' or 'LoRA Fine-Tune' on ChatML / UltraChat / Dolly / your custom Q&A JSONL so it learns to follow instructions cleanly.

### Curated Open Training Datasets

| Dataset | Category | License | Scale | Recommended Presets |
|---|---|---|---|---|
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | Starter / Pretrain | CDLA-Sharing-1.0 | ~2.1M short stories (~470M tokens) | Tiny, Nano, Micro |
| [FineWeb-Edu (Sample-10BT)](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | General Pretrain | ODC-By 1.0 | 10B educational web tokens (streamable) | Small, Medium, 1B, 3B, 7B |
| [Cosmopedia v2 (Synthetic Textbooks)](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | General Pretrain | Apache-2.0 / ODC-By | 28B+ textbook & story tokens | Micro, Small, Medium, 1B+ |
| [Simple English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | Knowledge / Pretrain | CC-BY-SA 4.0 | ~250K clean encyclopedia articles | Tiny, Nano, Micro, Small |
| [OpenHermes 2.5 (Chat / SFT)](https://huggingface.co/datasets/teknium/OpenHermes-2.5) | Chat & Instruction SFT | Mixed Open / Permissive | ~1M multi-turn conversations | Small, Medium, 1B, 3B, 7B |
| [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | Chat & Instruction SFT | MIT | 200K filtered multi-turn dialogues | Micro, Small, Medium, 1B, 3B |
| [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | Chat & Instruction SFT | CC-BY-SA 3.0 | 15K human-written instruction pairs | Tiny, Nano, Micro, Small |
| [OpenWebMath / GSM8K](https://huggingface.co/datasets/openai/gsm8k) | Math & Reasoning | MIT / ODC-By | 8.5K step-by-step math (GSM8K) / 14B web math | Small, Medium, 1B, 3B, 7B |
| [Project Gutenberg (Public Domain Books)](https://www.gutenberg.org/) | Literature / Domain | Public Domain | 70,000+ classic books (.txt) | Tiny, Nano, Micro, Small |
| [Your Own Codebase, Docs & Notes](https://github.com/ash-forge/model-studio-ide) | Private Domain / Sovereign | 100% Owned by You | Any size (.cs, .py, .cpp, .md, .txt, .json) | Tiny, Nano, Micro, Small, LoRA |

#### ChatML / OpenAI Messages JSONL Template

Recommended format for multi-turn chat assistants and SFT/LoRA training (1 JSON object per line):

```jsonl
{"messages":[{"role":"system","content":"You are a helpful, concise engineering assistant."},{"role":"user","content":"What is GGUF?"},{"role":"assistant","content":"GGUF is a single-file binary format that bundles quantized neural network weights, tensor metadata, and tokenizer vocabularies for fast local inference."}]}
{"messages":[{"role":"user","content":"Explain RMSNorm in one sentence."},{"role":"assistant","content":"RMSNorm normalizes activations by their root-mean-square magnitude without subtracting the mean, making Transformer layers faster and more numerically stable."}]}
```

#### Alpaca Instruction JSONL Template

Classic single-turn instruction/input/output format — automatically converted to ChatML turns by TextCorpusFoundry:

```jsonl
{"instruction":"Summarize why Q8_0 quantization is useful.","input":"","output":"Q8_0 stores weights in 32-element 8-bit blocks with a shared FP16 scale, shrinking model size by ~3.7x versus FP32 with virtually zero accuracy loss."}
{"instruction":"Convert this metric to gigabytes.","input":"2147483648 bytes","output":"2.00 GB (2 GiB)."}
```

#### Install HuggingFace datasets Helper (One-Time)

Use an isolated venv if you want to run any of the Python dataset download snippets below:

```bash
python -m venv .venv_data
# Windows PowerShell: .\.venv_data\Scripts\Activate.ps1
# Linux/macOS:        source .venv_data/bin/activate
pip install datasets huggingface_hub
```

---

## Hardware Sizing: CPU vs CUDA GPU vs Cloud TPU

*Match model presets to your hardware, set up PyTorch CUDA or Google Cloud TPU (torch_xla), and run ModelStudio's emitted train_llm_kernel.py locally or on remote accelerators.*

### Choosing the Right Training Backend

ModelStudio gives you two seamless paths over the exact same tokenizer.json and uint32 .bin shards:

1. Native C# SIMD CPU Trainer (Zero Python)
   • Best for: Tiny (131K) and Nano (5.5M) rapid prototyping, verifying data/loss curves, and learning Transformer internals.
   • Zero dependencies — runs directly in .NET 10 with Vector<float> SIMD.

2. Thin GPU / Cloud TPU Python Kernel (train_llm_kernel.py)
   • Best for: Nano through 7B+ real training, SFT, and LoRA.
   • Automatically detects CUDA (BF16/FP16 + Flash SDPA), Google Cloud TPU (torch_xla), Apple Silicon MPS, or PyTorch CPU.
   • Streams your .bin shards in constant RAM and saves HuggingFace SafeTensors + config.json ready for 1-click native C# GGUF export.

> **Tip:** Tip: Click the runtime pill in the top-right titlebar (or 'Run Environment Doctor' in Step 1) to verify Python, PyTorch, CUDA GPU, TPU XLA, and Ollama status.

### Approximate VRAM Guide by Preset

• Tiny (131K) / Nano (5.5M) → Runs on any CPU or 2–4 GB GPU.
• Micro (34M)               → 4–6 GB VRAM (Full BF16) • Fast on RTX 3060 / 4060 / 4070.
• Small (101M)              → 6–10 GB VRAM (Full BF16) • Great fit for 8–12 GB GPUs.
• Medium (320M)             → 12–16 GB VRAM (Full BF16) or 6–8 GB with LoRA.
• 1B                        → 16–24 GB VRAM (Full BF16 w/ grad accum) or 8–12 GB LoRA.
• 3B                        → 24–48 GB VRAM (RTX 3090/4090/A6000/L40S) or 12–16 GB LoRA.
• 7B                        → 80 GB GPU / Cloud TPU v5e/v6e (Full BF16) or 20–24 GB LoRA.

### Remote GPU / Google Cloud TPU Workflow

ModelStudio keeps your project folder 100% self-contained. To train on a remote CUDA server or Google Cloud TPU VM:
1. Run Steps 1 & 2 locally on your workstation to create blueprint_config.json, train_llm_kernel.py, out/tokenizer.json, and shards/*.bin.
2. Copy your project folder to your GPU or TPU VM (scp / rsync / gcloud compute tpus tpu-vm scp).
3. Run train_llm_kernel.py on the remote machine — it emits JSON progress lines and saves out/model.safetensors.
4. Copy out/model.safetensors back to your local project folder, then open Step 3 or Step 4 in ModelStudio IDE to export Q8_0/F16 GGUF and chat natively in C#!

#### Local CUDA GPU PyTorch Setup (.venv inside Project Folder)

ModelStudio automatically detects a .venv folder inside your project directory:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux:              source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

#### Run Emitted Kernel Directly on Remote CUDA GPU or Cloud TPU

Works with CUDA, Apple MPS, or Google Cloud TPU (pip install torch torch_xla[tpu]):

```bash
python train_llm_kernel.py \
  --project-dir ./my-sovereign-llm \
  --mode PretrainFromScratch \
  --steps 2000 \
  --batch-size 8 \
  --seq-len 512 \
  --lr 3e-4
```

---

## Quantization, SLERP Merging & Publishing

*Understand F32 vs F16 vs Q8_0 precision tradeoffs, execute genuine binary SLERP tensor merges, repair GGUF headers, and publish to Ollama or HuggingFace.*

### Choosing Export / Quantization Precision

ModelStudio's TensorCodec and GgufQuantizer perform genuine binary weight conversion with 32-byte aligned GGUF v3 tensor tables:
• F32 (4.00 B/param)  — Full training precision. Largest on disk; use for archival checkpoints or high-precision SLERP merges.
• F16 (2.00 B/param)  — Half precision. 2x smaller than F32 with negligible loss; ideal for GPU inference and HuggingFace SafeTensors.
• Q8_0 (1.06 B/param) — Exact 32-element 8-bit block quantization (FP16 block scale + 32 int8 weights = 34 bytes/block). ~3.7x smaller than F32 with near-lossless perplexity — recommended default for local CPU/GGUF distribution.

### Binary SLERP & Linear Model Merging

Open 'SLERP Merge & Splitter' in the left sidebar (or run `dotnet run -- merge`) to blend two GGUF models:
• Both Model A and Model B must share matching tensor names and dimensions (same architecture & vocab).
• Ratio 0.5 blends 50/50; Ratio 0.25 leans 75% toward Model A / 25% toward Model B.
• SLERP (Spherical Linear Interpolation) preserves weight vector magnitudes better than plain linear averaging and falls back safely to linear interpolation when vectors are nearly collinear.

### Metadata Sanitization & 1-Click Ollama Deployment

• Sanitize Metadata (top toolbar): Repairs broken or misaligned tokenizer array types and general.alignment fields in third-party GGUF files before loading them into llama.cpp or Ollama.
• 1-Click Ollama Deployer: Generates a clean Modelfile (system prompt, temperature, context length) and registers your local .gguf directly via `ollama create`.

#### Quantize & SLERP Merge via CLI

Convert precision or merge two compatible GGUF models directly from the terminal:

```bash
# Real binary F32 -> Q8_0 quantization
dotnet run -- quantize ./model_f32.gguf ./model_q8_0.gguf --type q8_0

# Real binary SLERP 50/50 merge
dotnet run -- merge ./model_a.gguf ./model_b.gguf ./merged_slerp.gguf --ratio 0.5 --method slerp

# Convert HuggingFace SafeTensors checkpoint to GGUF v3 Q8_0
dotnet run -- export-gguf ./my_llm/out ./my_llm/out/model_q8_0.gguf --precision q8_0
```

---

## Troubleshooting & Common Pitfalls

*Quick fixes for GPU/CPU out-of-memory errors, NaN or flat training loss, vocab size mismatches, and repetitive generation output.*

### Out of Memory (CUDA OOM or Slow CPU Training)

• Lower Batch Size first (e.g. 8 → 4 → 2 → 1) and lower Sequence Len (e.g. 1024 → 512 → 256).
• For 1B+ models on 12–24 GB GPUs, switch Step 3 Training Mode to 'LoRA Fine-Tune' (cuts optimizer VRAM dramatically).
• Keep Native C# CPU training for Tiny (131K) and Nano (5.5M) models; use the GPU/TPU kernel for Micro (34M) and larger.

### Loss Spikes to NaN or Stays Flat

• NaN / Exploding Loss: Lower Learning Rate by 3x–5x (e.g. 2e-3 → 5e-4 for Nano/Micro, or 3e-4 → 1e-4 for Small/1B+).
• Flat Loss: Verify your corpus actually has enough tokens for your sequence length (check Step 2 shard log — you want at least 10x your batch_size × seq_len tokens).
• Check Step 2 output: if 'Duplicates skipped' dropped most of your files, add more diverse documents.

### Vocab Size Mismatch Between Tokenizer & Model

If you retrain your BPE tokenizer in Step 2 with a different Target BPE Vocab Size (e.g. 512 vs 4096), make sure Step 1's Vocab Size matches before initializing or starting fresh pretraining. Step 2 automatically syncs the project's tokenizer.json and blueprint vocab count when sharding.

### Model Generates Gibberish or Repeats Tokens

• An initialized scratch model starts with random weights — it needs training steps before coherent English emerges (e.g. 50–200 steps on Tiny with a small corpus, or several thousand steps on Nano/Micro with TinyStories).
• In Step 4 Native Chat, keep Temperature around 0.6–0.85 (0.0 is purely greedy and more prone to loops on early checkpoints).

#### Run Full Diagnostics & Unit Tests

Verify your .NET 10 engine, Python/CUDA/TPU environment, and sibling studios:

```bash
dotnet run -- doctor
dotnet run -- hub
dotnet run -- test
```

---

## Root Launcher & CLI Cheat Sheet

*Every command supported directly from the repository root (`dotnet run -- ...`) and standalone cross-platform `model-studio-ide` CLI binary on Windows, Linux, and macOS.*

### Root Launcher Commands (`dotnet run`)

From the repository root (Windows, Linux, or macOS):
• dotnet run                      → Launches the WPF Desktop IDE on Windows (or prints CLI help on Linux/macOS).
• dotnet run -- ui                → Explicitly launches the WPF Desktop IDE on Windows.
• dotnet run -- test              → Runs the full ModelStudio.Tests xUnit verification suite.
• dotnet run -- docs [topic]      → Browses or searches this built-in Support & Training documentation right in your terminal.
• dotnet run -- <command> [args]  → Runs any ModelStudio.Core CLI subcommand directly.

#### Complete ModelStudio CLI Command Reference

All cross-platform CLI commands (works identically with `dotnet run -- ...` or the packaged `model-studio-ide` binary):

```bash
# Blueprint & Environment
dotnet run -- blueprint --preset 1b
dotnet run -- doctor
dotnet run -- hub
dotnet run -- docs training-data

# Create, Tokenize, Curate & Train
dotnet run -- init ./my_llm --name my-llm --preset tiny --precision q8_0
dotnet run -- tokenize ./corpus ./tokenizer.json --vocab 4096
dotnet run -- curate ./corpus ./my_llm --vocab 4096
dotnet run -- train ./my_llm --engine cpu --steps 100
dotnet run -- train ./my_llm --engine gpu --mode LoraFineTune --steps 500

# Generate, Convert, Quantize, Merge & Inspect
dotnet run -- generate ./my_llm/out/my-llm-q8_0.gguf ./my_llm/out/tokenizer.json --prompt "Hello" --max-tokens 64
dotnet run -- export-gguf ./my_llm/out ./my_llm/out/model_f16.gguf --precision f16
dotnet run -- quantize ./in_f32.gguf ./out_q8.gguf --type q8_0
dotnet run -- merge ./modelA.gguf ./modelB.gguf ./merged.gguf --ratio 0.5 --method slerp
dotnet run -- inspect ./my_llm/out/my-llm-q8_0.gguf
```

---

