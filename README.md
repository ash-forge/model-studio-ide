# ⬡ ModelStudio IDE v2.0 — Create, Train, Quantize & Inspect AI Models

[![Framework](https://img.shields.io/badge/.NET-10.0-8B5CF6?style=flat-square&logo=dotnet)](https://dotnet.microsoft.com/)
[![License](https://img.shields.io/badge/License-MIT-10B981?style=flat-square)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-06B6D4?style=flat-square)](https://github.com/ash-forge/model-studio-ide)
[![Status](https://img.shields.io/badge/Status-v2.0.0--Pro-EC4899?style=flat-square)](https://github.com/ash-forge/model-studio-ide)

> **The Sovereign Visual IDE for Creating, Training, Quantizing & Inspecting Text/LLM Models**
> *Design a brand-new transformer from scratch, train a lossless native C# Byte-Level BPE tokenizer, shard corpora, train natively on CPU (zero Python) or scale to CUDA GPU / Cloud TPU, test live in pure C# chat, quantize (`Q8_0`/`F16`/`F32`), SLERP-merge, inspect 400+ GB GGUF/SafeTensors weights in <309ms, and connect with sibling studios (`Diffusion Forge`, `LoRA Forge`, `Haven Diffusion`, `Haven-CPP`).*

---

## ✨ New in v2.0 — Native-First From-Scratch LLM Creation Studio

1. **🧬 New Model & Architecture Blueprint (`init`, `blueprint`, `doctor`)**:
   - Size presets from **Tiny (~1M instant CPU)** and **Nano (~12M)** up to **1B / 3B / 7B** (or full Custom GQA/SwiGLU/RMSNorm/RoPE/Context/Tied-Embedding specs) across Llama, Gemma, Qwen, Mistral, and Clean-Room families.
   - Live exact parameter breakdown, disk footprints (`F32`/`F16`/`Q8_0`/`Q4_K`), inference & training VRAM estimates (Full BF16 & LoRA), GFLOPs/token, and Chinchilla optimal token targets.
   - Built-in **Environment Doctor** + 1-click scratch model initialization directly to valid **GGUF v3** and **HuggingFace SafeTensors** (`model.safetensors` + `config.json` + `tokenizer.json`).
2. **📚 Text Corpus Foundry & Native Byte-Level BPE (`tokenize`, `curate`)**:
   - Pure zero-NuGet `.NET 10` **Byte-Level BPE tokenizer trainer & runtime** — 100% lossless UTF-8/code/emoji round-trip with ChatML special tokens and GGUF vocab/merges export.
   - Audits `.txt`, `.md`, `.jsonl` (OpenAI `messages`, Alpaca `instruction`/`output`, `prompt`/`completion`), `.json`, `.csv`, and source code with SHA-256 deduplication and constant-RAM `uint32` `.bin` train/val sharding.
3. **🔥 Train & Fine-Tune Studio (`train`, `export-gguf`)**:
   - **Native C# SIMD CPU Micro-Trainer (Zero Python):** Full forward + analytical backpropagation (RMSNorm, RoPE, Causal GQA Attention, SwiGLU) + AdamW + cosine LR + gradient clipping with a live WPF vector **Loss Curve** and live sample generations.
   - **Thin GPU / Cloud TPU Python Kernel (`train_llm_kernel.py`):** Supports **Pretraining from scratch**, **SFT**, and **LoRA (`r`, `α`)** on CUDA (`bf16`/`fp16` + Flash SDPA), Google Cloud TPU (`torch_xla`), Apple MPS, or CPU — streaming `.bin` shards in constant RAM and exporting SafeTensors ready for 1-click native C# GGUF v3 (`Q8_0`/`F16`/`F32`) conversion.
4. **⚡ 100% Native C# Chat & Test (`generate`)**:
   - KV-cached SIMD autoregressive generation directly on created/trained `.gguf` or `.safetensors` checkpoints (Temperature, Top-K, Top-P, Repetition Penalty, live token streaming) — zero Python or Ollama required.
5. **⚡ Real Binary GGUF Quantizer & SLERP Merger (`quantize`, `merge`)**:
   - Genuine binary `F32` ↔ `F16` ↔ `BF16` ↔ `Q8_0` (32-element block quantization) and real tensor-level **SLERP / Linear** model merging writing valid aligned GGUF v3 binaries.
6. **🛸 Sovereign Studio Ecosystem Hub (`hub`)**:
   - Dynamically discovers sibling studios (**Diffusion Forge**, **LoRA Forge**, **Haven Diffusion**, **Haven-CPP**, **Forge Train**) with zero hardcoded paths, lets you launch them, and indexes models across all studios for 1-click inspection in ModelStudio IDE.
7. **📖 Built-In Support & Training Docs (`docs`, [docs/HANDBOOK.md](docs/HANDBOOK.md))**:
   - Searchable offline handbook built directly into both the desktop IDE (`? Docs & Data Guide`) and CLI (`dotnet run -- docs`) — covering Zero-to-GGUF quick start, curated open-license training datasets (TinyStories, FineWeb-Edu, Cosmopedia, OpenHermes, UltraChat, Dolly 15k, GSM8K) with 1-click copyable download scripts & JSONL templates, CPU/CUDA/TPU scaling, quantization/SLERP guides, and troubleshooting.

---

## 🌟 Core Inspection & Publishing Features (v1.0+)

- ⚡ **Sub-309ms Zero-Copy Memory Reader**: Native `.NET 10` parser for GGUF v2/v3, SafeTensors, ONNX, and TFLite.
- 🌐 **Neural Translation Matrix & Human Semantic Anatomy Decoder**: 3D Galaxy Constellation projection & plain-English layer explanations.
- 📝 **Interactive Header & Jinja2 Chat Template Editor** + 1-Click GGUF Metadata Sanitizer.
- 🧩 **LoRA Workbench**, **Perplexity Evaluator**, **VRAM Estimator**, **Layer Latency Profiler**, **Checkpoint Diff Viewer**.
- 🚀 **1-Click Publishing** to **Ollama** and **HuggingFace Hub**.

---

## 🛠️ Build, Test & CLI Quick Start

```bash
# Build and launch the WPF IDE directly from the repo root (or CLI help on Linux/macOS)
dotnet build -c Release
dotnet run

# Run tests directly from the repo root
dotnet run -- test

# CLI: Create, curate, train natively on CPU, and generate text (Zero Python!)
dotnet run -- init ./my_llm --name my-llm --preset tiny
dotnet run -- curate ./my_corpus ./my_llm --vocab 512
dotnet run -- train ./my_llm --engine cpu --steps 40
dotnet run -- generate ./my_llm/out/my-llm-q8_0.gguf ./my_llm/out/tokenizer.json --prompt "Hello"
```

---

## 📜 License

Built with ❤️ by **ash-forge / Barrer Software © 2026**. Open source under the MIT License.
