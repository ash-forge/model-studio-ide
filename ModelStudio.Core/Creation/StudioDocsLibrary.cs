using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;

namespace ModelStudio.Core.Creation;

public sealed record DocSection(
    string Heading,
    string Body,
    string? CalloutTip = null);

public sealed record DocSnippet(
    string Title,
    string Language,
    string Description,
    string Code,
    string? SuggestedFileName = null);

public sealed record DatasetResource(
    string Name,
    string Category,
    string License,
    string Scale,
    string RecommendedPresets,
    string Url,
    string Notes,
    string DownloadSnippet);

public sealed record DocGuide(
    string Id,
    string Category,
    string Badge,
    string Title,
    string Summary,
    string[] Tags,
    DocSection[] Sections,
    DocSnippet[] Snippets,
    DatasetResource[] Datasets);

/// <summary>
/// Built-in, 100% offline cross-platform Support &amp; Training Documentation library for ModelStudio IDE.
/// Shared by both the WPF Desktop IDE (SupportDocsView) and the cross-platform CLI (`dotnet run -- docs`).
/// </summary>
public static class StudioDocsLibrary
{
    public static IReadOnlyList<DatasetResource> OpenDatasets { get; } =
    [
        new(
            Name: "TinyStories",
            Category: "Starter / Pretrain",
            License: "CDLA-Sharing-1.0",
            Scale: "~2.1M short stories (~470M tokens)",
            RecommendedPresets: "Tiny, Nano, Micro",
            Url: "https://huggingface.co/datasets/roneneldan/TinyStories",
            Notes: "Best first dataset for testing from-scratch LLM training. Tiny/Nano models start producing coherent English sentences in minutes.",
            DownloadSnippet: """
                from datasets import load_dataset
                import os

                os.makedirs("corpus_tinystories", exist_ok=True)
                ds = load_dataset("roneneldan/TinyStories", split="train[:25000]")
                with open("corpus_tinystories/tinystories.txt", "w", encoding="utf-8") as f:
                    for row in ds:
                        f.write(row["text"].strip() + "\n\n")
                print("Exported 25,000 stories to corpus_tinystories/tinystories.txt")
                """
        ),
        new(
            Name: "FineWeb-Edu (Sample-10BT)",
            Category: "General Pretrain",
            License: "ODC-By 1.0",
            Scale: "10B educational web tokens (streamable)",
            RecommendedPresets: "Small, Medium, 1B, 3B, 7B",
            Url: "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
            Notes: "High-signal filtered educational web text by HuggingFace. Use streaming=True to pull exactly the number of documents you need.",
            DownloadSnippet: """
                from datasets import load_dataset
                import json, os

                os.makedirs("corpus_fineweb_edu", exist_ok=True)
                ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
                with open("corpus_fineweb_edu/fineweb_edu_50k.jsonl", "w", encoding="utf-8") as f:
                    for i, row in enumerate(ds):
                        if i >= 50000:
                            break
                        f.write(json.dumps({"text": row["text"]}, ensure_ascii=False) + "\n")
                print("Streamed 50,000 FineWeb-Edu docs to corpus_fineweb_edu/")
                """
        ),
        new(
            Name: "Cosmopedia v2 (Synthetic Textbooks)",
            Category: "General Pretrain",
            License: "Apache-2.0 / ODC-By",
            Scale: "28B+ textbook & story tokens",
            RecommendedPresets: "Micro, Small, Medium, 1B+",
            Url: "https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus",
            Notes: "Synthetic textbooks, blog posts, and tutorials designed specifically for training strong small models (SmolLM family).",
            DownloadSnippet: """
                from datasets import load_dataset
                import json, os

                os.makedirs("corpus_cosmopedia", exist_ok=True)
                ds = load_dataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", split="train", streaming=True)
                with open("corpus_cosmopedia/cosmopedia_25k.jsonl", "w", encoding="utf-8") as f:
                    for i, row in enumerate(ds):
                        if i >= 25000:
                            break
                        f.write(json.dumps({"text": row["text"]}, ensure_ascii=False) + "\n")
                print("Exported 25,000 Cosmopedia textbook docs.")
                """
        ),
        new(
            Name: "Simple English Wikipedia",
            Category: "Knowledge / Pretrain",
            License: "CC-BY-SA 4.0",
            Scale: "~250K clean encyclopedia articles",
            RecommendedPresets: "Tiny, Nano, Micro, Small",
            Url: "https://huggingface.co/datasets/wikimedia/wikipedia",
            Notes: "Compact, clean factual knowledge in clear prose — great for small domain or reference models.",
            DownloadSnippet: """
                from datasets import load_dataset
                import json, os

                os.makedirs("corpus_simple_wiki", exist_ok=True)
                ds = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train")
                with open("corpus_simple_wiki/simple_wiki.jsonl", "w", encoding="utf-8") as f:
                    for row in ds:
                        f.write(json.dumps({"text": f"{row['title']}\n\n{row['text']}"}, ensure_ascii=False) + "\n")
                print(f"Exported {len(ds)} Simple Wikipedia articles.")
                """
        ),
        new(
            Name: "OpenHermes 2.5 (Chat / SFT)",
            Category: "Chat & Instruction SFT",
            License: "Mixed Open / Permissive",
            Scale: "~1M multi-turn conversations",
            RecommendedPresets: "Small, Medium, 1B, 3B, 7B",
            Url: "https://huggingface.co/datasets/teknium/OpenHermes-2.5",
            Notes: "High-quality instruction & reasoning conversations. Easily converts straight into ModelStudio's OpenAI/ChatML messages JSONL format.",
            DownloadSnippet: """
                from datasets import load_dataset
                import json, os

                os.makedirs("corpus_openhermes_sft", exist_ok=True)
                ds = load_dataset("teknium/OpenHermes-2.5", split="train[:20000]")
                role_map = {"system": "system", "human": "user", "gpt": "assistant"}
                with open("corpus_openhermes_sft/chat.jsonl", "w", encoding="utf-8") as f:
                    for row in ds:
                        msgs = [
                            {"role": role_map.get(m["from"], "user"), "content": m["value"]}
                            for m in row["conversations"]
                        ]
                        f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
                print("Exported 20,000 ChatML conversations to corpus_openhermes_sft/chat.jsonl")
                """
        ),
        new(
            Name: "UltraChat 200k",
            Category: "Chat & Instruction SFT",
            License: "MIT",
            Scale: "200K filtered multi-turn dialogues",
            RecommendedPresets: "Micro, Small, Medium, 1B, 3B",
            Url: "https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k",
            Notes: "MIT-licensed clean assistant conversations already in standard OpenAI 'messages' list format — drop straight into Step 2!",
            DownloadSnippet: """
                from datasets import load_dataset
                import json, os

                os.makedirs("corpus_ultrachat", exist_ok=True)
                ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:25000]")
                with open("corpus_ultrachat/ultrachat_sft.jsonl", "w", encoding="utf-8") as f:
                    for row in ds:
                        f.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")
                print("Exported 25,000 MIT-licensed UltraChat dialogues.")
                """
        ),
        new(
            Name: "Databricks Dolly 15k",
            Category: "Chat & Instruction SFT",
            License: "CC-BY-SA 3.0",
            Scale: "15K human-written instruction pairs",
            RecommendedPresets: "Tiny, Nano, Micro, Small",
            Url: "https://huggingface.co/datasets/databricks/databricks-dolly-15k",
            Notes: "100% human-authored Q&A, brainstorming, summarization, and classification pairs in Alpaca-compatible format.",
            DownloadSnippet: """
                from datasets import load_dataset
                import json, os

                os.makedirs("corpus_dolly15k", exist_ok=True)
                ds = load_dataset("databricks/databricks-dolly-15k", split="train")
                with open("corpus_dolly15k/dolly.jsonl", "w", encoding="utf-8") as f:
                    for row in ds:
                        f.write(json.dumps({
                            "instruction": row["instruction"],
                            "input": row["context"],
                            "output": row["response"]
                        }, ensure_ascii=False) + "\n")
                print("Exported Dolly 15k to corpus_dolly15k/dolly.jsonl")
                """
        ),
        new(
            Name: "OpenWebMath / GSM8K",
            Category: "Math & Reasoning",
            License: "MIT / ODC-By",
            Scale: "8.5K step-by-step math (GSM8K) / 14B web math",
            RecommendedPresets: "Small, Medium, 1B, 3B, 7B",
            Url: "https://huggingface.co/datasets/openai/gsm8k",
            Notes: "MIT-licensed grade-school math reasoning chains (GSM8K) great for teaching step-by-step problem solving.",
            DownloadSnippet: """
                from datasets import load_dataset
                import json, os

                os.makedirs("corpus_gsm8k", exist_ok=True)
                ds = load_dataset("openai/gsm8k", "main", split="train")
                with open("corpus_gsm8k/gsm8k.jsonl", "w", encoding="utf-8") as f:
                    for row in ds:
                        f.write(json.dumps({
                            "prompt": row["question"],
                            "completion": row["answer"]
                        }, ensure_ascii=False) + "\n")
                print("Exported GSM8K math pairs to corpus_gsm8k/gsm8k.jsonl")
                """
        ),
        new(
            Name: "Project Gutenberg (Public Domain Books)",
            Category: "Literature / Domain",
            License: "Public Domain",
            Scale: "70,000+ classic books (.txt)",
            RecommendedPresets: "Tiny, Nano, Micro, Small",
            Url: "https://www.gutenberg.org/",
            Notes: "Zero-restriction public domain literature. Download plain .txt books into a folder and point Step 2 directly at that folder.",
            DownloadSnippet: """
                # Drop any downloaded Project Gutenberg .txt files into a folder, e.g. ./corpus_books/
                # Tip: strip the Gutenberg header/footer boilerplate so the model learns clean prose.
                # Then point ModelStudio IDE Step 2 -> 'Folder...' directly at ./corpus_books/!
                """
        ),
        new(
            Name: "Your Own Codebase, Docs & Notes",
            Category: "Private Domain / Sovereign",
            License: "100% Owned by You",
            Scale: "Any size (.cs, .py, .cpp, .md, .txt, .json)",
            RecommendedPresets: "Tiny, Nano, Micro, Small, LoRA",
            Url: "https://github.com/ash-forge/model-studio-ide",
            Notes: "ModelStudio's TextCorpusFoundry natively scans folders of .txt, .md, .jsonl, .csv, and source code with automatic SHA-256 deduplication.",
            DownloadSnippet: """
                # No download script required!
                # Just drop your folder of .md / .txt / .jsonl / code files onto the ModelStudio IDE window,
                # or click Step 2 -> 'Folder...' and select your local directory.
                """
        )
    ];

    public static IReadOnlyList<DocGuide> Guides { get; } =
    [
        new(
            Id: "quick-start",
            Category: "Getting Started",
            Badge: "START HERE",
            Title: "Zero-to-GGUF Quick Start (5 Minutes)",
            Summary: "Create a brand-new transformer from scratch, train a lossless C# BPE tokenizer, pack .bin shards, train natively on CPU or GPU/TPU, chat in pure C#, and export valid GGUF v3 + SafeTensors.",
            Tags: ["quickstart", "tutorial", "beginner", "workflow", "gguf", "cpu", "bpe", "walkthrough"],
            Sections:
            [
                new(
                    "Step 1 — Design Your Blueprint & Initialize Project",
                    "Pick a project folder and click a Model Size Preset pill. For your first smoke test on CPU (zero Python required), pick Tiny (131K • CPU) or Nano (5.5M). Review the live parameter count, F32/F16/Q8_0 disk footprints, and VRAM budget on the right, then click 'Create Project & Initialize Scratch Model'.\n\nModelStudio immediately writes modelstudio.project.json, emits a ready-to-run train_llm_kernel.py GPU/TPU script, and (for models ≤ 80M params) initializes valid GGUF v3 + SafeTensors weights natively in C#.",
                    "Tip: You can drag and drop any existing .gguf, .safetensors, modelstudio.project.json, or raw corpus folder directly onto the ModelStudio IDE window at any time."
                ),
                new(
                    "Step 2 — Curate Corpus & Train Native Byte-Level BPE",
                    "Switch to Step 2 (Corpus & BPE Tokenizer). Select a folder or single file of .txt, .md, .jsonl, .json, .csv, or source code — or click 'Generate Starter Sample Corpus' to test the entire pipeline right away.\n\nSet your Target BPE Vocab Size (512–4096 for Tiny/Nano, 8192–32768 for Micro–1B+) and click 'Train Native BPE & Build .bin Shards'. ModelStudio trains a 100% lossless UTF-8 Byte-Level BPE tokenizer in pure C#, deduplicates documents with SHA-256, splits train/validation sets, and packs constant-RAM uint32 .bin shards.",
                    "Verify your tokenizer right away in the right-hand Live BPE Tester — it confirms lossless round-trip encoding on ChatML special tokens (<|im_start|>, <|im_end|>), code, and Unicode/emoji."
                ),
                new(
                    "Step 3 — Train on Native C# CPU or Scale to CUDA GPU / Cloud TPU",
                    "Switch to Step 3 (Train & Export Studio). Pick 'Native C# SIMD CPU Trainer' to train Tiny/Nano models immediately with zero Python setup, or pick 'GPU / Cloud TPU Python Kernel' to run BF16 Flash SDPA or LoRA on CUDA, Apple MPS, or Google Cloud TPU (torch_xla).\n\nWatch live train loss drop on the vector Loss Curve alongside throughput (tok/s) and live sample generations. When finished, pick Q8_0, F16, or F32 and click 'Export GGUF v3 + SafeTensors'.",
                    "Click 'Open Model in IDE Inspector' right after export to inspect every tensor, view the 2D Architecture Canvas, check Perplexity, or publish straight to Ollama."
                ),
                new(
                    "Step 4 — Test Live in Native C# SIMD Chat",
                    "Switch to Step 4 (Native C# Chat & Test) to run KV-cached autoregressive text generation directly on your .gguf or .safetensors checkpoint in 100% pure C# — no Ollama, llama.cpp, or Python runtime required."
                )
            ],
            Snippets:
            [
                new(
                    "End-to-End 4-Command CLI Smoke Test (Zero Python)",
                    "bash",
                    "Run directly from the model-studio-ide root folder to create, tokenize, train on CPU, and generate text:",
                    """
                    dotnet run -- init ./demo_llm --name demo-tiny --preset tiny
                    dotnet run -- curate ./my_corpus ./demo_llm --vocab 512
                    dotnet run -- train ./demo_llm --engine cpu --steps 40
                    dotnet run -- generate ./demo_llm/out/demo-tiny-q8_0.gguf ./demo_llm/out/tokenizer.json --prompt "Hello"
                    """,
                    "quickstart_cli.sh"
                )
            ],
            Datasets: []
        ),
        new(
            Id: "training-data",
            Category: "Training Data",
            Badge: "DATASETS",
            Title: "How to Get & Format Training Data",
            Summary: "Curated open-license datasets (TinyStories, FineWeb-Edu, Cosmopedia, OpenHermes, UltraChat, Dolly, GSM8K), supported file formats, JSONL schemas, and how much data each model size needs.",
            Tags: ["data", "dataset", "corpus", "jsonl", "chatml", "alpaca", "huggingface", "fineweb", "tinystories", "tokens", "chinchilla"],
            Sections:
            [
                new(
                    "Supported Input Formats (Automatic Detection)",
                    "ModelStudio's TextCorpusFoundry recursively scans any folder or file you point it at and automatically normalizes:\n" +
                    "• Plain Text & Markdown (.txt, .md) — great for pretraining on books, articles, notes, and documentation.\n" +
                    "• OpenAI / ChatML Messages JSONL (.jsonl) — {\"messages\": [{\"role\": \"user\", ...}, {\"role\": \"assistant\", ...}]}. Automatically wrapped in <|im_start|>role ... <|im_end|> chat turns.\n" +
                    "• Alpaca Instruction JSONL (.jsonl) — {\"instruction\": \"...\", \"input\": \"...\", \"output\": \"...\"}.\n" +
                    "• Prompt / Completion JSONL (.jsonl) — {\"prompt\": \"...\", \"completion\": \"...\"} or {\"text\": \"...\"}.\n" +
                    "• Source Code & CSV (.cs, .py, .cpp, .ts, .js, .rs, .go, .csv) — ingested cleanly with UTF-8 lossless BPE.",
                    "Automatic Hygiene: Every document is normalized and SHA-256 deduplicated before sharding, and automatically split into train_*.bin and val_*.bin so validation loss stays honest."
                ),
                new(
                    "How Much Training Data Do You Need? (Token Budgeting)",
                    "A rough rule of thumb is 1 MB of clean English text ≈ 250,000 tokens (≈ 4 characters/token). Chinchilla compute-optimal pretraining uses ~20 tokens per parameter, while small models benefit from overtraining (50–200 tokens/param) and SFT/LoRA needs far less:\n\n" +
                    "• Tiny (131K params)   → 1–10 MB text (250K–2.5M tokens) — great for instant CPU pipeline tests.\n" +
                    "• Nano (5.5M params)   → 20–150 MB text (5M–40M tokens) — e.g. TinyStories subset or domain docs.\n" +
                    "• Micro (34M params)   → 150 MB–1 GB text (40M–250M tokens) — coherent story/domain model on 1 GPU.\n" +
                    "• Small (101M params)  → 1–8 GB text (250M–2B tokens) — FineWeb-Edu / Cosmopedia subset.\n" +
                    "• Medium (320M params) → 6–25 GB text (1.5B–6B tokens) — strong general small LLM.\n" +
                    "• 1B – 7B params       → 20B–150B+ tokens for pretraining, OR just 5K–50K high-quality JSONL conversations for SFT / LoRA fine-tuning!",
                    "Quality beats raw quantity every time: 20,000 clean, deduplicated ChatML examples outperform 500,000 noisy web scrapes."
                ),
                new(
                    "Two-Stage Recipe: Pretrain First, Then Chat SFT",
                    "If you are training a model completely from scratch:\n" +
                    "1. Stage 1 (Pretrain From Scratch): Train on clean prose/knowledge (TinyStories, FineWeb-Edu, Cosmopedia, Wikipedia, or your domain docs) so the model learns grammar, facts, and world structure.\n" +
                    "2. Stage 2 (Supervised Fine-Tune / SFT): Switch Step 3 Training Mode to 'Supervised Fine-Tune (SFT)' or 'LoRA Fine-Tune' on ChatML / UltraChat / Dolly / your custom Q&A JSONL so it learns to follow instructions cleanly."
                )
            ],
            Snippets:
            [
                new(
                    "ChatML / OpenAI Messages JSONL Template",
                    "jsonl",
                    "Recommended format for multi-turn chat assistants and SFT/LoRA training (1 JSON object per line):",
                    """
                    {"messages":[{"role":"system","content":"You are a helpful, concise engineering assistant."},{"role":"user","content":"What is GGUF?"},{"role":"assistant","content":"GGUF is a single-file binary format that bundles quantized neural network weights, tensor metadata, and tokenizer vocabularies for fast local inference."}]}
                    {"messages":[{"role":"user","content":"Explain RMSNorm in one sentence."},{"role":"assistant","content":"RMSNorm normalizes activations by their root-mean-square magnitude without subtracting the mean, making Transformer layers faster and more numerically stable."}]}
                    """,
                    "chat_sft_template.jsonl"
                ),
                new(
                    "Alpaca Instruction JSONL Template",
                    "jsonl",
                    "Classic single-turn instruction/input/output format — automatically converted to ChatML turns by TextCorpusFoundry:",
                    """
                    {"instruction":"Summarize why Q8_0 quantization is useful.","input":"","output":"Q8_0 stores weights in 32-element 8-bit blocks with a shared FP16 scale, shrinking model size by ~3.7x versus FP32 with virtually zero accuracy loss."}
                    {"instruction":"Convert this metric to gigabytes.","input":"2147483648 bytes","output":"2.00 GB (2 GiB)."}
                    """,
                    "alpaca_template.jsonl"
                ),
                new(
                    "Install HuggingFace datasets Helper (One-Time)",
                    "bash",
                    "Use an isolated venv if you want to run any of the Python dataset download snippets below:",
                    """
                    python -m venv .venv_data
                    # Windows PowerShell: .\.venv_data\Scripts\Activate.ps1
                    # Linux/macOS:        source .venv_data/bin/activate
                    pip install datasets huggingface_hub
                    """,
                    "setup_data_venv.sh"
                )
            ],
            Datasets: [.. OpenDatasets]
        ),
        new(
            Id: "hardware-scaling",
            Category: "Hardware & TPU",
            Badge: "COMPUTE",
            Title: "Hardware Sizing: CPU vs CUDA GPU vs Cloud TPU",
            Summary: "Match model presets to your hardware, set up PyTorch CUDA or Google Cloud TPU (torch_xla), and run ModelStudio's emitted train_llm_kernel.py locally or on remote accelerators.",
            Tags: ["gpu", "cuda", "tpu", "xla", "vram", "cpu", "simd", "pytorch", "lora", "bf16", "remote"],
            Sections:
            [
                new(
                    "Choosing the Right Training Backend",
                    "ModelStudio gives you two seamless paths over the exact same tokenizer.json and uint32 .bin shards:\n\n" +
                    "1. Native C# SIMD CPU Trainer (Zero Python)\n" +
                    "   • Best for: Tiny (131K) and Nano (5.5M) rapid prototyping, verifying data/loss curves, and learning Transformer internals.\n" +
                    "   • Zero dependencies — runs directly in .NET 10 with Vector<float> SIMD.\n\n" +
                    "2. Thin GPU / Cloud TPU Python Kernel (train_llm_kernel.py)\n" +
                    "   • Best for: Nano through 7B+ real training, SFT, and LoRA.\n" +
                    "   • Automatically detects CUDA (BF16/FP16 + Flash SDPA), Google Cloud TPU (torch_xla), Apple Silicon MPS, or PyTorch CPU.\n" +
                    "   • Streams your .bin shards in constant RAM and saves HuggingFace SafeTensors + config.json ready for 1-click native C# GGUF export.",
                    "Tip: Click the runtime pill in the top-right titlebar (or 'Run Environment Doctor' in Step 1) to verify Python, PyTorch, CUDA GPU, TPU XLA, and Ollama status."
                ),
                new(
                    "Approximate VRAM Guide by Preset",
                    "• Tiny (131K) / Nano (5.5M) → Runs on any CPU or 2–4 GB GPU.\n" +
                    "• Micro (34M)               → 4–6 GB VRAM (Full BF16) • Fast on RTX 3060 / 4060 / 4070.\n" +
                    "• Small (101M)              → 6–10 GB VRAM (Full BF16) • Great fit for 8–12 GB GPUs.\n" +
                    "• Medium (320M)             → 12–16 GB VRAM (Full BF16) or 6–8 GB with LoRA.\n" +
                    "• 1B                        → 16–24 GB VRAM (Full BF16 w/ grad accum) or 8–12 GB LoRA.\n" +
                    "• 3B                        → 24–48 GB VRAM (RTX 3090/4090/A6000/L40S) or 12–16 GB LoRA.\n" +
                    "• 7B                        → 80 GB GPU / Cloud TPU v5e/v6e (Full BF16) or 20–24 GB LoRA."
                ),
                new(
                    "Remote GPU / Google Cloud TPU Workflow",
                    "ModelStudio keeps your project folder 100% self-contained. To train on a remote CUDA server or Google Cloud TPU VM:\n" +
                    "1. Run Steps 1 & 2 locally on your workstation to create blueprint_config.json, train_llm_kernel.py, out/tokenizer.json, and shards/*.bin.\n" +
                    "2. Copy your project folder to your GPU or TPU VM (scp / rsync / gcloud compute tpus tpu-vm scp).\n" +
                    "3. Run train_llm_kernel.py on the remote machine — it emits JSON progress lines and saves out/model.safetensors.\n" +
                    "4. Copy out/model.safetensors back to your local project folder, then open Step 3 or Step 4 in ModelStudio IDE to export Q8_0/F16 GGUF and chat natively in C#!"
                )
            ],
            Snippets:
            [
                new(
                    "Local CUDA GPU PyTorch Setup (.venv inside Project Folder)",
                    "bash",
                    "ModelStudio automatically detects a .venv folder inside your project directory:",
                    """
                    python -m venv .venv
                    # Windows PowerShell: .\.venv\Scripts\Activate.ps1
                    # Linux:              source .venv/bin/activate
                    pip install torch --index-url https://download.pytorch.org/whl/cu124
                    """,
                    "setup_cuda_venv.sh"
                ),
                new(
                    "Run Emitted Kernel Directly on Remote CUDA GPU or Cloud TPU",
                    "bash",
                    "Works with CUDA, Apple MPS, or Google Cloud TPU (pip install torch torch_xla[tpu]):",
                    """
                    python train_llm_kernel.py \
                      --project-dir ./my-sovereign-llm \
                      --mode PretrainFromScratch \
                      --steps 2000 \
                      --batch-size 8 \
                      --seq-len 512 \
                      --lr 3e-4
                    """,
                    "run_remote_kernel.sh"
                )
            ],
            Datasets: []
        ),
        new(
            Id: "quantize-merge",
            Category: "Quantize & Publish",
            Badge: "EXPORT",
            Title: "Quantization, SLERP Merging & Publishing",
            Summary: "Understand F32 vs F16 vs Q8_0 precision tradeoffs, execute genuine binary SLERP tensor merges, repair GGUF headers, and publish to Ollama or HuggingFace.",
            Tags: ["quantize", "q8_0", "f16", "bf16", "slerp", "merge", "ollama", "huggingface", "sanitize", "gguf", "safetensors"],
            Sections:
            [
                new(
                    "Choosing Export / Quantization Precision",
                    "ModelStudio's TensorCodec and GgufQuantizer perform genuine binary weight conversion with 32-byte aligned GGUF v3 tensor tables:\n" +
                    "• F32 (4.00 B/param)  — Full training precision. Largest on disk; use for archival checkpoints or high-precision SLERP merges.\n" +
                    "• F16 (2.00 B/param)  — Half precision. 2x smaller than F32 with negligible loss; ideal for GPU inference and HuggingFace SafeTensors.\n" +
                    "• Q8_0 (1.06 B/param) — Exact 32-element 8-bit block quantization (FP16 block scale + 32 int8 weights = 34 bytes/block). ~3.7x smaller than F32 with near-lossless perplexity — recommended default for local CPU/GGUF distribution."
                ),
                new(
                    "Binary SLERP & Linear Model Merging",
                    "Open 'SLERP Merge & Splitter' in the left sidebar (or run `dotnet run -- merge`) to blend two GGUF models:\n" +
                    "• Both Model A and Model B must share matching tensor names and dimensions (same architecture & vocab).\n" +
                    "• Ratio 0.5 blends 50/50; Ratio 0.25 leans 75% toward Model A / 25% toward Model B.\n" +
                    "• SLERP (Spherical Linear Interpolation) preserves weight vector magnitudes better than plain linear averaging and falls back safely to linear interpolation when vectors are nearly collinear."
                ),
                new(
                    "Metadata Sanitization & 1-Click Ollama Deployment",
                    "• Sanitize Metadata (top toolbar): Repairs broken or misaligned tokenizer array types and general.alignment fields in third-party GGUF files before loading them into llama.cpp or Ollama.\n" +
                    "• 1-Click Ollama Deployer: Generates a clean Modelfile (system prompt, temperature, context length) and registers your local .gguf directly via `ollama create`."
                )
            ],
            Snippets:
            [
                new(
                    "Quantize & SLERP Merge via CLI",
                    "bash",
                    "Convert precision or merge two compatible GGUF models directly from the terminal:",
                    """
                    # Real binary F32 -> Q8_0 quantization
                    dotnet run -- quantize ./model_f32.gguf ./model_q8_0.gguf --type q8_0

                    # Real binary SLERP 50/50 merge
                    dotnet run -- merge ./model_a.gguf ./model_b.gguf ./merged_slerp.gguf --ratio 0.5 --method slerp

                    # Convert HuggingFace SafeTensors checkpoint to GGUF v3 Q8_0
                    dotnet run -- export-gguf ./my_llm/out ./my_llm/out/model_q8_0.gguf --precision q8_0
                    """,
                    "quantize_and_merge.sh"
                )
            ],
            Datasets: []
        ),
        new(
            Id: "troubleshooting",
            Category: "Troubleshooting",
            Badge: "FIXES",
            Title: "Troubleshooting & Common Pitfalls",
            Summary: "Quick fixes for GPU/CPU out-of-memory errors, NaN or flat training loss, vocab size mismatches, and repetitive generation output.",
            Tags: ["error", "fix", "oom", "nan", "loss", "vocab", "repetitive", "troubleshoot", "help", "debug"],
            Sections:
            [
                new(
                    "Out of Memory (CUDA OOM or Slow CPU Training)",
                    "• Lower Batch Size first (e.g. 8 → 4 → 2 → 1) and lower Sequence Len (e.g. 1024 → 512 → 256).\n" +
                    "• For 1B+ models on 12–24 GB GPUs, switch Step 3 Training Mode to 'LoRA Fine-Tune' (cuts optimizer VRAM dramatically).\n" +
                    "• Keep Native C# CPU training for Tiny (131K) and Nano (5.5M) models; use the GPU/TPU kernel for Micro (34M) and larger."
                ),
                new(
                    "Loss Spikes to NaN or Stays Flat",
                    "• NaN / Exploding Loss: Lower Learning Rate by 3x–5x (e.g. 2e-3 → 5e-4 for Nano/Micro, or 3e-4 → 1e-4 for Small/1B+).\n" +
                    "• Flat Loss: Verify your corpus actually has enough tokens for your sequence length (check Step 2 shard log — you want at least 10x your batch_size × seq_len tokens).\n" +
                    "• Check Step 2 output: if 'Duplicates skipped' dropped most of your files, add more diverse documents."
                ),
                new(
                    "Vocab Size Mismatch Between Tokenizer & Model",
                    "If you retrain your BPE tokenizer in Step 2 with a different Target BPE Vocab Size (e.g. 512 vs 4096), make sure Step 1's Vocab Size matches before initializing or starting fresh pretraining. Step 2 automatically syncs the project's tokenizer.json and blueprint vocab count when sharding."
                ),
                new(
                    "Model Generates Gibberish or Repeats Tokens",
                    "• An initialized scratch model starts with random weights — it needs training steps before coherent English emerges (e.g. 50–200 steps on Tiny with a small corpus, or several thousand steps on Nano/Micro with TinyStories).\n" +
                    "• In Step 4 Native Chat, keep Temperature around 0.6–0.85 (0.0 is purely greedy and more prone to loops on early checkpoints)."
                )
            ],
            Snippets:
            [
                new(
                    "Run Full Diagnostics & Unit Tests",
                    "bash",
                    "Verify your .NET 10 engine, Python/CUDA/TPU environment, and sibling studios:",
                    """
                    dotnet run -- doctor
                    dotnet run -- hub
                    dotnet run -- test
                    """,
                    "diagnostics.sh"
                )
            ],
            Datasets: []
        ),
        new(
            Id: "cli-reference",
            Category: "CLI Reference",
            Badge: "CLI",
            Title: "Root Launcher & CLI Cheat Sheet",
            Summary: "Every command supported directly from the repository root (`dotnet run -- ...`) and standalone cross-platform `model-studio-ide` CLI binary on Windows, Linux, and macOS.",
            Tags: ["cli", "commands", "terminal", "dotnet", "automation", "linux", "macos", "windows"],
            Sections:
            [
                new(
                    "Root Launcher Commands (`dotnet run`)",
                    "From the repository root (Windows, Linux, or macOS):\n" +
                    "• dotnet run                      → Launches the WPF Desktop IDE on Windows (or prints CLI help on Linux/macOS).\n" +
                    "• dotnet run -- ui                → Explicitly launches the WPF Desktop IDE on Windows.\n" +
                    "• dotnet run -- test              → Runs the full ModelStudio.Tests xUnit verification suite.\n" +
                    "• dotnet run -- docs [topic]      → Browses or searches this built-in Support & Training documentation right in your terminal.\n" +
                    "• dotnet run -- <command> [args]  → Runs any ModelStudio.Core CLI subcommand directly."
                )
            ],
            Snippets:
            [
                new(
                    "Complete ModelStudio CLI Command Reference",
                    "bash",
                    "All cross-platform CLI commands (works identically with `dotnet run -- ...` or the packaged `model-studio-ide` binary):",
                    """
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
                    """,
                    "cli_cheatsheet.sh"
                )
            ],
            Datasets: []
        )
    ];

    public static IReadOnlyList<string> Categories { get; } =
    [
        "All",
        "Getting Started",
        "Training Data",
        "Hardware & TPU",
        "Quantize & Publish",
        "Troubleshooting",
        "CLI Reference"
    ];

    public static List<DocGuide> Search(string? query, string? category = null)
    {
        IEnumerable<DocGuide> pool = Guides;

        if (!string.IsNullOrWhiteSpace(category) && !category.Equals("All", StringComparison.OrdinalIgnoreCase))
            pool = pool.Where(g => g.Category.Equals(category, StringComparison.OrdinalIgnoreCase));

        if (string.IsNullOrWhiteSpace(query))
            return pool.ToList();

        var q = query.Trim();
        return pool.Where(g =>
            g.Id.Contains(q, StringComparison.OrdinalIgnoreCase) ||
            g.Title.Contains(q, StringComparison.OrdinalIgnoreCase) ||
            g.Summary.Contains(q, StringComparison.OrdinalIgnoreCase) ||
            g.Category.Contains(q, StringComparison.OrdinalIgnoreCase) ||
            g.Tags.Any(t => t.Contains(q, StringComparison.OrdinalIgnoreCase)) ||
            g.Sections.Any(s => s.Heading.Contains(q, StringComparison.OrdinalIgnoreCase) ||
                                s.Body.Contains(q, StringComparison.OrdinalIgnoreCase) ||
                                (s.CalloutTip?.Contains(q, StringComparison.OrdinalIgnoreCase) ?? false)) ||
            g.Snippets.Any(s => s.Title.Contains(q, StringComparison.OrdinalIgnoreCase) ||
                                s.Code.Contains(q, StringComparison.OrdinalIgnoreCase)) ||
            g.Datasets.Any(d => d.Name.Contains(q, StringComparison.OrdinalIgnoreCase) ||
                                d.Category.Contains(q, StringComparison.OrdinalIgnoreCase) ||
                                d.Notes.Contains(q, StringComparison.OrdinalIgnoreCase)))
            .ToList();
    }

    public static DocGuide? FindById(string id) =>
        Guides.FirstOrDefault(g => g.Id.Equals(id, StringComparison.OrdinalIgnoreCase));

    public static string FormatCliIndex()
    {
        var sb = new StringBuilder();
        sb.AppendLine("ModelStudio IDE — Built-In Support & Training Documentation");
        sb.AppendLine("===========================================================");
        sb.AppendLine();
        foreach (var g in Guides)
            sb.AppendLine($"  [{g.Id,-16}] {g.Title} ({g.Category})\n                     {g.Summary}");
        sb.AppendLine();
        sb.AppendLine("Open a guide or search:");
        sb.AppendLine("  dotnet run -- docs quick-start");
        sb.AppendLine("  dotnet run -- docs training-data");
        sb.AppendLine("  dotnet run -- docs hardware-scaling");
        sb.AppendLine("  dotnet run -- docs fineweb");
        return sb.ToString();
    }

    public static string FormatGuideForTerminal(DocGuide g)
    {
        var sb = new StringBuilder();
        sb.AppendLine($"=== {g.Title.ToUpperInvariant()} [{g.Category}] ===");
        sb.AppendLine(g.Summary);
        sb.AppendLine();

        foreach (var s in g.Sections)
        {
            sb.AppendLine($"## {s.Heading}");
            sb.AppendLine(s.Body);
            if (!string.IsNullOrWhiteSpace(s.CalloutTip))
                sb.AppendLine($"  [TIP] {s.CalloutTip}");
            sb.AppendLine();
        }

        if (g.Datasets.Length > 0)
        {
            sb.AppendLine("## Curated Open Datasets");
            foreach (var d in g.Datasets)
            {
                sb.AppendLine($"  - {d.Name} ({d.Category} | {d.License} | {d.Scale})");
                sb.AppendLine($"    Presets: {d.RecommendedPresets}");
                sb.AppendLine($"    URL    : {d.Url}");
                sb.AppendLine($"    Notes  : {d.Notes}");
            }
            sb.AppendLine();
        }

        if (g.Snippets.Length > 0)
        {
            sb.AppendLine("## Copyable Templates & Commands");
            foreach (var sn in g.Snippets)
            {
                sb.AppendLine($"--- {sn.Title} ({sn.Language}) ---");
                sb.AppendLine(sn.Description);
                sb.AppendLine(sn.Code);
                sb.AppendLine();
            }
        }

        return sb.ToString();
    }

    public static string ExportAllAsMarkdown()
    {
        var sb = new StringBuilder();
        sb.AppendLine("# ModelStudio IDE — Complete Support & Training Documentation");
        sb.AppendLine();
        sb.AppendLine("> Built-in offline handbook for creating, tokenizing, training, quantizing, merging, and publishing LLMs with ModelStudio IDE.");
        sb.AppendLine();

        foreach (var g in Guides)
        {
            sb.AppendLine($"## {g.Title}");
            sb.AppendLine();
            sb.AppendLine($"*{g.Summary}*");
            sb.AppendLine();

            foreach (var s in g.Sections)
            {
                sb.AppendLine($"### {s.Heading}");
                sb.AppendLine();
                sb.AppendLine(s.Body);
                sb.AppendLine();
                if (!string.IsNullOrWhiteSpace(s.CalloutTip))
                {
                    sb.AppendLine($"> **Tip:** {s.CalloutTip}");
                    sb.AppendLine();
                }
            }

            if (g.Datasets.Length > 0)
            {
                sb.AppendLine("### Curated Open Training Datasets");
                sb.AppendLine();
                sb.AppendLine("| Dataset | Category | License | Scale | Recommended Presets |");
                sb.AppendLine("|---|---|---|---|---|");
                foreach (var d in g.Datasets)
                    sb.AppendLine($"| [{d.Name}]({d.Url}) | {d.Category} | {d.License} | {d.Scale} | {d.RecommendedPresets} |");
                sb.AppendLine();
            }

            foreach (var sn in g.Snippets)
            {
                sb.AppendLine($"#### {sn.Title}");
                sb.AppendLine();
                sb.AppendLine(sn.Description);
                sb.AppendLine();
                sb.AppendLine($"```{sn.Language}");
                sb.AppendLine(sn.Code);
                sb.AppendLine("```");
                sb.AppendLine();
            }

            sb.AppendLine("---");
            sb.AppendLine();
        }

        return sb.ToString();
    }
}
