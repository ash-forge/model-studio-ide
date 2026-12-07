using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace ModelStudio.Core.Creation;

public sealed record EnvironmentDoctorReport(
    string? PythonPath,
    string PythonVersion,
    bool HasTorch,
    string TorchVersion,
    bool HasCuda,
    string CudaDeviceName,
    bool HasTpuXla,
    bool HasOllama,
    string Summary);

/// <summary>
/// Emits ONE thin, self-contained PyTorch GPU/TPU training kernel (train_llm_kernel.py)
/// that streams uint32 .bin shards in constant RAM, supports Pretrain / SFT / LoRA on
/// CUDA / Cloud TPU (torch_xla) / MPS / CPU, and exports HuggingFace SafeTensors checkpoints
/// directly consumable by ModelStudio IDE's native C# GGUF exporter & inference engine.
/// </summary>
public static class LlmTrainingKernelEmitter
{
    public static string EmitKernel(string projectDir, LlmBlueprintConfig cfg)
    {
        Directory.CreateDirectory(projectDir);
        var kernelPath = Path.Combine(projectDir, "train_llm_kernel.py");
        File.WriteAllText(kernelPath, BuildKernelSource(), new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));

        var cfgPath = Path.Combine(projectDir, "blueprint_config.json");
        var cfgJson = JsonSerializer.Serialize(new
        {
            model_name = cfg.ModelName,
            architecture = cfg.GgufArchitectureKey,
            vocab_size = cfg.VocabSize,
            hidden_size = cfg.HiddenSize,
            intermediate_size = cfg.IntermediateSize,
            num_hidden_layers = cfg.NumLayers,
            num_attention_heads = cfg.NumAttentionHeads,
            num_key_value_heads = cfg.NumKvHeads,
            max_position_embeddings = cfg.ContextLength,
            rope_theta = cfg.RopeTheta,
            rms_norm_eps = cfg.RmsNormEps,
            tie_word_embeddings = cfg.TieWordEmbeddings,
            training_mode = cfg.TrainingMode.ToString(),
            learning_rate = cfg.LearningRate,
            batch_size = cfg.BatchSize,
            grad_accum_steps = cfg.GradAccumSteps,
            seq_len = cfg.SequenceLength,
            max_steps = cfg.MaxSteps,
            lora_rank = cfg.LoraRank,
            lora_alpha = cfg.LoraAlpha,
            seed = cfg.RandomSeed
        }, new JsonSerializerOptions { WriteIndented = true });
        File.WriteAllText(cfgPath, cfgJson, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));

        return kernelPath;
    }

    public static async Task<EnvironmentDoctorReport> InspectEnvironmentAsync(string? projectDir = null, CancellationToken ct = default)
    {
        string? python = ResolvePythonExecutable(projectDir);
        string pyVer = "Not found";
        bool hasTorch = false;
        string torchVer = "Not installed";
        bool hasCuda = false;
        string cudaDev = "None";
        bool hasXla = false;

        if (!string.IsNullOrWhiteSpace(python))
        {
            const string probe =
                "import sys, json\n" +
                "info = {'py': sys.version.split()[0], 'torch': '', 'cuda': False, 'gpu': 'None', 'xla': False}\n" +
                "try:\n" +
                "    import torch\n" +
                "    info['torch'] = torch.__version__\n" +
                "    info['cuda'] = bool(torch.cuda.is_available())\n" +
                "    if info['cuda']:\n" +
                "        info['gpu'] = torch.cuda.get_device_name(0)\n" +
                "except Exception:\n" +
                "    pass\n" +
                "try:\n" +
                "    import torch_xla\n" +
                "    info['xla'] = True\n" +
                "except Exception:\n" +
                "    pass\n" +
                "print(json.dumps(info))\n";

            var (ok, stdout, _) = await RunProcessCaptureAsync(python, ["-c", probe], ct);
            if (ok && !string.IsNullOrWhiteSpace(stdout))
            {
                try
                {
                    using var doc = JsonDocument.Parse(stdout.Trim());
                    var root = doc.RootElement;
                    pyVer = root.GetProperty("py").GetString() ?? "Unknown";
                    torchVer = root.GetProperty("torch").GetString() ?? "";
                    hasTorch = !string.IsNullOrWhiteSpace(torchVer);
                    if (!hasTorch) torchVer = "Not installed";
                    hasCuda = root.GetProperty("cuda").GetBoolean();
                    cudaDev = root.GetProperty("gpu").GetString() ?? "None";
                    hasXla = root.GetProperty("xla").GetBoolean();
                }
                catch { }
            }
        }

        var (hasOllama, _, _) = await RunProcessCaptureAsync("ollama", ["--version"], ct);
        var netRoots = NetworkStoragePaths.ListNetworkRoots();
        var netText = netRoots.Count == 0
            ? "None detected"
            : string.Join(", ", netRoots.Select(r => r.DisplayLabel));

        var summary = new StringBuilder();
        summary.AppendLine($"Native C# Engine : READY (.NET {Environment.Version}, {Environment.ProcessorCount} CPU threads — Zero Python needed for Blueprint, BPE, Sharding, CPU Micro-Train, Chat, GGUF/SafeTensors Export)");
        summary.AppendLine($"Python Runtime   : {(python is null ? "Not found" : $"{pyVer} ({python})")}");
        summary.AppendLine($"PyTorch / CUDA   : {(hasTorch ? $"PyTorch {torchVer} | CUDA={(hasCuda ? cudaDev : "No")} | Cloud TPU (XLA)={hasXla}" : "Not installed (only needed for GPU/TPU kernel)")}");
        summary.AppendLine($"Ollama CLI       : {(hasOllama ? "Detected" : "Not detected on PATH")}");
        summary.AppendLine($"NAS / Net Drives : {netText}");

        return new EnvironmentDoctorReport(python, pyVer, hasTorch, torchVer, hasCuda, cudaDev, hasXla, hasOllama, summary.ToString().TrimEnd());
    }

    public static async Task<(bool Success, string Output)> RunPythonKernelAsync(
        string projectDir,
        LlmBlueprintConfig cfg,
        string? baseCheckpointPath = null,
        Action<LlmTrainStepEvent>? onStep = null,
        Action<string>? onLog = null,
        CancellationToken ct = default)
    {
        var python = ResolvePythonExecutable(projectDir);
        if (string.IsNullOrWhiteSpace(python))
            return (false, "No Python runtime found. Use Native C# CPU Trainer (Zero Python) or install Python + PyTorch for GPU/TPU acceleration.");

        var kernelPath = EmitKernel(projectDir, cfg);
        var modeArg = cfg.TrainingMode switch
        {
            LlmTrainingMode.SupervisedFineTune => "sft",
            LlmTrainingMode.LoraFineTune => "lora",
            _ => "pretrain"
        };

        var args = new List<string>
        {
            "-u", kernelPath,
            "--project", projectDir,
            "--mode", modeArg,
            "--steps", cfg.MaxSteps.ToString(),
            "--batch-size", cfg.BatchSize.ToString(),
            "--grad-accum", cfg.GradAccumSteps.ToString(),
            "--seq-len", cfg.SequenceLength.ToString(),
            "--lr", cfg.LearningRate.ToString("G6", System.Globalization.CultureInfo.InvariantCulture),
            "--lora-rank", cfg.LoraRank.ToString(),
            "--lora-alpha", cfg.LoraAlpha.ToString("G6", System.Globalization.CultureInfo.InvariantCulture)
        };

        if (!string.IsNullOrWhiteSpace(baseCheckpointPath) && File.Exists(baseCheckpointPath))
        {
            args.Add("--init-from");
            args.Add(baseCheckpointPath);
        }

        var psi = new ProcessStartInfo
        {
            FileName = python,
            WorkingDirectory = projectDir,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true
        };
        foreach (var a in args) psi.ArgumentList.Add(a);

        using var proc = Process.Start(psi);
        if (proc is null)
            return (false, "Failed to start Python training kernel process.");

        using var reg = ct.Register(() =>
        {
            try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch { }
        });

        var outputBuf = new StringBuilder();

        var stdoutTask = Task.Run(async () =>
        {
            string? line;
            while ((line = await proc.StandardOutput.ReadLineAsync(ct)) is not null)
            {
                if (line.StartsWith("{") && line.Contains("\"event\""))
                {
                    try
                    {
                        using var doc = JsonDocument.Parse(line);
                        var root = doc.RootElement;
                        if (root.TryGetProperty("event", out var ev) && ev.GetString() == "step")
                        {
                            int step = root.GetProperty("step").GetInt32();
                            int maxSteps = root.GetProperty("max_steps").GetInt32();
                            float loss = root.GetProperty("loss").GetSingle();
                            float? valLoss = root.TryGetProperty("val_loss", out var vl) && vl.ValueKind == JsonValueKind.Number ? vl.GetSingle() : null;
                            float lr = root.TryGetProperty("lr", out var lre) ? lre.GetSingle() : cfg.LearningRate;
                            double tokS = root.TryGetProperty("tok_s", out var ts) ? ts.GetDouble() : 0;
                            string? sample = root.TryGetProperty("sample", out var sp) && sp.ValueKind == JsonValueKind.String ? sp.GetString() : null;
                            onStep?.Invoke(new LlmTrainStepEvent(step, maxSteps, loss, valLoss, lr, tokS, sample));
                            continue;
                        }
                    }
                    catch { }
                }

                outputBuf.AppendLine(line);
                onLog?.Invoke(line);
            }
        }, ct);

        var stderrTask = Task.Run(async () =>
        {
            string? line;
            while ((line = await proc.StandardError.ReadLineAsync(ct)) is not null)
            {
                outputBuf.AppendLine("[stderr] " + line);
                onLog?.Invoke("[stderr] " + line);
            }
        }, ct);

        await Task.WhenAll(stdoutTask, stderrTask, proc.WaitForExitAsync(ct));
        bool ok = proc.ExitCode == 0;
        return (ok, ok ? "GPU/TPU kernel training finished cleanly." : $"Training kernel exited with code {proc.ExitCode}:\n{outputBuf}");
    }

    public static string? ResolvePythonExecutable(string? projectDir)
    {
        if (!string.IsNullOrWhiteSpace(projectDir))
        {
            var venvPy = RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
                ? Path.Combine(projectDir, ".venv", "Scripts", "python.exe")
                : Path.Combine(projectDir, ".venv", "bin", "python");
            if (File.Exists(venvPy))
                return venvPy;
        }

        foreach (var candidate in RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
            ? new[] { "python", "py", "python3" }
            : new[] { "python3", "python" })
        {
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = candidate,
                    Arguments = "--version",
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true
                };
                using var p = Process.Start(psi);
                if (p is not null && p.WaitForExit(3000) && p.ExitCode == 0)
                    return candidate;
            }
            catch { }
        }

        return null;
    }

    private static async Task<(bool Ok, string StdOut, string StdErr)> RunProcessCaptureAsync(string exe, string[] args, CancellationToken ct)
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = exe,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };
            foreach (var a in args) psi.ArgumentList.Add(a);

            using var proc = Process.Start(psi);
            if (proc is null) return (false, "", "");
            var outTask = proc.StandardOutput.ReadToEndAsync(ct);
            var errTask = proc.StandardError.ReadToEndAsync(ct);
            await proc.WaitForExitAsync(ct);
            return (proc.ExitCode == 0, await outTask, await errTask);
        }
        catch
        {
            return (false, "", "");
        }
    }

    private static string BuildKernelSource() => """"
#!/usr/bin/env python3
"""
ModelStudio IDE v2.0 — Thin Clean-Room LLM GPU/TPU Training Kernel
Supports:
  - Constant-RAM streaming of uint32 .bin token shards prepared natively by ModelStudio IDE (C#)
  - Pretrain From Scratch, SFT, and LoRA fine-tuning
  - Hardware auto-select: CUDA (bf16/fp16 + Flash SDPA), Cloud TPU (torch_xla), Apple MPS, or CPU
  - Zero extra pip dependencies beyond PyTorch (built-in pure-Python SafeTensors writer fallback)
"""
import argparse
import glob
import json
import math
import os
import struct
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / float(rank)
        self.lora_a = nn.Parameter(torch.randn(rank, base.in_features) * (1.0 / math.sqrt(rank)))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale

    def merged_weight(self) -> torch.Tensor:
        return (self.base.weight.data.float() + (self.lora_b.data.float() @ self.lora_a.data.float()) * self.scale).to(self.base.weight.dtype)


def apply_rope(x: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    # x: [B, n_heads, T, head_dim]
    b, nh, t, hd = x.shape
    half = hd // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / hd))
    pos = torch.arange(t, device=x.device, dtype=torch.float32)
    angles = torch.outer(pos, freqs)
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]
    x0 = x[..., 0::2].float()
    x1 = x[..., 1::2].float()
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    return torch.stack((out0, out1), dim=-1).flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        h = cfg["hidden_size"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = h // self.n_heads
        self.kv_dim = self.n_kv * self.head_dim
        self.rope_theta = float(cfg.get("rope_theta", 10000.0))

        self.q_proj = nn.Linear(h, h, bias=False)
        self.k_proj = nn.Linear(h, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(h, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(h, h, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        q = apply_rope(q, self.rope_theta)
        k = apply_rope(k, self.rope_theta)
        if self.n_kv != self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(b, t, h)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        h = cfg["hidden_size"]
        inter = cfg["intermediate_size"]
        self.gate_proj = nn.Linear(h, inter, bias=False)
        self.up_proj = nn.Linear(h, inter, bias=False)
        self.down_proj = nn.Linear(inter, h, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        eps = float(cfg.get("rms_norm_eps", 1e-5))
        self.input_layernorm = RMSNorm(cfg["hidden_size"], eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg["hidden_size"], eps)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class SovereignLlamaModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["num_hidden_layers"])])
        self.norm = RMSNorm(cfg["hidden_size"], float(cfg.get("rms_norm_eps", 1e-5)))
        self.tie = bool(cfg.get("tie_word_embeddings", True))
        self.lm_head = None if self.tie else nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)
        self._init_weights()

    def _init_weights(self):
        std = 0.02
        res_std = std / math.sqrt(2.0 * self.cfg["num_hidden_layers"])
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=std)
        for layer in self.layers:
            for m in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.mlp.gate_proj, layer.mlp.up_proj):
                nn.init.normal_(m.weight, mean=0.0, std=std)
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=res_std)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

    def inject_lora(self, rank: int, alpha: float):
        for p in self.parameters():
            p.requires_grad = False
        for layer in self.layers:
            layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, rank, alpha)
            layer.self_attn.k_proj = LoRALinear(layer.self_attn.k_proj, rank, alpha)
            layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, rank, alpha)
            layer.self_attn.o_proj = LoRALinear(layer.self_attn.o_proj, rank, alpha)
            layer.mlp.gate_proj = LoRALinear(layer.mlp.gate_proj, rank, alpha)
            layer.mlp.up_proj = LoRALinear(layer.mlp.up_proj, rank, alpha)
            layer.mlp.down_proj = LoRALinear(layer.mlp.down_proj, rank, alpha)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(idx)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        if self.lm_head is None:
            return F.linear(x, self.embed_tokens.weight)
        return self.lm_head(x)

    def export_hf_state_dict(self) -> dict:
        out = {"model.embed_tokens.weight": self.embed_tokens.weight.detach().cpu().float()}
        for i, layer in enumerate(self.layers):
            def get_w(mod):
                return mod.merged_weight().detach().cpu().float() if isinstance(mod, LoRALinear) else mod.weight.detach().cpu().float()
            out[f"model.layers.{i}.input_layernorm.weight"] = layer.input_layernorm.weight.detach().cpu().float()
            out[f"model.layers.{i}.self_attn.q_proj.weight"] = get_w(layer.self_attn.q_proj)
            out[f"model.layers.{i}.self_attn.k_proj.weight"] = get_w(layer.self_attn.k_proj)
            out[f"model.layers.{i}.self_attn.v_proj.weight"] = get_w(layer.self_attn.v_proj)
            out[f"model.layers.{i}.self_attn.o_proj.weight"] = get_w(layer.self_attn.o_proj)
            out[f"model.layers.{i}.post_attention_layernorm.weight"] = layer.post_attention_layernorm.weight.detach().cpu().float()
            out[f"model.layers.{i}.mlp.gate_proj.weight"] = get_w(layer.mlp.gate_proj)
            out[f"model.layers.{i}.mlp.up_proj.weight"] = get_w(layer.mlp.up_proj)
            out[f"model.layers.{i}.mlp.down_proj.weight"] = get_w(layer.mlp.down_proj)
        out["model.norm.weight"] = self.norm.weight.detach().cpu().float()
        if self.lm_head is not None:
            out["lm_head.weight"] = self.lm_head.weight.detach().cpu().float()
        return out


def save_safetensors_pure(state_dict: dict, path: str, metadata: dict):
    header = {"__metadata__": {k: str(v) for k, v in metadata.items()}}
    chunks = []
    offset = 0
    for name, tensor in state_dict.items():
        arr = tensor.contiguous().numpy().astype(np.float32, copy=False)
        raw = arr.tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    os.replace(tmp, path)


def load_safetensors_pure(path: str) -> dict:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        tensors = {}
        dtype_map = {"F32": np.float32, "F16": np.float16}
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            f.seek(data_start + start)
            raw = f.read(end - start)
            dt = dtype_map.get(meta["dtype"], np.float32)
            arr = np.frombuffer(raw, dtype=dt).reshape(meta["shape"]).astype(np.float32, copy=True)
            tensors[name] = torch.from_numpy(arr)
        return tensors


def detect_device():
    try:
        import torch_xla.core.xla_model as xm
        return xm.xla_device(), "tpu", xm
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda", None
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "mps", None
    return torch.device("cpu"), "cpu", None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--mode", choices=["pretrain", "sft", "lora"], default="pretrain")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--init-from", default="")
    args = parser.parse_args()

    with open(os.path.join(args.project, "blueprint_config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    device, kind, xm = detect_device()
    print(f"[ModelStudio Kernel] Device={device} ({kind}) | Mode={args.mode} | Steps={args.steps}", flush=True)

    shard_files = sorted(glob.glob(os.path.join(args.project, "shards", "train_*.bin")))
    if not shard_files:
        raise RuntimeError("No train_*.bin shards found. Run Corpus & BPE Sharding first.")

    model = SovereignLlamaModel(cfg)
    if args.init_from and os.path.isfile(args.init_from):
        print(f"[ModelStudio Kernel] Loading base weights from {args.init_from}...", flush=True)
        sd = load_safetensors_pure(args.init_from)
        mapped = {k.replace("model.", "", 1) if k.startswith("model.") else k: v for k, v in sd.items()}
        model.load_state_dict(mapped, strict=False)

    if args.mode == "lora":
        model.inject_lora(args.lora_rank, args.lora_alpha)
        print(f"[ModelStudio Kernel] Injected LoRA adapters (r={args.lora_rank}, alpha={args.lora_alpha})", flush=True)

    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    use_amp = kind == "cuda"
    amp_dtype = torch.bfloat16 if (kind == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    shard_idx = 0
    tokens = np.memmap(shard_files[0], dtype=np.uint32, mode="r")
    seq_len = min(args.seq_len, max(8, len(tokens) - 2))
    t0 = time.time()
    total_toks = 0
    warmup = max(2, args.steps // 10)

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        acc_loss = 0.0
        for _ in range(max(1, args.grad_accum)):
            max_start = max(1, len(tokens) - seq_len - 1)
            starts = np.random.randint(0, max_start, size=args.batch_size)
            x_np = np.stack([tokens[s:s + seq_len].astype(np.int64) for s in starts])
            y_np = np.stack([tokens[s + 1:s + 1 + seq_len].astype(np.int64) for s in starts])
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            total_toks += x.numel()

            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(x)
                    loss = F.cross_entropy(logits.view(-1, cfg["vocab_size"]), y.view(-1)) / args.grad_accum
                scaler.scale(loss).backward()
            else:
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, cfg["vocab_size"]), y.view(-1)) / args.grad_accum
                loss.backward()
            acc_loss += float(loss.detach().cpu().item())

        if step <= warmup:
            lr = args.lr * (step / float(warmup))
        else:
            prog = (step - warmup) / float(max(1, args.steps - warmup))
            lr = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if use_amp and amp_dtype == torch.float16:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            if xm is not None:
                xm.optimizer_step(optimizer)
            else:
                optimizer.step()

        if len(shard_files) > 1 and step % 50 == 0:
            shard_idx = (shard_idx + 1) % len(shard_files)
            tokens = np.memmap(shard_files[shard_idx], dtype=np.uint32, mode="r")

        elapsed = max(0.001, time.time() - t0)
        print(json.dumps({
            "event": "step",
            "step": step,
            "max_steps": args.steps,
            "loss": round(acc_loss, 5),
            "lr": lr,
            "tok_s": round(total_toks / elapsed, 1)
        }), flush=True)

    out_dir = os.path.join(args.project, "out")
    os.makedirs(out_dir, exist_ok=True)
    st_path = os.path.join(out_dir, "model.safetensors")
    save_safetensors_pure(model.export_hf_state_dict(), st_path, {
        "format": "pt",
        "producer": "ModelStudio IDE v2.0 GPU/TPU Kernel",
        "model_name": cfg["model_name"]
    })
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "vocab_size": cfg["vocab_size"],
            "hidden_size": cfg["hidden_size"],
            "intermediate_size": cfg["intermediate_size"],
            "num_hidden_layers": cfg["num_hidden_layers"],
            "num_attention_heads": cfg["num_attention_heads"],
            "num_key_value_heads": cfg["num_key_value_heads"],
            "max_position_embeddings": cfg["max_position_embeddings"],
            "rms_norm_eps": cfg["rms_norm_eps"],
            "rope_theta": cfg["rope_theta"],
            "tie_word_embeddings": cfg["tie_word_embeddings"]
        }, f, indent=2)
    print(f"[ModelStudio Kernel] Exported SafeTensors checkpoint -> {st_path}", flush=True)


if __name__ == "__main__":
    main()
"""";
}
