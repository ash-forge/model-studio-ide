using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace ModelStudio.Core.Creation;

public sealed record StudioSiblingInfo(
    string Id,
    string DisplayName,
    string Domain,
    string Description,
    string? DirectoryPath,
    string? ExecutablePath,
    bool IsDetected,
    int ModelArtifactsFound);

public sealed record EcosystemModelArtifact(
    string StudioName,
    string ModelName,
    string Format,
    long SizeBytes,
    string FullPath,
    DateTime LastWriteTime)
{
    public string SizeFormatted => LlmBlueprintMetrics.FormatBytes(SizeBytes);
}

/// <summary>
/// Cross-platform, zero-hardcoded-path sibling studio discovery for the Sovereign AI Model Ecosystem:
/// discovers ModelStudio IDE, Diffusion Forge, LoRA Forge, Haven Diffusion, Haven-CPP, and Forge Train
/// relative to the current workspace root so users can inspect any generated model or launch sibling tools.
/// </summary>
public static class StudioEcosystemHub
{
    private static readonly (string Id, string Name, string Domain, string Description, string[] FolderCandidates, string[] ExeCandidates)[] StudioCatalog =
    [
        (
            "model-studio-ide",
            "ModelStudio IDE",
            "Text / LLM Creation & Inspection",
            "Create, tokenize, train, quantize, merge, inspect & publish Text LLMs (GGUF / SafeTensors).",
            ["model-studio-ide"],
            ["ModelStudio.App/bin/Release/net10.0-windows/ModelStudio.App.exe", "ModelStudio.App/bin/Debug/net10.0-windows/ModelStudio.App.exe"]
        ),
        (
            "diffusion-forge",
            "Diffusion Forge",
            "From-Scratch Image Models",
            "Build brand-new Clean-Room KL-VAE + Rectified Flow DiT image models from scratch in .NET 10.",
            ["diffusion-forge", "DiffusionForge"],
            ["DiffusionForge.App/bin/Release/net10.0-windows/DiffusionForge.App.exe", "DiffusionForge.App/bin/Debug/net10.0-windows/DiffusionForge.App.exe", "bin/Release/net10.0-windows/DiffusionForge.exe"]
        ),
        (
            "lora-forge",
            "LoRA Forge",
            "Diffusion LoRA Adapters",
            "Dataset prep, WD14/VLM captioning, and Local/CUDA/TPU LoRA training for SDXL, FLUX, Pony & Wan.",
            ["lora-forge", "LoraForge"],
            ["LoraForge.App/bin/Release/net10.0-windows/LoraForge.App.exe", "LoraForge.App/bin/Debug/net10.0-windows/LoraForge.App.exe", "bin/Release/net10.0-windows/LoraForge.exe"]
        ),
        (
            "haven-diffusion",
            "Haven Diffusion",
            "Native C++ Image Runtime",
            "High-throughput pure C++ local image generation server (sd-server / sd-cli) with spatial MultiDiffusion.",
            ["haven-diffusion"],
            ["build/bin/Release/sd-server.exe", "build/bin/sd-server.exe", "build/bin/sd-server"]
        ),
        (
            "haven-cpp",
            "Haven-CPP",
            "Native C++ LLM Runtime",
            "Bare-metal ISO C++20 SIMD/AVX2 LLM inference runtime for GGUF models.",
            ["haven-cpp"],
            ["build/Release/haven-cli.exe", "build/haven-cli.exe", "build/haven-cli"]
        ),
        (
            "forge-train",
            "Forge Train",
            "Distributed Training Pipelines",
            "Automated cloud/workstation fine-tuning, quantization & publishing infrastructure.",
            ["forge-train"],
            []
        )
    ];

    public static string? InferWorkspaceRoot(string? customWorkspaceRoot = null)
    {
        if (!string.IsNullOrWhiteSpace(customWorkspaceRoot) && Directory.Exists(customWorkspaceRoot))
            return Path.GetFullPath(customWorkspaceRoot);

        // Walk upward from both AppContext.BaseDirectory and CurrentDirectory looking for a parent containing sibling repos
        foreach (var seed in new[] { AppContext.BaseDirectory, Directory.GetCurrentDirectory() })
        {
            var cur = new DirectoryInfo(seed);
            for (int depth = 0; depth < 7 && cur is not null; depth++, cur = cur.Parent)
            {
                int hits = 0;
                foreach (var entry in StudioCatalog)
                {
                    if (entry.FolderCandidates.Any(f => Directory.Exists(Path.Combine(cur.FullName, f))))
                        hits++;
                }
                if (hits >= 2)
                    return cur.FullName;
            }
        }

        // Fallback to parent of current directory
        return Directory.GetParent(Directory.GetCurrentDirectory())?.FullName;
    }

    public static (string? WorkspaceRoot, List<StudioSiblingInfo> Studios, List<EcosystemModelArtifact> Artifacts) Discover(string? customWorkspaceRoot = null, int maxArtifacts = 120)
    {
        var root = InferWorkspaceRoot(customWorkspaceRoot);
        var studios = new List<StudioSiblingInfo>();
        var artifacts = new List<EcosystemModelArtifact>();

        foreach (var entry in StudioCatalog)
        {
            string? foundDir = null;
            if (!string.IsNullOrWhiteSpace(root))
            {
                foreach (var folder in entry.FolderCandidates)
                {
                    var candidate = Path.Combine(root, folder);
                    if (Directory.Exists(candidate))
                    {
                        foundDir = candidate;
                        break;
                    }
                }
            }

            string? foundExe = null;
            int modelCount = 0;

            if (foundDir is not null)
            {
                foreach (var relExe in entry.ExeCandidates)
                {
                    var exeCandidate = Path.Combine(foundDir, relExe.Replace('/', Path.DirectorySeparatorChar));
                    if (File.Exists(exeCandidate))
                    {
                        foundExe = exeCandidate;
                        break;
                    }
                }

                var foundModels = ScanModelArtifacts(foundDir, entry.Name, maxPerStudio: 30);
                modelCount = foundModels.Count;
                artifacts.AddRange(foundModels);
            }

            studios.Add(new StudioSiblingInfo(
                entry.Id, entry.Name, entry.Domain, entry.Description,
                foundDir, foundExe, foundDir is not null, modelCount));
        }

        var orderedArtifacts = artifacts
            .OrderByDescending(a => a.LastWriteTime)
            .Take(maxArtifacts)
            .ToList();

        return (root, studios, orderedArtifacts);
    }

    private static List<EcosystemModelArtifact> ScanModelArtifacts(string studioRoot, string studioName, int maxPerStudio)
    {
        var results = new List<EcosystemModelArtifact>();
        var ignored = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { ".git", "bin", "obj", "node_modules", ".venv", "venv" };

        var queue = new Queue<(string Path, int Depth)>();
        queue.Enqueue((studioRoot, 0));

        while (queue.Count > 0 && results.Count < maxPerStudio)
        {
            var (dir, depth) = queue.Dequeue();
            if (depth > 4) continue;

            IEnumerable<string> files;
            try { files = Directory.EnumerateFiles(dir); }
            catch { continue; }

            foreach (var f in files)
            {
                var ext = Path.GetExtension(f).ToLowerInvariant();
                if (ext is ".gguf" or ".safetensors" or ".onnx" or ".tflite")
                {
                    try
                    {
                        var fi = new FileInfo(f);
                        if (fi.Length > 1024)
                        {
                            results.Add(new EcosystemModelArtifact(
                                studioName,
                                fi.Name,
                                ext.TrimStart('.').ToUpperInvariant(),
                                fi.Length,
                                fi.FullName,
                                fi.LastWriteTime));
                            if (results.Count >= maxPerStudio) break;
                        }
                    }
                    catch { }
                }
            }

            IEnumerable<string> subDirs;
            try { subDirs = Directory.EnumerateDirectories(dir); }
            catch { continue; }

            foreach (var sub in subDirs)
            {
                if (!ignored.Contains(Path.GetFileName(sub)))
                    queue.Enqueue((sub, depth + 1));
            }
        }

        return results;
    }
}
