using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace ModelStudio.Core.Creation;

public enum LlmModelPreset
{
    Tiny,       // ~1-3M params — instant CPU demo & verification
    Nano,       // ~12M params — fast single-CPU/entry-GPU scratch model
    Micro,      // ~48M params — starter conversational/domain model
    Small,      // ~160M params — compact specialized assistant
    Medium,     // ~500M params — capable edge LLM
    Standard1B, // ~1.1B params — strong local model
    Standard3B, // ~3.2B params — workstation model
    Standard7B, // ~7.2B params — flagship dense LLM
    Custom
}

public enum LlmArchitectureFamily
{
    Llama,
    Gemma,
    Qwen,
    Mistral,
    CleanRoom
}

public enum LlmTrainingMode
{
    PretrainFromScratch,
    SupervisedFineTune,
    LoraFineTune
}

public enum ExportPrecision
{
    F32,
    F16,
    Q8_0
}

public sealed class LlmBlueprintConfig
{
    public string ModelName { get; set; } = "my-sovereign-llm";
    public LlmModelPreset Preset { get; set; } = LlmModelPreset.Nano;
    public LlmArchitectureFamily Family { get; set; } = LlmArchitectureFamily.Llama;

    public int VocabSize { get; set; } = 4096;
    public int HiddenSize { get; set; } = 256;
    public int IntermediateSize { get; set; } = 704;
    public int NumLayers { get; set; } = 6;
    public int NumAttentionHeads { get; set; } = 8;
    public int NumKvHeads { get; set; } = 4;
    public int ContextLength { get; set; } = 512;
    public float RopeTheta { get; set; } = 10000f;
    public float RmsNormEps { get; set; } = 1e-5f;
    public bool TieWordEmbeddings { get; set; } = true;
    public int RandomSeed { get; set; } = 42;

    // Training defaults
    public LlmTrainingMode TrainingMode { get; set; } = LlmTrainingMode.PretrainFromScratch;
    public float LearningRate { get; set; } = 3e-4f;
    public int BatchSize { get; set; } = 4;
    public int GradAccumSteps { get; set; } = 4;
    public int SequenceLength { get; set; } = 128;
    public int MaxSteps { get; set; } = 200;
    public int LoraRank { get; set; } = 16;
    public float LoraAlpha { get; set; } = 32f;
    public ExportPrecision DefaultExportPrecision { get; set; } = ExportPrecision.Q8_0;

    public string ChatTemplate { get; set; } =
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    public int HeadDim => NumAttentionHeads > 0 ? HiddenSize / NumAttentionHeads : 64;

    public string GgufArchitectureKey => Family switch
    {
        LlmArchitectureFamily.Llama => "llama",
        LlmArchitectureFamily.Gemma => "gemma",
        LlmArchitectureFamily.Qwen => "qwen2",
        LlmArchitectureFamily.Mistral => "llama",
        _ => "llama" // llama architecture is universally supported by llama.cpp, haven-cpp & Ollama
    };

    public void ValidateAndNormalize()
    {
        if (string.IsNullOrWhiteSpace(ModelName))
            ModelName = "custom-llm";

        VocabSize = Math.Clamp(VocabSize, 256, 262144);
        NumLayers = Math.Clamp(NumLayers, 1, 128);
        NumAttentionHeads = Math.Clamp(NumAttentionHeads, 1, 128);

        // Ensure HiddenSize is a multiple of NumAttentionHeads * 2 (for RoPE pairs)
        int align = Math.Max(32, NumAttentionHeads * 2);
        HiddenSize = Math.Max(align, ((HiddenSize + align - 1) / align) * align);

        // Ensure NumAttentionHeads is divisible by NumKvHeads (GQA)
        NumKvHeads = Math.Clamp(NumKvHeads, 1, NumAttentionHeads);
        while (NumAttentionHeads % NumKvHeads != 0 && NumKvHeads > 1)
            NumKvHeads--;

        // Ensure IntermediateSize is a multiple of 32 (for Q8_0 block quantization alignment)
        IntermediateSize = Math.Max(64, ((IntermediateSize + 31) / 32) * 32);
        ContextLength = Math.Clamp(ContextLength, 64, 131072);
        SequenceLength = Math.Clamp(SequenceLength, 16, ContextLength);
        BatchSize = Math.Clamp(BatchSize, 1, 256);
        GradAccumSteps = Math.Clamp(GradAccumSteps, 1, 256);
        MaxSteps = Math.Clamp(MaxSteps, 1, 10_000_000);
        LearningRate = Math.Clamp(LearningRate, 1e-7f, 1e-1f);
        LoraRank = Math.Clamp(LoraRank, 2, 256);
        LoraAlpha = Math.Clamp(LoraAlpha, 1f, 512f);
    }

    public static LlmBlueprintConfig CreatePreset(LlmModelPreset preset, string? name = null, LlmArchitectureFamily family = LlmArchitectureFamily.Llama)
    {
        var cfg = preset switch
        {
            LlmModelPreset.Tiny => new LlmBlueprintConfig
            {
                Preset = preset,
                VocabSize = 512,
                HiddenSize = 64,
                IntermediateSize = 192,
                NumLayers = 2,
                NumAttentionHeads = 4,
                NumKvHeads = 2,
                ContextLength = 256,
                SequenceLength = 64,
                BatchSize = 4,
                GradAccumSteps = 1,
                MaxSteps = 60,
                LearningRate = 3e-3f,
                TieWordEmbeddings = true
            },
            LlmModelPreset.Nano => new LlmBlueprintConfig
            {
                Preset = preset,
                VocabSize = 4096,
                HiddenSize = 256,
                IntermediateSize = 704,
                NumLayers = 6,
                NumAttentionHeads = 8,
                NumKvHeads = 4,
                ContextLength = 1024,
                SequenceLength = 256,
                BatchSize = 4,
                GradAccumSteps = 4,
                MaxSteps = 500,
                LearningRate = 6e-4f,
                TieWordEmbeddings = true
            },
            LlmModelPreset.Micro => new LlmBlueprintConfig
            {
                Preset = preset,
                VocabSize = 8192,
                HiddenSize = 512,
                IntermediateSize = 1408,
                NumLayers = 10,
                NumAttentionHeads = 8,
                NumKvHeads = 4,
                ContextLength = 2048,
                SequenceLength = 512,
                BatchSize = 4,
                GradAccumSteps = 8,
                MaxSteps = 2000,
                LearningRate = 4e-4f,
                TieWordEmbeddings = true
            },
            LlmModelPreset.Small => new LlmBlueprintConfig
            {
                Preset = preset,
                VocabSize = 16384,
                HiddenSize = 768,
                IntermediateSize = 2048,
                NumLayers = 14,
                NumAttentionHeads = 12,
                NumKvHeads = 4,
                ContextLength = 4096,
                SequenceLength = 1024,
                BatchSize = 4,
                GradAccumSteps = 8,
                MaxSteps = 5000,
                LearningRate = 3e-4f,
                TieWordEmbeddings = true
            },
            LlmModelPreset.Medium => new LlmBlueprintConfig
            {
                Preset = preset,
                VocabSize = 32000,
                HiddenSize = 1152,
                IntermediateSize = 3072,
                NumLayers = 20,
                NumAttentionHeads = 18,
                NumKvHeads = 6,
                ContextLength = 8192,
                SequenceLength = 2048,
                BatchSize = 2,
                GradAccumSteps = 16,
                MaxSteps = 10000,
                LearningRate = 2.5e-4f,
                TieWordEmbeddings = true
            },
            LlmModelPreset.Standard1B => new LlmBlueprintConfig
            {
                Preset = preset,
                VocabSize = 32000,
                HiddenSize = 2048,
                IntermediateSize = 5632,
                NumLayers = 22,
                NumAttentionHeads = 16,
                NumKvHeads = 4,
                ContextLength = 8192,
                SequenceLength = 2048,
                BatchSize = 2,
                GradAccumSteps = 16,
                MaxSteps = 25000,
                LearningRate = 2e-4f,
                TieWordEmbeddings = true
            },
            LlmModelPreset.Standard3B => new LlmBlueprintConfig
            {
                Preset = preset,
                VocabSize = 32000,
                HiddenSize = 3072,
                IntermediateSize = 8192,
                NumLayers = 28,
                NumAttentionHeads = 24,
                NumKvHeads = 8,
                ContextLength = 16384,
                SequenceLength = 2048,
                BatchSize = 1,
                GradAccumSteps = 32,
                MaxSteps = 50000,
                LearningRate = 1.5e-4f,
                TieWordEmbeddings = false
            },
            LlmModelPreset.Standard7B => new LlmBlueprintConfig
            {
                Preset = preset,
                VocabSize = 32000,
                HiddenSize = 4096,
                IntermediateSize = 11008,
                NumLayers = 32,
                NumAttentionHeads = 32,
                NumKvHeads = 8,
                ContextLength = 32768,
                SequenceLength = 4096,
                BatchSize = 1,
                GradAccumSteps = 32,
                MaxSteps = 100000,
                LearningRate = 1e-4f,
                TieWordEmbeddings = false
            },
            _ => new LlmBlueprintConfig { Preset = LlmModelPreset.Custom }
        };

        cfg.Family = family;
        cfg.ModelName = string.IsNullOrWhiteSpace(name) ? $"sovereign-{preset.ToString().ToLowerInvariant()}" : name.Trim();
        cfg.ValidateAndNormalize();
        return cfg;
    }
}

public sealed record LlmBlueprintMetrics(
    long EmbeddingParams,
    long AttentionParams,
    long FfnParams,
    long NormParams,
    long LmHeadParams,
    long TotalParams,
    long F32Bytes,
    long F16Bytes,
    long Q8Bytes,
    long Q4KBytes,
    double InferenceVramQ8Gb,
    double InferenceVramF16Gb,
    double TrainingVramBf16Gb,
    double TrainingVramLoraGb,
    double FlopsPerToken,
    long RecommendedChinchillaTokens)
{
    public string TotalParamsFormatted => FormatCount(TotalParams);
    public string ChinchillaTokensFormatted => FormatCount(RecommendedChinchillaTokens);

    public static string FormatCount(long n)
    {
        if (n >= 1_000_000_000) return $"{n / 1_000_000_000.0:F2}B";
        if (n >= 1_000_000) return $"{n / 1_000_000.0:F2}M";
        if (n >= 1_000) return $"{n / 1_000.0:F1}K";
        return n.ToString("N0");
    }

    public static string FormatBytes(long bytes)
    {
        if (bytes >= 1024L * 1024 * 1024) return $"{bytes / (1024.0 * 1024 * 1024):F2} GB";
        if (bytes >= 1024L * 1024) return $"{bytes / (1024.0 * 1024):F2} MB";
        if (bytes >= 1024L) return $"{bytes / 1024.0:F1} KB";
        return $"{bytes} B";
    }
}

public static class LlmBlueprintCalculator
{
    public static LlmBlueprintMetrics Calculate(LlmBlueprintConfig cfg)
    {
        cfg.ValidateAndNormalize();

        long h = cfg.HiddenSize;
        long ff = cfg.IntermediateSize;
        long l = cfg.NumLayers;
        long v = cfg.VocabSize;
        long headDim = cfg.HeadDim;
        long kvDim = cfg.NumKvHeads * headDim;

        long embParams = v * h;
        long attnPerLayer = (h * h) + (h * kvDim) + (h * kvDim) + (h * h); // Q, K, V, O
        long ffnPerLayer = 3L * h * ff; // SwiGLU gate, up, down
        long normPerLayer = 2L * h;     // attn_norm + ffn_norm

        long attnParams = l * attnPerLayer;
        long ffnParams = l * ffnPerLayer;
        long normParams = l * normPerLayer + h; // + final output_norm
        long lmHeadParams = cfg.TieWordEmbeddings ? 0 : v * h;
        long total = embParams + attnParams + ffnParams + normParams + lmHeadParams;

        long f32Bytes = total * 4L;
        long f16Bytes = total * 2L;
        long q8Bytes = (long)(total * 1.0625); // 34 bytes per 32 floats
        long q4KBytes = (long)(total * 0.5625); // ~4.5 bits/weight

        // KV cache at configured context (FP16 K + V per layer)
        double kvCacheBytes = 2.0 * l * cfg.ContextLength * kvDim * 2.0;
        double gb = 1024.0 * 1024.0 * 1024.0;

        double inferQ8Gb = (q8Bytes + kvCacheBytes) / gb + 0.15;
        double inferF16Gb = (f16Bytes + kvCacheBytes) / gb + 0.15;

        // Training VRAM (BF16 weights 2B + FP32 master 4B + grads 2B + AdamW m/v 8B = 16B/param + activations)
        double actBytes = cfg.BatchSize * cfg.SequenceLength * h * l * 10.0;
        double trainBf16Gb = (total * 16.0 + actBytes) / gb + 0.35;

        // LoRA training VRAM (BF16 base 2B + ~2% adapter AdamW states + activations)
        double trainLoraGb = (total * 2.3 + actBytes * 0.65) / gb + 0.35;

        // Training FLOPs per token (~6N dense transformer rule)
        double flopsPerToken = 6.0 * total;
        long chinchillaTokens = total * 20L;

        return new LlmBlueprintMetrics(
            embParams, attnParams, ffnParams, normParams, lmHeadParams, total,
            f32Bytes, f16Bytes, q8Bytes, q4KBytes,
            inferQ8Gb, inferF16Gb, trainBf16Gb, trainLoraGb,
            flopsPerToken, chinchillaTokens);
    }

    public static string FormatReport(LlmBlueprintConfig cfg)
    {
        var m = Calculate(cfg);
        return
            $"Model Blueprint: {cfg.ModelName} ({cfg.Family} / GGUF '{cfg.GgufArchitectureKey}')\n" +
            $"  • Total Parameters : {m.TotalParamsFormatted} ({m.TotalParams:N0})\n" +
            $"    - Embeddings     : {LlmBlueprintMetrics.FormatCount(m.EmbeddingParams)} (Vocab {cfg.VocabSize:N0}, Tied={cfg.TieWordEmbeddings})\n" +
            $"    - Attention (GQA): {LlmBlueprintMetrics.FormatCount(m.AttentionParams)} ({cfg.NumLayers}L × {cfg.NumAttentionHeads}Q / {cfg.NumKvHeads}KV heads, d={cfg.HeadDim})\n" +
            $"    - SwiGLU FFN     : {LlmBlueprintMetrics.FormatCount(m.FfnParams)} (Hidden {cfg.HiddenSize} → Inter {cfg.IntermediateSize})\n" +
            $"  • Disk Footprint   : F32 {LlmBlueprintMetrics.FormatBytes(m.F32Bytes)} | F16 {LlmBlueprintMetrics.FormatBytes(m.F16Bytes)} | Q8_0 {LlmBlueprintMetrics.FormatBytes(m.Q8Bytes)} | Q4_K {LlmBlueprintMetrics.FormatBytes(m.Q4KBytes)}\n" +
            $"  • Inference VRAM   : ~{m.InferenceVramQ8Gb:F2} GB (Q8_0) | ~{m.InferenceVramF16Gb:F2} GB (F16) @ {cfg.ContextLength:N0} ctx\n" +
            $"  • Training VRAM    : ~{m.TrainingVramBf16Gb:F2} GB (Full BF16) | ~{m.TrainingVramLoraGb:F2} GB (LoRA r={cfg.LoraRank})\n" +
            $"  • Compute / Token  : {m.FlopsPerToken / 1e9:F3} GFLOPs/tok  •  Chinchilla Optimal: ~{m.ChinchillaTokensFormatted} tokens";
    }
}

public sealed class LlmProjectManifest
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        Converters = { new JsonStringEnumConverter() }
    };

    public string SchemaVersion { get; set; } = "2.0";
    public string ProjectDirectory { get; set; } = string.Empty;
    public DateTimeOffset CreatedUtc { get; set; } = DateTimeOffset.UtcNow;
    public DateTimeOffset UpdatedUtc { get; set; } = DateTimeOffset.UtcNow;
    public LlmBlueprintConfig Blueprint { get; set; } = new();
    public string CorpusDirectory { get; set; } = string.Empty;
    public string TokenizerPath { get; set; } = string.Empty;
    public string ShardsDirectory { get; set; } = string.Empty;
    public string OutputDirectory { get; set; } = string.Empty;
    public string LatestGgufPath { get; set; } = string.Empty;
    public string LatestSafeTensorsPath { get; set; } = string.Empty;
    public long TrainTokenCount { get; set; }
    public long ValTokenCount { get; set; }
    public int CompletedSteps { get; set; }
    public float LastLoss { get; set; }

    public string ManifestPath => Path.Combine(ProjectDirectory, "modelstudio.project.json");

    public void Save()
    {
        Directory.CreateDirectory(ProjectDirectory);
        UpdatedUtc = DateTimeOffset.UtcNow;
        var json = JsonSerializer.Serialize(this, JsonOpts);
        var tmp = ManifestPath + ".tmp";
        File.WriteAllText(tmp, json);
        File.Move(tmp, ManifestPath, overwrite: true);
    }

    public static LlmProjectManifest Load(string projectDirOrManifestFile)
    {
        var path = Directory.Exists(projectDirOrManifestFile)
            ? Path.Combine(projectDirOrManifestFile, "modelstudio.project.json")
            : projectDirOrManifestFile;

        if (!File.Exists(path))
            throw new FileNotFoundException($"ModelStudio project manifest not found: {path}");

        var json = File.ReadAllText(path);
        var manifest = JsonSerializer.Deserialize<LlmProjectManifest>(json, JsonOpts)
            ?? throw new InvalidDataException("Invalid modelstudio.project.json manifest.");
        manifest.ProjectDirectory = Path.GetDirectoryName(Path.GetFullPath(path)) ?? projectDirOrManifestFile;
        return manifest;
    }
}
