using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace ModelStudio.Core.Creation;

public sealed record LlmTrainStepEvent(
    int Step,
    int MaxSteps,
    float TrainLoss,
    float? ValLoss,
    float LearningRate,
    double TokensPerSec,
    string? SampleText = null);

public sealed class LlmGenerateOptions
{
    public int MaxNewTokens { get; set; } = 96;
    public float Temperature { get; set; } = 0.75f;
    public int TopK { get; set; } = 40;
    public float TopP { get; set; } = 0.9f;
    public float RepetitionPenalty { get; set; } = 1.12f;
    public int Seed { get; set; } = 0;
}

public sealed class LlmLayerWeights
{
    public required float[] AttnNorm { get; init; } // [H]
    public required float[] Wq { get; init; }       // [H, H]
    public required float[] Wk { get; init; }       // [KvDim, H]
    public required float[] Wv { get; init; }       // [KvDim, H]
    public required float[] Wo { get; init; }       // [H, H]
    public required float[] FfnNorm { get; init; }  // [H]
    public required float[] Wgate { get; init; }    // [Inter, H]
    public required float[] Wup { get; init; }      // [Inter, H]
    public required float[] Wdown { get; init; }    // [H, Inter]
}

/// <summary>
/// Pure zero-NuGet .NET 10 Clean-Room Decoder-Only Transformer (Llama/GQA/RoPE/RMSNorm/SwiGLU):
/// Supports scratch initialization, real native SIMD CPU training (AdamW + full backprop),
/// pure C# KV-cached autoregressive generation, and direct SafeTensors & GGUF v3 (F32/F16/Q8_0) export/load.
/// </summary>
public sealed class CleanRoomLlmModel
{
    public LlmBlueprintConfig Config { get; }
    public float[] TokenEmbd { get; }     // [Vocab, H]
    public LlmLayerWeights[] Layers { get; }
    public float[] OutputNorm { get; }    // [H]
    public float[]? OutputWeight { get; } // [Vocab, H] if not tied

    public int KvDim => Config.NumKvHeads * Config.HeadDim;

    public CleanRoomLlmModel(
        LlmBlueprintConfig config,
        float[] tokenEmbd,
        LlmLayerWeights[] layers,
        float[] outputNorm,
        float[]? outputWeight)
    {
        Config = config;
        TokenEmbd = tokenEmbd;
        Layers = layers;
        OutputNorm = outputNorm;
        OutputWeight = outputWeight;
    }

    public static CleanRoomLlmModel InitializeFromBlueprint(LlmBlueprintConfig config)
    {
        config.ValidateAndNormalize();
        var rng = new Random(config.RandomSeed);

        int v = config.VocabSize;
        int h = config.HiddenSize;
        int inter = config.IntermediateSize;
        int kvDim = config.NumKvHeads * config.HeadDim;
        float baseStd = 0.02f;
        float residualStd = baseStd / MathF.Sqrt(2f * config.NumLayers);

        var embd = RandNormal(rng, v * h, baseStd);
        var layers = new LlmLayerWeights[config.NumLayers];
        for (int i = 0; i < config.NumLayers; i++)
        {
            layers[i] = new LlmLayerWeights
            {
                AttnNorm = Filled(h, 1f),
                Wq = RandNormal(rng, h * h, baseStd),
                Wk = RandNormal(rng, kvDim * h, baseStd),
                Wv = RandNormal(rng, kvDim * h, baseStd),
                Wo = RandNormal(rng, h * h, residualStd),
                FfnNorm = Filled(h, 1f),
                Wgate = RandNormal(rng, inter * h, baseStd),
                Wup = RandNormal(rng, inter * h, baseStd),
                Wdown = RandNormal(rng, h * inter, residualStd)
            };
        }

        var outNorm = Filled(h, 1f);
        float[]? outWeight = config.TieWordEmbeddings ? null : RandNormal(rng, v * h, baseStd);
        return new CleanRoomLlmModel(config, embd, layers, outNorm, outWeight);
    }

    public IEnumerable<(string GgufName, string HfName, float[] Data, ulong[] GgufDims, ulong[] HfDims, bool AllowQuantize)> EnumerateTensors()
    {
        ulong v = (ulong)Config.VocabSize;
        ulong h = (ulong)Config.HiddenSize;
        ulong inter = (ulong)Config.IntermediateSize;
        ulong kv = (ulong)KvDim;

        // Note: GGUF puts inner/contiguous dim first [inDim, outDim]; SafeTensors puts [outDim, inDim].
        yield return ("token_embd.weight", "model.embed_tokens.weight", TokenEmbd, [h, v], [v, h], true);

        for (int i = 0; i < Layers.Length; i++)
        {
            var l = Layers[i];
            yield return ($"blk.{i}.attn_norm.weight", $"model.layers.{i}.input_layernorm.weight", l.AttnNorm, [h], [h], false);
            yield return ($"blk.{i}.attn_q.weight", $"model.layers.{i}.self_attn.q_proj.weight", l.Wq, [h, h], [h, h], true);
            yield return ($"blk.{i}.attn_k.weight", $"model.layers.{i}.self_attn.k_proj.weight", l.Wk, [h, kv], [kv, h], true);
            yield return ($"blk.{i}.attn_v.weight", $"model.layers.{i}.self_attn.v_proj.weight", l.Wv, [h, kv], [kv, h], true);
            yield return ($"blk.{i}.attn_output.weight", $"model.layers.{i}.self_attn.o_proj.weight", l.Wo, [h, h], [h, h], true);
            yield return ($"blk.{i}.ffn_norm.weight", $"model.layers.{i}.post_attention_layernorm.weight", l.FfnNorm, [h], [h], false);
            yield return ($"blk.{i}.ffn_gate.weight", $"model.layers.{i}.mlp.gate_proj.weight", l.Wgate, [h, inter], [inter, h], true);
            yield return ($"blk.{i}.ffn_up.weight", $"model.layers.{i}.mlp.up_proj.weight", l.Wup, [h, inter], [inter, h], true);
            yield return ($"blk.{i}.ffn_down.weight", $"model.layers.{i}.mlp.down_proj.weight", l.Wdown, [inter, h], [h, inter], true);
        }

        yield return ("output_norm.weight", "model.norm.weight", OutputNorm, [h], [h], false);

        if (OutputWeight is not null)
            yield return ("output.weight", "lm_head.weight", OutputWeight, [h, v], [v, h], true);
    }

    public void ExportGguf(string outputPath, NativeBpeTokenizer? tokenizer = null, ExportPrecision precision = ExportPrecision.Q8_0)
    {
        var dir = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrWhiteSpace(dir)) Directory.CreateDirectory(dir);

        var arch = Config.GgufArchitectureKey;
        var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            ["general.architecture"] = arch,
            ["general.name"] = Config.ModelName,
            ["general.author"] = "ModelStudio IDE",
            ["general.alignment"] = 32u,
            ["general.file_type"] = precision switch
            {
                ExportPrecision.F32 => 0u,
                ExportPrecision.F16 => 1u,
                ExportPrecision.Q8_0 => 7u,
                _ => 0u
            },
            [$"{arch}.context_length"] = (uint)Config.ContextLength,
            [$"{arch}.embedding_length"] = (uint)Config.HiddenSize,
            [$"{arch}.block_count"] = (uint)Config.NumLayers,
            [$"{arch}.feed_forward_length"] = (uint)Config.IntermediateSize,
            [$"{arch}.attention.head_count"] = (uint)Config.NumAttentionHeads,
            [$"{arch}.attention.head_count_kv"] = (uint)Config.NumKvHeads,
            [$"{arch}.attention.layer_norm_rms_epsilon"] = Config.RmsNormEps,
            [$"{arch}.rope.freq_base"] = Config.RopeTheta,
            [$"{arch}.rope.dimension_count"] = (uint)Config.HeadDim,
            [$"{arch}.vocab_size"] = (uint)Config.VocabSize,
            ["modelstudio.tie_word_embeddings"] = Config.TieWordEmbeddings
        };

        if (!string.IsNullOrWhiteSpace(Config.ChatTemplate))
            metadata["tokenizer.chat_template"] = Config.ChatTemplate;

        var activeTok = tokenizer ?? NativeBpeTokenizer.CreateBaseByteTokenizer();
        var (tokens, merges, tokenTypes) = activeTok.ToGgufMetadataArrays();
        // Pad token array to match Config.VocabSize if needed
        while (tokens.Count < Config.VocabSize)
        {
            tokens.Add($"<|extra_{tokens.Count}|>");
            tokenTypes.Add(3);
        }

        metadata["tokenizer.ggml.model"] = "gpt2";
        metadata["tokenizer.ggml.tokens"] = tokens;
        metadata["tokenizer.ggml.token_type"] = tokenTypes;
        if (merges.Count > 0)
            metadata["tokenizer.ggml.merges"] = merges;
        metadata["tokenizer.ggml.bos_token_id"] = (uint)activeTok.BosId;
        metadata["tokenizer.ggml.eos_token_id"] = (uint)activeTok.EosId;
        metadata["tokenizer.ggml.padding_token_id"] = (uint)activeTok.PadId;
        metadata["tokenizer.ggml.unknown_token_id"] = (uint)activeTok.UnkId;

        var targetType = precision switch
        {
            ExportPrecision.F16 => GgmlType.F16,
            ExportPrecision.Q8_0 => GgmlType.Q8_0,
            _ => GgmlType.F32
        };

        // Pre-encode tensor buffers & compute 32-byte aligned offsets
        var encodedTensors = new List<(string Name, ulong[] Dims, GgmlType Type, ulong Offset, byte[] Bytes)>();
        ulong runningOffset = 0;
        const ulong align = 32;

        foreach (var (ggufName, _, data, ggufDims, _, allowQuant) in EnumerateTensors())
        {
            var effectiveType = allowQuant && (targetType != GgmlType.Q8_0 || TensorCodec.CanQuantizeQ8(ggufDims))
                ? targetType
                : GgmlType.F32;

            var bytes = TensorCodec.QuantizeFromF32(data, effectiveType);
            encodedTensors.Add((ggufName, ggufDims, effectiveType, runningOffset, bytes));
            ulong paddedLen = ((ulong)bytes.Length + (align - 1)) & ~(align - 1);
            runningOffset += paddedLen;
        }

        var tmpPath = outputPath + ".tmp";
        using (var fs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 131072))
        using (var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: true))
        {
            bw.Write(0x46554747u); // 'GGUF'
            bw.Write(3u);          // Version 3
            bw.Write((ulong)encodedTensors.Count);
            bw.Write((ulong)metadata.Count);

            foreach (var kv in metadata)
            {
                GgufWriter.WriteGgufKeyValue(bw, kv.Key, kv.Value);
            }

            foreach (var t in encodedTensors)
            {
                GgufWriter.WriteGgufStringPublic(bw, t.Name);
                bw.Write((uint)t.Dims.Length);
                foreach (var d in t.Dims) bw.Write(d);
                bw.Write((uint)t.Type);
                bw.Write(t.Offset);
            }

            bw.Flush();
            long pad = (32 - (fs.Position % 32)) % 32;
            for (int i = 0; i < pad; i++) bw.Write((byte)0);

            foreach (var t in encodedTensors)
            {
                bw.Write(t.Bytes);
                int tPad = (int)((32 - (t.Bytes.Length % 32)) % 32);
                for (int i = 0; i < tPad; i++) bw.Write((byte)0);
            }
            bw.Flush();
        }

        File.Move(tmpPath, outputPath, overwrite: true);
    }

    public string ExportSafeTensorsDirectory(string outputDir, NativeBpeTokenizer? tokenizer = null, bool useF16 = false)
    {
        Directory.CreateDirectory(outputDir);
        var modelPath = Path.Combine(outputDir, "model.safetensors");
        var dtype = useF16 ? "F16" : "F32";
        var ggmlType = useF16 ? GgmlType.F16 : GgmlType.F32;

        var headerMap = new Dictionary<string, object>
        {
            ["__metadata__"] = new Dictionary<string, string>
            {
                ["format"] = "pt",
                ["producer"] = "ModelStudio IDE v2.0",
                ["model_name"] = Config.ModelName,
                ["architecture"] = Config.GgufArchitectureKey
            }
        };

        var payloads = new List<byte[]>();
        ulong offset = 0;
        foreach (var (_, hfName, data, _, hfDims, allowQuant) in EnumerateTensors())
        {
            var effType = allowQuant ? ggmlType : GgmlType.F32;
            var effDtype = allowQuant ? dtype : "F32";
            var bytes = TensorCodec.QuantizeFromF32(data, effType);
            ulong end = offset + (ulong)bytes.Length;
            headerMap[hfName] = new Dictionary<string, object>
            {
                ["dtype"] = effDtype,
                ["shape"] = hfDims,
                ["data_offsets"] = new[] { offset, end }
            };
            payloads.Add(bytes);
            offset = end;
        }

        var headerBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(headerMap));
        var tmpPath = modelPath + ".tmp";
        using (var fs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 131072))
        using (var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: true))
        {
            bw.Write((ulong)headerBytes.Length);
            bw.Write(headerBytes);
            foreach (var p in payloads) bw.Write(p);
            bw.Flush();
        }
        File.Move(tmpPath, modelPath, overwrite: true);

        // Emit standard HuggingFace LlamaForCausalLM config.json
        var hfConfig = new Dictionary<string, object>
        {
            ["architectures"] = new[] { "LlamaForCausalLM" },
            ["model_type"] = "llama",
            ["vocab_size"] = Config.VocabSize,
            ["hidden_size"] = Config.HiddenSize,
            ["intermediate_size"] = Config.IntermediateSize,
            ["num_hidden_layers"] = Config.NumLayers,
            ["num_attention_heads"] = Config.NumAttentionHeads,
            ["num_key_value_heads"] = Config.NumKvHeads,
            ["max_position_embeddings"] = Config.ContextLength,
            ["rms_norm_eps"] = Config.RmsNormEps,
            ["rope_theta"] = Config.RopeTheta,
            ["tie_word_embeddings"] = Config.TieWordEmbeddings,
            ["bos_token_id"] = tokenizer?.BosId ?? 1,
            ["eos_token_id"] = tokenizer?.EosId ?? 2,
            ["pad_token_id"] = tokenizer?.PadId ?? 0,
            ["torch_dtype"] = useF16 ? "float16" : "float32"
        };
        File.WriteAllText(
            Path.Combine(outputDir, "config.json"),
            JsonSerializer.Serialize(hfConfig, new JsonSerializerOptions { WriteIndented = true }));

        if (tokenizer is not null)
            tokenizer.Save(Path.Combine(outputDir, "tokenizer.json"));

        return modelPath;
    }

    public static CleanRoomLlmModel LoadFromGguf(string ggufPath)
    {
        var header = GgufReader.ParseHeader(ggufPath);
        var arch = header.Metadata.TryGetValue("general.architecture", out var a) ? a.ToString() ?? "llama" : "llama";

        int ReadMetaInt(string suffix, int fallback) =>
            header.Metadata.TryGetValue($"{arch}.{suffix}", out var v) ? Convert.ToInt32(v) : fallback;
        float ReadMetaFloat(string suffix, float fallback) =>
            header.Metadata.TryGetValue($"{arch}.{suffix}", out var v) ? Convert.ToSingle(v) : fallback;

        var embInfo = header.Tensors.FirstOrDefault(t => t.Name == "token_embd.weight")
            ?? throw new InvalidDataException("GGUF missing 'token_embd.weight'.");

        int hidden = embInfo.Dimensions.Length >= 1 ? (int)embInfo.Dimensions[0] : ReadMetaInt("embedding_length", 256);
        int vocab = embInfo.Dimensions.Length >= 2 ? (int)embInfo.Dimensions[1] : ReadMetaInt("vocab_size", 4096);
        int numLayers = ReadMetaInt("block_count", header.Tensors.Count(t => t.Name.EndsWith(".attn_q.weight")));
        int inter = ReadMetaInt("feed_forward_length", hidden * 3);
        int nHeads = ReadMetaInt("attention.head_count", Math.Max(1, hidden / 32));
        int nKvHeads = ReadMetaInt("attention.head_count_kv", nHeads);

        var cfg = new LlmBlueprintConfig
        {
            ModelName = header.Metadata.TryGetValue("general.name", out var n) ? n.ToString() ?? "loaded" : Path.GetFileNameWithoutExtension(ggufPath),
            VocabSize = vocab,
            HiddenSize = hidden,
            IntermediateSize = inter,
            NumLayers = numLayers,
            NumAttentionHeads = nHeads,
            NumKvHeads = nKvHeads,
            ContextLength = ReadMetaInt("context_length", 1024),
            RopeTheta = ReadMetaFloat("rope.freq_base", 10000f),
            RmsNormEps = ReadMetaFloat("attention.layer_norm_rms_epsilon", 1e-5f),
            TieWordEmbeddings = !header.Tensors.Any(t => t.Name == "output.weight")
        };

        var tensorMap = header.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        using var fs = new FileStream(ggufPath, FileMode.Open, FileAccess.Read, FileShare.Read);

        float[] ReadTensor(string name)
        {
            if (!tensorMap.TryGetValue(name, out var info))
                throw new InvalidDataException($"Required GGUF tensor missing: {name}");
            long byteLen = TensorCodec.GetByteLength(info.Type, info.TotalElements);
            var raw = new byte[byteLen];
            fs.Seek(header.DataOffset + (long)info.Offset, SeekOrigin.Begin);
            fs.ReadExactly(raw);
            return TensorCodec.DequantizeToF32(raw, info.Type, (int)info.TotalElements);
        }

        var tokenEmbd = ReadTensor("token_embd.weight");
        var layers = new LlmLayerWeights[numLayers];
        for (int i = 0; i < numLayers; i++)
        {
            layers[i] = new LlmLayerWeights
            {
                AttnNorm = ReadTensor($"blk.{i}.attn_norm.weight"),
                Wq = ReadTensor($"blk.{i}.attn_q.weight"),
                Wk = ReadTensor($"blk.{i}.attn_k.weight"),
                Wv = ReadTensor($"blk.{i}.attn_v.weight"),
                Wo = ReadTensor($"blk.{i}.attn_output.weight"),
                FfnNorm = ReadTensor($"blk.{i}.ffn_norm.weight"),
                Wgate = ReadTensor($"blk.{i}.ffn_gate.weight"),
                Wup = ReadTensor($"blk.{i}.ffn_up.weight"),
                Wdown = ReadTensor($"blk.{i}.ffn_down.weight")
            };
        }

        var outNorm = ReadTensor("output_norm.weight");
        float[]? outWeight = tensorMap.ContainsKey("output.weight") ? ReadTensor("output.weight") : null;
        return new CleanRoomLlmModel(cfg, tokenEmbd, layers, outNorm, outWeight);
    }

    public static CleanRoomLlmModel LoadFromSafeTensors(string fileOrDir)
    {
        var stPath = Directory.Exists(fileOrDir) ? Path.Combine(fileOrDir, "model.safetensors") : fileOrDir;
        var dir = Path.GetDirectoryName(stPath) ?? ".";
        var cfgPath = Path.Combine(dir, "config.json");

        var header = SafeTensorsReader.ParseHeader(stPath);
        var tensorMap = header.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);

        int vocab = 4096, hidden = 256, inter = 704, numLayers = 4, nHeads = 8, nKvHeads = 4, ctx = 1024;
        float ropeTheta = 10000f, eps = 1e-5f;
        bool tie = !tensorMap.ContainsKey("lm_head.weight");

        if (File.Exists(cfgPath))
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(cfgPath));
            var root = doc.RootElement;
            if (root.TryGetProperty("vocab_size", out var e)) vocab = e.GetInt32();
            if (root.TryGetProperty("hidden_size", out e)) hidden = e.GetInt32();
            if (root.TryGetProperty("intermediate_size", out e)) inter = e.GetInt32();
            if (root.TryGetProperty("num_hidden_layers", out e)) numLayers = e.GetInt32();
            if (root.TryGetProperty("num_attention_heads", out e)) nHeads = e.GetInt32();
            if (root.TryGetProperty("num_key_value_heads", out e)) nKvHeads = e.GetInt32();
            if (root.TryGetProperty("max_position_embeddings", out e)) ctx = e.GetInt32();
            if (root.TryGetProperty("rope_theta", out e)) ropeTheta = e.GetSingle();
            if (root.TryGetProperty("rms_norm_eps", out e)) eps = e.GetSingle();
            if (root.TryGetProperty("tie_word_embeddings", out e)) tie = e.GetBoolean();
        }
        else if (tensorMap.TryGetValue("model.embed_tokens.weight", out var emb) && emb.Dimensions.Length == 2)
        {
            vocab = (int)emb.Dimensions[0];
            hidden = (int)emb.Dimensions[1];
            numLayers = header.Tensors.Count(t => t.Name.EndsWith(".self_attn.q_proj.weight"));
        }

        var cfg = new LlmBlueprintConfig
        {
            ModelName = header.Metadata.TryGetValue("model_name", out var mn) ? mn.ToString() ?? "safetensors-llm" : Path.GetFileNameWithoutExtension(stPath),
            VocabSize = vocab,
            HiddenSize = hidden,
            IntermediateSize = inter,
            NumLayers = numLayers,
            NumAttentionHeads = nHeads,
            NumKvHeads = nKvHeads,
            ContextLength = ctx,
            RopeTheta = ropeTheta,
            RmsNormEps = eps,
            TieWordEmbeddings = tie
        };

        using var fs = new FileStream(stPath, FileMode.Open, FileAccess.Read, FileShare.Read);
        float[] ReadTensor(string name)
        {
            if (!tensorMap.TryGetValue(name, out var info))
                throw new InvalidDataException($"Required SafeTensors tensor missing: {name}");
            long byteLen = TensorCodec.GetByteLength(info.Type, info.TotalElements);
            var raw = new byte[byteLen];
            fs.Seek(header.DataOffset + (long)info.Offset, SeekOrigin.Begin);
            fs.ReadExactly(raw);
            return TensorCodec.DequantizeToF32(raw, info.Type, (int)info.TotalElements);
        }

        var tokenEmbd = ReadTensor("model.embed_tokens.weight");
        var layers = new LlmLayerWeights[numLayers];
        for (int i = 0; i < numLayers; i++)
        {
            layers[i] = new LlmLayerWeights
            {
                AttnNorm = ReadTensor($"model.layers.{i}.input_layernorm.weight"),
                Wq = ReadTensor($"model.layers.{i}.self_attn.q_proj.weight"),
                Wk = ReadTensor($"model.layers.{i}.self_attn.k_proj.weight"),
                Wv = ReadTensor($"model.layers.{i}.self_attn.v_proj.weight"),
                Wo = ReadTensor($"model.layers.{i}.self_attn.o_proj.weight"),
                FfnNorm = ReadTensor($"model.layers.{i}.post_attention_layernorm.weight"),
                Wgate = ReadTensor($"model.layers.{i}.mlp.gate_proj.weight"),
                Wup = ReadTensor($"model.layers.{i}.mlp.up_proj.weight"),
                Wdown = ReadTensor($"model.layers.{i}.mlp.down_proj.weight")
            };
        }

        var outNorm = ReadTensor("model.norm.weight");
        float[]? outWeight = tensorMap.ContainsKey("lm_head.weight") ? ReadTensor("lm_head.weight") : null;
        return new CleanRoomLlmModel(cfg, tokenEmbd, layers, outNorm, outWeight);
    }

    // ==================== PURE C# SIMD AUTOREGRESSIVE GENERATION (KV-CACHED) ====================

    public Task<string> GenerateAsync(
        NativeBpeTokenizer tokenizer,
        string prompt,
        LlmGenerateOptions? options = null,
        Action<string>? onToken = null,
        CancellationToken ct = default)
    {
        return Task.Run(() => GenerateSync(tokenizer, prompt, options ?? new LlmGenerateOptions(), onToken, ct), ct);
    }

    private string GenerateSync(
        NativeBpeTokenizer tokenizer,
        string prompt,
        LlmGenerateOptions opts,
        Action<string>? onToken,
        CancellationToken ct)
    {
        int h = Config.HiddenSize;
        int inter = Config.IntermediateSize;
        int nHeads = Config.NumAttentionHeads;
        int nKv = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        int kvDim = KvDim;
        int kvMul = nHeads / nKv;
        int maxCtx = Config.ContextLength;
        int v = Config.VocabSize;

        var promptIds = tokenizer.Encode(prompt, addBos: true, addEos: false);
        if (promptIds.Length == 0) promptIds = [tokenizer.BosId];

        int maxTotal = Math.Min(maxCtx, promptIds.Length + Math.Max(1, opts.MaxNewTokens));
        var kCache = new float[Layers.Length][];
        var vCache = new float[Layers.Length][];
        for (int l = 0; l < Layers.Length; l++)
        {
            kCache[l] = new float[maxTotal * kvDim];
            vCache[l] = new float[maxTotal * kvDim];
        }

        // Reusable scratch buffers (zero GC allocation per token!)
        var x = new float[h];
        var xb = new float[h];
        var xb2 = new float[h];
        var q = new float[h];
        var k = new float[kvDim];
        var val = new float[kvDim];
        var att = new float[maxTotal];
        var hb = new float[inter];
        var hb2 = new float[inter];
        var logits = new float[v];
        var lmHead = OutputWeight ?? TokenEmbd;

        void ForwardToken(int tokenId, int pos)
        {
            int safeId = Math.Clamp(tokenId, 0, v - 1);
            Array.Copy(TokenEmbd, safeId * h, x, 0, h);

            for (int l = 0; l < Layers.Length; l++)
            {
                var lw = Layers[l];
                RmsNorm(xb, x, lw.AttnNorm, Config.RmsNormEps);

                MatVec(q, lw.Wq, xb, h, h);
                MatVec(k, lw.Wk, xb, kvDim, h);
                MatVec(val, lw.Wv, xb, kvDim, h);

                ApplyRoPE(q, nHeads, headDim, pos, Config.RopeTheta);
                ApplyRoPE(k, nKv, headDim, pos, Config.RopeTheta);

                Array.Copy(k, 0, kCache[l], pos * kvDim, kvDim);
                Array.Copy(val, 0, vCache[l], pos * kvDim, kvDim);

                Array.Clear(xb);
                float invSqrtD = 1f / MathF.Sqrt(headDim);
                for (int head = 0; head < nHeads; head++)
                {
                    int qOff = head * headDim;
                    int kvHead = head / kvMul;
                    int kvBase = kvHead * headDim;

                    float maxScore = float.NegativeInfinity;
                    for (int t = 0; t <= pos; t++)
                    {
                        float dot = DotProduct(q, qOff, kCache[l], t * kvDim + kvBase, headDim) * invSqrtD;
                        att[t] = dot;
                        if (dot > maxScore) maxScore = dot;
                    }

                    float sumExp = 0f;
                    for (int t = 0; t <= pos; t++)
                    {
                        float e = MathF.Exp(att[t] - maxScore);
                        att[t] = e;
                        sumExp += e;
                    }
                    float invSum = 1f / (sumExp + 1e-12f);
                    for (int t = 0; t <= pos; t++) att[t] *= invSum;

                    for (int t = 0; t <= pos; t++)
                    {
                        float a = att[t];
                        int vOff = t * kvDim + kvBase;
                        for (int d = 0; d < headDim; d++)
                            xb[qOff + d] += a * vCache[l][vOff + d];
                    }
                }

                MatVec(xb2, lw.Wo, xb, h, h);
                for (int i = 0; i < h; i++) x[i] += xb2[i];

                // SwiGLU FFN
                RmsNorm(xb, x, lw.FfnNorm, Config.RmsNormEps);
                MatVec(hb, lw.Wgate, xb, inter, h);
                MatVec(hb2, lw.Wup, xb, inter, h);
                for (int i = 0; i < inter; i++)
                {
                    float g = hb[i];
                    float silu = g / (1f + MathF.Exp(-g));
                    hb[i] = silu * hb2[i];
                }
                MatVec(xb2, lw.Wdown, hb, h, inter);
                for (int i = 0; i < h; i++) x[i] += xb2[i];
            }

            RmsNorm(xb, x, OutputNorm, Config.RmsNormEps);
            MatVec(logits, lmHead, xb, v, h);
        }

        // Prefill prompt tokens
        for (int pos = 0; pos < promptIds.Length; pos++)
        {
            ct.ThrowIfCancellationRequested();
            ForwardToken(promptIds[pos], pos);
        }

        var rng = opts.Seed == 0 ? Random.Shared : new Random(opts.Seed);
        var generatedIds = new List<int>(opts.MaxNewTokens);
        var recentHistory = new List<int>(promptIds);
        int curPos = promptIds.Length;

        for (int step = 0; step < opts.MaxNewTokens && curPos < maxTotal; step++)
        {
            ct.ThrowIfCancellationRequested();

            // Repetition penalty
            if (opts.RepetitionPenalty > 1.0f)
            {
                int windowStart = Math.Max(0, recentHistory.Count - 64);
                for (int i = windowStart; i < recentHistory.Count; i++)
                {
                    int tid = recentHistory[i];
                    if (tid >= 0 && tid < v)
                        logits[tid] = logits[tid] > 0 ? logits[tid] / opts.RepetitionPenalty : logits[tid] * opts.RepetitionPenalty;
                }
            }

            int nextId = SampleToken(logits, opts.Temperature, opts.TopK, opts.TopP, rng);
            if (nextId == tokenizer.EosId || nextId == tokenizer.PadId)
                break;

            generatedIds.Add(nextId);
            recentHistory.Add(nextId);

            if (onToken is not null)
            {
                var piece = tokenizer.Decode(new[] { nextId }, skipSpecialTokens: true);
                if (!string.IsNullOrEmpty(piece))
                    onToken(piece);
            }

            ForwardToken(nextId, curPos);
            curPos++;
        }

        return tokenizer.Decode(generatedIds.ToArray(), skipSpecialTokens: true);
    }

    // ==================== PURE C# NATIVE CPU MICRO-TRAINER (FULL BACKPROP + ADAMW) ====================

    public Task<float> TrainOnCpuAsync(
        uint[] trainTokens,
        uint[]? valTokens,
        NativeBpeTokenizer tokenizer,
        LlmBlueprintConfig trainCfg,
        Action<LlmTrainStepEvent>? onStep = null,
        CancellationToken ct = default)
    {
        return Task.Run(() => TrainOnCpuSync(trainTokens, valTokens, tokenizer, trainCfg, onStep, ct), ct);
    }

    private float TrainOnCpuSync(
        uint[] trainTokens,
        uint[]? valTokens,
        NativeBpeTokenizer tokenizer,
        LlmBlueprintConfig trainCfg,
        Action<LlmTrainStepEvent>? onStep,
        CancellationToken ct)
    {
        int seqLen = Math.Clamp(trainCfg.SequenceLength, 8, Math.Min(Config.ContextLength, Math.Max(8, trainTokens.Length - 1)));
        if (trainTokens.Length < seqLen + 1)
            throw new InvalidOperationException($"Corpus needs at least {seqLen + 1} tokens for seqLen={seqLen} (got {trainTokens.Length}).");

        int v = Config.VocabSize;
        int h = Config.HiddenSize;
        int inter = Config.IntermediateSize;
        int nHeads = Config.NumAttentionHeads;
        int nKv = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        int kvDim = KvDim;
        int kvMul = nHeads / nKv;
        int numLayers = Layers.Length;
        float invSqrtD = 1f / MathF.Sqrt(headDim);

        // Register all trainable parameter arrays + matching gradients & AdamW (m, v) states
        var paramList = new List<(float[] W, float[] G, float[] M, float[] V, bool Decay)>();
        int AddParam(float[] w, bool decay)
        {
            int idx = paramList.Count;
            paramList.Add((w, new float[w.Length], new float[w.Length], new float[w.Length], decay));
            return idx;
        }

        int pEmbd = AddParam(TokenEmbd, false);
        var pLayers = new (int AttnNorm, int Wq, int Wk, int Wv, int Wo, int FfnNorm, int Wgate, int Wup, int Wdown)[numLayers];
        for (int l = 0; l < numLayers; l++)
        {
            pLayers[l] = (
                AddParam(Layers[l].AttnNorm, false),
                AddParam(Layers[l].Wq, true),
                AddParam(Layers[l].Wk, true),
                AddParam(Layers[l].Wv, true),
                AddParam(Layers[l].Wo, true),
                AddParam(Layers[l].FfnNorm, false),
                AddParam(Layers[l].Wgate, true),
                AddParam(Layers[l].Wup, true),
                AddParam(Layers[l].Wdown, true)
            );
        }
        int pOutNorm = AddParam(OutputNorm, false);
        int pOutW = OutputWeight is not null ? AddParam(OutputWeight, false) : pEmbd;

        var rng = new Random(trainCfg.RandomSeed + 7);
        int maxSteps = Math.Max(1, trainCfg.MaxSteps);
        int batchSize = Math.Clamp(trainCfg.BatchSize, 1, 16);
        float maxLr = trainCfg.LearningRate;
        float minLr = maxLr * 0.1f;
        int warmupSteps = Math.Max(2, maxSteps / 10);

        // Activation caches for a single sequence of length T = seqLen
        var layerXIn = new float[numLayers][];
        var layerAttnNormed = new float[numLayers][];
        var layerAttnRms = new float[numLayers][];
        var layerQ = new float[numLayers][];
        var layerK = new float[numLayers][];
        var layerV = new float[numLayers][];
        var layerAttProbs = new float[numLayers][];
        var layerAttnCtx = new float[numLayers][];
        var layerXMid = new float[numLayers][];
        var layerFfnNormed = new float[numLayers][];
        var layerFfnRms = new float[numLayers][];
        var layerGatePre = new float[numLayers][];
        var layerUpPre = new float[numLayers][];
        var layerFfnAct = new float[numLayers][];

        for (int l = 0; l < numLayers; l++)
        {
            layerXIn[l] = new float[seqLen * h];
            layerAttnNormed[l] = new float[seqLen * h];
            layerAttnRms[l] = new float[seqLen];
            layerQ[l] = new float[seqLen * h];
            layerK[l] = new float[seqLen * kvDim];
            layerV[l] = new float[seqLen * kvDim];
            layerAttProbs[l] = new float[nHeads * seqLen * seqLen];
            layerAttnCtx[l] = new float[seqLen * h];
            layerXMid[l] = new float[seqLen * h];
            layerFfnNormed[l] = new float[seqLen * h];
            layerFfnRms[l] = new float[seqLen];
            layerGatePre[l] = new float[seqLen * inter];
            layerUpPre[l] = new float[seqLen * inter];
            layerFfnAct[l] = new float[seqLen * inter];
        }

        var xCur = new float[seqLen * h];
        var xFinalNorm = new float[seqLen * h];
        var xFinalRms = new float[seqLen];
        var logits = new float[seqLen * v];
        var dLogits = new float[seqLen * v];
        var dx = new float[seqLen * h];
        var dNormIn = new float[seqLen * h];
        var dQ = new float[seqLen * h];
        var dK = new float[seqLen * kvDim];
        var dV = new float[seqLen * kvDim];
        var dCtx = new float[seqLen * h];
        var dGate = new float[seqLen * inter];
        var dUp = new float[seqLen * inter];
        var dFfnAct = new float[seqLen * inter];

        float ForwardAndBackwardSequence(uint[] tokens, int startOffset, float lossScale, bool doBackward)
        {
            // 1. Token embeddings
            for (int t = 0; t < seqLen; t++)
            {
                int id = Math.Clamp((int)tokens[startOffset + t], 0, v - 1);
                Array.Copy(TokenEmbd, id * h, xCur, t * h, h);
            }

            // 2. Transformer layers forward
            for (int l = 0; l < numLayers; l++)
            {
                var lw = Layers[l];
                Array.Copy(xCur, layerXIn[l], seqLen * h);

                for (int t = 0; t < seqLen; t++)
                {
                    layerAttnRms[l][t] = RmsNormSlice(layerAttnNormed[l], t * h, xCur, t * h, lw.AttnNorm, h, Config.RmsNormEps);
                    MatVecSlice(layerQ[l], t * h, lw.Wq, layerAttnNormed[l], t * h, h, h);
                    MatVecSlice(layerK[l], t * kvDim, lw.Wk, layerAttnNormed[l], t * h, kvDim, h);
                    MatVecSlice(layerV[l], t * kvDim, lw.Wv, layerAttnNormed[l], t * h, kvDim, h);
                    ApplyRoPESlice(layerQ[l], t * h, nHeads, headDim, t, Config.RopeTheta);
                    ApplyRoPESlice(layerK[l], t * kvDim, nKv, headDim, t, Config.RopeTheta);
                }

                // Causal Multi-Head GQA Attention
                Array.Clear(layerAttnCtx[l]);
                var probs = layerAttProbs[l];
                for (int head = 0; head < nHeads; head++)
                {
                    int kvHead = head / kvMul;
                    int qOff = head * headDim;
                    int kvOff = kvHead * headDim;
                    int pHeadBase = head * seqLen * seqLen;

                    for (int t = 0; t < seqLen; t++)
                    {
                        int pRow = pHeadBase + t * seqLen;
                        float maxS = float.NegativeInfinity;
                        for (int s = 0; s <= t; s++)
                        {
                            float score = DotProduct(layerQ[l], t * h + qOff, layerK[l], s * kvDim + kvOff, headDim) * invSqrtD;
                            probs[pRow + s] = score;
                            if (score > maxS) maxS = score;
                        }
                        float sumE = 0f;
                        for (int s = 0; s <= t; s++)
                        {
                            float e = MathF.Exp(probs[pRow + s] - maxS);
                            probs[pRow + s] = e;
                            sumE += e;
                        }
                        float invSum = 1f / (sumE + 1e-12f);
                        for (int s = 0; s <= t; s++) probs[pRow + s] *= invSum;

                        int ctxBase = t * h + qOff;
                        for (int s = 0; s <= t; s++)
                        {
                            float p = probs[pRow + s];
                            int vBase = s * kvDim + kvOff;
                            for (int d = 0; d < headDim; d++)
                                layerAttnCtx[l][ctxBase + d] += p * layerV[l][vBase + d];
                        }
                    }
                }

                // Output projection + residual
                for (int t = 0; t < seqLen; t++)
                {
                    MatVecSlice(layerXMid[l], t * h, lw.Wo, layerAttnCtx[l], t * h, h, h);
                    for (int i = 0; i < h; i++)
                        layerXMid[l][t * h + i] += layerXIn[l][t * h + i];
                }

                // SwiGLU FFN + residual
                for (int t = 0; t < seqLen; t++)
                {
                    layerFfnRms[l][t] = RmsNormSlice(layerFfnNormed[l], t * h, layerXMid[l], t * h, lw.FfnNorm, h, Config.RmsNormEps);
                    MatVecSlice(layerGatePre[l], t * inter, lw.Wgate, layerFfnNormed[l], t * h, inter, h);
                    MatVecSlice(layerUpPre[l], t * inter, lw.Wup, layerFfnNormed[l], t * h, inter, h);

                    int baseI = t * inter;
                    for (int i = 0; i < inter; i++)
                    {
                        float g = layerGatePre[l][baseI + i];
                        float sig = 1f / (1f + MathF.Exp(-g));
                        layerFfnAct[l][baseI + i] = (g * sig) * layerUpPre[l][baseI + i];
                    }

                    MatVecSlice(xCur, t * h, lw.Wdown, layerFfnAct[l], t * inter, h, inter);
                    for (int i = 0; i < h; i++)
                        xCur[t * h + i] += layerXMid[l][t * h + i];
                }
            }

            // 3. Final RMSNorm + LM Head + Cross-Entropy Loss
            var lmHeadW = OutputWeight ?? TokenEmbd;
            float seqLoss = 0f;
            float invT = 1f / seqLen;

            for (int t = 0; t < seqLen; t++)
            {
                xFinalRms[t] = RmsNormSlice(xFinalNorm, t * h, xCur, t * h, OutputNorm, h, Config.RmsNormEps);
                MatVecSlice(logits, t * v, lmHeadW, xFinalNorm, t * h, v, h);

                int lOff = t * v;
                float maxL = float.NegativeInfinity;
                for (int j = 0; j < v; j++)
                    if (logits[lOff + j] > maxL) maxL = logits[lOff + j];

                float sumE = 0f;
                for (int j = 0; j < v; j++)
                {
                    float e = MathF.Exp(logits[lOff + j] - maxL);
                    dLogits[lOff + j] = e;
                    sumE += e;
                }
                float invS = 1f / (sumE + 1e-12f);
                int targetId = Math.Clamp((int)tokens[startOffset + t + 1], 0, v - 1);
                float probTarget = MathF.Max(1e-12f, dLogits[lOff + targetId] * invS);
                seqLoss -= MathF.Log(probTarget);

                if (doBackward)
                {
                    float scale = lossScale * invT;
                    for (int j = 0; j < v; j++)
                        dLogits[lOff + j] = (dLogits[lOff + j] * invS) * scale;
                    dLogits[lOff + targetId] -= scale;
                }
            }

            float avgLoss = seqLoss * invT;
            if (!doBackward) return avgLoss;

            // 4. Backward through LM Head & Final RMSNorm
            Array.Clear(dx);
            var gLmHead = paramList[pOutW].G;
            var gOutNorm = paramList[pOutNorm].G;
            for (int t = 0; t < seqLen; t++)
            {
                LinearBackwardSlice(dNormIn, t * h, gLmHead, lmHeadW, xFinalNorm, t * h, dLogits, t * v, v, h);
                RmsNormBackwardSlice(dx, t * h, gOutNorm, xCur, t * h, OutputNorm, xFinalRms[t], dNormIn, t * h, h);
            }

            // 5. Backward through Transformer layers (reverse order)
            for (int l = numLayers - 1; l >= 0; l--)
            {
                var lw = Layers[l];
                var pl = pLayers[l];

                // FFN backward (dx is d(xOut), which splits to residual dXMid and FFN branch)
                Array.Clear(dFfnAct);
                Array.Clear(dGate);
                Array.Clear(dUp);
                Array.Clear(dNormIn);

                for (int t = 0; t < seqLen; t++)
                {
                    LinearBackwardSlice(dFfnAct, t * inter, paramList[pl.Wdown].G, lw.Wdown, layerFfnAct[l], t * inter, dx, t * h, h, inter);

                    int baseI = t * inter;
                    for (int i = 0; i < inter; i++)
                    {
                        float g = layerGatePre[l][baseI + i];
                        float sig = 1f / (1f + MathF.Exp(-g));
                        float silu = g * sig;
                        float dSilu = sig * (1f + g * (1f - sig));
                        float dAct = dFfnAct[baseI + i];
                        dUp[baseI + i] = dAct * silu;
                        dGate[baseI + i] = dAct * layerUpPre[l][baseI + i] * dSilu;
                    }

                    LinearBackwardSlice(dNormIn, t * h, paramList[pl.Wgate].G, lw.Wgate, layerFfnNormed[l], t * h, dGate, t * inter, inter, h);
                    LinearBackwardSlice(dNormIn, t * h, paramList[pl.Wup].G, lw.Wup, layerFfnNormed[l], t * h, dUp, t * inter, inter, h);

                    // Add FFN RMSNorm grad into dx (residual accumulation: dx already holds dXOut)
                    RmsNormBackwardSlice(dx, t * h, paramList[pl.FfnNorm].G, layerXMid[l], t * h, lw.FfnNorm, layerFfnRms[l][t], dNormIn, t * h, h);
                }

                // Attention output projection backward
                Array.Clear(dCtx);
                for (int t = 0; t < seqLen; t++)
                {
                    LinearBackwardSlice(dCtx, t * h, paramList[pl.Wo].G, lw.Wo, layerAttnCtx[l], t * h, dx, t * h, h, h);
                }

                // Attention backward
                Array.Clear(dQ);
                Array.Clear(dK);
                Array.Clear(dV);
                var probs = layerAttProbs[l];
                var dScores = new float[seqLen];

                for (int head = 0; head < nHeads; head++)
                {
                    int kvHead = head / kvMul;
                    int qOff = head * headDim;
                    int kvOff = kvHead * headDim;
                    int pHeadBase = head * seqLen * seqLen;

                    for (int t = 0; t < seqLen; t++)
                    {
                        int pRow = pHeadBase + t * seqLen;
                        int dCtxBase = t * h + qOff;

                        // dP[s] = dot(dCtx[t], V[s]) and dV[s] += P[s] * dCtx[t]
                        float sumPdP = 0f;
                        for (int s = 0; s <= t; s++)
                        {
                            float p = probs[pRow + s];
                            int vBase = s * kvDim + kvOff;
                            float dp = 0f;
                            for (int d = 0; d < headDim; d++)
                            {
                                float dc = dCtx[dCtxBase + d];
                                dp += dc * layerV[l][vBase + d];
                                dV[vBase + d] += p * dc;
                            }
                            dScores[s] = dp;
                            sumPdP += p * dp;
                        }

                        // Softmax backward -> dScore[s] = p * (dp - sumPdP) * invSqrtD
                        int qBase = t * h + qOff;
                        for (int s = 0; s <= t; s++)
                        {
                            float ds = probs[pRow + s] * (dScores[s] - sumPdP) * invSqrtD;
                            int kBase = s * kvDim + kvOff;
                            for (int d = 0; d < headDim; d++)
                            {
                                dQ[qBase + d] += ds * layerK[l][kBase + d];
                                dK[kBase + d] += ds * layerQ[l][qBase + d];
                            }
                        }
                    }
                }

                // Inverse RoPE + Q/K/V projections + Attn RMSNorm backward
                Array.Clear(dNormIn);
                for (int t = 0; t < seqLen; t++)
                {
                    ApplyRoPEBackwardSlice(dQ, t * h, nHeads, headDim, t, Config.RopeTheta);
                    ApplyRoPEBackwardSlice(dK, t * kvDim, nKv, headDim, t, Config.RopeTheta);

                    LinearBackwardSlice(dNormIn, t * h, paramList[pl.Wq].G, lw.Wq, layerAttnNormed[l], t * h, dQ, t * h, h, h);
                    LinearBackwardSlice(dNormIn, t * h, paramList[pl.Wk].G, lw.Wk, layerAttnNormed[l], t * h, dK, t * kvDim, kvDim, h);
                    LinearBackwardSlice(dNormIn, t * h, paramList[pl.Wv].G, lw.Wv, layerAttnNormed[l], t * h, dV, t * kvDim, kvDim, h);

                    // Residual accumulation into dx
                    RmsNormBackwardSlice(dx, t * h, paramList[pl.AttnNorm].G, layerXIn[l], t * h, lw.AttnNorm, layerAttnRms[l][t], dNormIn, t * h, h);
                }
            }

            // 6. Embedding backward
            var gEmbd = paramList[pEmbd].G;
            for (int t = 0; t < seqLen; t++)
            {
                int id = Math.Clamp((int)tokens[startOffset + t], 0, v - 1);
                int eOff = id * h;
                int dOff = t * h;
                for (int i = 0; i < h; i++)
                    gEmbd[eOff + i] += dx[dOff + i];
            }

            return avgLoss;
        }

        float lastLoss = 0f;
        int maxStart = trainTokens.Length - seqLen - 1;
        var sw = Stopwatch.StartNew();
        long totalTokensProcessed = 0;

        for (int step = 1; step <= maxSteps; step++)
        {
            ct.ThrowIfCancellationRequested();

            foreach (var p in paramList) Array.Clear(p.G);

            float batchLoss = 0f;
            float invB = 1f / batchSize;
            for (int b = 0; b < batchSize; b++)
            {
                int start = maxStart > 0 ? rng.Next(0, maxStart) : 0;
                batchLoss += ForwardAndBackwardSequence(trainTokens, start, invB, doBackward: true) * invB;
                totalTokensProcessed += seqLen;
            }
            lastLoss = batchLoss;

            // Global L2 gradient clipping (max norm = 1.0)
            double normSq = 0;
            foreach (var p in paramList)
            {
                var g = p.G;
                for (int i = 0; i < g.Length; i++) normSq += (double)g[i] * g[i];
            }
            float gradNorm = (float)Math.Sqrt(normSq);
            float clipScale = gradNorm > 1.0f ? 1.0f / (gradNorm + 1e-6f) : 1.0f;

            // Cosine LR schedule with linear warmup
            float lr;
            if (step <= warmupSteps)
                lr = maxLr * (step / (float)warmupSteps);
            else
            {
                float progress = (step - warmupSteps) / (float)Math.Max(1, maxSteps - warmupSteps);
                lr = minLr + 0.5f * (maxLr - minLr) * (1f + MathF.Cos(MathF.PI * progress));
            }

            // AdamW update
            const float beta1 = 0.9f, beta2 = 0.999f, adamEps = 1e-8f, wd = 0.01f;
            float bc1 = 1f - MathF.Pow(beta1, step);
            float bc2 = 1f - MathF.Pow(beta2, step);

            foreach (var p in paramList)
            {
                var w = p.W; var g = p.G; var m = p.M; var vBuf = p.V;
                float decayFactor = p.Decay ? (1f - lr * wd) : 1f;
                for (int i = 0; i < w.Length; i++)
                {
                    float gi = g[i] * clipScale;
                    float mi = beta1 * m[i] + (1f - beta1) * gi;
                    float vi = beta2 * vBuf[i] + (1f - beta2) * gi * gi;
                    m[i] = mi;
                    vBuf[i] = vi;
                    float mHat = mi / bc1;
                    float vHat = vi / bc2;
                    w[i] = w[i] * decayFactor - lr * mHat / (MathF.Sqrt(vHat) + adamEps);
                }
            }

            float? valLoss = null;
            string? sample = null;
            bool isCheckpointStep = step == 1 || step == maxSteps || step % Math.Max(1, maxSteps / 10) == 0;
            if (isCheckpointStep)
            {
                if (valTokens is not null && valTokens.Length > seqLen + 1)
                {
                    valLoss = ForwardAndBackwardSequence(valTokens, 0, 1f, doBackward: false);
                }
                if (step == maxSteps || step % Math.Max(5, maxSteps / 5) == 0)
                {
                    var seedPrompt = tokenizer.Decode(trainTokens.Take(Math.Min(6, trainTokens.Length)).Select(u => (int)u).ToArray(), skipSpecialTokens: true);
                    sample = GenerateSync(tokenizer, string.IsNullOrWhiteSpace(seedPrompt) ? "The " : seedPrompt,
                        new LlmGenerateOptions { MaxNewTokens = 28, Temperature = 0.7f, TopK = 20, Seed = 42 }, null, ct);
                }
            }

            double tokPerSec = totalTokensProcessed / Math.Max(0.001, sw.Elapsed.TotalSeconds);
            onStep?.Invoke(new LlmTrainStepEvent(step, maxSteps, lastLoss, valLoss, lr, tokPerSec, sample));
        }

        return lastLoss;
    }

    // ==================== SIMD MATH KERNELS ====================

    private static float DotProduct(float[] a, int aOff, float[] b, int bOff, int len)
    {
        int vecLen = Vector<float>.Count;
        int i = 0;
        float sum = 0f;
        if (Vector.IsHardwareAccelerated && len >= vecLen)
        {
            var acc = Vector<float>.Zero;
            for (; i <= len - vecLen; i += vecLen)
            {
                var va = new Vector<float>(a, aOff + i);
                var vb = new Vector<float>(b, bOff + i);
                acc += va * vb;
            }
            sum = Vector.Sum(acc);
        }
        for (; i < len; i++)
            sum += a[aOff + i] * b[bOff + i];
        return sum;
    }

    private static void MatVec(float[] dst, float[] mat, float[] x, int rows, int cols) =>
        MatVecSlice(dst, 0, mat, x, 0, rows, cols);

    private static void MatVecSlice(float[] dst, int dstOff, float[] mat, float[] x, int xOff, int rows, int cols)
    {
        for (int r = 0; r < rows; r++)
            dst[dstOff + r] = DotProduct(mat, r * cols, x, xOff, cols);
    }

    private static void LinearBackwardSlice(
        float[] dx, int dxOff, float[] dW, float[] W, float[] x, int xOff, float[] dy, int dyOff, int outDim, int inDim)
    {
        for (int r = 0; r < outDim; r++)
        {
            float dyr = dy[dyOff + r];
            if (dyr == 0f) continue;
            int wRow = r * inDim;
            for (int c = 0; c < inDim; c++)
            {
                dx[dxOff + c] += dyr * W[wRow + c];
                dW[wRow + c] += dyr * x[xOff + c];
            }
        }
    }

    private static void RmsNorm(float[] dst, float[] x, float[] weight, float eps) =>
        RmsNormSlice(dst, 0, x, 0, weight, x.Length, eps);

    private static float RmsNormSlice(float[] dst, int dstOff, float[] x, int xOff, float[] weight, int len, float eps)
    {
        float ss = DotProduct(x, xOff, x, xOff, len) / len + eps;
        float invRms = 1f / MathF.Sqrt(ss);
        for (int i = 0; i < len; i++)
            dst[dstOff + i] = x[xOff + i] * invRms * weight[i];
        return invRms;
    }

    private static void RmsNormBackwardSlice(
        float[] dxAccum, int dxOff, float[] dWeight, float[] x, int xOff, float[] weight, float invRms, float[] dy, int dyOff, int len)
    {
        float dot = 0f;
        for (int i = 0; i < len; i++)
        {
            float xi = x[xOff + i];
            float dyi = dy[dyOff + i];
            dWeight[i] += dyi * xi * invRms;
            dot += dyi * weight[i] * xi;
        }
        float coeff = dot * (invRms * invRms * invRms) / len;
        for (int i = 0; i < len; i++)
        {
            dxAccum[dxOff + i] += dy[dyOff + i] * weight[i] * invRms - x[xOff + i] * coeff;
        }
    }

    private static void ApplyRoPE(float[] vec, int nHeads, int headDim, int pos, float theta) =>
        ApplyRoPESlice(vec, 0, nHeads, headDim, pos, theta);

    private static void ApplyRoPESlice(float[] vec, int offset, int nHeads, int headDim, int pos, float theta)
    {
        for (int h = 0; h < nHeads; h++)
        {
            int hOff = offset + h * headDim;
            for (int i = 0; i < headDim; i += 2)
            {
                float freq = 1f / MathF.Pow(theta, i / (float)headDim);
                float angle = pos * freq;
                float cos = MathF.Cos(angle);
                float sin = MathF.Sin(angle);
                float v0 = vec[hOff + i];
                float v1 = vec[hOff + i + 1];
                vec[hOff + i] = v0 * cos - v1 * sin;
                vec[hOff + i + 1] = v0 * sin + v1 * cos;
            }
        }
    }

    private static void ApplyRoPEBackwardSlice(float[] dVec, int offset, int nHeads, int headDim, int pos, float theta)
    {
        for (int h = 0; h < nHeads; h++)
        {
            int hOff = offset + h * headDim;
            for (int i = 0; i < headDim; i += 2)
            {
                float freq = 1f / MathF.Pow(theta, i / (float)headDim);
                float angle = pos * freq;
                float cos = MathF.Cos(angle);
                float sin = MathF.Sin(angle);
                float g0 = dVec[hOff + i];
                float g1 = dVec[hOff + i + 1];
                dVec[hOff + i] = g0 * cos + g1 * sin;
                dVec[hOff + i + 1] = -g0 * sin + g1 * cos;
            }
        }
    }

    private static int SampleToken(float[] logits, float temperature, int topK, float topP, Random rng)
    {
        int n = logits.Length;
        if (temperature <= 1e-4f)
        {
            int best = 0;
            for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
            return best;
        }

        var indexed = new (int Id, float Val)[n];
        for (int i = 0; i < n; i++) indexed[i] = (i, logits[i] / temperature);
        Array.Sort(indexed, (a, b) => b.Val.CompareTo(a.Val));

        int k = topK > 0 ? Math.Min(topK, n) : n;
        float maxV = indexed[0].Val;
        var probs = new float[k];
        float sum = 0f;
        for (int i = 0; i < k; i++)
        {
            float e = MathF.Exp(indexed[i].Val - maxV);
            probs[i] = e;
            sum += e;
        }
        float invSum = 1f / (sum + 1e-12f);
        for (int i = 0; i < k; i++) probs[i] *= invSum;

        // Nucleus Top-P cutoff
        int cutoff = k;
        if (topP > 0f && topP < 1f)
        {
            float cum = 0f;
            for (int i = 0; i < k; i++)
            {
                cum += probs[i];
                if (cum >= topP) { cutoff = i + 1; break; }
            }
        }

        float totalP = 0f;
        for (int i = 0; i < cutoff; i++) totalP += probs[i];
        float r = (float)rng.NextDouble() * totalP;
        float acc = 0f;
        for (int i = 0; i < cutoff; i++)
        {
            acc += probs[i];
            if (r <= acc) return indexed[i].Id;
        }
        return indexed[0].Id;
    }

    private static float[] Filled(int len, float val)
    {
        var arr = new float[len];
        Array.Fill(arr, val);
        return arr;
    }

    private static float[] RandNormal(Random rng, int len, float std)
    {
        var arr = new float[len];
        for (int i = 0; i < len; i += 2)
        {
            double u1 = Math.Max(1e-12, rng.NextDouble());
            double u2 = rng.NextDouble();
            double mag = Math.Sqrt(-2.0 * Math.Log(u1)) * std;
            double theta = 2.0 * Math.PI * u2;
            arr[i] = (float)(mag * Math.Cos(theta));
            if (i + 1 < len) arr[i + 1] = (float)(mag * Math.Sin(theta));
        }
        return arr;
    }
}
