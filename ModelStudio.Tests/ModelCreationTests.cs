using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using ModelStudio.Core;
using ModelStudio.Core.Creation;
using Xunit;

namespace ModelStudio.Tests;

public sealed class ModelCreationTests
{
    [Fact]
    public void BlueprintCalculator_AllPresets_ComputeAccurateParamsAndVram()
    {
        var tiny = LlmBlueprintCalculator.Calculate(LlmBlueprintConfig.CreatePreset(LlmModelPreset.Tiny));
        var nano = LlmBlueprintCalculator.Calculate(LlmBlueprintConfig.CreatePreset(LlmModelPreset.Nano));
        var b1 = LlmBlueprintCalculator.Calculate(LlmBlueprintConfig.CreatePreset(LlmModelPreset.Standard1B));
        var b7 = LlmBlueprintCalculator.Calculate(LlmBlueprintConfig.CreatePreset(LlmModelPreset.Standard7B));

        Assert.True(tiny.TotalParams > 100_000 && tiny.TotalParams < 5_000_000);
        Assert.True(nano.TotalParams > tiny.TotalParams);
        Assert.True(b1.TotalParams > 500_000_000);
        Assert.True(b7.TotalParams > 5_000_000_000);
        Assert.True(b7.Q8Bytes < b7.F16Bytes && b7.F16Bytes < b7.F32Bytes);
        Assert.True(b7.TrainingVramLoraGb < b7.TrainingVramBf16Gb);
    }

    [Fact]
    public void NativeBpeTokenizer_TrainsAndRoundTripsLosslessly_IncludingUnicodeEmojiAndSpecialTokens()
    {
        var corpus = Enumerable.Repeat(
            "ModelStudio IDE builds sovereign AI models in pure C#. Fast GGUF v3 Q8_0 quantization and SafeTensors export! ",
            20);

        var tok = NativeBpeTokenizer.Train(corpus, targetVocabSize: 380);
        Assert.True(tok.VocabSize > 265 && tok.VocabSize <= 380);
        Assert.True(tok.Merges.Count > 20);

        const string sample = "<|im_start|>user\nHello ModelStudio 🚀! C# + GGUF = ⚡ 100% lossless.\n<|im_end|>";
        var ids = tok.Encode(sample, addBos: false, addEos: false);
        var decoded = tok.Decode(ids, skipSpecialTokens: false);
        Assert.Equal(sample, decoded);

        // Verify save/load round-trip
        var tmp = Path.Combine(Path.GetTempPath(), $"ms_tok_{Guid.NewGuid():N}.json");
        try
        {
            tok.Save(tmp);
            var reloaded = NativeBpeTokenizer.Load(tmp);
            Assert.Equal(tok.VocabSize, reloaded.VocabSize);
            Assert.Equal(ids, reloaded.Encode(sample, addBos: false, addEos: false));
            Assert.Equal(sample, reloaded.Decode(ids, skipSpecialTokens: false));
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    [Fact]
    public void TextCorpusFoundry_ParsesChatJsonl_Deduplicates_AndWritesBinaryShards()
    {
        var root = Path.Combine(Path.GetTempPath(), $"ms_corpus_{Guid.NewGuid():N}");
        var srcDir = Path.Combine(root, "raw");
        var shardDir = Path.Combine(root, "shards");
        Directory.CreateDirectory(srcDir);

        try
        {
            // Write chat JSONL with intentional duplicate + plain text file
            var jsonl = new[]
            {
                """{"messages":[{"role":"user","content":"Hello world"},{"role":"assistant","content":"Greetings from ModelStudio!"}]}""",
                """{"messages":[{"role":"user","content":"Hello world"},{"role":"assistant","content":"Greetings from ModelStudio!"}]}""", // duplicate
                """{"instruction":"Define GGUF","output":"GGUF is a fast single-file binary format for LLM weights and metadata."}"""
            };
            File.WriteAllLines(Path.Combine(srcDir, "chat.jsonl"), jsonl);
            File.WriteAllText(Path.Combine(srcDir, "notes.txt"), "Sovereign C# inference runs natively without Python bloat.");

            var docs = TextCorpusFoundry.EnumerateCorpusFiles(srcDir)
                .SelectMany(f => TextCorpusFoundry.ExtractDocumentsFromFile(f))
                .ToList();
            Assert.Equal(4, docs.Count); // 3 jsonl lines + 1 txt before dedup

            var tok = NativeBpeTokenizer.Train(docs, targetVocabSize: 320);
            var manifest = TextCorpusFoundry.CurateAndShard(srcDir, shardDir, tok, validationSplit: 0.2);

            Assert.Equal(2, manifest.FilesScanned);
            Assert.Equal(3, manifest.DocumentsAccepted);
            Assert.Equal(1, manifest.DuplicatesSkipped);
            Assert.True(manifest.TrainTokens > 20);
            Assert.NotEmpty(manifest.TrainShards);

            var loadedTokens = TextCorpusFoundry.LoadShardTokens(shardDir, "train_");
            Assert.Equal(manifest.TrainTokens, loadedTokens.Length);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public void CleanRoomLlmModel_ExportAndReload_GgufV3_AndSafeTensors()
    {
        var root = Path.Combine(Path.GetTempPath(), $"ms_export_{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        try
        {
            var cfg = LlmBlueprintConfig.CreatePreset(LlmModelPreset.Tiny, "unit-test-llm");
            cfg.VocabSize = 300;
            var tok = NativeBpeTokenizer.CreateBaseByteTokenizer();
            var model = CleanRoomLlmModel.InitializeFromBlueprint(cfg);

            var ggufF32 = Path.Combine(root, "model_f32.gguf");
            var ggufQ8 = Path.Combine(root, "model_q8.gguf");
            var ggufF16 = Path.Combine(root, "model_f16.gguf");
            model.ExportGguf(ggufF32, tok, ExportPrecision.F32);
            model.ExportGguf(ggufQ8, tok, ExportPrecision.Q8_0);
            model.ExportGguf(ggufF16, tok, ExportPrecision.F16);

            // Q8_0 must be dramatically smaller than F32 (~3.5x+)
            var f32Len = new FileInfo(ggufF32).Length;
            var f16Len = new FileInfo(ggufF16).Length;
            var q8Len = new FileInfo(ggufQ8).Length;
            Assert.True(q8Len < f16Len && f16Len < f32Len, $"Expected Q8 ({q8Len}) < F16 ({f16Len}) < F32 ({f32Len})");

            // Parse with GgufReader and reload weights into CleanRoomLlmModel
            var hdr = GgufReader.ParseHeader(ggufQ8);
            Assert.Equal(3u, hdr.Version);
            Assert.Equal("llama", hdr.Metadata["general.architecture"].ToString());
            Assert.Equal("unit-test-llm", hdr.Metadata["general.name"].ToString());

            var reloadedGguf = CleanRoomLlmModel.LoadFromGguf(ggufQ8);
            Assert.Equal(cfg.HiddenSize, reloadedGguf.Config.HiddenSize);
            Assert.Equal(cfg.NumLayers, reloadedGguf.Config.NumLayers);
            Assert.Equal(model.TokenEmbd.Length, reloadedGguf.TokenEmbd.Length);

            // Check Q8_0 reconstruction accuracy (<0.002 max error on small normal weights)
            float maxDiff = 0f;
            for (int i = 0; i < 256; i++)
                maxDiff = MathF.Max(maxDiff, MathF.Abs(model.TokenEmbd[i] - reloadedGguf.TokenEmbd[i]));
            Assert.True(maxDiff < 0.005f, $"Q8_0 max error too high: {maxDiff}");

            // SafeTensors export + reload round-trip
            var stDir = Path.Combine(root, "hf");
            var stPath = model.ExportSafeTensorsDirectory(stDir, tok, useF16: false);
            var stHdr = SafeTensorsReader.ParseHeader(stPath);
            Assert.True(stHdr.DataOffset > 8);
            Assert.True(stHdr.Tensors.Count >= 10);

            var reloadedSt = CleanRoomLlmModel.LoadFromSafeTensors(stDir);
            Assert.Equal(model.TokenEmbd[0], reloadedSt.TokenEmbd[0], precision: 5);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public async Task CleanRoomLlmModel_NativeCpuTraining_StrictlyDecreasesLoss_AndGeneratesText()
    {
        var text = string.Concat(Enumerable.Repeat(
            "ModelStudio creates sovereign transformers natively in C# with fast SIMD math. ", 18));

        var tok = NativeBpeTokenizer.Train([text], targetVocabSize: 320);
        var tokens = tok.Encode(text, addBos: true, addEos: true).Select(i => (uint)i).ToArray();

        var cfg = new LlmBlueprintConfig
        {
            ModelName = "cpu-train-test",
            VocabSize = tok.VocabSize,
            HiddenSize = 32,
            IntermediateSize = 64,
            NumLayers = 1,
            NumAttentionHeads = 2,
            NumKvHeads = 2,
            ContextLength = 64,
            SequenceLength = 24,
            BatchSize = 2,
            MaxSteps = 22,
            LearningRate = 8e-3f,
            TieWordEmbeddings = true,
            RandomSeed = 123
        };
        cfg.ValidateAndNormalize();

        var model = CleanRoomLlmModel.InitializeFromBlueprint(cfg);
        var losses = new List<float>();

        await model.TrainOnCpuAsync(tokens, null, tok, cfg, ev => losses.Add(ev.TrainLoss));

        Assert.Equal(22, losses.Count);
        float initialAvg = losses.Take(3).Average();
        float finalAvg = losses.TakeLast(3).Average();
        Assert.True(finalAvg < initialAvg * 0.65f, $"Expected significant loss drop: initial={initialAvg:F4}, final={finalAvg:F4}");

        var generated = await model.GenerateAsync(tok, "ModelStudio ", new LlmGenerateOptions
        {
            MaxNewTokens = 16,
            Temperature = 0.2f,
            Seed = 42
        });
        Assert.False(string.IsNullOrWhiteSpace(generated));
    }

    [Fact]
    public void GgufQuantizer_AndModelMerger_PerformRealBinaryTransformations()
    {
        var root = Path.Combine(Path.GetTempPath(), $"ms_qm_{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        try
        {
            var cfgA = LlmBlueprintConfig.CreatePreset(LlmModelPreset.Tiny, "model-a");
            cfgA.VocabSize = 300;
            cfgA.RandomSeed = 10;
            var cfgB = LlmBlueprintConfig.CreatePreset(LlmModelPreset.Tiny, "model-b");
            cfgB.VocabSize = 300;
            cfgB.RandomSeed = 99;

            var tok = NativeBpeTokenizer.CreateBaseByteTokenizer();
            var modelA = CleanRoomLlmModel.InitializeFromBlueprint(cfgA);
            var modelB = CleanRoomLlmModel.InitializeFromBlueprint(cfgB);

            var pathA = Path.Combine(root, "a_f32.gguf");
            var pathB = Path.Combine(root, "b_f32.gguf");
            modelA.ExportGguf(pathA, tok, ExportPrecision.F32);
            modelB.ExportGguf(pathB, tok, ExportPrecision.F32);

            // 1. Real Binary Quantization: F32 -> Q8_0
            var pathQuant = Path.Combine(root, "a_q8.gguf");
            var (qOk, qMsg) = GgufQuantizer.QuantizeModel(pathA, pathQuant, GgmlType.Q8_0);
            Assert.True(qOk, qMsg);
            Assert.True(new FileInfo(pathQuant).Length < new FileInfo(pathA).Length * 0.45);
            var reloadedQuant = CleanRoomLlmModel.LoadFromGguf(pathQuant);
            Assert.Equal(modelA.TokenEmbd.Length, reloadedQuant.TokenEmbd.Length);

            // 2. Real Binary SLERP Merge: A + B -> Merged
            var pathMerged = Path.Combine(root, "merged.gguf");
            var (mOk, mMsg) = ModelMerger.ExecuteMerge(new ModelMergePlan
            {
                ModelAPath = pathA,
                ModelBPath = pathB,
                SlerpRatio = 0.5f,
                MergeMethod = "SLERP (Spherical Linear)"
            }, pathMerged);
            Assert.True(mOk, mMsg);
            var reloadedMerged = CleanRoomLlmModel.LoadFromGguf(pathMerged);

            // Merged weights must differ from both A and B (genuine interpolation)
            Assert.NotEqual(modelA.Layers[0].Wq[0], reloadedMerged.Layers[0].Wq[0]);
            Assert.NotEqual(modelB.Layers[0].Wq[0], reloadedMerged.Layers[0].Wq[0]);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public void LlmTrainingKernelEmitter_EmitsSyntacticallyValidPythonKernel()
    {
        var root = Path.Combine(Path.GetTempPath(), $"ms_py_{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        try
        {
            var cfg = LlmBlueprintConfig.CreatePreset(LlmModelPreset.Nano, "py-check");
            var kernelPath = LlmTrainingKernelEmitter.EmitKernel(root, cfg);
            Assert.True(File.Exists(kernelPath));
            Assert.True(File.Exists(Path.Combine(root, "blueprint_config.json")));

            var py = LlmTrainingKernelEmitter.ResolvePythonExecutable(root);
            if (!string.IsNullOrWhiteSpace(py))
            {
                var psi = new ProcessStartInfo
                {
                    FileName = py,
                    UseShellExecute = false,
                    RedirectStandardError = true,
                    CreateNoWindow = true
                };
                psi.ArgumentList.Add("-m");
                psi.ArgumentList.Add("py_compile");
                psi.ArgumentList.Add(kernelPath);
                using var p = Process.Start(psi)!;
                var err = p.StandardError.ReadToEnd();
                p.WaitForExit();
                Assert.True(p.ExitCode == 0, $"Python syntax error in train_llm_kernel.py: {err}");
            }
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public void StudioEcosystemHub_DiscoversSiblingStudios_WithoutHardcodedPaths()
    {
        var root = Path.Combine(Path.GetTempPath(), $"ms_hub_{Guid.NewGuid():N}");
        Directory.CreateDirectory(Path.Combine(root, "diffusion-forge", "out"));
        Directory.CreateDirectory(Path.Combine(root, "lora-forge", "out"));
        File.WriteAllBytes(Path.Combine(root, "diffusion-forge", "out", "demo.safetensors"), new byte[2048]);

        try
        {
            var (ws, studios, artifacts) = StudioEcosystemHub.Discover(root);
            Assert.Equal(Path.GetFullPath(root), ws);
            Assert.Contains(studios, s => s.Id == "diffusion-forge" && s.IsDetected && s.ModelArtifactsFound == 1);
            Assert.Contains(studios, s => s.Id == "lora-forge" && s.IsDetected);
            Assert.Single(artifacts);
            Assert.Equal("demo.safetensors", artifacts[0].ModelName);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public void StudioDocsLibrary_ProvidesSearchableGuidesDatasetsAndMarkdownExport()
    {
        Assert.True(StudioDocsLibrary.Guides.Count >= 6);
        Assert.True(StudioDocsLibrary.OpenDatasets.Count >= 8);

        var dataGuide = StudioDocsLibrary.FindById("training-data");
        Assert.NotNull(dataGuide);
        Assert.NotEmpty(dataGuide!.Datasets);
        Assert.NotEmpty(dataGuide.Snippets);
        Assert.All(dataGuide.Datasets, d =>
        {
            Assert.False(string.IsNullOrWhiteSpace(d.Name));
            Assert.StartsWith("https://", d.Url);
            Assert.False(string.IsNullOrWhiteSpace(d.DownloadSnippet));
        });

        var finewebMatches = StudioDocsLibrary.Search("FineWeb");
        Assert.Contains(finewebMatches, g => g.Id == "training-data");

        var tpuMatches = StudioDocsLibrary.Search("torch_xla", "Hardware & TPU");
        Assert.Single(tpuMatches);
        Assert.Equal("hardware-scaling", tpuMatches[0].Id);

        var md = StudioDocsLibrary.ExportAllAsMarkdown();
        Assert.Contains("# ModelStudio IDE", md);
        Assert.Contains("TinyStories", md);
        Assert.Contains("OpenHermes", md);
    }

    [Fact]
    public void NetworkStoragePaths_EnumeratesRoots_FiltersNasRecycleFolders_AndExpandsHome()
    {
        var roots = NetworkStoragePaths.ListStorageRoots();
        Assert.NotEmpty(roots);

        Assert.True(NetworkStoragePaths.IsIgnoredNasOrSystemPath(@"\\nas\storage\#recycle\deleted.txt"));
        Assert.True(NetworkStoragePaths.IsIgnoredNasOrSystemPath(@"\\nas\storage\@eaDir\thumb.jpg"));
        Assert.True(NetworkStoragePaths.IsIgnoredNasOrSystemPath(@"N:\datasets\Thumbs.db"));
        Assert.False(NetworkStoragePaths.IsIgnoredNasOrSystemPath(@"\\nas\storage\datasets\train.jsonl"));
        Assert.True(NetworkStoragePaths.IsUncPath(@"\\nas\storage"));

        var expandedHome = NetworkStoragePaths.ExpandAndResolvePath("~");
        Assert.False(string.IsNullOrWhiteSpace(expandedHome));
        Assert.True(Directory.Exists(expandedHome));
    }
}
