using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using ModelStudio.Core.Creation;

namespace ModelStudio.Core;

public class Program
{
    public static async Task<int> Main(string[] args)
    {
        if (args.Length > 0)
        {
            var cmd = args[0].ToLowerInvariant();
            switch (cmd)
            {
                case "help" or "--help" or "-h":
                    PrintUsage();
                    return 0;
                case "blueprint":
                    return RunBlueprint(args);
                case "init":
                    return RunInit(args);
                case "tokenize":
                    return RunTokenize(args);
                case "curate":
                    return RunCurate(args);
                case "train":
                    return await RunTrainAsync(args);
                case "generate":
                    return await RunGenerateAsync(args);
                case "export-gguf":
                    return RunExportGguf(args);
                case "quantize":
                    return RunQuantize(args);
                case "merge":
                    return RunMerge(args);
                case "doctor":
                    return await RunDoctorAsync(args);
                case "hub":
                    return RunHub(args);
                case "docs":
                    return RunDocs(args);
                case "inspect" when args.Length > 1 && File.Exists(args[1]):
                    InspectRealModel(args[1]);
                    return 0;
            }

            if (File.Exists(args[0]))
            {
                InspectRealModel(args[0]);
                return 0;
            }
        }

        Console.WriteLine("==========================================================================");
        Console.WriteLine(" 🦙 MODELSTUDIO IDE v2.0 — CREATE, TRAIN, QUANTIZE & INSPECT ENGINE");
        Console.WriteLine("==========================================================================\n");
        RunDiagnosticSuite();
        return 0;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("""
ModelStudio IDE v2.0 — Native-First .NET 10 LLM Creation & Inspection CLI

Commands:
  init <dir> [--name NAME] [--preset tiny|nano|micro|small|medium|1b|3b|7b] [--precision f32|f16|q8_0]
  blueprint [--preset tiny|nano|micro|small|medium|1b|3b|7b]
  tokenize <corpus_dir> <tokenizer.json> [--vocab 4096]
  curate <corpus_dir> <project_dir> [--vocab 4096]
  train <project_dir> [--engine cpu|gpu] [--steps 100] [--mode pretrain|sft|lora]
  generate <model.gguf|model.safetensors> <tokenizer.json> --prompt "Hello" [--max-tokens 64]
  export-gguf <safetensors_dir> <output.gguf> [--precision q8_0|f16|f32]
  quantize <input.gguf> <output.gguf> [--type q8_0|f16|f32|bf16]
  merge <modelA.gguf> <modelB.gguf> <output.gguf> [--ratio 0.5] [--method slerp|linear]
  doctor [project_dir]
  hub [workspace_root]
  docs [topic|search|--export PATH]
  inspect <model.gguf|model.safetensors>
""");
    }

    private static int RunDocs(string[] args)
    {
        var exportPath = GetArg(args, "--export");
        if (!string.IsNullOrWhiteSpace(exportPath))
        {
            var dir = Path.GetDirectoryName(Path.GetFullPath(exportPath));
            if (!string.IsNullOrWhiteSpace(dir)) Directory.CreateDirectory(dir);
            File.WriteAllText(exportPath, StudioDocsLibrary.ExportAllAsMarkdown());
            Console.WriteLine($"Exported full ModelStudio IDE handbook to: {Path.GetFullPath(exportPath)}");
            return 0;
        }

        if (args.Length < 2)
        {
            Console.WriteLine(StudioDocsLibrary.FormatCliIndex());
            return 0;
        }

        var query = string.Join(' ', args.Skip(1)).Trim();
        var exact = StudioDocsLibrary.FindById(query);
        if (exact is not null)
        {
            Console.WriteLine(StudioDocsLibrary.FormatGuideForTerminal(exact));
            return 0;
        }

        var matches = StudioDocsLibrary.Search(query);
        if (matches.Count == 0)
        {
            Console.WriteLine($"No documentation matched '{query}'. Run 'dotnet run -- docs' to list all guides.");
            return 1;
        }

        foreach (var g in matches)
            Console.WriteLine(StudioDocsLibrary.FormatGuideForTerminal(g));
        return 0;
    }

    private static string? GetArg(string[] args, string flag, string? fallback = null)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (args[i].Equals(flag, StringComparison.OrdinalIgnoreCase))
                return args[i + 1];
        return fallback;
    }

    private static LlmModelPreset ParsePreset(string? raw) => (raw ?? "nano").ToLowerInvariant() switch
    {
        "tiny" => LlmModelPreset.Tiny,
        "nano" => LlmModelPreset.Nano,
        "micro" => LlmModelPreset.Micro,
        "small" => LlmModelPreset.Small,
        "medium" => LlmModelPreset.Medium,
        "1b" or "standard1b" => LlmModelPreset.Standard1B,
        "3b" or "standard3b" => LlmModelPreset.Standard3B,
        "7b" or "standard7b" => LlmModelPreset.Standard7B,
        _ => LlmModelPreset.Nano
    };

    private static ExportPrecision ParsePrecision(string? raw) => (raw ?? "q8_0").ToLowerInvariant() switch
    {
        "f32" => ExportPrecision.F32,
        "f16" => ExportPrecision.F16,
        _ => ExportPrecision.Q8_0
    };

    private static int RunBlueprint(string[] args)
    {
        var preset = ParsePreset(GetArg(args, "--preset", "nano"));
        var cfg = LlmBlueprintConfig.CreatePreset(preset, GetArg(args, "--name"));
        Console.WriteLine(LlmBlueprintCalculator.FormatReport(cfg));
        return 0;
    }

    private static int RunInit(string[] args)
    {
        if (args.Length < 2) { Console.Error.WriteLine("Usage: init <project_dir> [--name ...] [--preset ...]"); return 1; }
        var projectDir = Path.GetFullPath(args[1]);
        var preset = ParsePreset(GetArg(args, "--preset", "nano"));
        var name = GetArg(args, "--name", Path.GetFileName(projectDir));
        var precision = ParsePrecision(GetArg(args, "--precision", "q8_0"));

        var cfg = LlmBlueprintConfig.CreatePreset(preset, name);
        cfg.DefaultExportPrecision = precision;

        Directory.CreateDirectory(projectDir);
        var outDir = Path.Combine(projectDir, "out");
        var shardsDir = Path.Combine(projectDir, "shards");
        Directory.CreateDirectory(outDir);
        Directory.CreateDirectory(shardsDir);

        var tokPath = Path.Combine(outDir, "tokenizer.json");
        var tok = NativeBpeTokenizer.CreateBaseByteTokenizer();
        tok.Save(tokPath);

        LlmTrainingKernelEmitter.EmitKernel(projectDir, cfg);

        var manifest = new LlmProjectManifest
        {
            ProjectDirectory = projectDir,
            Blueprint = cfg,
            TokenizerPath = tokPath,
            ShardsDirectory = shardsDir,
            OutputDirectory = outDir
        };

        // Initialize scratch weights immediately for Tiny/Nano/Micro models (<150M params)
        var metrics = LlmBlueprintCalculator.Calculate(cfg);
        if (metrics.TotalParams <= 80_000_000)
        {
            Console.WriteLine($"Initializing scratch {metrics.TotalParamsFormatted} weights natively in C#...");
            var model = CleanRoomLlmModel.InitializeFromBlueprint(cfg);
            var stPath = model.ExportSafeTensorsDirectory(outDir, tok);
            var ggufPath = Path.Combine(outDir, $"{cfg.ModelName}-{precision.ToString().ToLowerInvariant()}.gguf");
            model.ExportGguf(ggufPath, tok, precision);
            manifest.LatestSafeTensorsPath = stPath;
            manifest.LatestGgufPath = ggufPath;
            Console.WriteLine($"  • SafeTensors : {stPath}");
            Console.WriteLine($"  • GGUF v3     : {ggufPath}");
        }

        manifest.Save();
        Console.WriteLine(LlmBlueprintCalculator.FormatReport(cfg));
        Console.WriteLine($"\nProject initialized at: {projectDir}");
        return 0;
    }

    private static int RunTokenize(string[] args)
    {
        if (args.Length < 3) { Console.Error.WriteLine("Usage: tokenize <corpus_dir> <tokenizer.json> [--vocab 4096]"); return 1; }
        int vocab = int.TryParse(GetArg(args, "--vocab", "4096"), out var v) ? v : 4096;
        var docs = TextCorpusFoundry.EnumerateCorpusFiles(args[1]).SelectMany(f => TextCorpusFoundry.ExtractDocumentsFromFile(f));
        var tok = NativeBpeTokenizer.Train(docs, vocab, progress: Console.WriteLine);
        tok.Save(args[2]);
        Console.WriteLine($"Saved tokenizer ({tok.VocabSize:N0} tokens) -> {args[2]}");
        return 0;
    }

    private static int RunCurate(string[] args)
    {
        if (args.Length < 3) { Console.Error.WriteLine("Usage: curate <corpus_dir> <project_dir> [--vocab 4096]"); return 1; }
        var manifest = LlmProjectManifest.Load(args[2]);
        int vocab = int.TryParse(GetArg(args, "--vocab", manifest.Blueprint.VocabSize.ToString()), out var v) ? v : manifest.Blueprint.VocabSize;

        var docs = TextCorpusFoundry.EnumerateCorpusFiles(args[1]).SelectMany(f => TextCorpusFoundry.ExtractDocumentsFromFile(f));
        var tok = NativeBpeTokenizer.Train(docs, vocab, progress: Console.WriteLine);
        tok.Save(manifest.TokenizerPath);
        manifest.Blueprint.VocabSize = tok.VocabSize;

        var shardManifest = TextCorpusFoundry.CurateAndShard(args[1], manifest.ShardsDirectory, tok, progress: Console.WriteLine);
        manifest.CorpusDirectory = Path.GetFullPath(args[1]);
        manifest.TrainTokenCount = shardManifest.TrainTokens;
        manifest.ValTokenCount = shardManifest.ValTokens;
        manifest.Save();
        return 0;
    }

    private static async Task<int> RunTrainAsync(string[] args)
    {
        if (args.Length < 2) { Console.Error.WriteLine("Usage: train <project_dir> [--engine cpu|gpu] [--steps 100]"); return 1; }
        var manifest = LlmProjectManifest.Load(args[1]);
        var engine = (GetArg(args, "--engine", "cpu") ?? "cpu").ToLowerInvariant();
        if (int.TryParse(GetArg(args, "--steps"), out var steps)) manifest.Blueprint.MaxSteps = steps;

        var tok = File.Exists(manifest.TokenizerPath)
            ? NativeBpeTokenizer.Load(manifest.TokenizerPath)
            : NativeBpeTokenizer.CreateBaseByteTokenizer();
        manifest.Blueprint.VocabSize = tok.VocabSize;

        if (engine == "gpu" || engine == "tpu" || engine == "python")
        {
            var (ok, output) = await LlmTrainingKernelEmitter.RunPythonKernelAsync(
                manifest.ProjectDirectory, manifest.Blueprint, manifest.LatestSafeTensorsPath,
                onStep: ev => Console.WriteLine($"Step {ev.Step}/{ev.MaxSteps} | loss={ev.TrainLoss:F4} | lr={ev.LearningRate:E2} | {ev.TokensPerSec:F0} tok/s"),
                onLog: Console.WriteLine);
            Console.WriteLine(output);
            return ok ? 0 : 1;
        }

        var trainTokens = TextCorpusFoundry.LoadShardTokens(manifest.ShardsDirectory, "train_");
        var valTokens = TextCorpusFoundry.LoadShardTokens(manifest.ShardsDirectory, "val_");
        var model = !string.IsNullOrWhiteSpace(manifest.LatestSafeTensorsPath) && File.Exists(manifest.LatestSafeTensorsPath)
            ? CleanRoomLlmModel.LoadFromSafeTensors(manifest.LatestSafeTensorsPath)
            : CleanRoomLlmModel.InitializeFromBlueprint(manifest.Blueprint);

        float finalLoss = await model.TrainOnCpuAsync(trainTokens, valTokens, tok, manifest.Blueprint, ev =>
        {
            Console.WriteLine($"Step {ev.Step}/{ev.MaxSteps} | loss={ev.TrainLoss:F4} | lr={ev.LearningRate:E2} | {ev.TokensPerSec:F0} tok/s");
            if (!string.IsNullOrWhiteSpace(ev.SampleText))
                Console.WriteLine($"  Sample: {ev.SampleText.Replace("\n", " ")}");
        });

        var stPath = model.ExportSafeTensorsDirectory(manifest.OutputDirectory, tok);
        var ggufPath = Path.Combine(manifest.OutputDirectory, $"{manifest.Blueprint.ModelName}-{manifest.Blueprint.DefaultExportPrecision.ToString().ToLowerInvariant()}.gguf");
        model.ExportGguf(ggufPath, tok, manifest.Blueprint.DefaultExportPrecision);
        manifest.LatestSafeTensorsPath = stPath;
        manifest.LatestGgufPath = ggufPath;
        manifest.CompletedSteps += manifest.Blueprint.MaxSteps;
        manifest.LastLoss = finalLoss;
        manifest.Save();
        Console.WriteLine($"Saved trained checkpoints:\n  • {stPath}\n  • {ggufPath}");
        return 0;
    }

    private static async Task<int> RunGenerateAsync(string[] args)
    {
        if (args.Length < 3) { Console.Error.WriteLine("Usage: generate <model.gguf|safetensors> <tokenizer.json> --prompt \"...\""); return 1; }
        var modelPath = args[1];
        var tok = NativeBpeTokenizer.Load(args[2]);
        var prompt = GetArg(args, "--prompt", "Hello") ?? "Hello";
        int maxToks = int.TryParse(GetArg(args, "--max-tokens", "64"), out var m) ? m : 64;

        var model = modelPath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
            ? CleanRoomLlmModel.LoadFromGguf(modelPath)
            : CleanRoomLlmModel.LoadFromSafeTensors(modelPath);

        Console.Write(prompt);
        await model.GenerateAsync(tok, prompt, new LlmGenerateOptions { MaxNewTokens = maxToks }, piece => Console.Write(piece));
        Console.WriteLine();
        return 0;
    }

    private static int RunExportGguf(string[] args)
    {
        if (args.Length < 3) { Console.Error.WriteLine("Usage: export-gguf <safetensors_dir> <output.gguf> [--precision q8_0|f16|f32]"); return 1; }
        var model = CleanRoomLlmModel.LoadFromSafeTensors(args[1]);
        var dir = Directory.Exists(args[1]) ? args[1] : Path.GetDirectoryName(args[1]) ?? ".";
        var tokPath = Path.Combine(dir, "tokenizer.json");
        var tok = File.Exists(tokPath) ? NativeBpeTokenizer.Load(tokPath) : null;
        var prec = ParsePrecision(GetArg(args, "--precision", "q8_0"));
        model.ExportGguf(args[2], tok, prec);
        Console.WriteLine($"Exported GGUF v3 ({prec}) -> {args[2]}");
        return 0;
    }

    private static int RunQuantize(string[] args)
    {
        if (args.Length < 3) { Console.Error.WriteLine("Usage: quantize <in.gguf> <out.gguf> [--type q8_0|f16|f32|bf16]"); return 1; }
        var typeStr = (GetArg(args, "--type", "q8_0") ?? "q8_0").ToUpperInvariant();
        var target = typeStr switch { "F32" => GgmlType.F32, "F16" => GgmlType.F16, "BF16" => GgmlType.BF16, _ => GgmlType.Q8_0 };
        var (ok, msg) = GgufQuantizer.QuantizeModel(args[1], args[2], target);
        Console.WriteLine(msg);
        return ok ? 0 : 1;
    }

    private static int RunMerge(string[] args)
    {
        if (args.Length < 4) { Console.Error.WriteLine("Usage: merge <a.gguf> <b.gguf> <out.gguf> [--ratio 0.5] [--method slerp|linear]"); return 1; }
        float ratio = float.TryParse(GetArg(args, "--ratio", "0.5"), out var r) ? r : 0.5f;
        var method = (GetArg(args, "--method", "slerp") ?? "slerp").Equals("linear", StringComparison.OrdinalIgnoreCase)
            ? "Linear Interpolation"
            : "SLERP (Spherical Linear)";
        var (ok, msg) = ModelMerger.ExecuteMerge(new ModelMergePlan { ModelAPath = args[1], ModelBPath = args[2], SlerpRatio = ratio, MergeMethod = method }, args[3]);
        Console.WriteLine(msg);
        return ok ? 0 : 1;
    }

    private static async Task<int> RunDoctorAsync(string[] args)
    {
        var report = await LlmTrainingKernelEmitter.InspectEnvironmentAsync(args.Length > 1 ? args[1] : null);
        Console.WriteLine(report.Summary);
        return 0;
    }

    private static int RunHub(string[] args)
    {
        var (root, studios, artifacts) = StudioEcosystemHub.Discover(args.Length > 1 ? args[1] : null);
        Console.WriteLine($"Workspace Root: {root ?? "(not detected)"}");
        foreach (var s in studios)
            Console.WriteLine($"  [{(s.IsDetected ? "FOUND" : "  -  ")}] {s.DisplayName,-18} | {s.Domain,-30} | {s.ModelArtifactsFound} models");
        Console.WriteLine($"Recent artifacts across studios: {artifacts.Count}");
        return 0;
    }

    private static void InspectRealModel(string targetFile)
    {
        Console.WriteLine($"🔍 Loading Model: {targetFile}");
        var sw = System.Diagnostics.Stopwatch.StartNew();

        try
        {
            var header = UniversalModelReader.ParseHeader(targetFile);
            sw.Stop();

            Console.WriteLine($"✅ Successfully parsed header in {sw.ElapsedMilliseconds} ms!");
            Console.WriteLine($"---------------------------------------------------------");
            Console.WriteLine($" Magic        : 0x{header.Magic:X8} (v{header.Version})");
            Console.WriteLine($" Tensor Count : {header.TensorCount:N0} tensors");
            Console.WriteLine($" Metadata KVs : {header.MetadataCount:N0} key-value entries");
            Console.WriteLine($"---------------------------------------------------------\n");

            var anatomy = HumanSemanticDecoder.GenerateAnatomyReport(header);
            Console.WriteLine("🧠 Human Semantic Anatomy Report:");
            Console.WriteLine($"  • Total Layers: {anatomy.TotalLayers}");
            Console.WriteLine($"  • Total Memory: {anatomy.TotalMemoryFormatted}");
            Console.WriteLine($"  • Safe Prune Candidates: {anatomy.SafePruneCandidatesCount}");
            Console.WriteLine($"  • Executive Summary: {anatomy.ExecutiveSummary}\n");

            var matrixEngine = new NeuralTranslationMatrixEngine();
            var galaxy = matrixEngine.ProjectModelToGalaxy(header);
            Console.WriteLine("🌌 Neural Translation Matrix (3D Galaxy Constellation):");
            Console.WriteLine($"  • Projected Points: {galaxy.Points.Count}");
            Console.WriteLine($"  • Galaxy Bounding Radius: {galaxy.BoundingRadius:F2}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"❌ Error: {ex.Message}");
        }
    }

    private static void RunDiagnosticSuite()
    {
        var cfg = LlmBlueprintConfig.CreatePreset(LlmModelPreset.Tiny, "diag-tiny-llm");
        Console.WriteLine(LlmBlueprintCalculator.FormatReport(cfg));
        Console.WriteLine("\nRun 'dotnet run -- help' for full Create / Train / Quantize / Merge CLI commands.");
    }
}
