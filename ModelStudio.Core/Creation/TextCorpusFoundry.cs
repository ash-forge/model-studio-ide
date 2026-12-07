using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace ModelStudio.Core.Creation;

public sealed record CorpusShardManifest(
    int FilesScanned,
    int DocumentsAccepted,
    int DuplicatesSkipped,
    long TotalCharacters,
    long TrainTokens,
    long ValTokens,
    int VocabSize,
    List<string> TrainShards,
    List<string> ValShards);

/// <summary>
/// Pure zero-NuGet .NET 10 Text Corpus Foundry:
/// audits folders of .txt/.md/.jsonl/code files, parses ChatML/Alpaca/OpenAI JSONL formats,
/// deduplicates by SHA-256, trains or loads NativeBpeTokenizer, and streams binary uint32 token shards.
/// </summary>
public static class TextCorpusFoundry
{
    private static readonly HashSet<string> SupportedExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".txt", ".md", ".markdown", ".jsonl", ".json", ".csv", ".tsv",
        ".cs", ".cpp", ".c", ".h", ".hpp", ".py", ".ts", ".js", ".rs", ".go", ".java", ".sql", ".yaml", ".yml"
    };

    private static readonly HashSet<string> IgnoredDirs = new(StringComparer.OrdinalIgnoreCase)
    {
        ".git", ".vs", "bin", "obj", "node_modules", ".venv", "venv", "__pycache__",
        "#recycle", "#snapshot", "@eaDir", "$RECYCLE.BIN", "System Volume Information"
    };

    public static IEnumerable<string> EnumerateCorpusFiles(string sourcePath)
    {
        sourcePath = NetworkStoragePaths.ExpandAndResolvePath(sourcePath);

        if (File.Exists(sourcePath))
        {
            yield return sourcePath;
            yield break;
        }

        if (!Directory.Exists(sourcePath))
            yield break;

        var stack = new Stack<string>();
        stack.Push(sourcePath);

        while (stack.Count > 0)
        {
            var dir = stack.Pop();
            IEnumerable<string> subDirs;
            try { subDirs = Directory.EnumerateDirectories(dir); }
            catch { continue; }

            foreach (var sub in subDirs)
            {
                var name = Path.GetFileName(sub);
                if (!IgnoredDirs.Contains(name) && !NetworkStoragePaths.IsIgnoredNasOrSystemPath(sub))
                    stack.Push(sub);
            }

            IEnumerable<string> files;
            try { files = Directory.EnumerateFiles(dir); }
            catch { continue; }

            foreach (var f in files)
            {
                if (!NetworkStoragePaths.IsIgnoredNasOrSystemPath(f) && SupportedExtensions.Contains(Path.GetExtension(f)))
                    yield return f;
            }
        }
    }

    public static IEnumerable<string> ExtractDocumentsFromFile(string filePath, int minChars = 16)
    {
        var ext = Path.GetExtension(filePath).ToLowerInvariant();
        if (ext == ".jsonl")
        {
            foreach (var line in File.ReadLines(filePath, Encoding.UTF8))
            {
                var trimmed = line.Trim();
                if (string.IsNullOrEmpty(trimmed)) continue;

                var extracted = TryFormatJsonRecord(trimmed);
                if (!string.IsNullOrWhiteSpace(extracted) && extracted.Length >= minChars)
                    yield return extracted;
            }
            yield break;
        }

        if (ext == ".json")
        {
            string raw;
            try { raw = File.ReadAllText(filePath, Encoding.UTF8); }
            catch { yield break; }

            var trimmed = raw.Trim();
            if (trimmed.StartsWith('['))
            {
                using var doc = TryParseJson(trimmed);
                if (doc is not null && doc.RootElement.ValueKind == JsonValueKind.Array)
                {
                    foreach (var elem in doc.RootElement.EnumerateArray())
                    {
                        var formatted = FormatJsonElement(elem);
                        if (!string.IsNullOrWhiteSpace(formatted) && formatted.Length >= minChars)
                            yield return formatted;
                    }
                    yield break;
                }
            }
            else if (trimmed.StartsWith('{'))
            {
                var formatted = TryFormatJsonRecord(trimmed);
                if (!string.IsNullOrWhiteSpace(formatted) && formatted.Length >= minChars)
                {
                    yield return formatted;
                    yield break;
                }
            }
        }

        // Plain text / markdown / source code
        string text;
        try { text = File.ReadAllText(filePath, Encoding.UTF8); }
        catch { yield break; }

        if (text.Length >= minChars)
            yield return text;
    }

    public static CorpusShardManifest CurateAndShard(
        string sourcePath,
        string shardsOutputDir,
        NativeBpeTokenizer tokenizer,
        double validationSplit = 0.05,
        int minChars = 16,
        int tokensPerShard = 2_000_000,
        Action<string>? progress = null,
        CancellationToken ct = default)
    {
        Directory.CreateDirectory(shardsOutputDir);
        foreach (var old in Directory.EnumerateFiles(shardsOutputDir, "*.bin"))
        {
            try { File.Delete(old); } catch { }
        }

        var files = EnumerateCorpusFiles(sourcePath).ToList();
        progress?.Invoke($"Found {files.Count:N0} candidate corpus file(s) in '{sourcePath}'...");

        var seenHashes = new HashSet<string>(StringComparer.Ordinal);
        int docsAccepted = 0;
        int duplicates = 0;
        long totalChars = 0;
        long trainTokens = 0;
        long valTokens = 0;

        var trainShards = new List<string>();
        var valShards = new List<string>();

        int trainShardIdx = 0;
        long trainShardCount = 0;
        BinaryWriter? trainWriter = null;
        BinaryWriter? valWriter = null;

        void EnsureTrainWriter()
        {
            if (trainWriter is not null && trainShardCount < tokensPerShard)
                return;

            trainWriter?.Dispose();
            var path = Path.Combine(shardsOutputDir, $"train_{trainShardIdx:D4}.bin");
            trainShards.Add(path);
            trainWriter = new BinaryWriter(new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.Read, 65536));
            trainShardIdx++;
            trainShardCount = 0;
        }

        void EnsureValWriter()
        {
            if (valWriter is not null) return;
            var path = Path.Combine(shardsOutputDir, "val_0000.bin");
            valShards.Add(path);
            valWriter = new BinaryWriter(new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.Read, 65536));
        }

        try
        {
            int valStride = validationSplit > 0 ? Math.Max(2, (int)Math.Round(1.0 / Math.Clamp(validationSplit, 0.01, 0.5))) : int.MaxValue;

            foreach (var file in files)
            {
                ct.ThrowIfCancellationRequested();
                foreach (var doc in ExtractDocumentsFromFile(file, minChars))
                {
                    ct.ThrowIfCancellationRequested();
                    var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(doc)));
                    if (!seenHashes.Add(hash))
                    {
                        duplicates++;
                        continue;
                    }

                    docsAccepted++;
                    totalChars += doc.Length;

                    var ids = tokenizer.Encode(doc, addBos: true, addEos: true);
                    bool isVal = docsAccepted >= 10 && (docsAccepted % valStride == 0);

                    if (isVal)
                    {
                        EnsureValWriter();
                        foreach (var id in ids)
                            valWriter!.Write((uint)id);
                        valTokens += ids.Length;
                    }
                    else
                    {
                        EnsureTrainWriter();
                        foreach (var id in ids)
                            trainWriter!.Write((uint)id);
                        trainTokens += ids.Length;
                        trainShardCount += ids.Length;
                    }

                    if (docsAccepted % 200 == 0)
                        progress?.Invoke($"Sharded {docsAccepted:N0} docs ({trainTokens + valTokens:N0} tokens, {duplicates:N0} dupes skipped)...");
                }
            }
        }
        finally
        {
            trainWriter?.Dispose();
            valWriter?.Dispose();
        }

        var manifest = new CorpusShardManifest(
            files.Count, docsAccepted, duplicates, totalChars,
            trainTokens, valTokens, tokenizer.VocabSize, trainShards, valShards);

        var manifestPath = Path.Combine(shardsOutputDir, "corpus_manifest.json");
        File.WriteAllText(manifestPath, JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true }));
        progress?.Invoke($"Corpus sharding complete: {docsAccepted:N0} docs → {trainTokens:N0} train + {valTokens:N0} val tokens ({duplicates:N0} dupes skipped).");
        return manifest;
    }

    public static uint[] LoadShardTokens(string shardsDirectory, string prefix = "train_", int maxTokens = 4_000_000)
    {
        if (!Directory.Exists(shardsDirectory))
            return [];

        var files = Directory.EnumerateFiles(shardsDirectory, $"{prefix}*.bin")
            .OrderBy(f => f, StringComparer.OrdinalIgnoreCase)
            .ToList();

        var result = new List<uint>();
        foreach (var file in files)
        {
            var bytes = File.ReadAllBytes(file);
            int count = bytes.Length / 4;
            for (int i = 0; i < count && result.Count < maxTokens; i++)
            {
                result.Add(BitConverter.ToUInt32(bytes, i * 4));
            }
            if (result.Count >= maxTokens) break;
        }
        return result.ToArray();
    }

    private static string? TryFormatJsonRecord(string jsonLine)
    {
        using var doc = TryParseJson(jsonLine);
        return doc is null ? null : FormatJsonElement(doc.RootElement);
    }

    private static JsonDocument? TryParseJson(string raw)
    {
        try { return JsonDocument.Parse(raw); }
        catch { return null; }
    }

    private static string? FormatJsonElement(JsonElement el)
    {
        if (el.ValueKind == JsonValueKind.String)
            return el.GetString();

        if (el.ValueKind != JsonValueKind.Object)
            return null;

        // 1. OpenAI / ChatML messages array
        if (el.TryGetProperty("messages", out var msgs) && msgs.ValueKind == JsonValueKind.Array)
        {
            var sb = new StringBuilder();
            foreach (var msg in msgs.EnumerateArray())
            {
                var role = msg.TryGetProperty("role", out var r) ? r.GetString() ?? "user" : "user";
                var content = msg.TryGetProperty("content", out var c) ? c.GetString() ?? "" : "";
                sb.Append($"{NativeBpeTokenizer.ImStartToken}{role}\n{content}{NativeBpeTokenizer.ImEndToken}\n");
            }
            return sb.ToString();
        }

        // 2. Alpaca instruction / input / output
        if (el.TryGetProperty("instruction", out var instr) && el.TryGetProperty("output", out var output))
        {
            var userPrompt = instr.GetString() ?? "";
            if (el.TryGetProperty("input", out var inp) && !string.IsNullOrWhiteSpace(inp.GetString()))
                userPrompt += "\n" + inp.GetString();
            return $"{NativeBpeTokenizer.ImStartToken}user\n{userPrompt}{NativeBpeTokenizer.ImEndToken}\n{NativeBpeTokenizer.ImStartToken}assistant\n{output.GetString()}{NativeBpeTokenizer.ImEndToken}\n";
        }

        // 3. Prompt / Completion
        if (el.TryGetProperty("prompt", out var prompt) && el.TryGetProperty("completion", out var completion))
        {
            return $"{NativeBpeTokenizer.ImStartToken}user\n{prompt.GetString()}{NativeBpeTokenizer.ImEndToken}\n{NativeBpeTokenizer.ImStartToken}assistant\n{completion.GetString()}{NativeBpeTokenizer.ImEndToken}\n";
        }

        // 4. Generic "text" / "content" field
        if (el.TryGetProperty("text", out var txt) && txt.ValueKind == JsonValueKind.String)
            return txt.GetString();
        if (el.TryGetProperty("content", out var cnt) && cnt.ValueKind == JsonValueKind.String)
            return cnt.GetString();

        return null;
    }
}
