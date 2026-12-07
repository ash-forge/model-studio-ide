using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace ModelStudio.Core.Creation;

/// <summary>
/// Pure zero-NuGet .NET 10 Byte-Level BPE Tokenizer Trainer & Runtime.
/// Trains lossless UTF-8 BPE vocabularies directly from raw text corpora with zero Python,
/// exports tokenizer.json (compatible with both C# and PyTorch kernels) and GGUF vocab arrays.
/// </summary>
public sealed partial class NativeBpeTokenizer
{
    public const string PadToken = "<|pad|>";
    public const string BosToken = "<|bos|>";
    public const string EosToken = "<|eos|>";
    public const string UnkToken = "<|unk|>";
    public const string ImStartToken = "<|im_start|>";
    public const string ImEndToken = "<|im_end|>";
    public const string SystemToken = "<|system|>";
    public const string UserToken = "<|user|>";
    public const string AssistantToken = "<|assistant|>";

    public static readonly string[] DefaultSpecialTokens =
    [
        PadToken, BosToken, EosToken, UnkToken,
        ImStartToken, ImEndToken, SystemToken, UserToken, AssistantToken
    ];

    private static readonly char[] ByteToChar;
    private static readonly Dictionary<char, byte> CharToByte;

    static NativeBpeTokenizer()
    {
        // Standard GPT-2/Llama-3 reversible byte-to-unicode table (zero control chars, lossless UTF-8)
        var bs = new List<int>(256);
        for (int b = '!'; b <= '~'; b++) bs.Add(b);
        for (int b = 0xA1; b <= 0xAC; b++) bs.Add(b);
        for (int b = 0xAE; b <= 0xFF; b++) bs.Add(b);

        var cs = new List<int>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++)
        {
            if (!bs.Contains(b))
            {
                bs.Add(b);
                cs.Add(256 + n);
                n++;
            }
        }

        ByteToChar = new char[256];
        CharToByte = new Dictionary<char, byte>(256);
        for (int i = 0; i < 256; i++)
        {
            ByteToChar[bs[i]] = (char)cs[i];
            CharToByte[(char)cs[i]] = (byte)bs[i];
        }
    }

    // Splits text into GPT-style word/number/punctuation/whitespace chunks
    [GeneratedRegex(@"<\|[a-z_]+\|>|'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+", RegexOptions.Compiled)]
    private static partial Regex PreTokenizerRegex();

    private readonly List<string> _idToToken = [];
    private readonly Dictionary<string, int> _tokenToId = new(StringComparer.Ordinal);
    private readonly List<(string Left, string Right)> _merges = [];
    private readonly Dictionary<(string, string), int> _mergeRanks = new();
    private readonly HashSet<string> _specialTokenSet = new(StringComparer.Ordinal);

    public int VocabSize => _idToToken.Count;
    public int PadId => _tokenToId.GetValueOrDefault(PadToken, 0);
    public int BosId => _tokenToId.GetValueOrDefault(BosToken, 1);
    public int EosId => _tokenToId.GetValueOrDefault(EosToken, 2);
    public int UnkId => _tokenToId.GetValueOrDefault(UnkToken, 3);
    public IReadOnlyList<string> Vocabulary => _idToToken;
    public IReadOnlyList<(string Left, string Right)> Merges => _merges;
    public IReadOnlySet<string> SpecialTokens => _specialTokenSet;

    public static NativeBpeTokenizer CreateBaseByteTokenizer()
    {
        var tok = new NativeBpeTokenizer();
        foreach (var sp in DefaultSpecialTokens)
        {
            tok.AddToken(sp, isSpecial: true);
        }

        for (int b = 0; b < 256; b++)
        {
            tok.AddToken(ByteToChar[b].ToString(), isSpecial: false);
        }

        return tok;
    }

    public static NativeBpeTokenizer Train(
        IEnumerable<string> documents,
        int targetVocabSize = 4096,
        int maxTrainingChars = 4_000_000,
        Action<string>? progress = null,
        CancellationToken ct = default)
    {
        targetVocabSize = Math.Clamp(targetVocabSize, 265, 65536);
        var tok = CreateBaseByteTokenizer();

        // 1. Collect pre-tokenized byte-encoded word frequencies
        var wordFreqs = new Dictionary<string, int>(StringComparer.Ordinal);
        long charsSeen = 0;
        var preRegex = PreTokenizerRegex();

        foreach (var doc in documents)
        {
            ct.ThrowIfCancellationRequested();
            if (string.IsNullOrEmpty(doc)) continue;

            var slice = charsSeen + doc.Length > maxTrainingChars
                ? doc[..Math.Max(0, (int)(maxTrainingChars - charsSeen))]
                : doc;

            foreach (Match m in preRegex.Matches(slice))
            {
                var piece = m.Value;
                if (tok._specialTokenSet.Contains(piece))
                    continue;

                var encoded = BytesToUnicodeString(Encoding.UTF8.GetBytes(piece));
                wordFreqs.TryGetValue(encoded, out var cur);
                wordFreqs[encoded] = cur + 1;
            }

            charsSeen += slice.Length;
            if (charsSeen >= maxTrainingChars)
                break;
        }

        if (wordFreqs.Count == 0)
        {
            progress?.Invoke("No corpus words found — initialized base 265-token byte tokenizer.");
            return tok;
        }

        // 2. Represent each distinct word as an array of symbol strings + frequency
        var words = new List<(List<string> Symbols, int Freq)>(wordFreqs.Count);
        foreach (var (word, freq) in wordFreqs)
        {
            var syms = new List<string>(word.Length);
            for (int i = 0; i < word.Length; i++)
                syms.Add(word[i].ToString());
            words.Add((syms, freq));
        }

        int mergesNeeded = targetVocabSize - tok.VocabSize;
        progress?.Invoke($"Training Native Byte-Level BPE: {words.Count:N0} unique chunks, target vocab {targetVocabSize:N0} ({mergesNeeded:N0} merges)...");

        var pairCounts = new Dictionary<(string, string), long>(8192);
        for (int step = 0; step < mergesNeeded; step++)
        {
            ct.ThrowIfCancellationRequested();
            pairCounts.Clear();

            for (int w = 0; w < words.Count; w++)
            {
                var (syms, freq) = words[w];
                for (int i = 0; i < syms.Count - 1; i++)
                {
                    var pair = (syms[i], syms[i + 1]);
                    pairCounts.TryGetValue(pair, out var c);
                    pairCounts[pair] = c + freq;
                }
            }

            if (pairCounts.Count == 0)
                break;

            (string Left, string Right) bestPair = (string.Empty, string.Empty);
            long bestCount = 0;
            foreach (var (pair, count) in pairCounts)
            {
                if (count > bestCount)
                {
                    bestCount = count;
                    bestPair = pair;
                }
            }

            if (bestCount < 2)
                break;

            string merged = bestPair.Left + bestPair.Right;
            tok.AddMerge(bestPair.Left, bestPair.Right, merged);

            // Apply merge across active words
            for (int w = 0; w < words.Count; w++)
            {
                var syms = words[w].Symbols;
                if (syms.Count < 2) continue;

                for (int i = 0; i < syms.Count - 1; i++)
                {
                    if (syms[i] == bestPair.Left && syms[i + 1] == bestPair.Right)
                    {
                        syms[i] = merged;
                        syms.RemoveAt(i + 1);
                    }
                }
            }

            if ((step + 1) % 250 == 0 || step == mergesNeeded - 1)
                progress?.Invoke($"BPE merge {step + 1}/{mergesNeeded} — vocab={tok.VocabSize:N0} (top freq={bestCount:N0})");
        }

        progress?.Invoke($"BPE tokenizer ready: {tok.VocabSize:N0} tokens ({tok._merges.Count:N0} learned merges).");
        return tok;
    }

    public int[] Encode(string text, bool addBos = false, bool addEos = false)
    {
        var ids = new List<int>(Math.Max(16, text.Length / 2));
        if (addBos) ids.Add(BosId);

        if (!string.IsNullOrEmpty(text))
        {
            foreach (Match m in PreTokenizerRegex().Matches(text))
            {
                var piece = m.Value;
                if (_specialTokenSet.Contains(piece) && _tokenToId.TryGetValue(piece, out var spId))
                {
                    ids.Add(spId);
                    continue;
                }

                var encoded = BytesToUnicodeString(Encoding.UTF8.GetBytes(piece));
                var syms = new List<string>(encoded.Length);
                for (int i = 0; i < encoded.Length; i++)
                    syms.Add(encoded[i].ToString());

                ApplyBpeMerges(syms);

                foreach (var sym in syms)
                {
                    ids.Add(_tokenToId.TryGetValue(sym, out var id) ? id : UnkId);
                }
            }
        }

        if (addEos) ids.Add(EosId);
        return ids.ToArray();
    }

    public string Decode(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens = true)
    {
        var byteBuf = new List<byte>(tokenIds.Length * 4);
        var sb = new StringBuilder();

        void FlushBytes()
        {
            if (byteBuf.Count > 0)
            {
                sb.Append(Encoding.UTF8.GetString(byteBuf.ToArray()));
                byteBuf.Clear();
            }
        }

        foreach (var id in tokenIds)
        {
            if (id < 0 || id >= _idToToken.Count) continue;
            var tok = _idToToken[id];

            if (_specialTokenSet.Contains(tok))
            {
                if (!skipSpecialTokens)
                {
                    FlushBytes();
                    sb.Append(tok);
                }
                continue;
            }

            foreach (var ch in tok)
            {
                if (CharToByte.TryGetValue(ch, out var b))
                    byteBuf.Add(b);
            }
        }

        FlushBytes();
        return sb.ToString();
    }

    public List<TokenInfo> InspectEncode(string text)
    {
        var ids = Encode(text, addBos: false, addEos: false);
        var list = new List<TokenInfo>(ids.Length);
        foreach (var id in ids)
        {
            var raw = id >= 0 && id < _idToToken.Count ? _idToToken[id] : "<unk>";
            var isSpecial = _specialTokenSet.Contains(raw);
            var display = isSpecial ? raw : Decode(new[] { id }, skipSpecialTokens: false);
            list.Add(new TokenInfo
            {
                Id = id,
                Token = display.Replace("\n", "↵").Replace("\r", ""),
                Type = isSpecial ? "Special Control Token" : (raw.Length == 1 ? "Byte Token" : "Learned BPE Subword")
            });
        }
        return list;
    }

    public void Save(string filePath)
    {
        var dir = Path.GetDirectoryName(filePath);
        if (!string.IsNullOrWhiteSpace(dir))
            Directory.CreateDirectory(dir);

        var dto = new TokenizerFileDto
        {
            Version = "modelstudio-bpe-1.0",
            VocabSize = VocabSize,
            SpecialTokens = _specialTokenSet.ToList(),
            Vocab = _idToToken,
            Merges = _merges.Select(m => $"{m.Left} {m.Right}").ToList()
        };

        var json = JsonSerializer.Serialize(dto, new JsonSerializerOptions { WriteIndented = true });
        var tmp = filePath + ".tmp";
        File.WriteAllText(tmp, json, Encoding.UTF8);
        File.Move(tmp, filePath, overwrite: true);
    }

    public static NativeBpeTokenizer Load(string filePath)
    {
        var json = File.ReadAllText(filePath, Encoding.UTF8);
        var dto = JsonSerializer.Deserialize<TokenizerFileDto>(json)
            ?? throw new InvalidDataException($"Invalid tokenizer file: {filePath}");

        var tok = new NativeBpeTokenizer();
        var specials = new HashSet<string>(dto.SpecialTokens ?? DefaultSpecialTokens.ToList(), StringComparer.Ordinal);
        foreach (var t in dto.Vocab)
            tok.AddToken(t, specials.Contains(t));

        if (dto.Merges is not null)
        {
            foreach (var merge in dto.Merges)
            {
                var idx = merge.IndexOf(' ');
                if (idx <= 0 || idx >= merge.Length - 1) continue;
                var left = merge[..idx];
                var right = merge[(idx + 1)..];
                tok._mergeRanks[(left, right)] = tok._merges.Count;
                tok._merges.Add((left, right));
            }
        }

        return tok;
    }

    public (List<object> Tokens, List<object> Merges, List<object> TokenTypes) ToGgufMetadataArrays()
    {
        var tokens = new List<object>(_idToToken.Count);
        var types = new List<object>(_idToToken.Count);
        foreach (var t in _idToToken)
        {
            tokens.Add(t);
            // GGUF token_type: 1=NORMAL, 3=CONTROL
            types.Add(_specialTokenSet.Contains(t) ? 3 : 1);
        }

        var merges = new List<object>(_merges.Count);
        foreach (var (l, r) in _merges)
            merges.Add($"{l} {r}");

        return (tokens, merges, types);
    }

    private void ApplyBpeMerges(List<string> syms)
    {
        while (syms.Count >= 2)
        {
            int bestRank = int.MaxValue;
            int bestIdx = -1;

            for (int i = 0; i < syms.Count - 1; i++)
            {
                if (_mergeRanks.TryGetValue((syms[i], syms[i + 1]), out var rank) && rank < bestRank)
                {
                    bestRank = rank;
                    bestIdx = i;
                }
            }

            if (bestIdx < 0)
                break;

            var merged = syms[bestIdx] + syms[bestIdx + 1];
            syms[bestIdx] = merged;
            syms.RemoveAt(bestIdx + 1);
        }
    }

    private void AddToken(string token, bool isSpecial)
    {
        if (_tokenToId.ContainsKey(token)) return;
        _tokenToId[token] = _idToToken.Count;
        _idToToken.Add(token);
        if (isSpecial) _specialTokenSet.Add(token);
    }

    private void AddMerge(string left, string right, string merged)
    {
        _mergeRanks[(left, right)] = _merges.Count;
        _merges.Add((left, right));
        AddToken(merged, isSpecial: false);
    }

    private static string BytesToUnicodeString(byte[] bytes)
    {
        var chars = new char[bytes.Length];
        for (int i = 0; i < bytes.Length; i++)
            chars[i] = ByteToChar[bytes[i]];
        return new string(chars);
    }

    private sealed class TokenizerFileDto
    {
        public string Version { get; set; } = string.Empty;
        public int VocabSize { get; set; }
        public List<string>? SpecialTokens { get; set; }
        public List<string> Vocab { get; set; } = [];
        public List<string>? Merges { get; set; }
    }
}
