using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using ModelStudio.Core.Creation;

namespace ModelStudio.Core;

public class ModelMergePlan
{
    public string ModelAPath { get; set; } = string.Empty;
    public string ModelBPath { get; set; } = string.Empty;
    public float SlerpRatio { get; set; } = 0.5f; // 0.0 = 100% Model A, 1.0 = 100% Model B
    public string MergeMethod { get; set; } = "SLERP (Spherical Linear)";
}

public class ModelMerger
{
    public static (bool success, string summary) PreviewMerge(ModelMergePlan plan)
    {
        if (string.IsNullOrEmpty(plan.ModelAPath) || string.IsNullOrEmpty(plan.ModelBPath))
            return (false, "Both Model A and Model B file paths are required.");

        try
        {
            var headerA = UniversalModelReader.ParseHeader(plan.ModelAPath);
            var headerB = UniversalModelReader.ParseHeader(plan.ModelBPath);

            var mapB = headerB.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
            int shared = headerA.Tensors.Count(t => mapB.TryGetValue(t.Name, out var b) && t.Dimensions.SequenceEqual(b.Dimensions));

            var summary = $"Merge Plan Ready:\n" +
                          $"  • Model A: {headerA.Metadata.GetValueOrDefault("general.name", "ModelA")} ({headerA.TensorCount:N0} tensors)\n" +
                          $"  • Model B: {headerB.Metadata.GetValueOrDefault("general.name", "ModelB")} ({headerB.TensorCount:N0} tensors)\n" +
                          $"  • Compatible Tensors: {shared:N0} / {headerA.Tensors.Count:N0}\n" +
                          $"  • Merge Method: {plan.MergeMethod}\n" +
                          $"  • Interpolation Ratio: {plan.SlerpRatio:F2} (Model A: {(1.0f - plan.SlerpRatio) * 100:F0}%, Model B: {plan.SlerpRatio * 100:F0}%)\n" +
                          $"  • Target Merged Architecture: {headerA.Metadata.GetValueOrDefault("general.architecture", "gguf")}";

            return (true, summary);
        }
        catch (Exception ex)
        {
            return (false, $"Merge preview error: {ex.Message}");
        }
    }

    /// <summary>
    /// Performs REAL binary tensor-level SLERP or Linear interpolation across two GGUF models
    /// (supporting F32, F16, BF16, and Q8_0 tensors) and writes a valid merged GGUF v3 binary.
    /// </summary>
    public static (bool success, string summary) ExecuteMerge(ModelMergePlan plan, string outputPath)
    {
        if (string.IsNullOrEmpty(plan.ModelAPath) || string.IsNullOrEmpty(plan.ModelBPath))
            return (false, "Both Model A and Model B paths are required.");

        try
        {
            var headerA = GgufReader.ParseHeader(plan.ModelAPath);
            var headerB = GgufReader.ParseHeader(plan.ModelBPath);
            var mapB = headerB.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);

            float tRatio = Math.Clamp(plan.SlerpRatio, 0f, 1f);
            bool useSlerp = plan.MergeMethod.Contains("SLERP", StringComparison.OrdinalIgnoreCase);

            long align = 32;
            if (headerA.Metadata.TryGetValue("general.alignment", out var ao))
                align = Math.Max(1, Convert.ToInt64(ao));

            var outRecords = new List<(GgufTensorInfo Tensor, byte[] Bytes, ulong Offset)>(headerA.Tensors.Count);
            ulong runningOffset = 0;
            int mergedCount = 0;
            int copiedCount = 0;

            using var fsA = new FileStream(plan.ModelAPath, FileMode.Open, FileAccess.Read, FileShare.Read, 131072);
            using var fsB = new FileStream(plan.ModelBPath, FileMode.Open, FileAccess.Read, FileShare.Read, 131072);

            foreach (var ta in headerA.Tensors)
            {
                if (!TensorCodec.IsNativelySupportedType(ta.Type))
                    return (false, $"Tensor '{ta.Name}' uses {ta.Type}; native SLERP merge currently supports F32, F16, BF16, and Q8_0 GGUF models.");

                long lenA = TensorCodec.GetByteLength(ta.Type, ta.TotalElements);
                var rawA = new byte[lenA];
                fsA.Seek(headerA.DataOffset + (long)ta.Offset, SeekOrigin.Begin);
                fsA.ReadExactly(rawA);

                byte[] outBytes;
                if (mapB.TryGetValue(ta.Name, out var tb) &&
                    ta.Dimensions.SequenceEqual(tb.Dimensions) &&
                    TensorCodec.IsNativelySupportedType(tb.Type))
                {
                    long lenB = TensorCodec.GetByteLength(tb.Type, tb.TotalElements);
                    var rawB = new byte[lenB];
                    fsB.Seek(headerB.DataOffset + (long)tb.Offset, SeekOrigin.Begin);
                    fsB.ReadExactly(rawB);

                    var vecA = TensorCodec.DequantizeToF32(rawA, ta.Type, (int)ta.TotalElements);
                    var vecB = TensorCodec.DequantizeToF32(rawB, tb.Type, (int)tb.TotalElements);
                    var merged = useSlerp ? SlerpVectors(vecA, vecB, tRatio) : LerpVectors(vecA, vecB, tRatio);
                    outBytes = TensorCodec.QuantizeFromF32(merged, ta.Type);
                    mergedCount++;
                }
                else
                {
                    outBytes = rawA;
                    copiedCount++;
                }

                outRecords.Add((ta, outBytes, runningOffset));
                runningOffset += ((ulong)outBytes.Length + (ulong)(align - 1)) & ~(ulong)(align - 1);
            }

            var nameA = headerA.Metadata.GetValueOrDefault("general.name", "ModelA").ToString();
            var nameB = headerB.Metadata.GetValueOrDefault("general.name", "ModelB").ToString();
            headerA.Metadata["general.name"] = $"{nameA}-x-{nameB}-Merged";

            var dir = Path.GetDirectoryName(outputPath);
            if (!string.IsNullOrWhiteSpace(dir)) Directory.CreateDirectory(dir);
            var tmpPath = outputPath + ".tmp";

            using (var dstFs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 131072))
            using (var bw = new BinaryWriter(dstFs, Encoding.UTF8, leaveOpen: true))
            {
                bw.Write(headerA.Magic);
                bw.Write(headerA.Version);
                bw.Write((ulong)outRecords.Count);
                bw.Write((ulong)headerA.Metadata.Count);

                foreach (var kv in headerA.Metadata)
                    GgufWriter.WriteGgufKeyValue(bw, kv.Key, kv.Value);

                foreach (var rec in outRecords)
                {
                    GgufWriter.WriteGgufStringPublic(bw, rec.Tensor.Name);
                    bw.Write((uint)rec.Tensor.Dimensions.Length);
                    foreach (var d in rec.Tensor.Dimensions) bw.Write(d);
                    bw.Write((uint)rec.Tensor.Type);
                    bw.Write(rec.Offset);
                }

                bw.Flush();
                long pad = (align - (dstFs.Position % align)) % align;
                for (long i = 0; i < pad; i++) bw.Write((byte)0);

                foreach (var rec in outRecords)
                {
                    bw.Write(rec.Bytes);
                    long tPad = (align - (rec.Bytes.Length % align)) % align;
                    for (long i = 0; i < tPad; i++) bw.Write((byte)0);
                }
                bw.Flush();
            }

            File.Move(tmpPath, outputPath, overwrite: true);
            return (true,
                $"Binary merge complete ({(useSlerp ? "SLERP" : "Linear")} t={tRatio:F2})!\n" +
                $"  • Merged tensors : {mergedCount:N0} (copied from A: {copiedCount:N0})\n" +
                $"  • Saved to       : {outputPath}");
        }
        catch (Exception ex)
        {
            return (false, $"Merge failed: {ex.Message}");
        }
    }

    private static float[] LerpVectors(float[] a, float[] b, float t)
    {
        var outArr = new float[a.Length];
        float s = 1f - t;
        for (int i = 0; i < a.Length; i++)
            outArr[i] = a[i] * s + b[i] * t;
        return outArr;
    }

    private static float[] SlerpVectors(float[] a, float[] b, float t)
    {
        double normA = 0, normB = 0, dot = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double va = a[i], vb = b[i];
            normA += va * va;
            normB += vb * vb;
            dot += va * vb;
        }
        normA = Math.Sqrt(normA);
        normB = Math.Sqrt(normB);
        if (normA < 1e-8 || normB < 1e-8)
            return LerpVectors(a, b, t);

        double cosTheta = Math.Clamp(dot / (normA * normB), -1.0, 1.0);
        if (cosTheta > 0.9995)
            return LerpVectors(a, b, t);

        double theta = Math.Acos(cosTheta);
        double sinTheta = Math.Sin(theta);
        double wA = Math.Sin((1.0 - t) * theta) / sinTheta;
        double wB = Math.Sin(t * theta) / sinTheta;
        double targetNorm = (1.0 - t) * normA + t * normB;

        var outArr = new float[a.Length];
        double scaleA = (wA / normA) * targetNorm;
        double scaleB = (wB / normB) * targetNorm;
        for (int i = 0; i < a.Length; i++)
            outArr[i] = (float)(a[i] * scaleA + b[i] * scaleB);
        return outArr;
    }
}
