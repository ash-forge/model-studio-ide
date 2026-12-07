using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using ModelStudio.Core.Creation;

namespace ModelStudio.Core;

public class GgufQuantizer
{
    public static (bool success, string message) QuantizeModel(string inputFilePath, string outputFilePath, GgmlType targetType)
    {
        if (!File.Exists(inputFilePath)) return (false, "Input file not found.");

        try
        {
            var header = GgufReader.ParseHeader(inputFilePath);
            var origSize = new FileInfo(inputFilePath).Length;

            if (!TensorCodec.IsNativelySupportedType(targetType))
            {
                return (false, $"Native C# binary quantization supports F32, F16, BF16, and Q8_0 (requested {targetType}). For K-quants like Q4_K_M, quantize to F16/Q8_0 or run llama-quantize.");
            }

            long alignment = 32;
            if (header.Metadata.TryGetValue("general.alignment", out var alignObj))
                alignment = Math.Max(1, Convert.ToInt64(alignObj));

            // Sort tensors by original offset to compute exact raw spans for any pass-through tensors
            var byOffset = header.Tensors.OrderBy(t => t.Offset).ToList();
            var rawLengths = new Dictionary<string, long>(StringComparer.Ordinal);
            for (int i = 0; i < byOffset.Count; i++)
            {
                var cur = byOffset[i];
                long nextStart = i + 1 < byOffset.Count
                    ? header.DataOffset + (long)byOffset[i + 1].Offset
                    : origSize;
                long exact = TensorCodec.IsNativelySupportedType(cur.Type)
                    ? TensorCodec.GetByteLength(cur.Type, cur.TotalElements)
                    : Math.Max(0, nextStart - (header.DataOffset + (long)cur.Offset));
                rawLengths[cur.Name] = exact;
            }

            var plan = new List<(GgufTensorInfo Tensor, GgmlType OutType, long OutBytes, ulong OutOffset, bool Requantize)>(header.Tensors.Count);
            ulong runningOffset = 0;
            int quantizedCount = 0;
            int passthroughCount = 0;

            foreach (var t in header.Tensors)
            {
                bool isNormOr1D = t.Dimensions.Length < 2 || t.Name.Contains("_norm", StringComparison.OrdinalIgnoreCase);
                bool canConvert = !isNormOr1D &&
                                  TensorCodec.IsNativelySupportedType(t.Type) &&
                                  (targetType != GgmlType.Q8_0 || TensorCodec.CanQuantizeQ8(t.Dimensions));

                GgmlType outType = canConvert ? targetType : t.Type;
                long outBytes = canConvert
                    ? TensorCodec.GetByteLength(outType, t.TotalElements)
                    : rawLengths[t.Name];

                if (canConvert) quantizedCount++;
                else passthroughCount++;

                plan.Add((t, outType, outBytes, runningOffset, canConvert));
                ulong padded = ((ulong)outBytes + (ulong)(alignment - 1)) & ~(ulong)(alignment - 1);
                runningOffset += padded;
            }

            // Update file_type metadata cleanly
            header.Metadata["general.file_type"] = targetType switch
            {
                GgmlType.F32 => 0u,
                GgmlType.F16 => 1u,
                GgmlType.Q8_0 => 7u,
                GgmlType.BF16 => 32u,
                _ => 0u
            };

            var dir = Path.GetDirectoryName(outputFilePath);
            if (!string.IsNullOrWhiteSpace(dir)) Directory.CreateDirectory(dir);
            var tmpPath = outputFilePath + ".tmp";

            using (var srcFs = new FileStream(inputFilePath, FileMode.Open, FileAccess.Read, FileShare.Read, 131072))
            using (var dstFs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 131072))
            using (var bw = new BinaryWriter(dstFs, Encoding.UTF8, leaveOpen: true))
            {
                bw.Write(header.Magic);
                bw.Write(header.Version);
                bw.Write((ulong)plan.Count);
                bw.Write((ulong)header.Metadata.Count);

                foreach (var kv in header.Metadata)
                    GgufWriter.WriteGgufKeyValue(bw, kv.Key, kv.Value);

                foreach (var item in plan)
                {
                    GgufWriter.WriteGgufStringPublic(bw, item.Tensor.Name);
                    bw.Write((uint)item.Tensor.Dimensions.Length);
                    foreach (var d in item.Tensor.Dimensions) bw.Write(d);
                    bw.Write((uint)item.OutType);
                    bw.Write(item.OutOffset);
                }

                bw.Flush();
                long pad = (alignment - (dstFs.Position % alignment)) % alignment;
                for (long i = 0; i < pad; i++) bw.Write((byte)0);

                foreach (var item in plan)
                {
                    srcFs.Seek(header.DataOffset + (long)item.Tensor.Offset, SeekOrigin.Begin);
                    long srcByteLen = rawLengths[item.Tensor.Name];
                    var srcBuf = new byte[srcByteLen];
                    srcFs.ReadExactly(srcBuf);

                    byte[] outBuf;
                    if (item.Requantize && item.Tensor.Type != item.OutType)
                    {
                        var floats = TensorCodec.DequantizeToF32(srcBuf, item.Tensor.Type, (int)item.Tensor.TotalElements);
                        outBuf = TensorCodec.QuantizeFromF32(floats, item.OutType);
                    }
                    else
                    {
                        outBuf = srcBuf;
                    }

                    bw.Write(outBuf);
                    long tPad = (alignment - (outBuf.Length % alignment)) % alignment;
                    for (long i = 0; i < tPad; i++) bw.Write((byte)0);
                }

                bw.Flush();
            }

            File.Move(tmpPath, outputFilePath, overwrite: true);
            var newSize = new FileInfo(outputFilePath).Length;
            double ratio = origSize > 0 ? (double)newSize / origSize * 100.0 : 100.0;

            return (true,
                $"Real binary quantization complete ({targetType})!\n" +
                $"  • Quantized tensors : {quantizedCount:N0} (1D/passthrough: {passthroughCount:N0})\n" +
                $"  • Size change       : {LlmBlueprintMetrics.FormatBytes(origSize)} → {LlmBlueprintMetrics.FormatBytes(newSize)} ({ratio:F1}%)\n" +
                $"  • Saved to          : {outputFilePath}");
        }
        catch (Exception ex)
        {
            return (false, $"Quantization error: {ex.Message}");
        }
    }
}
