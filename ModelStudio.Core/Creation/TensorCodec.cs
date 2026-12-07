using System;
using System.Buffers.Binary;
using System.Runtime.InteropServices;

namespace ModelStudio.Core.Creation;

/// <summary>
/// Pure zero-NuGet .NET 10 binary tensor quantization & dequantization codec supporting
/// GGUF/GGML F32, F16, BF16, and exact 32-element block-quantized Q8_0 (34 bytes/block).
/// </summary>
public static class TensorCodec
{
    public const int Q8BlockSize = 32;
    public const int Q8BlockBytes = 34; // 2-byte Half scale + 32 x sbyte

    public static bool CanQuantizeQ8(ulong[] dims) =>
        dims.Length >= 2 && dims[0] > 0 && (dims[0] % Q8BlockSize == 0);

    public static long GetByteLength(GgmlType type, ulong totalElements)
    {
        return type switch
        {
            GgmlType.F32 => (long)(totalElements * 4UL),
            GgmlType.F16 or GgmlType.BF16 => (long)(totalElements * 2UL),
            GgmlType.Q8_0 => (long)((totalElements / Q8BlockSize) * Q8BlockBytes),
            GgmlType.Q4_0 => (long)((totalElements / 32UL) * 18UL),
            _ => (long)((totalElements * 4UL)) // fallback estimate for unsupported legacy types
        };
    }

    public static bool IsNativelySupportedType(GgmlType type) =>
        type is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16 or GgmlType.Q8_0;

    public static byte[] QuantizeFromF32(ReadOnlySpan<float> src, GgmlType targetType)
    {
        return targetType switch
        {
            GgmlType.F32 => EncodeF32(src),
            GgmlType.F16 => EncodeF16(src),
            GgmlType.BF16 => EncodeBf16(src),
            GgmlType.Q8_0 => EncodeQ8_0(src),
            _ => throw new NotSupportedException($"Native quantization target {targetType} is not yet supported (supported: F32, F16, BF16, Q8_0).")
        };
    }

    public static float[] DequantizeToF32(ReadOnlySpan<byte> src, GgmlType sourceType, int elementCount)
    {
        return sourceType switch
        {
            GgmlType.F32 => DecodeF32(src, elementCount),
            GgmlType.F16 => DecodeF16(src, elementCount),
            GgmlType.BF16 => DecodeBf16(src, elementCount),
            GgmlType.Q8_0 => DecodeQ8_0(src, elementCount),
            _ => throw new NotSupportedException($"Native dequantization from {sourceType} is not supported (supported: F32, F16, BF16, Q8_0).")
        };
    }

    private static byte[] EncodeF32(ReadOnlySpan<float> src)
    {
        var dst = new byte[src.Length * 4];
        MemoryMarshal.AsBytes(src).CopyTo(dst);
        return dst;
    }

    private static float[] DecodeF32(ReadOnlySpan<byte> src, int count)
    {
        var dst = new float[count];
        var bytesNeeded = count * 4;
        MemoryMarshal.Cast<byte, float>(src[..Math.Min(src.Length, bytesNeeded)]).CopyTo(dst);
        return dst;
    }

    private static byte[] EncodeF16(ReadOnlySpan<float> src)
    {
        var dst = new byte[src.Length * 2];
        for (int i = 0; i < src.Length; i++)
        {
            ushort bits = BitConverter.HalfToUInt16Bits((Half)src[i]);
            BinaryPrimitives.WriteUInt16LittleEndian(dst.AsSpan(i * 2, 2), bits);
        }
        return dst;
    }

    private static float[] DecodeF16(ReadOnlySpan<byte> src, int count)
    {
        var dst = new float[count];
        for (int i = 0; i < count && (i * 2 + 1) < src.Length; i++)
        {
            ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(src.Slice(i * 2, 2));
            dst[i] = (float)BitConverter.UInt16BitsToHalf(bits);
        }
        return dst;
    }

    private static byte[] EncodeBf16(ReadOnlySpan<float> src)
    {
        var dst = new byte[src.Length * 2];
        for (int i = 0; i < src.Length; i++)
        {
            uint fbits = BitConverter.SingleToUInt32Bits(src[i]);
            // Round-to-nearest-even BF16
            uint roundingBias = 0x7FFFU + ((fbits >> 16) & 1U);
            ushort bf = (ushort)((fbits + roundingBias) >> 16);
            BinaryPrimitives.WriteUInt16LittleEndian(dst.AsSpan(i * 2, 2), bf);
        }
        return dst;
    }

    private static float[] DecodeBf16(ReadOnlySpan<byte> src, int count)
    {
        var dst = new float[count];
        for (int i = 0; i < count && (i * 2 + 1) < src.Length; i++)
        {
            ushort bf = BinaryPrimitives.ReadUInt16LittleEndian(src.Slice(i * 2, 2));
            dst[i] = BitConverter.UInt32BitsToSingle((uint)bf << 16);
        }
        return dst;
    }

    private static byte[] EncodeQ8_0(ReadOnlySpan<float> src)
    {
        if (src.Length % Q8BlockSize != 0)
            throw new ArgumentException($"Q8_0 requires element count divisible by {Q8BlockSize} (got {src.Length}).");

        int numBlocks = src.Length / Q8BlockSize;
        var dst = new byte[numBlocks * Q8BlockBytes];

        for (int b = 0; b < numBlocks; b++)
        {
            int srcOff = b * Q8BlockSize;
            float maxAbs = 0f;
            for (int j = 0; j < Q8BlockSize; j++)
            {
                float a = MathF.Abs(src[srcOff + j]);
                if (a > maxAbs) maxAbs = a;
            }

            float scale = maxAbs / 127f;
            float invScale = scale > 0f ? 1f / scale : 0f;

            int dstOff = b * Q8BlockBytes;
            ushort scaleHalf = BitConverter.HalfToUInt16Bits((Half)scale);
            BinaryPrimitives.WriteUInt16LittleEndian(dst.AsSpan(dstOff, 2), scaleHalf);

            for (int j = 0; j < Q8BlockSize; j++)
            {
                int q = (int)MathF.Round(src[srcOff + j] * invScale);
                q = Math.Clamp(q, -127, 127);
                dst[dstOff + 2 + j] = unchecked((byte)(sbyte)q);
            }
        }

        return dst;
    }

    private static float[] DecodeQ8_0(ReadOnlySpan<byte> src, int count)
    {
        var dst = new float[count];
        int numBlocks = count / Q8BlockSize;

        for (int b = 0; b < numBlocks; b++)
        {
            int srcOff = b * Q8BlockBytes;
            if (srcOff + Q8BlockBytes > src.Length) break;

            ushort scaleHalf = BinaryPrimitives.ReadUInt16LittleEndian(src.Slice(srcOff, 2));
            float scale = (float)BitConverter.UInt16BitsToHalf(scaleHalf);

            int dstOff = b * Q8BlockSize;
            for (int j = 0; j < Q8BlockSize; j++)
            {
                sbyte q = unchecked((sbyte)src[srcOff + 2 + j]);
                dst[dstOff + j] = q * scale;
            }
        }

        return dst;
    }
}
