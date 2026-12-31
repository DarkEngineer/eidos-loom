using EidosLoom.Backends.Managed.Weights;

namespace EidosLoom.Model;

/// <summary>
/// Precision mode for the Phase 4 per-component quantization ablation.
/// </summary>
public enum QuantMode
{
    /// <summary>fp16 roundtrip (11-bit mantissa) — tiny, near-uniform drift.</summary>
    Fp16,

    /// <summary>Symmetric int8, one scale per tensor (coarsest).</summary>
    Int8PerTensor,

    /// <summary>
    /// Symmetric int8, one scale per output channel (the shape[0] axis of
    /// rank-2+ tensors; rank-1 tensors such as biases and norm weights fall
    /// back to per-tensor scaling).
    /// </summary>
    Int8PerChannel,
}

/// <summary>
/// Quantization utilities for the Phase 4 per-component ablation (plan:
/// "check the impact of reduced precision independently for the generator
/// (Transformer) and the frozen VQ/decoder").
///
/// This is SIMULATED quantization: tensors are quantized and dequantized back
/// to F32, and the unchanged fp32 ladder then runs on them — so the measured
/// drift isolates the WEIGHT-precision effect alone, before any int8/fp16
/// kernel (G4) is committed. This measurement is the quality gate that decides
/// whether the kernel work pays for itself.
///
/// Component groups follow the checkpoint's tensor-name layout: the generator
/// body (transformer.* + l0_queries), the level heads (lm_heads.*), the VQ
/// codebook/quantizer (vq.*), the frozen decoder (decoder.*), the encoder
/// (encoder.*), or everything.
/// </summary>
public static class Quantize
{
    /// <summary>Transformer body + level-0 query token (generator file).</summary>
    public const string Generator = "generator";

    /// <summary>The per-level LM heads (lm_heads.*).</summary>
    public const string Heads = "heads";

    /// <summary>VQ codebook embeddings + Phi quant_resi + learned upsampler (vq.*).</summary>
    public const string Vq = "vq";

    /// <summary>The frozen VQ-VAE decoder (decoder.*).</summary>
    public const string Decoder = "decoder";

    /// <summary>Encoder embeddings (encoder.*).</summary>
    public const string Encoder = "encoder";

    /// <summary>Every F32 tensor in both files.</summary>
    public const string All = "all";

    private static readonly Dictionary<string, string[]> GroupPrefixes = new(StringComparer.Ordinal)
    {
        [Generator] = ["transformer.", "l0_queries"],
        [Heads] = ["lm_heads."],
        [Vq] = ["vq."],
        [Decoder] = ["decoder."],
        [Encoder] = ["encoder."],
        [All] = [],
    };

    /// <summary>
    /// Returns a validated NcmWeights view in which every F32 tensor of the
    /// given component group is replaced by its quantize→dequantize roundtrip
    /// (I64 bookkeeping tensors and other groups share the original instances).
    /// </summary>
    public static NcmWeights Quantized(NcmWeights source, string group, QuantMode mode)
    {
        ArgumentNullException.ThrowIfNull(source);
        return NcmWeights.FromTensors(
            ApplyGroup(source.Tokenizer, group, mode),
            ApplyGroup(source.Generator, group, mode));
    }

    private static IReadOnlyDictionary<string, SafetensorsTensor> ApplyGroup(
        IReadOnlyDictionary<string, SafetensorsTensor> source, string group, QuantMode mode)
    {
        if (!GroupPrefixes.TryGetValue(group, out string[]? prefixes))
        {
            throw new ArgumentException($"unknown quantization group '{group}'", nameof(group));
        }

        var copy = new Dictionary<string, SafetensorsTensor>(source.Count, StringComparer.Ordinal);
        foreach ((string key, SafetensorsTensor tensor) in source)
        {
            if (tensor.Dtype == "F32" && InGroup(key, prefixes))
            {
                float[] quantized = ApplyToTensor(tensor.AsFloats(), tensor.Shape, mode);
                copy[key] = SafetensorsTensor.FromFloats(tensor.Shape, quantized);
            }
            else
            {
                copy[key] = tensor;
            }
        }

        return copy;
    }

    private static bool InGroup(string key, string[] prefixes)
    {
        if (prefixes.Length == 0)
        {
            return true; // the All group
        }

        foreach (string prefix in prefixes)
        {
            if (key.StartsWith(prefix, StringComparison.Ordinal))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Quantize→dequantize one tensor back to F32 (the simulated roundtrip).</summary>
    public static float[] ApplyToTensor(float[] data, int[] shape, QuantMode mode)
    {
        ArgumentNullException.ThrowIfNull(data);
        ArgumentNullException.ThrowIfNull(shape);
        return mode switch
        {
            QuantMode.Fp16 => Fp16Roundtrip(data),
            QuantMode.Int8PerTensor => Int8Roundtrip(data, channels: 1),
            QuantMode.Int8PerChannel => Int8Roundtrip(data, ChannelsOf(shape)),
            _ => throw new ArgumentOutOfRangeException(nameof(mode)),
        };
    }

    /// <summary>
    /// The channel axis of a weight tensor: shape[0] for rank-2+ (the output
    /// dimension of an [out, in, ...] weight); rank-1 tensors (biases, norm
    /// weights) quantize per-tensor instead.
    /// </summary>
    private static int ChannelsOf(int[] shape) => shape.Length >= 2 ? Math.Max(shape[0], 1) : 1;

    /// <summary>
    /// Symmetric int8 roundtrip. channels == 1 → one scale for the whole
    /// tensor; otherwise the tensor splits into `channels` equal contiguous
    /// rows and each row gets its own scale. Rounding is nearest with ties-to-
    /// even; extremes land exactly on the ±127 grid points. Max error per row
    /// = rowMax / 254.
    /// </summary>
    public static float[] Int8Roundtrip(float[] data, int channels)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (channels < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(channels), "channels must be >= 1");
        }

        if (channels > 1 && data.Length % channels != 0)
        {
            throw new ArgumentException(
                $"tensor length {data.Length} is not divisible into {channels} equal rows", nameof(channels));
        }

        float[] result = new float[data.Length];
        int rowLen = channels > 1 ? data.Length / channels : data.Length;
        for (int row = 0; row < channels; row++)
        {
            int start = row * rowLen;
            float rowMax = 0f;
            for (int i = start; i < start + rowLen; i++)
            {
                rowMax = MathF.Max(rowMax, MathF.Abs(data[i]));
            }

            // All-zero row guard: scale 1 keeps the roundtrip exact at zero.
            float scale = rowMax > 0f ? rowMax / 127f : 1f;
            for (int i = start; i < start + rowLen; i++)
            {
                int q = (int)MathF.Round(data[i] / scale, MidpointRounding.ToEven);
                q = Math.Clamp(q, -127, 127);
                result[i] = q * scale;
            }
        }

        return result;
    }

    /// <summary>fp16 roundtrip (nearest-even); exact for powers of two.</summary>
    public static float[] Fp16Roundtrip(float[] data)
    {
        ArgumentNullException.ThrowIfNull(data);
        float[] result = new float[data.Length];
        for (int i = 0; i < data.Length; i++)
        {
            result[i] = (float)(Half)data[i];
        }

        return result;
    }
}