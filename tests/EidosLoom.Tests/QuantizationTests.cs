using EidosLoom.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk Z — the quantization utilities behind the Phase 4 per-component
/// ablation: symmetric int8 and fp16 roundtrips with their error bounds, the
/// per-channel-vs-per-tensor ordering, and the degenerate all-zero guard.
/// Pure math — no checkpoint needed.
/// </summary>
public sealed class QuantizationTests
{
    [Fact]
    public void Int8Roundtrip_Pertensor_ErrorWithinHalfScale()
    {
        // Deterministic heterogeneous data: magnitudes vary by an order across
        // the tensor, so a single scale is genuinely stressed.
        var rng = new Random(12345);
        float[] data = new float[4096];
        float max = 0f;
        int maxIndex = 0;
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * (0.01f + (float)(i % 13) * 0.3f);
            if (MathF.Abs(data[i]) > max)
            {
                max = MathF.Abs(data[i]);
                maxIndex = i;
            }
        }

        float[] quantized = Quantize.Int8Roundtrip(data, channels: 1);

        // Rounding to the nearest multiple of scale = max/127 costs at most
        // scale/2 = max/254 per element (0.1% slack for float rounding).
        float bound = max / 254f;
        for (int i = 0; i < data.Length; i++)
        {
            float err = MathF.Abs(quantized[i] - data[i]);
            Assert.True(err <= bound * 1.001f,
                $"element {i}: err {err:E2} exceeds half-scale bound {bound:E2}");
        }

        // The tensor's extreme values land exactly on the ±127 grid points.
        Assert.Equal(data[maxIndex], quantized[maxIndex]);
    }

    [Fact]
    public void Int8Roundtrip_PerChannel_BeatsPerTensor_WhenScalesHeterogeneous()
    {
        // Two rows with very different magnitudes: the per-tensor scale is
        // dominated by the loud row and wastes precision on the quiet one.
        float[] data = new float[2048];
        var rng = new Random(54321);
        for (int i = 0; i < 1024; i++)
        {
            data[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.001f;   // quiet row
            data[1024 + i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 100f; // loud row
        }

        float[] perTensor = Quantize.Int8Roundtrip(data, channels: 1);
        float[] perChannel = Quantize.Int8Roundtrip(data, channels: 2);

        float MaxErr(float[] q)
        {
            float m = 0f;
            for (int i = 0; i < q.Length; i++)
            {
                m = MathF.Max(m, MathF.Abs(q[i] - data[i]));
            }

            return m;
        }

        float quietErr(float[] q)
        {
            float m = 0f;
            for (int i = 0; i < 1024; i++)
            {
                m = MathF.Max(m, MathF.Abs(q[i] - data[i]));
            }

            return m;
        }

        // Per-channel never exceeds per-tensor — and on the loud row the two
        // scales are identical (its max IS the global max), so the max errors
        // tie exactly; the discriminating signal is the quiet row below.
        Assert.True(MaxErr(perChannel) <= MaxErr(perTensor),
            "per-channel max error must never exceed per-tensor max error");
        Assert.True(quietErr(perChannel) < quietErr(perTensor) * 0.5f,
            "the quiet row's error must shrink markedly under per-channel scales");
        Assert.True(quietErr(perChannel) <= 0.001f / 254f * 1.001f,
            "the quiet row stays within its own half-scale bound");
    }

    [Fact]
    public void Int8Roundtrip_AllZero_StaysZero()
    {
        float[] zeros = new float[256];
        float[] quantized = Quantize.Int8Roundtrip(zeros, channels: 1);
        foreach (float v in quantized)
        {
            Assert.Equal(0f, v);
        }
    }

    [Fact]
    public void Fp16Roundtrip_WithinBound_AndExactForPowersOfTwo()
    {
        var rng = new Random(999);
        float[] data = new float[2048];
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = (float)(rng.NextDouble() * 2000.0 - 1000.0);
        }

        // Powers of two are exactly representable in fp16 — the roundtrip must
        // not perturb them at all.
        float[] powers = [1f, 0.5f, 2f, 0.25f, 4f, 1024f, 0.0625f];
        float[] powersQuantized = Quantize.Fp16Roundtrip(powers);
        for (int i = 0; i < powers.Length; i++)
        {
            Assert.Equal(powers[i], powersQuantized[i]);
        }

        float[] quantized = Quantize.Fp16Roundtrip(data);
        for (int i = 0; i < data.Length; i++)
        {
            // fp16 has an 11-bit significand: rounding error <= half an ulp.
            // Loose-but-meaningful bound (2^-10 relative + tiny-value floor).
            float bound = MathF.Abs(data[i]) * 1e-3f + 1e-7f;
            Assert.True(MathF.Abs(quantized[i] - data[i]) <= bound,
                $"element {i} ({data[i]:E2}): fp16 err {MathF.Abs(quantized[i] - data[i]):E2} exceeds {bound:E2}");
        }
    }
}