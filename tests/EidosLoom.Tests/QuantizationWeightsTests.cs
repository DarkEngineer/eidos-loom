using EidosLoom.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk Z — group-scoped quantization on the REAL checkpoint: the quantized
/// copy must change only the selected component group's F32 tensors (I64
/// bookkeeping tensors and untouched groups share the original instances),
/// and the result must still pass NcmWeights validation. Fixture-gated: with
/// no local checkpoint the facts assert nothing.
/// </summary>
[Collection("Ncm")]
public sealed class QuantizationWeightsTests
{
    private readonly NcmGenerationFixture _f;

    public QuantizationWeightsTests(NcmGenerationFixture fixture) => _f = fixture;

    [Fact]
    public void Quantized_VqGroup_ChangesCodebooksOnly()
    {
        if (!_f.Available)
        {
            return;
        }

        NcmWeights w = _f.Weights!;
        NcmWeights q = Quantize.Quantized(w, Quantize.Vq, QuantMode.Int8PerChannel);

        // The codebook changed — every row's error stays within its own
        // half-scale bound (row max / 254, 0.1% slack for float rounding).
        float[] before = w.Arr("vq.embeddings.0.weight");
        float[] after = q.Arr("vq.embeddings.0.weight");
        Assert.NotSame(before, after);
        int codebook = w.CodebookSize(0);
        int rowLen = before.Length / codebook;
        float maxErr = 0f;
        for (int row = 0; row < codebook; row++)
        {
            float rowMax = 0f;
            for (int c = 0; c < rowLen; c++)
            {
                rowMax = MathF.Max(rowMax, MathF.Abs(before[row * rowLen + c]));
            }

            float rowBound = rowMax / 254f * 1.001f;
            for (int c = 0; c < rowLen; c++)
            {
                int i = row * rowLen + c;
                float err = MathF.Abs(after[i] - before[i]);
                maxErr = MathF.Max(maxErr, err);
                Assert.True(err <= rowBound,
                    $"codebook row {row}: err {err:E2} exceeds half-scale bound {rowBound:E2}");
            }
        }

        Assert.True(maxErr > 0f, "the codebook must actually change under quantization");

        // Untouched groups and I64 bookkeeping share the original instances.
        Assert.Same(w.Generator["transformer.wte.weight"], q.Generator["transformer.wte.weight"]);
        Assert.Same(w.Generator["lvl_1L"], q.Generator["lvl_1L"]);
        Assert.Same(w.Tokenizer["encoder.wte.weight"], q.Tokenizer["encoder.wte.weight"]);
    }

    [Fact]
    public void Quantized_AllGroup_Int8_StillPassesValidation()
    {
        if (!_f.Available)
        {
            return;
        }

        NcmWeights w = _f.Weights!;
        NcmWeights q = Quantize.Quantized(w, Quantize.All, QuantMode.Int8PerTensor);

        // FromTensors ran the full validation (geometry, shapes, key shapes).
        Assert.Equal(w.NumLevels, q.NumLevels);
        Assert.Equal(w.TargetPositions, q.TargetPositions);
        Assert.Equal(w.PrefixLen, q.PrefixLen);

        // Values changed (the generator embedding is quantized) — and the
        // tensor API still works on the quantized copy.
        float[] before = w.Arr("transformer.wte.weight");
        float[] after = q.Arr("transformer.wte.weight");
        Assert.NotSame(before, after);
        Assert.True(before.AsSpan().SequenceEqual(after) == false,
            "the wte matrix must actually change under int8 quantization");
    }
}