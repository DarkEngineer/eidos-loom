using EidosLoom.Backends.Gpu;
using EidosLoom.Gpu;
using EidosLoom.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk Y — the ROCm-backed decode adapter: the full 12-level NCM generation
/// ladder driven end-to-end by the HIP kernels (the AMD counterpart of the
/// chunk-W CUDA adapter), reproducing the managed backend's logits, codes and
/// zhats on the real sudoku/easy checkpoint — and the committed reference grid
/// when the GPU run's own final latent is decoded through the managed VQ-VAE
/// decoder. Acceptance mirrors the CUDA adapter's gates: codes EXACT, logits
/// and zhats within the FMA-drift budget, grid exact. Shares the "Ncm"
/// collection fixture, so the managed generation runs once per session for
/// every fact here. Gated: with a ROCm runtime and the local weights it
/// validates; without either it asserts the graceful degradation contract.
/// </summary>
[Collection("Ncm")]
public sealed class GpuRocmDecodeAdapterTests
{
    private readonly NcmGenerationFixture _f;

    public GpuRocmDecodeAdapterTests(NcmGenerationFixture fixture) => _f = fixture;

    [Fact]
    public void Generate_ReproducesManagedCodesLogitsZhatsAndGrid_WhenAvailable()
    {
        RocmComputeContext? context = RocmComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        if (!_f.Available)
        {
            return; // local weights absent — nothing to compare against
        }

        using (context)
        {
            NcmWeights w = _f.Weights!;
            NcmGenerationResult reference = _f.Result!;

            using RocmDecodeAdapter adapter = new(w, context);
            NcmGenerationResult result = adapter.Generate(_f.PrefixIds);

            // Codes: exact — flat and per level.
            Assert.Equal(reference.FlatCodes, result.FlatCodes);
            for (int k = 0; k < w.NumLevels; k++)
            {
                Assert.Equal(reference.PerLevelCodes[k], result.PerLevelCodes[k]);
            }

            // Logits / zhats: FMA-order drift, gated like the CUDA adapter.
            double maxLogitDiff = 0;
            double maxZhatDiff = 0;
            for (int k = 0; k < w.NumLevels; k++)
            {
                Assert.Equal(reference.PerLevelLogits[k].Length, result.PerLevelLogits[k].Length);
                for (int i = 0; i < reference.PerLevelLogits[k].Length; i++)
                {
                    Assert.Equal(reference.PerLevelLogits[k][i].Length, result.PerLevelLogits[k][i].Length);
                    for (int j = 0; j < reference.PerLevelLogits[k][i].Length; j++)
                    {
                        maxLogitDiff = Math.Max(
                            maxLogitDiff,
                            Math.Abs(result.PerLevelLogits[k][i][j] - reference.PerLevelLogits[k][i][j]));
                    }
                }

                int levelStride = w.ContextLength * w.EmbedDimLatent;
                for (int i = 0; i < levelStride; i++)
                {
                    int index = k * levelStride + i;
                    maxZhatDiff = Math.Max(maxZhatDiff, Math.Abs(result.Zhats[index] - reference.Zhats[index]));
                }
            }

            Assert.True(maxLogitDiff < 1.0e-3, $"rocm Generate per-level logits max abs diff {maxLogitDiff:E2} exceeds 1e-3");
            Assert.True(maxZhatDiff < 1.0e-2, $"rocm Generate trajectory zhats max abs diff {maxZhatDiff:E2} exceeds 1e-2");

            // Grid: decode the GPU run's OWN final latent through the managed
            // VQ-VAE decoder — the committed reference grid must come out.
            NcmDecoder decoder = new(w);
            int finalStride = w.ContextLength * w.EmbedDimLatent;
            float[] finalLatent = new float[finalStride];
            Array.Copy(result.Zhats, (w.NumLevels - 1) * finalStride, finalLatent, 0, finalStride);
            string text = SudokuText.Decode(decoder.DecodeTokens(finalLatent));
            Assert.Equal(_f.ReferenceGrid!, text);
        }
    }
}