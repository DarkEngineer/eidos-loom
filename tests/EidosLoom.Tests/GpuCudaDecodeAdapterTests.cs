using EidosLoom.Backends.Gpu;
using EidosLoom.Gpu;
using EidosLoom.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk W — the GPU-backed decode adapter: the full 12-level NCM generation
/// ladder (prefix embedding, level-0 upsampler, per-level Phi blend / area
/// downsample / wte projection / transformer blocks / head) driven end-to-end
/// by the CUDA kernels, reproducing the managed backend's logits, codes and
/// zhats on the real sudoku/easy checkpoint — and the committed reference grid
/// when the GPU run's own final latent is decoded through the managed VQ-VAE
/// decoder. Acceptance mirrors the plan's gates: codes EXACT (argmax is
/// discrete — kernel drift must not flip a single code), logits and zhats
/// within the FMA-order drift budget (gated like the managed-vs-reference
/// gates, tightened for GPU-vs-managed parity), grid exact. Shares the
/// "Ncm" collection fixture, so the managed generation runs once per session
/// for every fact here. Gated: with a CUDA runtime and the local weights it
/// validates; without either it asserts the graceful degradation contract.
/// </summary>
[Collection("Ncm")]
public sealed class GpuCudaDecodeAdapterTests
{
    private readonly NcmGenerationFixture _f;

    public GpuCudaDecodeAdapterTests(NcmGenerationFixture fixture) => _f = fixture;

    [Fact]
    public void Generate_ReproducesManagedCodesLogitsZhatsAndGrid_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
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

            using GpuDecodeAdapter adapter = new(w, context);
            NcmGenerationResult result = adapter.Generate(_f.PrefixIds);

            // Codes: exact — flat and per level.
            Assert.Equal(reference.FlatCodes, result.FlatCodes);
            for (int k = 0; k < w.NumLevels; k++)
            {
                Assert.Equal(reference.PerLevelCodes[k], result.PerLevelCodes[k]);
            }

            // Logits / zhats: FMA-order drift, gated tighter than the
            // managed-vs-reference gates (same algorithm, different order).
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

            Assert.True(maxLogitDiff < 1.0e-3, $"cuda Generate per-level logits max abs diff {maxLogitDiff:E2} exceeds 1e-3");
            Assert.True(maxZhatDiff < 1.0e-2, $"cuda Generate trajectory zhats max abs diff {maxZhatDiff:E2} exceeds 1e-2");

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