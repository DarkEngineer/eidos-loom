using System.Diagnostics;
using EidosLoom.Model;
using Xunit;
using Xunit.Abstractions;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk Z — the Phase 4 per-component quantization ablation: runs the full
/// managed ladder on quantize→dequantize roundtripped weights, one component
/// group at a time (plan: "check the impact of reduced precision independently
/// for the generator (Transformer) and the frozen VQ/decoder"), and records
/// codes preserved, logit/zhats drift, reference-grid survival and wall time
/// per configuration.
///
/// This is an on-demand MEASUREMENT, not a regression gate: it asserts the
/// structural invariants (the unquantized sanity config must reproduce the
/// committed reference codes exactly; no config may produce NaN/inf), and
/// prints the measured table for docs/ablations.md. Run with
/// EIDOSLOOM_ABLATION=1 (the default suite skips it — the numbers are recorded
/// once and re-measured on demand). The quality gate that decides whether the
/// int8/fp16 kernels (G4) pay for themselves is exactly this table.
/// </summary>
[Collection("Ncm")]
public sealed class QuantizationAblationTests
{
    private readonly NcmGenerationFixture _f;
    private readonly ITestOutputHelper _output;

    public QuantizationAblationTests(NcmGenerationFixture fixture, ITestOutputHelper output)
    {
        _f = fixture;
        _output = output;
    }

    [Fact]
    [Trait("Category", "Ablation")]
    public void QuantizationAblation_MeasuredTable_WhenEnabled()
    {
        if (!_f.Available)
        {
            return; // local checkpoint absent — nothing to measure
        }

        if (Environment.GetEnvironmentVariable("EIDOSLOOM_ABLATION") != "1")
        {
            _output.WriteLine("EIDOSLOOM_ABLATION=1 not set — skipping the ablation (on-demand measurement)");
            return;
        }

        NcmWeights w = _f.Weights!;
        int[] prefix = _f.PrefixIds;
        NcmGenerationResult reference = _f.Result!;
        int[] referenceCodes = _f.ReferenceCodesFlat!;
        double[][][] referenceLogits = _f.ReferenceLogits!;
        float[]? referenceZhats = _f.ReferenceZhats;
        string referenceGrid = _f.ReferenceGrid!;
        int totalPositions = referenceCodes.Length;

        (string Label, string Group, QuantMode Mode)[] configs =
        [
            ("fp32 baseline (sanity)", "", QuantMode.Fp16),
            ("fp16 generator", Quantize.Generator, QuantMode.Fp16),
            ("int8 tensor generator", Quantize.Generator, QuantMode.Int8PerTensor),
            ("int8 channel generator", Quantize.Generator, QuantMode.Int8PerChannel),
            ("int8 tensor vq", Quantize.Vq, QuantMode.Int8PerTensor),
            ("int8 channel vq", Quantize.Vq, QuantMode.Int8PerChannel),
            ("int8 tensor decoder", Quantize.Decoder, QuantMode.Int8PerTensor),
            ("int8 tensor all", Quantize.All, QuantMode.Int8PerTensor),
        ];

        _output.WriteLine("QUANTIZATION ABLATION — managed ladder, sudoku/easy " +
                          $"({w.NumLevels} levels, {totalPositions} positions)");
        _output.WriteLine($"{"config",-26} {"codes%",-9} {"maxLogitDiff",-14} {"maxZhatDiff",-13} {"grid",-16} {"wall",-10}");

        foreach ((string label, string group, QuantMode mode) in configs)
        {
            // The baseline re-runs the unquantized weights — it must reproduce
            // the committed reference codes exactly (harness sanity).
            NcmWeights runWeights = group.Length == 0 ? w : Quantize.Quantized(w, group, mode);

            Stopwatch sw = Stopwatch.StartNew();
            NextConceptTransformer model = new(runWeights);
            NcmGenerationResult result = model.Generate(prefix);
            sw.Stop();

            // Codes preserved (per position, flat).
            int preserved = 0;
            for (int i = 0; i < totalPositions; i++)
            {
                if (result.FlatCodes[i] == referenceCodes[i])
                {
                    preserved++;
                }
            }

            double codesPercent = 100.0 * preserved / totalPositions;

            // Logit drift vs the committed reference.
            double maxLogitDiff = 0;
            for (int k = 0; k < w.NumLevels; k++)
            {
                for (int p = 0; p < result.PerLevelLogits[k].Length; p++)
                {
                    for (int c = 0; c < result.PerLevelLogits[k][p].Length; c++)
                    {
                        double diff = Math.Abs(result.PerLevelLogits[k][p][c] - referenceLogits[k][p][c]);
                        maxLogitDiff = Math.Max(maxLogitDiff, diff);
                        if (double.IsNaN(result.PerLevelLogits[k][p][c]) ||
                            double.IsInfinity(result.PerLevelLogits[k][p][c]))
                        {
                            Assert.Fail($"{label}: non-finite logit at level {k} position {p} cell {c}");
                        }
                    }
                }
            }

            // Trajectory drift (when the reference zhats are available).
            double maxZhatDiff = 0;
            if (referenceZhats is not null)
            {
                for (int i = 0; i < referenceZhats.Length; i++)
                {
                    double diff = Math.Abs(result.Zhats[i] - referenceZhats[i]);
                    maxZhatDiff = Math.Max(maxZhatDiff, diff);
                    if (float.IsNaN(result.Zhats[i]) || float.IsInfinity(result.Zhats[i]))
                    {
                        Assert.Fail($"{label}: non-finite zhat at {i}");
                    }
                }
            }

            // Grid: decode this run's OWN final latent with this run's decoder.
            NcmDecoder decoder = new(runWeights);
            int finalStride = w.ContextLength * w.EmbedDimLatent;
            float[] finalLatent = new float[finalStride];
            Array.Copy(result.Zhats, (w.NumLevels - 1) * finalStride, finalLatent, 0, finalStride);
            string grid = SudokuText.Decode(decoder.DecodeTokens(finalLatent));
            string gridText = grid == referenceGrid ? "exact" : "DIVERGED";

            // Harness sanity: the unquantized baseline must reproduce the
            // committed reference — codes bit-exact, grid exact. The logit
            // drift floor (~3.8e-5) is the JSON dump precision of the
            // reference fixture itself, not engine drift, so it is gated at
            // the same 1e-3 budget as every other config.
            if (group.Length == 0)
            {
                Assert.Equal(100.0, codesPercent);
                Assert.Equal("exact", gridText);
                Assert.True(maxLogitDiff < 1e-3, $"baseline logit drift {maxLogitDiff:E2} exceeds 1e-3");
            }

            _output.WriteLine($"{label,-26} {codesPercent,-9:F2} {maxLogitDiff,-14:E3} " +
                              $"{maxZhatDiff,-13:E3} {gridText,-16} {sw.ElapsedMilliseconds,-10}");
        }

        _output.WriteLine("codes% = per-position greedy codes preserved vs the fp32 reference;");
        _output.WriteLine("drifts are max-abs vs the committed reference; 'DIVERGED' = the run's own");
        _output.WriteLine("final latent decoded to a different grid. NO-GO trigger (ablations.md §3):");
        _output.WriteLine("codebook/decoder 8-bit degrading the grid > 10% of positions.");
    }
}