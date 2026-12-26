using System.Globalization;
using System.Text.Json;
using EidosLoom.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Phase 5 validation ladder, rungs 2-3: the transcribed model must reproduce the
/// committed torch reference fixtures for the sudoku-easy checkpoint — per-level
/// generator logits within fp32 tolerance and exact greedy codes. Rung 4 (final
/// grid) lands in NcmDecoderTests (chunk D).
///
/// Weights are local-only (gitignored, regenerable via tools/convert_weights.py):
/// EIDOSLOOM_NCM_DIR or ~/.hermes/models/ncm/sudoku-easy. Facts pass trivially
/// when the weights are absent so the suite stays portable; on the dev machine
/// they exercise the full 12-level greedy generation.
/// </summary>
[Collection("Ncm")]
public sealed class NcmModelGenerationTests
{
    // fp32 accumulation-order drift vs torch (different GEMM blocking) plus the
    // fixture's 7-significant-digit rounding. Codes (the hard gate) are exact.
    private const double Tol = 5e-3;
    private const double TolZhats = 1e-2; // cumulative latent drift is diagnostic only

    private readonly NcmGenerationFixture _f;

    public NcmModelGenerationTests(NcmGenerationFixture fixture) => _f = fixture;

    [Fact]
    public void Weights_DeriveCheckpointGeometry()
    {
        if (!_f.Available)
        {
            return;
        }

        NcmWeights w = _f.Weights!;
        Assert.Equal(new[] { 1, 2, 4, 6, 9, 13, 18, 26, 37, 50, 67, 89 }, w.Levels);
        Assert.Equal(12, w.NumLevels);
        Assert.Equal(91, w.PrefixLen);      // attn_mask 413 = 91 prefix + 322 target
        Assert.Equal(89, w.ContextLength);  // encoder.wpe rows
        Assert.Equal(8, w.NumLayers);
        Assert.Equal(8, w.NumHeads);
        Assert.Equal(64, w.HeadDim);
        Assert.Equal(512, w.EmbedDimGenerator);
        Assert.Equal(256, w.EmbedDimLatent);
        Assert.Equal(16, w.CodebookSize(0));
        Assert.Equal(16, w.CodebookSize(11));
    }

    [Fact]
    public void Generation_LogitsMatchReference()
    {
        if (!_f.Available)
        {
            return;
        }

        float[][][] actual = _f.Result!.PerLevelLogits;
        double[][][] expected = _f.ReferenceLogits!;
        Assert.Equal(expected.Length, actual.Length);
        for (int k = 0; k < expected.Length; k++)
        {
            Assert.Equal(expected[k].Length, actual[k].Length);
            for (int p = 0; p < expected[k].Length; p++)
            {
                Assert.Equal(expected[k][p].Length, actual[k][p].Length);
                for (int c = 0; c < expected[k][p].Length; c++)
                {
                    double drift = Math.Abs(actual[k][p][c] - expected[k][p][c]);
                    Assert.True(drift <= Tol,
                        $"level {k} pos {p} code {c}: {actual[k][p][c]} vs {expected[k][p][c]} (drift {drift:E2})");
                }
            }
        }
    }

    [Fact]
    public void Generation_CodesMatchReferenceExactly()
    {
        if (!_f.Available)
        {
            return;
        }

        Assert.Equal(_f.ReferenceCodesFlat!, _f.Result!.FlatCodes);
        Assert.Equal(_f.ReferenceCodesPerLevel!.Length, _f.Result.PerLevelCodes.Length);
        for (int k = 0; k < _f.ReferenceCodesPerLevel.Length; k++)
        {
            Assert.Equal(_f.ReferenceCodesPerLevel[k], _f.Result.PerLevelCodes[k]);
        }
    }

    [Fact]
    public void Generation_TrajectoryMatchesLocalZhatsFixture()
    {
        if (!_f.Available || !_f.ZhatsAvailable || _f.ReferenceZhats is null)
        {
            return; // reference_zhats.bin is local-only (gitignored, regenerable)
        }

        float[] actual = _f.Result!.Zhats;
        Assert.Equal(_f.ReferenceZhats.Length, actual.Length);
        double worst = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(actual[i] - _f.ReferenceZhats[i]));
        }

        Assert.True(worst <= TolZhats, $"worst latent drift {worst:E2} exceeds {TolZhats:E2}");
    }
}

/// <summary>
/// Loads the local checkpoint weights once, runs the full greedy generation, and
/// parses the committed reference fixtures. Shared by all facts in the class.
/// </summary>
public sealed class NcmGenerationFixture
{
    /// <summary>
    /// True once the local checkpoint loaded. Derived from the load result so a
    /// successful path can never leave the guard false and silently skip facts
    /// (the original get-only auto-property was only ever assigned false —
    /// every Ncm fact skipped its assertions while the fixture still generated).
    /// </summary>
    public bool Available => Weights is not null;
    public bool ZhatsAvailable { get; }
    public NcmWeights? Weights { get; }
    public NcmGenerationResult? Result { get; }
    public int[]? ReferenceCodesFlat { get; }
    public int[][]? ReferenceCodesPerLevel { get; }
    public double[][][]? ReferenceLogits { get; }
    public float[]? ReferenceZhats { get; }
    public int[]? ReferenceTokens { get; }
    public string? ReferenceGrid { get; }
    public TrajectoryEntry[]? ReferenceTrajectory { get; }

    /// <summary>One decoded trajectory level: raw token ids + its text.</summary>
    public sealed record TrajectoryEntry(int[] RawIds, string Text);

    public NcmGenerationFixture()
    {
        string modelsDir = Environment.GetEnvironmentVariable("EIDOSLOOM_NCM_DIR")
            ?? Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                ".hermes", "models", "ncm", "sudoku-easy");
        string tokenizerPath = Path.Combine(modelsDir, "tokenizer.safetensors");
        string generatorPath = Path.Combine(modelsDir, "generator.safetensors");
        string fixturesDir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "reference");

        if (!File.Exists(tokenizerPath) || !File.Exists(generatorPath))
        {
            return;
        }

        Weights = NcmWeights.Load(tokenizerPath, generatorPath);

        string metaPath = Path.Combine(fixturesDir, "reference_meta.json");
        string codesPath = Path.Combine(fixturesDir, "reference_codes.json");
        string logitsPath = Path.Combine(fixturesDir, "reference_logits.json");
        string tokensPath = Path.Combine(fixturesDir, "reference_tokens.json");
        string gridPath = Path.Combine(fixturesDir, "reference_grid.txt");
        string trajectoryPath = Path.Combine(fixturesDir, "reference_trajectory.json");
        if (!File.Exists(metaPath) || !File.Exists(codesPath) || !File.Exists(logitsPath)
            || !File.Exists(tokensPath) || !File.Exists(gridPath) || !File.Exists(trajectoryPath))
        {
            throw new FileNotFoundException(
                "reference fixtures missing — regenerate with tools/dump_reference.py");
        }

        using (JsonDocument metaDoc = JsonDocument.Parse(File.ReadAllText(metaPath)))
        {
            PrefixIds = metaDoc.RootElement.GetProperty("prefix_ids")
                .EnumerateArray().Select(e => e.GetInt32()).ToArray();
        }

        using (JsonDocument codesDoc = JsonDocument.Parse(File.ReadAllText(codesPath)))
        {
            ReferenceCodesFlat = codesDoc.RootElement.GetProperty("flat")
                .EnumerateArray().Select(e => e.GetInt32()).ToArray();
            ReferenceCodesPerLevel = codesDoc.RootElement.GetProperty("codes")
                .EnumerateArray()
                .Select(level => level.EnumerateArray().Select(e => e.GetInt32()).ToArray())
                .ToArray();
        }

        using (JsonDocument logitsDoc = JsonDocument.Parse(File.ReadAllText(logitsPath)))
        {
            JsonElement logitsJson = logitsDoc.RootElement.GetProperty("logits");
            ReferenceLogits = new double[logitsJson.GetArrayLength()][][];
            for (int k = 0; k < ReferenceLogits.Length; k++)
            {
                JsonElement[] positions = logitsJson[k].EnumerateArray().ToArray();
                ReferenceLogits[k] = new double[positions.Length][];
                for (int p = 0; p < positions.Length; p++)
                {
                    JsonElement[] cells = positions[p].EnumerateArray().ToArray();
                    ReferenceLogits[k][p] = new double[cells.Length];
                    for (int c = 0; c < cells.Length; c++)
                    {
                        ReferenceLogits[k][p][c] =
                            double.Parse(cells[c].GetString()!, CultureInfo.InvariantCulture);
                    }
                }
            }
        }

        using (JsonDocument tokensDoc = JsonDocument.Parse(File.ReadAllText(tokensPath)))
        {
            ReferenceTokens = tokensDoc.RootElement.GetProperty("tokens")
                .EnumerateArray().Select(e => e.GetInt32()).ToArray();
        }

        ReferenceGrid = File.ReadAllText(gridPath).Trim();

        using (JsonDocument trajectoryDoc = JsonDocument.Parse(File.ReadAllText(trajectoryPath)))
        {
            ReferenceTrajectory = trajectoryDoc.RootElement.EnumerateArray()
                .Select(e => new TrajectoryEntry(
                    e.GetProperty("raw_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray(),
                    e.GetProperty("text").GetString()!))
                .ToArray();
        }

        string zhatsPath = Path.Combine(fixturesDir, "reference_zhats.bin");
        ZhatsAvailable = File.Exists(zhatsPath);
        if (ZhatsAvailable)
        {
            byte[] bytes = File.ReadAllBytes(zhatsPath);
            ReferenceZhats = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, ReferenceZhats, 0, ReferenceZhats.Length * 4);
        }

        NextConceptTransformer model = new(Weights!);
        Result = model.Generate(PrefixIds);
    }

    public int[] PrefixIds { get; } = [];
}