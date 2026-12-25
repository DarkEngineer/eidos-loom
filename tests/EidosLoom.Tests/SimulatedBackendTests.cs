using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Core;
using EidosLoom.Engine.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Referencyjny symulowany backend (brak wag NCM — wagi są publiczne na HF,
/// ale backend ONNX to Faza 2+): determinizm, zakresy kodów, kształty stanu.
/// </summary>
public class SimulatedBackendTests
{
    private static readonly NcmModelConfig Config =
        NcmModelConfig.Create(3, new[] { 2, 4, 8 }, new[] { 8, 16, 32 }, 4);

    private static LevelwiseGenerator Engine(int seed) => new(
        Config,
        new SimulatedConceptGenerator(Config, seed),
        new SimulatedResidualReconstruction(Config, seed),
        new SimulatedTextDecoder());

    private static GenerationRequest Request(int seed) => new()
    {
        TargetLength = 8,
        Options = new GenerationOptions { Seed = seed, EmitPreviews = true },
    };

    [Fact]
    public async Task SimulatedBackend_EndToEnd_ProducesTextWithExpectedTokenCount()
    {
        var result = await Engine(42).GenerateAsync(Request(42));

        Assert.False(string.IsNullOrWhiteSpace(result.Text.Text));
        Assert.Equal(8, result.Text.TokenIds.Count);
        Assert.All(result.Drafts, d => Assert.False(string.IsNullOrEmpty(d.Preview)));
        Assert.Equal(3, result.Stats.GeneratorCalls); // NFE = K
    }

    [Fact]
    public async Task SimulatedBackend_IsDeterministicWithSameSeed()
    {
        var a = await Engine(7).GenerateAsync(Request(7));
        var b = await Engine(7).GenerateAsync(Request(7));

        Assert.Equal(a.Text.Text, b.Text.Text);
        Assert.Equal(a.Text.TokenIds, b.Text.TokenIds);
        Assert.Equal(
            string.Join(',', a.Drafts.SelectMany(d => d.Codes)),
            string.Join(',', b.Drafts.SelectMany(d => d.Codes)));

        var c = await Engine(999).GenerateAsync(Request(999));
        Assert.NotEqual(a.Text.Text, c.Text.Text);
    }

    [Fact]
    public async Task SimulatedGenerator_ProducesCodesInRangePerLevel()
    {
        var gen = new SimulatedConceptGenerator(Config, 1);
        var rec = new SimulatedResidualReconstruction(Config, 1);
        var state = ReconstructionState.Zeros(8, 4);

        for (int level = 1; level <= Config.LevelCount; level++)
        {
            var context = new GenerationContext(Config, state, level, new GenerationOptions(), null);
            var codes = await gen.PredictLevelAsync(context, CancellationToken.None);

            Assert.Equal(Config.LevelLengths[level - 1], codes.Codes.Count);
            Assert.All(codes.Codes, c => Assert.InRange(c, 0, Config.CodebookSizes[level - 1] - 1));

            state = rec.Update(context, codes);
            Assert.Equal(level, state.Level);
        }
    }

    [Fact]
    public void SimulatedReconstruction_PreservesShapeAndAccumulatesValues()
    {
        var rec = new SimulatedResidualReconstruction(Config, 5);
        var state = ReconstructionState.Zeros(8, 4);
        var codes = new LevelCodes(1, new[] { 0, 1 });

        var next = rec.Update(
            new GenerationContext(Config, state, 1, new GenerationOptions(), null), codes);

        Assert.Equal(1, next.Level);
        Assert.Equal(8 * 4, next.Values.Length);
        Assert.NotEqual(state.Values.Sum(), next.Values.Sum());
        Assert.Equal(0f, state.Values.Sum()); // poprzedni stan niemutowalny
    }

    [Fact]
    public async Task SimulatedDecoder_IsDeterministicPerState()
    {
        var dec = new SimulatedTextDecoder();
        var values = new float[8 * 4];
        for (int i = 0; i < values.Length; i++)
            values[i] = i * 0.5f;
        var state = ReconstructionState.Create(3, 8, 4, values);

        var a = await dec.DecodeAsync(state, new GenerationOptions(), CancellationToken.None);
        var b = await dec.DecodeAsync(state, new GenerationOptions(), CancellationToken.None);

        Assert.Equal(a.Text, b.Text);
        Assert.Equal(a.TokenIds, b.TokenIds);
        Assert.Equal(8, a.TokenIds.Count);
        Assert.All(a.TokenIds, t => Assert.InRange(t, 0, 255));
    }

    [Fact]
    public void SimulatedVocabulary_ExposesImmutableList()
    {
        // Thread-safety: statyczne słownictwo współdzielone między sesjami
        Assert.Throws<NotSupportedException>(() => ((IList<string>)SimulatedVocabulary.Words)[0] = "x");
    }
}