using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Phase 2: level-synchronous batching contract — SimulatedConceptGenerator as
/// ILevelBatchedGenerator: codes identical to individual calls, level/shape guards.
/// </summary>
public class BatchedGeneratorTests
{
    private static readonly NcmModelConfig Config =
        NcmModelConfig.Create(3, new[] { 2, 4, 8 }, new[] { 8, 16, 32 }, 4);

    private static GenerationContext Context(int level, int sequenceLength, int seed) =>
        new(Config, ReconstructionState.Zeros(sequenceLength, 4), level,
            new GenerationOptions { Seed = seed }, null);

    [Fact]
    public async Task Batch_ProducesSameCodesAsIndividualCalls()
    {
        var gen = new SimulatedConceptGenerator(Config, 42);
        var contexts = new[] { Context(2, 8, 7), Context(2, 8, 8), Context(2, 8, 9) };

        var batched = await gen.PredictLevelBatchAsync(contexts, CancellationToken.None);

        Assert.Equal(3, batched.Count);
        for (int i = 0; i < contexts.Length; i++)
        {
            var single = await gen.PredictLevelAsync(contexts[i], CancellationToken.None);
            Assert.Equal(single.Codes, batched[i].Codes);
        }
    }

    [Fact]
    public async Task Batch_WhenLevelsDiffer_Throws()
    {
        var gen = new SimulatedConceptGenerator(Config, 1);
        var contexts = new[] { Context(1, 8, 1), Context(2, 8, 2) };

        await Assert.ThrowsAsync<ArgumentException>(
            () => gen.PredictLevelBatchAsync(contexts, CancellationToken.None));
    }

    [Fact]
    public async Task Batch_WhenStateShapesDiffer_Throws()
    {
        var gen = new SimulatedConceptGenerator(Config, 1);
        var contexts = new[] { Context(1, 8, 1), Context(1, 16, 2) };

        await Assert.ThrowsAsync<ArgumentException>(
            () => gen.PredictLevelBatchAsync(contexts, CancellationToken.None));
    }

    [Fact]
    public async Task Batch_WhenEmpty_ReturnsEmpty()
    {
        var gen = new SimulatedConceptGenerator(Config, 1);

        var batched = await gen.PredictLevelBatchAsync([], CancellationToken.None);

        Assert.Empty(batched);
    }

    [Fact]
    public async Task Batch_WhenNullContexts_Throws()
    {
        var gen = new SimulatedConceptGenerator(Config, 1);

        await Assert.ThrowsAsync<ArgumentNullException>(
            () => gen.PredictLevelBatchAsync(null!, CancellationToken.None));
    }
}