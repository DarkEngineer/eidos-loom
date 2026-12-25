using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Core;
using EidosLoom.Engine.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Requirement: many sessions at once on SHARED engine and backend
/// instances — determinism per seed, state isolation, no races.
/// </summary>
public class ConcurrencyTests
{
    private static readonly NcmModelConfig Config =
        NcmModelConfig.Create(3, new[] { 2, 4, 8 }, new[] { 8, 16, 32 }, 4);

    [Fact]
    public async Task ConcurrentSessions_SharedEngine_ProduceDeterministicIsolatedResults()
    {
        // One engine + backend instance shared by all sessions
        var engine = new LevelwiseGenerator(
            Config,
            new SimulatedConceptGenerator(Config, baseSeed: 42),
            new SimulatedResidualReconstruction(Config, baseSeed: 42),
            new SimulatedTextDecoder());

        const int sessions = 16;
        var seeds = Enumerable.Range(0, sessions).Select(i => i * 13).ToArray();
        seeds[^1] = seeds[0]; // repeat the first seed — determinism despite parallelism

        var tasks = seeds.Select(seed => Task.Run(async () =>
        {
            var request = new GenerationRequest
            {
                TargetLength = 8,
                Options = new GenerationOptions { Seed = seed, EmitPreviews = true },
            };
            return await engine.GenerateAsync(request, CancellationToken.None);
        })).ToArray();

        var results = await Task.WhenAll(tasks);

        Assert.All(results, r =>
        {
            Assert.Equal(8, r.Text.TokenIds.Count);
            Assert.False(string.IsNullOrWhiteSpace(r.Text.Text));
            Assert.Equal(3, r.Drafts.Count);
            Assert.Equal(3, r.Stats.GeneratorCalls);
        });

        // Same seeds → identical results despite parallel execution
        Assert.Equal(results[0].Text.Text, results[^1].Text.Text);
        Assert.Equal(results[0].Text.TokenIds, results[^1].Text.TokenIds);

        // Different seeds → different token sequences (no state leakage across sessions)
        var distinct = results
            .Take(sessions - 1)
            .Select(r => string.Join(',', r.Text.TokenIds))
            .Distinct()
            .Count();
        Assert.Equal(sessions - 1, distinct);
    }

    [Fact]
    public async Task ConcurrentStreamAsyncEnumerations_OnSharedEngine_AreIsolated()
    {
        var engine = new LevelwiseGenerator(
            Config,
            new SimulatedConceptGenerator(Config, 7),
            new SimulatedResidualReconstruction(Config, 7),
            new SimulatedTextDecoder());

        async Task<string> RunOnceAsync(int seed)
        {
            var last = string.Empty;
            var request = new GenerationRequest
            {
                TargetLength = 8,
                Options = new GenerationOptions { Seed = seed, EmitPreviews = true },
            };
            await foreach (var e in engine.StreamAsync(request, CancellationToken.None))
            {
                if (e is GenerationCompletedEvent completed)
                    last = completed.Text.Text;
            }
            return last;
        }

        var batch = await Task.WhenAll(
            Enumerable.Range(0, 8).Select(i => RunOnceAsync(i * 101)));

        Assert.All(batch, t => Assert.False(string.IsNullOrWhiteSpace(t)));
        Assert.Equal(batch[0], await RunOnceAsync(0)); // determinism of a re-run
    }
}