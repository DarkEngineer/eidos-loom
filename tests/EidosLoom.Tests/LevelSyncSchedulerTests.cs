using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Buffers;
using EidosLoom.Engine.Core;
using EidosLoom.Engine.Model;
using EidosLoom.Engine.Scheduling;
using EidosLoom.Tests.Support;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Phase 2: level-synchronous scheduler — bucket grouping, batched vs sequential
/// backend calls, buffer pooling (no leaks), trimming to requested length,
/// cancellation and concurrency.
/// </summary>
public class LevelSyncSchedulerTests
{
    private static readonly NcmModelConfig Config =
        NcmModelConfig.Create(3, new[] { 2, 4, 8 }, new[] { 8, 16, 32 }, 4);

    private static GenerationRequest Request(int targetLength, int seed, bool previews = false) => new()
    {
        TargetLength = targetLength,
        Options = new GenerationOptions { Seed = seed, EmitPreviews = previews },
    };

    [Fact]
    public async Task RunAsync_SingleRequest_MatchesLevelwiseGeneratorOutput()
    {
        // Same config/seed/backends → identical output on both execution paths
        var gen = new SimulatedConceptGenerator(Config, 42);
        var rec = new SimulatedResidualReconstruction(Config, 42);
        var dec = new SimulatedTextDecoder();

        var single = await new LevelwiseGenerator(Config, gen, rec, dec)
            .GenerateAsync(Request(8, 42));

        var scheduler = new LevelSyncScheduler(Config, gen, rec, dec, statePool: new BufferPool<float>());
        var batched = (await scheduler.RunAsync([Request(8, 42)])).Single();

        Assert.Equal(single.Text.TokenIds, batched.Text.TokenIds);
        Assert.Equal(single.Text.Text, batched.Text.Text);
        Assert.Equal(3, batched.Drafts.Count);
        Assert.Equal(3, batched.Stats.GeneratorCalls);
        Assert.Equal(3, batched.Stats.ReconstructionCalls);
        Assert.Equal(1, batched.Stats.DecoderCalls);
    }

    [Fact]
    public async Task RunAsync_GroupsByBucketAndLevel_RespectsMaxBatchSize()
    {
        var gen = new RecordingBatchGenerator();
        var scheduler = new LevelSyncScheduler(
            Config, gen,
            new SimulatedResidualReconstruction(Config, 1),
            new SimulatedTextDecoder(),
            maxBatchSize: 4);

        var requests = new List<GenerationRequest>();
        requests.AddRange(Enumerable.Range(0, 4).Select(_ => Request(100, 1))); // bucket 128
        requests.AddRange(Enumerable.Range(0, 2).Select(_ => Request(128, 2))); // bucket 128
        requests.Add(Request(200, 3));                                          // bucket 256

        var results = await scheduler.RunAsync(requests);

        Assert.Equal(7, results.Count);
        Assert.Equal(9, gen.Calls.Count); // 3 levels × 3 chunks (4+2 at 128, 1 at 256)

        foreach (int level in new[] { 1, 2, 3 })
        {
            var levelCalls = gen.Calls.Where(c => c.Level == level).ToList();
            Assert.Equal(3, levelCalls.Count);
            Assert.Equal(new[] { 1, 2, 4 }, levelCalls.Select(c => c.BatchSize).OrderBy(x => x).ToArray());
            Assert.Equal(new[] { 128, 128, 256 }, levelCalls.Select(c => c.SequenceLength).OrderBy(x => x).ToArray());
        }

        // Outputs trimmed back to the requested lengths
        Assert.All(results.Take(4), r => Assert.Equal(100, r.Text.TokenIds.Count));
        Assert.All(results.Skip(4).Take(2), r => Assert.Equal(128, r.Text.TokenIds.Count));
        Assert.Equal(200, results[6].Text.TokenIds.Count);
    }

    [Fact]
    public async Task RunAsync_FallsBackToSequential_WhenGeneratorNotBatched()
    {
        var gen = new ScriptedGenerator(CodeScript.Correct); // plain IConceptGenerator
        var scheduler = new LevelSyncScheduler(
            Config, gen,
            new SimulatedResidualReconstruction(Config, 1),
            new SimulatedTextDecoder());

        var results = await scheduler.RunAsync([Request(8, 1), Request(8, 2)]);

        Assert.Equal(6, gen.Calls.Count); // 2 requests × 3 levels, one call each
        Assert.Equal(2, results.Count);
        Assert.All(results, r => Assert.Equal(8, r.Text.TokenIds.Count));
    }

    [Fact]
    public async Task RunAsync_WithPool_ReusesBuffersAndLeaksNone()
    {
        var pool = new BufferPool<float>();
        var scheduler = new LevelSyncScheduler(
            Config,
            new SimulatedConceptGenerator(Config, 9),
            new SimulatedResidualReconstruction(Config, 9),
            new SimulatedTextDecoder(),
            statePool: pool);

        var results = await scheduler.RunAsync([Request(8, 1), Request(8, 2), Request(8, 3)]);

        Assert.Equal(3, results.Count);
        Assert.Equal(0, pool.ActiveBuffers);    // everything returned
        Assert.Equal(12, pool.TotalRents);      // 3 requests × (1 initial + 3 levels)
        // 4 allocations for 12 rents proves reuse: 3 concurrent z^(0) buffers
        // (nothing returned yet) + 1 double-buffered update; the rest are recycled.
        Assert.Equal(4, pool.AllocatedBuffers);
    }

    [Fact]
    public async Task RunAsync_TrimsToRequestedLength_WithinBucket()
    {
        var scheduler = new LevelSyncScheduler(
            Config,
            new SimulatedConceptGenerator(Config, 3),
            new SimulatedResidualReconstruction(Config, 3),
            new SimulatedTextDecoder());

        var result = (await scheduler.RunAsync([Request(100, 7)])).Single();

        Assert.Equal(100, result.Text.TokenIds.Count);
        Assert.Equal(100, result.Text.Text.Split(' ').Length);
        // Code lengths stay level-defined, independent of the length bucket
        Assert.Equal(new[] { 2, 4, 8 }, result.Drafts.Select(d => d.Length).ToArray());
    }

    [Fact]
    public async Task RunAsync_HonorsEmitPreviews_DecodesEachLevel()
    {
        var decoder = new CountingDecoder(state => $"S{state.Level}");
        var scheduler = new LevelSyncScheduler(
            Config,
            new SimulatedConceptGenerator(Config, 5),
            new SimulatedResidualReconstruction(Config, 5),
            decoder);

        var results = await scheduler.RunAsync(
            [Request(8, 1, previews: true), Request(8, 2, previews: true), Request(8, 3, previews: true)]);

        Assert.Equal(9, decoder.CallCount); // 3 requests × 3 levels
        Assert.Equal(new[] { 1, 1, 1, 2, 2, 2, 3, 3, 3 }, decoder.DecodedStateLevels);
        Assert.All(results, r =>
        {
            Assert.All(r.Drafts, d => Assert.NotNull(d.Preview));
            Assert.Equal("S3", r.Text.Text);
        });
    }

    [Fact]
    public async Task RunAsync_CancellationMidRun_ThrowsAndReturnsBuffers()
    {
        using var cts = new CancellationTokenSource();
        var gen = new RecordingBatchGenerator(afterBatch: level =>
        {
            if (level == 1) cts.Cancel();
        });
        var pool = new BufferPool<float>();
        var scheduler = new LevelSyncScheduler(
            Config, gen,
            new SimulatedResidualReconstruction(Config, 1),
            new SimulatedTextDecoder(),
            statePool: pool);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => scheduler.RunAsync([Request(8, 1), Request(8, 2)], cts.Token));

        Assert.Equal(0, pool.ActiveBuffers); // no leaks despite cancellation
    }

    [Fact]
    public async Task RunAsync_EmptyRequests_ReturnsEmptyWithoutBackendCalls()
    {
        var gen = new RecordingBatchGenerator();
        var scheduler = new LevelSyncScheduler(
            Config, gen,
            new SimulatedResidualReconstruction(Config, 1),
            new SimulatedTextDecoder());

        var results = await scheduler.RunAsync([]);

        Assert.Empty(results);
        Assert.Empty(gen.Calls);
    }

    [Fact]
    public async Task RunAsync_WhenTargetLengthNotPositive_Throws()
    {
        var scheduler = new LevelSyncScheduler(
            Config,
            new SimulatedConceptGenerator(Config, 1),
            new SimulatedResidualReconstruction(Config, 1),
            new SimulatedTextDecoder());

        await Assert.ThrowsAsync<ArgumentException>(() => scheduler.RunAsync([Request(0, 1)]));
    }

    [Fact]
    public async Task RunAsync_ConcurrentSchedulers_SharedPool_AreIsolated()
    {
        var pool = new BufferPool<float>();
        var gen = new SimulatedConceptGenerator(Config, 11);
        var rec = new SimulatedResidualReconstruction(Config, 11);
        var dec = new SimulatedTextDecoder();

        var schedulerA = new LevelSyncScheduler(Config, gen, rec, dec, statePool: pool);
        var schedulerB = new LevelSyncScheduler(Config, gen, rec, dec, statePool: pool);

        var results = await Task.WhenAll(
            schedulerA.RunAsync([Request(8, 5), Request(8, 6), Request(8, 7), Request(8, 8)]),
            schedulerB.RunAsync([Request(8, 5), Request(8, 9), Request(8, 10), Request(8, 11)]));

        Assert.Equal(8, results.Sum(r => r.Count));
        Assert.All(results.SelectMany(r => r), r => Assert.Equal(8, r.Text.TokenIds.Count));
        Assert.Equal(0, pool.ActiveBuffers);

        // Same seed through different scheduler instances → identical text
        Assert.Equal(results[0][0].Text.Text, results[1][0].Text.Text);
    }

    [Fact]
    public void Constructor_WhenMaxBatchSizeNotPositive_Throws()
    {
        Assert.Throws<ArgumentException>(() => new LevelSyncScheduler(
            Config,
            new SimulatedConceptGenerator(Config, 1),
            new SimulatedResidualReconstruction(Config, 1),
            new SimulatedTextDecoder(),
            maxBatchSize: 0));
    }
}