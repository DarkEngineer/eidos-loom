using BenchmarkDotNet.Attributes;
using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Buffers;
using EidosLoom.Engine.Model;
using EidosLoom.Engine.Scheduling;

namespace EidosLoom.Benchmarks;

/// <summary>
/// Level-synchronous scheduler batches (Phases 2–3): 8 requests × L=256,
/// batch sizes {1, 4, 8}. The buffer pool persists across iterations, so
/// steady-state runs reuse state buffers instead of allocating.
/// </summary>
[MemoryDiagnoser]
public class SchedulerBenchmarks
{
    private const int Length = 256;
    private const int RequestCount = 8;

    [Params(1, 4, 8)]
    public int BatchSize { get; set; }

    private LevelSyncScheduler _scheduler = null!;
    private GenerationRequest[] _requests = null!;

    [GlobalSetup]
    public void Setup()
    {
        var config = NcmModelConfig.Create(
            levelCount: 4,
            levelLengths: new[] { 16, 64, 128, Length },
            codebookSizes: new[] { 256, 1024, 4096, 16384 },
            reconstructionDim: 32);

        _scheduler = new LevelSyncScheduler(
            config,
            new SimulatedConceptGenerator(config),
            new SimulatedResidualReconstruction(config),
            new SimulatedTextDecoder(),
            statePool: new BufferPool<float>(),
            maxBatchSize: BatchSize);

        _requests = Enumerable.Range(0, RequestCount)
            .Select(i => new GenerationRequest
            {
                TargetLength = Length,
                Options = new GenerationOptions { Seed = i + 1 },
            })
            .ToArray();
    }

    [Benchmark]
    public async Task<IReadOnlyList<GenerationResult>> RunBatchedAsync() =>
        await _scheduler.RunAsync(_requests).ConfigureAwait(false);
}