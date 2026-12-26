using BenchmarkDotNet.Attributes;
using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Buffers;
using EidosLoom.Engine.Model;
using EidosLoom.Engine.Scheduling;

namespace EidosLoom.Benchmarks;

/// <summary>
/// Mixed-length batch fragmentation (Phase 4 of the plan): six requests with
/// lengths {96, 128, 200, 256, 300, 512} assigned to buckets {128, 128, 256,
/// 256, 512, 512} — three bucket groups per level instead of one, i.e. the
/// cost of serving a "typical length distribution" through level-synchronous
/// waves. Config: K=4, ℓ=[2,4,8,16], d=32, maxBatchSize=4.
/// </summary>
[MemoryDiagnoser]
public class MixedLengthBenchmarks
{
    private static readonly int[] Lengths = { 96, 128, 200, 256, 300, 512 };

    private LevelSyncScheduler _scheduler = null!;
    private GenerationRequest[] _requests = null!;

    [GlobalSetup]
    public void Setup()
    {
        var config = NcmModelConfig.Create(
            levelCount: 4,
            levelLengths: new[] { 2, 4, 8, 16 },
            codebookSizes: new[] { 64, 256, 1024, 4096 },
            reconstructionDim: 32);

        _scheduler = new LevelSyncScheduler(
            config,
            new SimulatedConceptGenerator(config),
            new SimulatedResidualReconstruction(config),
            new SimulatedTextDecoder(),
            statePool: new BufferPool<float>(),
            maxBatchSize: 4);

        _requests = Lengths
            .Select((length, i) => new GenerationRequest
            {
                TargetLength = length,
                Options = new GenerationOptions { Seed = i + 1 },
            })
            .ToArray();
    }

    [Benchmark]
    public async Task<IReadOnlyList<GenerationResult>> MixedBatchAsync() =>
        await _scheduler.RunAsync(_requests).ConfigureAwait(false);
}