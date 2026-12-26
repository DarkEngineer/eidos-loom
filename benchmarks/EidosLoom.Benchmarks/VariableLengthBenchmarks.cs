using BenchmarkDotNet.Attributes;
using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Buffers;
using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;
using EidosLoom.Engine.Scheduling;

namespace EidosLoom.Benchmarks;

/// <summary>
/// Variable-length padding/bucketing overhead (Phase 4 of the plan): the same
/// request run through the scheduler twice — once on the default power-of-two
/// ladder (generation at bucket length + trim) and once on a custom single-step
/// ladder {RequestedLength} (zero padding). The delta isolates bucketing cost.
/// Config: K=4, ℓ=[2,4,8,16] (l_K=16 is the bucket minimum), d=32.
/// </summary>
[MemoryDiagnoser]
public class VariableLengthBenchmarks
{
    [Params(100, 200, 300, 400, 500)]
    public int RequestedLength { get; set; }

    private LevelSyncScheduler _bucketed = null!;
    private LevelSyncScheduler _exact = null!;
    private GenerationRequest _request = null!;

    [GlobalSetup]
    public void Setup()
    {
        var config = NcmModelConfig.Create(
            levelCount: 4,
            levelLengths: new[] { 2, 4, 8, 16 },
            codebookSizes: new[] { 64, 256, 1024, 4096 },
            reconstructionDim: 32);

        IConceptGenerator generator = new SimulatedConceptGenerator(config);
        var reconstruction = new SimulatedResidualReconstruction(config);
        var decoder = new SimulatedTextDecoder();

        _bucketed = new LevelSyncScheduler(
            config, generator, reconstruction, decoder,
            statePool: new BufferPool<float>());

        _exact = new LevelSyncScheduler(
            config, generator, reconstruction, decoder,
            statePool: new BufferPool<float>(),
            buckets: new LengthBuckets(new[] { RequestedLength }));

        _request = new GenerationRequest
        {
            TargetLength = RequestedLength,
            Options = new GenerationOptions { Seed = 3 },
        };
    }

    [Benchmark]
    public async Task<IReadOnlyList<GenerationResult>> BucketedAsync() =>
        await _bucketed.RunAsync(new[] { _request }).ConfigureAwait(false);

    [Benchmark]
    public async Task<IReadOnlyList<GenerationResult>> ExactLadderAsync() =>
        await _exact.RunAsync(new[] { _request }).ConfigureAwait(false);
}