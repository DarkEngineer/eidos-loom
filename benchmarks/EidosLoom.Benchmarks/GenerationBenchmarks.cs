using BenchmarkDotNet.Attributes;
using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Core;
using EidosLoom.Engine.Model;

namespace EidosLoom.Benchmarks;

/// <summary>
/// Single-session generation across the length matrix (Phase 3):
/// L ∈ {64, 128, 256, 512}, K=4 levels (ℓ = L/16, L/8, L/4, L), d=32.
/// Simulated backend — measures orchestration overhead, not model FLOPs;
/// swap in the ONNX backend to measure real inference.
/// </summary>
[MemoryDiagnoser]
public class GenerationBenchmarks
{
    [Params(64, 128, 256, 512)]
    public int Length { get; set; }

    private LevelwiseGenerator _engine = null!;
    private GenerationRequest _request = null!;

    [GlobalSetup]
    public void Setup()
    {
        var config = NcmModelConfig.Create(
            levelCount: 4,
            levelLengths: new[] { Length / 16, Length / 8, Length / 4, Length },
            codebookSizes: new[] { 256, 1024, 4096, 16384 },
            reconstructionDim: 32);

        _engine = new LevelwiseGenerator(
            config,
            new SimulatedConceptGenerator(config),
            new SimulatedResidualReconstruction(config),
            new SimulatedTextDecoder());

        _request = new GenerationRequest
        {
            TargetLength = Length,
            Options = new GenerationOptions { Seed = 42 },
        };
    }

    [Benchmark]
    public async Task<GenerationResult> GenerateSingleSessionAsync() =>
        await _engine.GenerateAsync(_request).ConfigureAwait(false);
}