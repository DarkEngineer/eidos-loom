using BenchmarkDotNet.Attributes;
using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Model;

namespace EidosLoom.Benchmarks;

/// <summary>
/// Reconstruction paths (Phases 2–3): Update (immutable — allocates two
/// L×d buffers per call) vs UpdatePooled (in-place write into a rented
/// buffer — zero allocations). L=256, d=32, level 1 (ℓ₁=64 codes).
/// </summary>
[MemoryDiagnoser]
public class ReconstructionBenchmarks
{
    private const int Length = 256;
    private const int Dim = 32;

    private SimulatedResidualReconstruction _reconstruction = null!;
    private GenerationContext _context = null!;
    private LevelCodes _codes;
    private float[] _buffer = null!;

    [GlobalSetup]
    public void Setup()
    {
        var config = NcmModelConfig.Create(
            levelCount: 3,
            levelLengths: new[] { 64, 128, Length },
            codebookSizes: new[] { 256, 1024, 4096 },
            reconstructionDim: Dim);

        _reconstruction = new SimulatedResidualReconstruction(config);
        var state = ReconstructionState.Zeros(Length, Dim);
        _context = new GenerationContext(config, state, 1, new GenerationOptions { Seed = 1 }, null);
        _codes = new LevelCodes(1, Enumerable.Range(0, 64).Select(i => i % 256).ToList());
        _buffer = new float[Length * Dim];
    }

    [Benchmark(Baseline = true)]
    public ReconstructionState Update() =>
        _reconstruction.Update(_context, _codes);

    [Benchmark]
    public ReconstructionState UpdatePooled() =>
        _reconstruction.UpdatePooled(_context, _codes, _buffer);
}