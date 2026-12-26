using BenchmarkDotNet.Attributes;
using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Core;
using EidosLoom.Engine.Model;

namespace EidosLoom.Benchmarks;

/// <summary>
/// NCM vs structural NTP baseline (Phase 4 production-decision input): same
/// target length, simulated backends, identical per-call cost structure —
/// the ratio isolates the algorithmic difference (K parallel level passes vs
/// L sequential token steps). Re-run with the ONNX backend for real numbers.
/// </summary>
[MemoryDiagnoser]
public class NtpComparisonBenchmarks
{
    [Params(128, 256, 512)]
    public int Length { get; set; }

    private LevelwiseGenerator _ncm = null!;
    private GenerationRequest _request = null!;
    private NtpBaseline _ntp = null!;

    [GlobalSetup]
    public void Setup()
    {
        var config = NcmModelConfig.Create(
            levelCount: 4,
            levelLengths: new[] { Length / 16, Length / 8, Length / 4, Length },
            codebookSizes: new[] { 256, 1024, 4096, 16384 },
            reconstructionDim: 32);

        _ncm = new LevelwiseGenerator(
            config,
            new SimulatedConceptGenerator(config),
            new SimulatedResidualReconstruction(config),
            new SimulatedTextDecoder());

        _request = new GenerationRequest
        {
            TargetLength = Length,
            Options = new GenerationOptions { Seed = 7 },
        };
        _ntp = new NtpBaseline(Length, seed: 7);
    }

    [Benchmark(Baseline = true)]
    public async Task<GenerationResult> NcmGenerateAsync() =>
        await _ncm.GenerateAsync(_request).ConfigureAwait(false);

    [Benchmark]
    public GenerationStats NtpGenerate() => _ntp.Generate();
}