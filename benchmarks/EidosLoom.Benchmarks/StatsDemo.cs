using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Core;
using EidosLoom.Engine.Metrics;
using EidosLoom.Engine.Model;

namespace EidosLoom.Benchmarks;

/// <summary>
/// Phase 3 metrics demo: runs single-session generation <c>runs</c> times
/// (L=256, K=4, d=32, simulated backend), records every run in a
/// <see cref="RunRecorder"/> and prints p50/p95/p99 for NFE, TTFC, total
/// time and the generator/reconstruction/decoder breakdown. Each run is also
/// recorded through <see cref="EngineMeter"/> (System.Diagnostics.Metrics).
/// </summary>
public static class StatsDemo
{
    public static void Run(int runs = 100)
    {
        const int Length = 256;
        var config = NcmModelConfig.Create(
            levelCount: 4,
            levelLengths: new[] { 16, 64, 128, Length },
            codebookSizes: new[] { 256, 1024, 4096, 16384 },
            reconstructionDim: 32);

        var engine = new LevelwiseGenerator(
            config,
            new SimulatedConceptGenerator(config),
            new SimulatedResidualReconstruction(config),
            new SimulatedTextDecoder());

        var recorder = new RunRecorder();
        using var meter = new EngineMeter();

        for (var i = 0; i < runs; i++)
        {
            var request = new GenerationRequest
            {
                TargetLength = Length,
                Options = new GenerationOptions { Seed = i + 1 },
            };
            var result = engine.GenerateAsync(request).GetAwaiter().GetResult();
            recorder.Record(result.Stats);
            meter.Record(result.Stats, source: "stats-demo");
        }

        var snapshot = recorder.Snapshot();
        Console.WriteLine($"Runs: {snapshot.Runs}  (L={Length}, K=4, d=32, simulated backend, seed = run index)");
        Print("NFE", snapshot.Nfe);
        Print("TTFC (ms)", snapshot.TimeToFirstLevelMs);
        Print("Total (ms)", snapshot.TotalMs);
        Print("Generator (ms)", snapshot.GeneratorMs);
        Print("Reconstruction (ms)", snapshot.ReconstructionMs);
        Print("Decoder (ms)", snapshot.DecoderMs);
    }

    private static void Print(string label, PercentileSummary p) =>
        Console.WriteLine(
            $"{label,-22} min={p.Min,9:F3}  p50={p.P50,9:F3}  p95={p.P95,9:F3}  p99={p.P99,9:F3}  max={p.Max,9:F3}  mean={p.Mean,9:F3}");
}