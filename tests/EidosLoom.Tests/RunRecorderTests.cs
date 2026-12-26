using EidosLoom.Engine.Metrics;
using EidosLoom.Engine.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Phase 3: run recording and percentile summaries (p50/p95/p99 for NFE,
/// TTFC, total time and the generator/reconstruction/decoder breakdown).
/// </summary>
public class RunRecorderTests
{
    private static GenerationStats Stats(
        int nfe, double ttfcMs, double totalMs,
        double genMs = 1, double recMs = 1, double decMs = 1) =>
        new(
            GeneratorCalls: nfe,
            ReconstructionCalls: nfe,
            DecoderCalls: 1,
            TimeToFirstLevel: TimeSpan.FromMilliseconds(ttfcMs),
            Total: TimeSpan.FromMilliseconds(totalMs),
            GeneratorMs: genMs,
            ReconstructionMs: recMs,
            DecoderMs: decMs);

    [Fact]
    public void Percentiles_SingleValue_AllStatsEqual()
    {
        var p = RunRecorder.Percentiles(new[] { 7.0 });

        Assert.Equal(7, p.Min);
        Assert.Equal(7, p.P50);
        Assert.Equal(7, p.P95);
        Assert.Equal(7, p.P99);
        Assert.Equal(7, p.Max);
        Assert.Equal(7, p.Mean);
    }

    [Fact]
    public void Percentiles_KnownDataset_LinearInterpolation()
    {
        var values = Enumerable.Range(1, 100).Select(i => (double)i).ToArray();

        var p = RunRecorder.Percentiles(values);

        Assert.Equal(1, p.Min);
        Assert.Equal(100, p.Max);
        Assert.Equal(50.5, p.Mean);
        // Linear interpolation between closest ranks (numpy-style)
        Assert.Equal(50.5, p.P50, 6);   // 0.50 × 99 = 49.5 → between 50 and 51
        Assert.Equal(95.05, p.P95, 6);  // 0.95 × 99 = 94.05 → 95 + 0.05
        Assert.Equal(99.01, p.P99, 6);  // 0.99 × 99 = 98.01 → 99 + 0.01
    }

    [Fact]
    public void Percentiles_Empty_Throws()
    {
        Assert.Throws<ArgumentException>(() => RunRecorder.Percentiles([]));
    }

    [Fact]
    public void Record_Snapshot_ComputesPercentilesAcrossRuns()
    {
        var recorder = new RunRecorder();
        for (int i = 1; i <= 100; i++)
            recorder.Record(Stats(nfe: 4, ttfcMs: i, totalMs: i * 2));

        var snapshot = recorder.Snapshot();

        Assert.Equal(100, snapshot.Runs);
        Assert.Equal(4, snapshot.Nfe.P50);
        Assert.Equal(50.5, snapshot.TimeToFirstLevelMs.P50, 6);
        Assert.Equal(101, snapshot.TotalMs.P50, 6);
        Assert.Equal(198.02, snapshot.TotalMs.P99, 6);
        Assert.Equal(1, snapshot.GeneratorMs.P50);
        Assert.Equal(1, snapshot.ReconstructionMs.P50);
        Assert.Equal(1, snapshot.DecoderMs.P50);
    }

    [Fact]
    public void Snapshot_WhenNoRuns_Throws()
    {
        var recorder = new RunRecorder();

        Assert.Throws<InvalidOperationException>(() => recorder.Snapshot());
    }

    [Fact]
    public void ConcurrentRecord_StaysConsistent()
    {
        var recorder = new RunRecorder();

        Parallel.For(0, 8, _ =>
        {
            for (int i = 0; i < 1000; i++)
                recorder.Record(Stats(4, 1, 2));
        });

        Assert.Equal(8000, recorder.Count);
        Assert.Equal(8000, recorder.Snapshot().Runs);
    }
}