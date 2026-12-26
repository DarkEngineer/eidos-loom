using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Metrics;

/// <summary>
/// Collects per-run <see cref="GenerationStats"/> and computes percentile
/// summaries (Phase 3: p50/p95/p99 for NFE, TTFC, total time and the
/// generator/reconstruction/decoder breakdown).
/// Thread-safe: Record and Snapshot may be called concurrently.
/// </summary>
public sealed class RunRecorder
{
    private readonly List<GenerationStats> _samples = [];
    private readonly object _gate = new();

    public int Count { get { lock (_gate) return _samples.Count; } }

    public void Record(GenerationStats stats)
    {
        ArgumentNullException.ThrowIfNull(stats);
        lock (_gate) _samples.Add(stats);
    }

    public RunSnapshot Snapshot()
    {
        GenerationStats[] samples;
        lock (_gate)
        {
            if (_samples.Count == 0)
                throw new InvalidOperationException("No runs recorded.");
            samples = [.. _samples];
        }

        return new RunSnapshot(
            Runs: samples.Length,
            Nfe: Percentiles(samples.Select(s => (double)s.GeneratorCalls).ToArray()),
            TimeToFirstLevelMs: Percentiles(samples.Select(s => s.TimeToFirstLevel.TotalMilliseconds).ToArray()),
            TotalMs: Percentiles(samples.Select(s => s.Total.TotalMilliseconds).ToArray()),
            GeneratorMs: Percentiles(samples.Select(s => s.GeneratorMs).ToArray()),
            ReconstructionMs: Percentiles(samples.Select(s => s.ReconstructionMs).ToArray()),
            DecoderMs: Percentiles(samples.Select(s => s.DecoderMs).ToArray()));
    }

    /// <summary>
    /// Min/P50/P95/P99/Max/Mean over a sample. Percentiles use linear
    /// interpolation between closest ranks (numpy-style): position = p × (n − 1).
    /// </summary>
    public static PercentileSummary Percentiles(double[] values)
    {
        ArgumentNullException.ThrowIfNull(values);
        if (values.Length == 0)
            throw new ArgumentException("At least one value is required.", nameof(values));

        var sorted = (double[])values.Clone();
        Array.Sort(sorted);

        double Percentile(double p)
        {
            if (sorted.Length == 1)
                return sorted[0];
            double position = p * (sorted.Length - 1);
            int low = (int)Math.Floor(position);
            int high = (int)Math.Ceiling(position);
            return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
        }

        return new PercentileSummary(
            Min: sorted[0],
            P50: Percentile(0.50),
            P95: Percentile(0.95),
            P99: Percentile(0.99),
            Max: sorted[^1],
            Mean: sorted.Average());
    }
}