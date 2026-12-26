using System.Diagnostics;
using System.Diagnostics.Metrics;
using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Metrics;

/// <summary>
/// System.Diagnostics.Metrics instrumentation (Phase 3): histograms for TTFC,
/// total time and the generator/reconstruction/decoder breakdown, plus counters
/// for NFE and completed runs.
/// Meter name: "EidosLoom.Engine". Recording is cheap — attach a MeterListener
/// (tests) or an OTLP/Prometheus exporter (production).
/// Thread-safe: instruments support concurrent Record calls.
/// </summary>
public sealed class EngineMeter : IDisposable
{
    public const string MeterName = "EidosLoom.Engine";

    private readonly Meter _meter = new(MeterName, "1.0.0");
    private readonly Histogram<double> _timeToFirstLevelMs;
    private readonly Histogram<double> _totalMs;
    private readonly Histogram<double> _generatorMs;
    private readonly Histogram<double> _reconstructionMs;
    private readonly Histogram<double> _decoderMs;
    private readonly Histogram<long> _nfe;
    private readonly Counter<long> _runs;

    public EngineMeter()
    {
        _timeToFirstLevelMs = _meter.CreateHistogram<double>("eidosloom.ttfc.ms", "ms", "Time to first level (TTFC)");
        _totalMs = _meter.CreateHistogram<double>("eidosloom.total.ms", "ms", "Total generation time (level-K completion)");
        _generatorMs = _meter.CreateHistogram<double>("eidosloom.generator.ms", "ms", "IConceptGenerator time per run");
        _reconstructionMs = _meter.CreateHistogram<double>("eidosloom.reconstruction.ms", "ms", "IResidualReconstruction time per run");
        _decoderMs = _meter.CreateHistogram<double>("eidosloom.decoder.ms", "ms", "ITextDecoder time per run");
        _nfe = _meter.CreateHistogram<long>("eidosloom.nfe", "1", "Number of function evaluations (generator calls)");
        _runs = _meter.CreateCounter<long>("eidosloom.runs", "1", "Completed generation runs");
    }

    /// <summary>Records one completed run; <paramref name="source"/> becomes an optional tag.</summary>
    public void Record(GenerationStats stats, string? source = null)
    {
        ArgumentNullException.ThrowIfNull(stats);

        TagList tags = default;
        if (source is not null)
            tags.Add("eidosloom.source", source);

        _timeToFirstLevelMs.Record(stats.TimeToFirstLevel.TotalMilliseconds, tags);
        _totalMs.Record(stats.Total.TotalMilliseconds, tags);
        _generatorMs.Record(stats.GeneratorMs, tags);
        _reconstructionMs.Record(stats.ReconstructionMs, tags);
        _decoderMs.Record(stats.DecoderMs, tags);
        _nfe.Record(stats.GeneratorCalls, tags);
        _runs.Add(1, tags);
    }

    public void Dispose() => _meter.Dispose();
}