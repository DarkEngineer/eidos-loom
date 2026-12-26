namespace EidosLoom.Engine.Metrics;

/// <summary>Min/P50/P95/P99/Max/Mean for one metric across recorded runs.</summary>
public sealed record PercentileSummary(double Min, double P50, double P95, double P99, double Max, double Mean);

/// <summary>
/// Percentile snapshot over all recorded runs (Phase 3 metrics: NFE, TTFC,
/// level-K completion time and the generator/reconstruction/decoder breakdown).
/// </summary>
public sealed record RunSnapshot(
    int Runs,
    PercentileSummary Nfe,
    PercentileSummary TimeToFirstLevelMs,
    PercentileSummary TotalMs,
    PercentileSummary GeneratorMs,
    PercentileSummary ReconstructionMs,
    PercentileSummary DecoderMs);