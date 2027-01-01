namespace EidosLoom.Host;

/// <summary>
/// Configuration for <see cref="EidosEngine.Create"/>. Immutable after
/// construction; one instance may be shared across sessions.
/// </summary>
public sealed class EidosEngineOptions
{
    /// <summary>Which backend to run on; <see cref="BackendKind.Auto"/> probes and falls back (the default).</summary>
    public BackendKind Backend { get; init; } = BackendKind.Auto;

    /// <summary>Root directory the model registry scans for checkpoints, or null for no registry.</summary>
    public string? ModelsDirectory { get; init; }

    /// <summary>GPU device index to bind when a GPU backend resolves; null defaults to 0.</summary>
    public int? DeviceIndex { get; init; } = 0;

    /// <summary>Maximum number of concurrent runs the host serves.</summary>
    public int MaxConcurrentRuns { get; init; } = 4;
}