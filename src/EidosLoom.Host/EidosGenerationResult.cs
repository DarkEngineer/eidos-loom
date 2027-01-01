namespace EidosLoom.Host;

/// <summary>
/// The unified outcome of one <see cref="EidosEngine.RunAsync"/> generation,
/// whatever backend produced it. Both backends populate ModelId, Backend,
/// Text and Codes. The managed path additionally fills Total and StatsText
/// from the engine's GenerationStats; the GPU path measures Total as wall
/// time and leaves StatsText null, because the monolithic decode adapter
/// exposes no phase breakdown (task B3 adds real GPU streaming).
/// </summary>
public sealed record EidosGenerationResult
{
    /// <summary>The Id of the registered model that ran.</summary>
    public required string ModelId { get; init; }

    /// <summary>The backend the run actually used — the engine's resolved backend.</summary>
    public required BackendKind Backend { get; init; }

    /// <summary>The decoded final text (the sudoku grid for the NCM checkpoint).</summary>
    public required string Text { get; init; }

    /// <summary>Greedy codes in level order (the sum of the model's level lengths).</summary>
    public required IReadOnlyList<int> Codes { get; init; }

    /// <summary>Wall time of the run; null when the backend cannot measure it.</summary>
    public TimeSpan? Total { get; init; }

    /// <summary>Human-readable phase breakdown; null on the GPU path (no phases exposed).</summary>
    public string? StatsText { get; init; }
}