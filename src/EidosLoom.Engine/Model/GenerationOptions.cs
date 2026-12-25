namespace EidosLoom.Engine.Model;

/// <summary>Sampling and streaming options. Defaults match the public weights' configs (temperature 1.0).</summary>
public sealed record GenerationOptions
{
    /// <summary>Sampling temperature (&gt; 0).</summary>
    public double Temperature { get; init; } = 1.0;

    /// <summary>Random seed for deterministic runs (interpretation depends on the backend).</summary>
    public int? Seed { get; init; }

    /// <summary>
    /// When true, the decoder is invoked after every level and produces a coarse
    /// text preview in LevelDraft (enabled by nested dropout — paper §3.3).
    /// Defaults to false — every preview is an extra decoder pass.
    /// </summary>
    public bool EmitPreviews { get; init; }
}