namespace EidosLoom.Engine.Model;

/// <summary>
/// Generation request. TargetLength = L; requirement: L >= l_K (the finest level).
/// L greater than l_K = padding/length bucketing (Phase 2 of the plan).
/// PromptTokenIds — optional prompt conditioning (prefix-LM attention).
/// </summary>
public sealed record GenerationRequest
{
    /// <summary>Target text length L (number of tokens).</summary>
    public int TargetLength { get; init; }

    /// <summary>Prompt tokens (optional).</summary>
    public IReadOnlyList<int>? PromptTokenIds { get; init; }

    /// <summary>Sampling / streaming options.</summary>
    public GenerationOptions Options { get; init; } = new();
}