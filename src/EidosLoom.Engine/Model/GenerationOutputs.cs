namespace EidosLoom.Engine.Model;

/// <summary>Decoder output: IDs of L tokens + text.</summary>
public sealed record DecodedText(IReadOnlyList<int> TokenIds, string Text);

/// <summary>
/// Intermediate level snapshot (LevelDraft — Phase 1 of the plan): codes r_k,
/// coarse text preview (when EmitPreviews) and elapsed time since the request started.
/// Enables a UI preview of the text before level K is completed.
/// </summary>
public sealed record LevelDraft(
    int Level,
    int Length,
    IReadOnlyList<int> Codes,
    string? Preview,
    TimeSpan Elapsed);

/// <summary>
/// Generation statistics (Phase 3 metrics of the plan, in prototype form):
/// NFE = GeneratorCalls (one forward pass per level),
/// TTFC = TimeToFirstLevel, time breakdown across path components.
/// </summary>
public sealed record GenerationStats(
    int GeneratorCalls,
    int ReconstructionCalls,
    int DecoderCalls,
    TimeSpan TimeToFirstLevel,
    TimeSpan Total,
    double GeneratorMs,
    double ReconstructionMs,
    double DecoderMs);

/// <summary>Non-streaming generation result (GenerateAsync).</summary>
public sealed record GenerationResult(DecodedText Text, GenerationStats Stats, IReadOnlyList<LevelDraft> Drafts);

/// <summary>Base type for streaming events.</summary>
public abstract record GenerationEvent;

/// <summary>Event: level k completed (snapshot + optional text preview).</summary>
public sealed record LevelDraftEvent(LevelDraft Draft) : GenerationEvent;

/// <summary>Event: generation finished — final text + statistics.</summary>
public sealed record GenerationCompletedEvent(DecodedText Text, GenerationStats Stats) : GenerationEvent;