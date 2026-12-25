namespace EidosLoom.Engine.Model;

/// <summary>Wynik dekodera: identyfikatory L tokenów + tekst.</summary>
public sealed record DecodedText(IReadOnlyList<int> TokenIds, string Text);

/// <summary>
/// Migawka pośredniego poziomu (LevelDraft — Faza 1 planu): kody r_k,
/// podgląd zgrubnego tekstu (gdy EmitPreviews) oraz czas od startu żądania.
/// Umożliwia UI podgląd wersji tekstu przed domknięciem poziomu K.
/// </summary>
public sealed record LevelDraft(
    int Level,
    int Length,
    IReadOnlyList<int> Codes,
    string? Preview,
    TimeSpan Elapsed);

/// <summary>
/// Statystyki generowania (metryki Fazy 3 planu w formie prototypowej):
/// NFE = GeneratorCalls (jeden forward pass na poziom),
/// TTFC = TimeToFirstLevel, rozbicie czasu na komponenty ścieżki.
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

/// <summary>Wynik generowania bezstrumieniowego (GenerateAsync).</summary>
public sealed record GenerationResult(DecodedText Text, GenerationStats Stats, IReadOnlyList<LevelDraft> Drafts);

/// <summary>Base type zdarzeń strumieniowych.</summary>
public abstract record GenerationEvent;

/// <summary>Zdarzenie: poziom k ukończony (migawka + opcjonalny podgląd tekstu).</summary>
public sealed record LevelDraftEvent(LevelDraft Draft) : GenerationEvent;

/// <summary>Zdarzenie: generowanie zakończone — finalny tekst + statystyki.</summary>
public sealed record GenerationCompletedEvent(DecodedText Text, GenerationStats Stats) : GenerationEvent;