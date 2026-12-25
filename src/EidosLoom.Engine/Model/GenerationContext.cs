namespace EidosLoom.Engine.Model;

/// <summary>
/// Pełny kontekst pojedynczego wywołania generatora: konfiguracja, stan z^(k-1),
/// numer poziomu k, opcje próbkowania oraz tokeny promptu
/// (w backendzie produkcyjnym — wzorzec prefix-LM attention, paper §3.4).
/// </summary>
public sealed record GenerationContext(
    NcmModelConfig Config,
    ReconstructionState State,
    int Level,
    GenerationOptions Options,
    IReadOnlyList<int>? PromptTokenIds);