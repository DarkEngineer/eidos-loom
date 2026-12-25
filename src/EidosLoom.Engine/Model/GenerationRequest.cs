namespace EidosLoom.Engine.Model;

/// <summary>
/// Żądanie generowania. TargetLength = L; wymaganie: L >= l_K (najdrobniejszy poziom).
/// L greater than l_K = padding/bucketowanie długości (Faza 2 planu).
/// PromptTokenIds — opcjonalne warunkowanie promptem (prefix-LM attention).
/// </summary>
public sealed record GenerationRequest
{
    /// <summary>Docelowa długość tekstu L (liczba tokenów).</summary>
    public int TargetLength { get; init; }

    /// <summary>Tokeny promptu (opcjonalne).</summary>
    public IReadOnlyList<int>? PromptTokenIds { get; init; }

    /// <summary>Opcje próbkowania / strumieniowania.</summary>
    public GenerationOptions Options { get; init; } = new();
}