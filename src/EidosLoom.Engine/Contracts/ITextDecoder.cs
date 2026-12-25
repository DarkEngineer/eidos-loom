using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Contracts;

/// <summary>
/// Dekoder tekstu (kontrakt Fazy 0): mapuje rekonstrukcję z na rozkłady tokenów
/// we wszystkich L pozycjach (arXiv:2610.14162 po równaniu 8).
/// Dekoder przyjmuje Dowolną rekonstrukcję z^(k) — pełną lub częściową;
/// model treningowy uczy tego nested dropout (§3.3), więc podglądy poziomów
/// pośrednich (LevelDraft) są pierwszorzędnym scenariuszem, nie obejściem.
/// </summary>
public interface ITextDecoder
{
    /// <summary>Dekoduje stan (z^(K) lub częściowy z^(k)) na tokeny + tekst długości L.</summary>
    Task<DecodedText> DecodeAsync(
        ReconstructionState state,
        GenerationOptions options,
        CancellationToken cancellationToken);
}