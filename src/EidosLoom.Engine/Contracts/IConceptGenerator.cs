using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Contracts;

/// <summary>
/// Generator pojęć (kontrakt Fazy 0): przewiduje RÓWNOLEGLE wszystkie l_k kody
/// poziomu k na podstawie skumulowanej rekonstrukcji z^(k-1)
/// (arXiv:2610.14162, równania 4–5: kody wewnątrz poziomu są próbkowane niezależnie,
/// jeden forward pass na poziom).
/// Produkcja: Transformer wyeksportowany do ONNX Runtime / backend natywny.
/// </summary>
public interface IConceptGenerator
{
    /// <summary>
    /// Przewiduje kody r_k dla poziomu k (1..K) na podstawie context.State = z^(k-1).
    /// Zwraca dokładnie l_k kodów w zakresie [0, |V_k|).
    /// </summary>
    Task<LevelCodes> PredictLevelAsync(GenerationContext context, CancellationToken cancellationToken);
}