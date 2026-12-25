using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Contracts;

/// <summary>
/// Concept generator (Phase 0 contract): predicts ALL l_k codes of level k
/// IN PARALLEL from the cumulative reconstruction z^(k-1)
/// (arXiv:2610.14162, equations 4–5: codes within a level are sampled independently,
/// one forward pass per level).
/// Production: Transformer exported to ONNX Runtime / native backend.
/// </summary>
public interface IConceptGenerator
{
    /// <summary>
    /// Predicts the r_k codes for level k (1..K) from context.State = z^(k-1).
    /// Returns exactly l_k codes in the range [0, |V_k|).
    /// </summary>
    Task<LevelCodes> PredictLevelAsync(GenerationContext context, CancellationToken cancellationToken);
}