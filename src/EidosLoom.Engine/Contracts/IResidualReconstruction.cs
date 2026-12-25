using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Contracts;

/// <summary>
/// Residual reconstruction (Phase 0 contract): lookup in codebook V_k,
/// application of operator R_k (mapping e_k(r_k) ∈ R^(l_k×d) to a length-L contribution)
/// and update z^(k) = z^(k-1) + R_k(e_k(r_k)) (arXiv:2610.14162, equation 8).
/// Synchronous by design — lookup + R_k are lightweight memory operations;
/// the contract can be extended with an async variant if a backend requires it.
/// </summary>
public interface IResidualReconstruction
{
    /// <summary>
    /// Returns a NEW state z^(context.Level) from z^(Level-1) and the level's codes.
    /// Immutable object — thread-safe for level-synchronous batching (Phase 2).
    /// </summary>
    ReconstructionState Update(GenerationContext context, LevelCodes codes);
}