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

    /// <summary>
    /// Pooled variant (Phase 2): writes z^(k) into a caller-provided target buffer
    /// (typically rented from a BufferPool) and returns a state borrowing it.
    /// Ownership: the caller keeps <paramref name="target"/> alive and unmodified
    /// for the lifetime of the returned state, and may return it to the pool once
    /// the state is discarded. Default implementation falls back to
    /// <see cref="Update"/> and copies the result; backends with in-place kernels
    /// should override.
    /// </summary>
    ReconstructionState UpdatePooled(GenerationContext context, LevelCodes codes, float[] target)
    {
        ArgumentNullException.ThrowIfNull(target);
        var updated = Update(context, codes);
        if (target.Length != updated.Values.Length)
            throw new ArgumentException(
                $"Target length ({target.Length}) must match state size ({updated.Values.Length}).",
                nameof(target));
        updated.Values.CopyTo(target, 0);
        return ReconstructionState.CreateBorrowed(updated.Level, updated.SequenceLength, updated.Dim, target);
    }
}