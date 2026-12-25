using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Contracts;

/// <summary>
/// Batched concept generator (Phase 2: level-synchronous batching).
/// Predicts codes for a batch of requests in a single backend call, so one
/// forward pass shares one tensor shape. All contexts in a batch MUST share
/// the same level and state shape (sequence length) — schedulers group
/// requests by length bucket and level before calling.
/// Returns one <see cref="LevelCodes"/> per context, in order.
/// </summary>
public interface ILevelBatchedGenerator : IConceptGenerator
{
    Task<IReadOnlyList<LevelCodes>> PredictLevelBatchAsync(
        IReadOnlyList<GenerationContext> contexts,
        CancellationToken cancellationToken);
}