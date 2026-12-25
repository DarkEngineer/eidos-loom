using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Backends.Simulated;

/// <summary>
/// Reference simulated concept generator (Phase 0 of the plan — no model weights):
/// deterministic pseudo-random codes per level, derived from the base seed,
/// the user seed, the level number and a checksum of state z^(k-1).
/// Stands in for the production Transformer (ONNX Runtime / native backend);
/// the <see cref="IConceptGenerator"/> contract is identical for both variants.
/// Phase 2: implements <see cref="ILevelBatchedGenerator"/> — one batched call
/// per (level, shape) group, codes identical to individual calls.
/// </summary>
public sealed class SimulatedConceptGenerator : ILevelBatchedGenerator
{
    private readonly NcmModelConfig _config;
    private readonly int _baseSeed;

    public SimulatedConceptGenerator(NcmModelConfig config, int baseSeed = 0)
    {
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _baseSeed = baseSeed;
    }

    public Task<LevelCodes> PredictLevelAsync(GenerationContext context, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Task.FromResult(PredictLevelCore(context));
    }

    public Task<IReadOnlyList<LevelCodes>> PredictLevelBatchAsync(
        IReadOnlyList<GenerationContext> contexts,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(contexts);
        cancellationToken.ThrowIfCancellationRequested();

        if (contexts.Count == 0)
            return Task.FromResult<IReadOnlyList<LevelCodes>>(Array.Empty<LevelCodes>());

        // Batched calls must share one tensor shape: same level, same state length
        int level = contexts[0].Level;
        int length = contexts[0].State.SequenceLength;
        foreach (var context in contexts)
        {
            if (context.Level != level || context.State.SequenceLength != length)
                throw new ArgumentException(
                    "All contexts in a batch must share the same level and state shape (group by bucket and level).",
                    nameof(contexts));
        }

        var results = new LevelCodes[contexts.Count];
        for (int i = 0; i < contexts.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            results[i] = PredictLevelCore(contexts[i]);
        }

        return Task.FromResult<IReadOnlyList<LevelCodes>>(results);
    }

    private LevelCodes PredictLevelCore(GenerationContext context)
    {
        ArgumentNullException.ThrowIfNull(context);

        int level = context.Level;
        if (level < 1 || level > _config.LevelCount)
            throw new ArgumentOutOfRangeException(nameof(context), $"Level {level} outside 1..{_config.LevelCount}.");

        int length = _config.LevelLengths[level - 1];
        int codebookSize = _config.CodebookSizes[level - 1];

        var rng = new Random(SeedFor(context, level));
        var codes = new int[length];
        for (int i = 0; i < length; i++)
            codes[i] = rng.Next(codebookSize);

        return new LevelCodes(level, codes);
    }

    private int SeedFor(GenerationContext context, int level)
    {
        // Mix: base seed + options seed + state checksum (codes depend on z^(k-1)) + level
        unchecked
        {
            int h = 17;
            h = h * 31 + _baseSeed;
            foreach (float v in context.State.Values)
                h = h * 31 + (int)BitConverter.SingleToUInt32Bits(v);
            h = h * 31 + level;
            h = h * 31 + (context.Options?.Seed ?? 0);
            return h;
        }
    }
}