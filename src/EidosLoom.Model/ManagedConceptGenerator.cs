using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;

namespace EidosLoom.Model;

/// <summary>
/// IConceptGenerator backed by the transcribed NCM transformer (chunk E): one
/// stateless per-level decode per call — level 1 from the learned query token,
/// level k >= 2 from the cumulative latent carried in context.State (the
/// engine's z^(k-1) is exactly the model's z_hat trajectory entry). Returns
/// the greedy codes plus the soft codebook expectation the reconstruction
/// contract consumes (soft decisions, as the reference config enables).
/// The prefix embedding is recomputed per call from context.PromptTokenIds
/// (~12 MFLOP) so the adapter stays stateless and shareable.
/// Thread-safe: one shared instance for many parallel sessions.
/// Also implements <see cref="ILevelBatchedGenerator"/> (chunk I): one shared
/// forward pass for a whole (level, state-shape) chunk — bitwise identical to
/// per-context calls because every decode op is row-wise.
/// </summary>
public sealed class ManagedConceptGenerator : ILevelBatchedGenerator
{
    private readonly NextConceptTransformer _model;

    public ManagedConceptGenerator(NextConceptTransformer model) =>
        _model = model ?? throw new ArgumentNullException(nameof(model));

    public Task<LevelCodes> PredictLevelAsync(GenerationContext context, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(context);

        if (context.PromptTokenIds is null)
        {
            throw new ArgumentException(
                "the NCM backend requires prefix conditioning (PromptTokenIds).", nameof(context));
        }

        float[] prefixEmb = _model.EmbedPrefix(context.PromptTokenIds.ToArray());
        int levelIndex = context.Level - 1;
        ReadOnlySpan<float> latent = levelIndex == 0 ? ReadOnlySpan<float>.Empty : context.State.Values;
        NcmLevelDecode decode = _model.DecodeLevel(prefixEmb, latent, levelIndex);
        return Task.FromResult(new LevelCodes(context.Level, decode.Codes, decode.SoftEmbedding));
    }

    /// <summary>
    /// Batched level prediction (chunk I): one shared forward pass for a whole
    /// (level, state-shape) chunk — the shape the level-synchronous scheduler
    /// issues. Every context must share the same level and state values length;
    /// the batched decode is bitwise identical to per-context
    /// <see cref="PredictLevelAsync"/> calls (all decode ops are row-wise).
    /// Returns one <see cref="LevelCodes"/> per context, in input order.
    /// </summary>
    public Task<IReadOnlyList<LevelCodes>> PredictLevelBatchAsync(
        IReadOnlyList<GenerationContext> contexts,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(contexts);
        cancellationToken.ThrowIfCancellationRequested();

        if (contexts.Count == 0)
        {
            return Task.FromResult<IReadOnlyList<LevelCodes>>(Array.Empty<LevelCodes>());
        }

        // One tensor shape per batch: same level, same state values length
        // (the scheduler groups by bucket and level before calling).
        int level = contexts[0].Level;
        int stateLength = contexts[0].State.Values.Length;
        foreach (GenerationContext context in contexts)
        {
            ArgumentNullException.ThrowIfNull(context);
            if (context.Level != level || context.State.Values.Length != stateLength)
            {
                throw new ArgumentException(
                    "All contexts in a batch must share the same level and state shape (group by bucket and level).",
                    nameof(contexts));
            }
        }

        int levelIndex = level - 1;
        var prefixes = new int[contexts.Count][];
        for (int i = 0; i < contexts.Count; i++)
        {
            GenerationContext context = contexts[i];
            if (context.PromptTokenIds is null)
            {
                throw new ArgumentException(
                    "the NCM backend requires prefix conditioning (PromptTokenIds).", nameof(contexts));
            }

            prefixes[i] = context.PromptTokenIds.ToArray();
        }

        float[] prefixEmb = _model.EmbedPrefixBatched(prefixes);

        // Level 1 decodes from the learned query token (no latent); level
        // k >= 2 carries the cumulative latent z_hat in each context's state.
        float[] latents = Array.Empty<float>();
        if (levelIndex != 0)
        {
            latents = new float[contexts.Count * stateLength];
            for (int i = 0; i < contexts.Count; i++)
            {
                contexts[i].State.Values.CopyTo(latents, i * stateLength);
            }
        }

        NcmLevelDecodeBatch decode = _model.DecodeLevelBatched(prefixEmb, latents, levelIndex, contexts.Count);

        var results = new LevelCodes[contexts.Count];
        for (int i = 0; i < contexts.Count; i++)
        {
            results[i] = new LevelCodes(level, decode.Codes[i], decode.SoftEmbeddings[i]);
        }

        return Task.FromResult<IReadOnlyList<LevelCodes>>(results);
    }
}