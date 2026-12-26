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
/// </summary>
public sealed class ManagedConceptGenerator : IConceptGenerator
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
}