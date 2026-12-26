using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;

namespace EidosLoom.Model;

/// <summary>
/// IResidualReconstruction backed by the transcribed VQ path (chunk E):
/// z^(k) = z^(k-1) + R_k(e_k(r_k)) (paper eq. 8), where R_k upsamples the
/// level's soft codebook expectation — or its hard rows when the generator
/// did not provide soft decisions — to the full context and Phi-blends it
/// (reference MultiscaleResidualVQ._up_to_full + _apply_quant_resi).
/// The state is the model's fixed [ContextLength x EmbedDimLatent] latent; an
/// oversized input buffer (the scheduler's bucket-shaped state) is read from
/// its first ContextLength x EmbedDimLatent values and normalized back to the
/// canonical shape.
/// Thread-safe: one shared instance; per-call buffers only.
/// </summary>
public sealed class ManagedResidualReconstruction : IResidualReconstruction
{
    private readonly NextConceptTransformer _model;

    public ManagedResidualReconstruction(NextConceptTransformer model) =>
        _model = model ?? throw new ArgumentNullException(nameof(model));

    public ReconstructionState Update(GenerationContext context, LevelCodes codes)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(codes.Codes);

        ReconstructionState previous = context.State;
        int levelIndex = context.Level - 1;

        // Soft decisions (the reference config) when the generator supplied
        // them; hard codebook lookup otherwise.
        float[] expectation = codes.SoftExpectations is { Length: > 0 } soft
            ? soft.ToArray()
            : _model.HardExpectations(levelIndex, codes.Codes.ToArray());

        float[] residual = _model.PrepareResidual(expectation, levelIndex);

        // This backend's state is the model's fixed [ContextLength x
        // EmbedDimLatent] latent. The scheduler may hand over a larger
        // bucket-shaped buffer (its state geometry is bucket x dim): the
        // latent is then the buffer's first ContextLength x EmbedDimLatent
        // values, and the result always carries the canonical model shape.
        int latentLength = _model.ContextLength * _model.EmbedDimLatent;
        if (previous.Values.Length < latentLength)
        {
            throw new InvalidOperationException(
                $"reconstruction: state length {previous.Values.Length} < latent length {latentLength} at level {context.Level}.");
        }

        float[] values = new float[latentLength];
        for (int i = 0; i < latentLength; i++)
        {
            values[i] = previous.Values[i] + residual[i];
        }

        return ReconstructionState.Create(context.Level, _model.ContextLength, _model.EmbedDimLatent, values);
    }

    /// <summary>
    /// Pooled variant (chunk I): when the target buffer matches the state shape
    /// exactly, z^(k) is written into it and borrowed (zero extra allocation —
    /// the pooled fast path). This backend's state is the model's fixed
    /// [ContextLength x EmbedDimLatent] latent, smaller than the scheduler's
    /// bucket-shaped targets: in that case the isolated canonical-shaped state
    /// is returned and the target is left untouched (the caller pools the
    /// buffer back and never reads it again).
    /// </summary>
    public ReconstructionState UpdatePooled(GenerationContext context, LevelCodes codes, float[] target)
    {
        ArgumentNullException.ThrowIfNull(target);

        ReconstructionState updated = Update(context, codes);
        if (target.Length < updated.Values.Length)
        {
            throw new ArgumentException(
                $"target buffer ({target.Length}) is smaller than the state ({updated.Values.Length}).",
                nameof(target));
        }

        if (target.Length == updated.Values.Length)
        {
            updated.Values.CopyTo(target, 0);
            return ReconstructionState.CreateBorrowed(updated.Level, updated.SequenceLength, updated.Dim, target);
        }

        return updated;
    }
}