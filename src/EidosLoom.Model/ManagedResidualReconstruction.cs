using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;

namespace EidosLoom.Model;

/// <summary>
/// IResidualReconstruction backed by the transcribed VQ path (chunk E):
/// z^(k) = z^(k-1) + R_k(e_k(r_k)) (paper eq. 8), where R_k upsamples the
/// level's soft codebook expectation — or its hard rows when the generator
/// did not provide soft decisions — to the full context and Phi-blends it
/// (reference MultiscaleResidualVQ._up_to_full + _apply_quant_resi).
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
        if (residual.Length != previous.Values.Length)
        {
            throw new InvalidOperationException(
                $"reconstruction: residual length {residual.Length} != state length {previous.Values.Length} at level {context.Level}.");
        }

        float[] values = (float[])previous.Values.Clone();
        for (int i = 0; i < values.Length; i++)
        {
            values[i] += residual[i];
        }

        return ReconstructionState.Create(context.Level, previous.SequenceLength, previous.Dim, values);
    }
}