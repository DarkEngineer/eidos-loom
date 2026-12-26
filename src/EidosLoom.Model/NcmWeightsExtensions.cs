using EidosLoom.Engine.Model;

namespace EidosLoom.Model;

/// <summary>Engine-facing projections of a loaded checkpoint (chunk E).</summary>
public static class NcmWeightsExtensions
{
    /// <summary>
    /// Builds the engine's <see cref="NcmModelConfig"/> from the checkpoint
    /// geometry: level lengths from the lvl_1L run lengths, codebook sizes from
    /// the VQ embeddings, reconstruction dim = latent width.
    /// </summary>
    public static NcmModelConfig ToModelConfig(this NcmWeights weights)
    {
        ArgumentNullException.ThrowIfNull(weights);

        int[] codebookSizes = new int[weights.NumLevels];
        for (int k = 0; k < weights.NumLevels; k++)
        {
            codebookSizes[k] = weights.CodebookSize(k);
        }

        return NcmModelConfig.Create(
            weights.NumLevels, weights.Levels, codebookSizes, weights.EmbedDimLatent);
    }
}