namespace EidosLoom.Engine.Model;

/// <summary>
/// Static NCM hierarchy parameters (arXiv:2610.14162 §3.3):
/// K levels, lengths l_1 &lt; l_2 &lt; ... &lt; l_K, codebook sizes |V_k|
/// and latent dimension d.
///
/// Reference values from the public weights (hazyresearch/ncm-checkpoints, TinyStories):
/// K=12, l=[1,8,16,24,32,40,52,64,76,92,108,128], |V_k|=4096, d=384, L=128.
/// </summary>
public sealed class NcmModelConfig
{
    /// <summary>Number of hierarchy levels K.</summary>
    public int LevelCount { get; }

    /// <summary>Level lengths l_k (number of r_k codes at level k), strictly increasing.</summary>
    public IReadOnlyList<int> LevelLengths { get; }

    /// <summary>Codebook sizes |V_k| for each level.</summary>
    public IReadOnlyList<int> CodebookSizes { get; }

    /// <summary>Reconstruction latent dim d (z^(k) has shape L×d).</summary>
    public int ReconstructionDim { get; }

    private NcmModelConfig(int levelCount, int[] levelLengths, int[] codebookSizes, int reconstructionDim)
    {
        LevelCount = levelCount;
        // Array.AsReadOnly: read-only collections — the config can be shared
        // across many parallel sessions with no risk of mutation.
        LevelLengths = Array.AsReadOnly(levelLengths);
        CodebookSizes = Array.AsReadOnly(codebookSizes);
        ReconstructionDim = reconstructionDim;
    }

    public static NcmModelConfig Create(
        int levelCount,
        IReadOnlyList<int> levelLengths,
        IReadOnlyList<int> codebookSizes,
        int reconstructionDim)
    {
        ArgumentNullException.ThrowIfNull(levelLengths);
        ArgumentNullException.ThrowIfNull(codebookSizes);

        if (levelCount <= 0)
            throw new ArgumentException("Level count must be positive.", nameof(levelCount));

        if (levelLengths.Count != levelCount)
            throw new ArgumentException($"LevelLengths must contain exactly {levelCount} entries.", nameof(levelLengths));

        if (codebookSizes.Count != levelCount)
            throw new ArgumentException($"CodebookSizes must contain exactly {levelCount} entries.", nameof(codebookSizes));

        for (int k = 0; k < levelCount; k++)
        {
            if (levelLengths[k] <= 0)
                throw new ArgumentException($"Level length l_{k + 1} must be positive.", nameof(levelLengths));

            if (k > 0 && levelLengths[k] <= levelLengths[k - 1])
                throw new ArgumentException(
                    "Level lengths must be strictly increasing (l_1 < l_2 < ... < l_K).",
                    nameof(levelLengths));

            if (codebookSizes[k] <= 0)
                throw new ArgumentException($"Codebook size |V_{k + 1}| must be positive.", nameof(codebookSizes));
        }

        if (reconstructionDim <= 0)
            throw new ArgumentException("Reconstruction dim must be positive.", nameof(reconstructionDim));

        return new NcmModelConfig(levelCount, levelLengths.ToArray(), codebookSizes.ToArray(), reconstructionDim);
    }
}