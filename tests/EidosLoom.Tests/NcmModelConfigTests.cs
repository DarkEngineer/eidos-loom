using EidosLoom.Engine.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Faza 0: walidacja parametrów hierarchii NCM (K, l_k, |V_k|, d) zgodnie z
/// arXiv:2610.14162 §3.3: l_1 < l_2 < ... < l_K = L, |V_k| > 0, d > 0.
/// </summary>
public class NcmModelConfigTests
{
    private static NcmModelConfig Valid() => NcmModelConfig.Create(
        levelCount: 3,
        levelLengths: new[] { 4, 16, 64 },
        codebookSizes: new[] { 64, 256, 1024 },
        reconstructionDim: 8);

    [Fact]
    public void Create_WithValidParameters_Succeeds()
    {
        var config = Valid();

        Assert.Equal(3, config.LevelCount);
        Assert.Equal(new[] { 4, 16, 64 }, config.LevelLengths);
        Assert.Equal(new[] { 64, 256, 1024 }, config.CodebookSizes);
        Assert.Equal(8, config.ReconstructionDim);
    }

    [Fact]
    public void Create_WhenLevelLengthsCountMismatch_Throws()
    {
        Assert.Throws<ArgumentException>(() =>
            NcmModelConfig.Create(3, new[] { 4, 16 }, new[] { 64, 256, 1024 }, 8));
    }

    [Fact]
    public void Create_WhenCodebookSizesCountMismatch_Throws()
    {
        Assert.Throws<ArgumentException>(() =>
            NcmModelConfig.Create(3, new[] { 4, 16, 64 }, new[] { 64, 256 }, 8));
    }

    [Fact]
    public void Create_WhenLevelLengthsNotStrictlyIncreasing_Throws()
    {
        // Paper: l_1 < l_2 < ... < l_K (scisle rosnace)
        Assert.Throws<ArgumentException>(() =>
            NcmModelConfig.Create(3, new[] { 16, 4, 64 }, new[] { 64, 256, 1024 }, 8));
        Assert.Throws<ArgumentException>(() =>
            NcmModelConfig.Create(3, new[] { 4, 4, 64 }, new[] { 64, 256, 1024 }, 8));
    }

    [Fact]
    public void Create_WhenLevelLengthNotPositive_Throws()
    {
        Assert.Throws<ArgumentException>(() =>
            NcmModelConfig.Create(3, new[] { 0, 16, 64 }, new[] { 64, 256, 1024 }, 8));
    }

    [Fact]
    public void Create_WhenCodebookSizeNotPositive_Throws()
    {
        Assert.Throws<ArgumentException>(() =>
            NcmModelConfig.Create(2, new[] { 4, 16 }, new[] { 64, 0 }, 8));
    }

    [Fact]
    public void Create_WhenDimNotPositive_Throws()
    {
        Assert.Throws<ArgumentException>(() =>
            NcmModelConfig.Create(2, new[] { 4, 16 }, new[] { 64, 256 }, 0));
    }

    [Fact]
    public void Create_WhenLevelCountNotPositive_Throws()
    {
        Assert.Throws<ArgumentException>(() =>
            NcmModelConfig.Create(0, Array.Empty<int>(), Array.Empty<int>(), 8));
    }

    [Fact]
    public void Create_ExposesImmutableCollections()
    {
        // Thread-safety: konfiguracja współdzielona między sesjami —
        // mutacja przez rzutowanie na IList musi być niemożliwa.
        var config = Valid();

        Assert.Throws<NotSupportedException>(() => ((IList<int>)config.LevelLengths)[0] = 99);
        Assert.Throws<NotSupportedException>(() => ((IList<int>)config.CodebookSizes)[0] = 99);
    }
}