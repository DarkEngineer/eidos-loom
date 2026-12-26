using EidosLoom.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Shares the single full-generation run between the generation-ladder and the
/// decoder-ladder classes (xunit collections): one fixture instance, one
/// generation for every fact in the "Ncm" collection.
/// </summary>
[CollectionDefinition("Ncm")]
public sealed class NcmCollection : ICollectionFixture<NcmGenerationFixture>
{
}

/// <summary>
/// Phase 5 validation ladder, rung 4: the transcribed VQ-VAE decoder must turn
/// the final latent into the committed reference token ids and grid text, and
/// every trajectory level's latent into its committed decoded ids + text
/// (reference_trajectory.json). The decoder's attention is plain full
/// bidirectional (no rope, no mask), so this rung exercises the vae.py module
/// family rather than the generator's rope/mask composition.
///
/// Facts skip when the local weights or the local-only zhats fixture are absent.
/// </summary>
[Collection("Ncm")]
public sealed class NcmDecoderTests
{
    private readonly NcmGenerationFixture _f;

    public NcmDecoderTests(NcmGenerationFixture fixture) => _f = fixture;

    [Fact]
    public void Decoder_FinalLatent_ProducesReferenceTokens()
    {
        if (!_f.Available)
        {
            return;
        }

        int[] ids = DecodeFinalLatent();
        Assert.Equal(_f.ReferenceTokens!, ids);
    }

    [Fact]
    public void Decoder_Grid_MatchesReference()
    {
        if (!_f.Available)
        {
            return;
        }

        string text = SudokuText.Decode(DecodeFinalLatent());
        Assert.Equal(_f.ReferenceGrid!, text);
    }

    [Fact]
    public void Decoder_TrajectoryLevels_MatchReference()
    {
        if (!_f.Available || !_f.ZhatsAvailable || _f.ReferenceTrajectory is null || _f.ReferenceZhats is null)
        {
            return; // reference_zhats.bin is local-only (gitignored, regenerable)
        }

        NcmDecoder decoder = new(_f.Weights!);
        int levelStride = _f.Weights!.ContextLength * _f.Weights.EmbedDimLatent;
        for (int k = 0; k < _f.ReferenceTrajectory.Length; k++)
        {
            float[] latent = new float[levelStride];
            Array.Copy(_f.ReferenceZhats, k * levelStride, latent, 0, levelStride);
            int[] ids = decoder.DecodeTokens(latent);
            Assert.Equal(_f.ReferenceTrajectory[k].RawIds, ids);
            Assert.Equal(_f.ReferenceTrajectory[k].Text, SudokuText.Decode(ids));
        }
    }

    private int[] DecodeFinalLatent()
    {
        NcmWeights w = _f.Weights!;
        NcmDecoder decoder = new(w);
        int levelStride = w.ContextLength * w.EmbedDimLatent;
        float[] final = new float[levelStride];
        Array.Copy(_f.Result!.Zhats, (w.NumLevels - 1) * levelStride, final, 0, levelStride);
        return decoder.DecodeTokens(final);
    }
}