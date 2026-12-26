using EidosLoom.Engine.Core;
using EidosLoom.Engine.Model;
using EidosLoom.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk E gate: the engine driven by the pure-managed NCM backends must
/// reproduce the committed reference grid and per-level codes end-to-end
/// (prefix -> 12 levels -> decoder -> text), and parallel sessions on shared
/// adapter instances must stay deterministic (the thread-safety requirement).
/// Joins the "Ncm" collection — weights and fixtures load once for the whole
/// collection; the heavy generation runs a single time inside the fixture.
/// </summary>
[Collection("Ncm")]
public sealed class NcmBackendAdapterTests
{
    private readonly NcmGenerationFixture _f;

    public NcmBackendAdapterTests(NcmGenerationFixture fixture) => _f = fixture;

    [Fact]
    public void ModelConfig_FromWeights_MatchesCheckpoint()
    {
        if (!_f.Available)
        {
            return;
        }

        NcmModelConfig config = _f.Weights!.ToModelConfig();
        Assert.Equal(12, config.LevelCount);
        Assert.Equal(new[] { 1, 2, 4, 6, 9, 13, 18, 26, 37, 50, 67, 89 }, config.LevelLengths);
        Assert.Equal(256, config.ReconstructionDim);
        Assert.All(config.CodebookSizes, size => Assert.Equal(16, size));
    }

    [Fact]
    public async Task Engine_WithManagedAdapters_ProducesReferenceGrid()
    {
        if (!_f.Available)
        {
            return;
        }

        LevelwiseGenerator engine = BuildEngine();
        GenerationResult result = await engine.GenerateAsync(NewRequest());

        // Hard gate: the engine's per-level codes must equal the generation
        // ladder's (the adapter path is the same per-level decode, level by
        // level, orchestrated by LevelwiseGenerator instead of Generate()).
        Assert.Equal(_f.ReferenceCodesPerLevel!.Length, result.Drafts.Count);
        for (int k = 0; k < result.Drafts.Count; k++)
        {
            Assert.Equal(k + 1, result.Drafts[k].Level);
            Assert.Equal(_f.ReferenceCodesPerLevel[k], result.Drafts[k].Codes);
        }

        Assert.Equal(_f.ReferenceGrid!, result.Text.Text);
        Assert.Equal(_f.ReferenceTokens!, result.Text.TokenIds);
    }

    [Fact]
    public async Task Engine_ManagedAdapters_ConcurrentSessions_AreDeterministic()
    {
        if (!_f.Available)
        {
            return;
        }

        // One shared engine + adapter instances, two parallel sessions.
        LevelwiseGenerator engine = BuildEngine();
        GenerationRequest request = NewRequest();

        GenerationResult[] results = await Task.WhenAll(
            engine.GenerateAsync(request),
            engine.GenerateAsync(request));

        foreach (GenerationResult result in results)
        {
            Assert.Equal(_f.ReferenceGrid!, result.Text.Text);
            for (int k = 0; k < result.Drafts.Count; k++)
            {
                Assert.Equal(_f.ReferenceCodesPerLevel![k], result.Drafts[k].Codes);
            }
        }
    }

    private LevelwiseGenerator BuildEngine()
    {
        NcmWeights w = _f.Weights!;
        NextConceptTransformer model = new(w);
        return new LevelwiseGenerator(
            w.ToModelConfig(),
            new ManagedConceptGenerator(model),
            new ManagedResidualReconstruction(model),
            new ManagedTextDecoder(new NcmDecoder(w)));
    }

    private GenerationRequest NewRequest()
    {
        NcmWeights weights = _f.Weights!;
        int[] prefix = _f.PrefixIds!;
        return new GenerationRequest
        {
            TargetLength = weights.ContextLength,
            PromptTokenIds = prefix,
            Options = new GenerationOptions { EmitPreviews = false },
        };
    }
}