using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Core;
using EidosLoom.Engine.Model;
using EidosLoom.Engine.Scheduling;
using EidosLoom.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk I (G3 phase 1) gate: batched level prediction on the REAL backend.
/// Every batched op in the decode path is per-row/per-element, so flattening a
/// batch of sequences into one set of GEMMs must leave each sequence bitwise
/// identical to its individual decode — the facts assert exact equality, not
/// tolerance. Also covers the two scheduler-integration pieces: the pooled
/// reconstruction override (the engine's bucket buffer can be larger than the
/// model's fixed latent) and an end-to-end level-synchronous scheduler run on
/// real tensors reproducing the reference grid through batched waves.
/// Joins the "Ncm" collection — weights and fixtures load once for the class.
/// </summary>
[Collection("Ncm")]
public sealed class ManagedBatchedGenerationTests
{
    private readonly NcmGenerationFixture _f;

    public ManagedBatchedGenerationTests(NcmGenerationFixture fixture) => _f = fixture;

    // ---- model-level batched primitives ------------------------------------

    [Fact]
    public void EmbedPrefixBatched_MatchesIndividualEmbeddings_Exactly()
    {
        if (!_f.Available)
        {
            return;
        }

        NextConceptTransformer model = new(_f.Weights!);
        int[] prefix = _f.PrefixIds!;
        int[] reversed = (int[])prefix.Clone();
        Array.Reverse(reversed);
        int[] shifted = new int[prefix.Length];
        for (int i = 0; i < prefix.Length; i++)
        {
            shifted[i] = prefix[(i + 1) % prefix.Length];
        }

        float[] individualPrefix = model.EmbedPrefix(prefix);
        float[] individualReversed = model.EmbedPrefix(reversed);
        float[] individualShifted = model.EmbedPrefix(shifted);

        float[] batched = model.EmbedPrefixBatched([prefix, reversed, shifted]);

        // P x G per sequence, row-major, in input order.
        int perSequence = individualPrefix.Length;
        Assert.Equal(3 * perSequence, batched.Length);
        float[][] individuals = [individualPrefix, individualReversed, individualShifted];
        for (int i = 0; i < 3; i++)
        {
            Assert.True(batched.AsSpan(i * perSequence, perSequence).SequenceEqual(individuals[i]),
                $"sequence {i}: batched prefix embedding differs from the individual one");
        }
    }

    [Fact]
    public void DecodeLevelBatched_LatentLevel_MatchesIndividualDecodes_Exactly()
    {
        if (!_f.Available)
        {
            return;
        }

        NextConceptTransformer model = new(_f.Weights!);
        int levelIndex = 5; // len 18 — mid ladder, exercises the area-resize path
        int[] prefix = _f.PrefixIds!;

        // Three distinct latents from the fixture trajectory (z_hat after levels 2, 4, 7)
        // and three distinct prefixes — every sequence differs in both inputs.
        float[][] latents =
        [
            LatentSlice(_f.Result!, 2),
            LatentSlice(_f.Result!, 4),
            LatentSlice(_f.Result!, 7),
        ];
        int[] reversed = (int[])prefix.Clone();
        Array.Reverse(reversed);
        float[][] prefixEmbeddings =
        [
            model.EmbedPrefix(prefix),
            model.EmbedPrefix(reversed),
            model.EmbedPrefix(Shift(prefix)),
        ];

        NcmLevelDecodeBatch batched = model.DecodeLevelBatched(
            Flatten(prefixEmbeddings), Flatten(latents), levelIndex, 3);

        Assert.Equal(3, batched.Codes.Count);
        for (int i = 0; i < 3; i++)
        {
            NcmLevelDecode individual = model.DecodeLevel(prefixEmbeddings[i], latents[i], levelIndex);
            Assert.Equal(individual.Codes, batched.Codes[i]);
            Assert.True(batched.SoftEmbeddings[i].AsSpan().SequenceEqual(individual.SoftEmbedding),
                $"sequence {i}: batched soft embedding differs bitwise from the individual decode");
        }
    }

    [Fact]
    public void DecodeLevelBatched_Level0_MatchesIndividualDecodes_Exactly()
    {
        if (!_f.Available)
        {
            return;
        }

        NextConceptTransformer model = new(_f.Weights!);
        int[] prefix = _f.PrefixIds!;
        float[][] prefixEmbeddings =
        [
            model.EmbedPrefix(prefix),
            model.EmbedPrefix(Shift(prefix)),
        ];

        NcmLevelDecodeBatch batched = model.DecodeLevelBatched(
            Flatten(prefixEmbeddings), ReadOnlySpan<float>.Empty, 0, 2);

        for (int i = 0; i < 2; i++)
        {
            NcmLevelDecode individual = model.DecodeLevel(prefixEmbeddings[i], [], 0);
            Assert.Equal(individual.Codes, batched.Codes[i]);
            Assert.True(batched.SoftEmbeddings[i].AsSpan().SequenceEqual(individual.SoftEmbedding),
                $"sequence {i}: batched level-0 soft embedding differs bitwise");
        }
    }

    [Fact]
    public void DecodeLevelBatched_RejectsMismatchedShapes()
    {
        if (!_f.Available)
        {
            return;
        }

        NextConceptTransformer model = new(_f.Weights!);
        int[] prefix = _f.PrefixIds!;
        float[] prefixEmb = model.EmbedPrefix(prefix);

        // Wrong prefix embedding size for batch 2.
        Assert.Throws<ArgumentException>(
            () => model.DecodeLevelBatched(prefixEmb, ReadOnlySpan<float>.Empty, 0, 2));

        // Level >= 1 without latents.
        Assert.Throws<ArgumentException>(
            () => model.DecodeLevelBatched(Flatten([prefixEmb, prefixEmb]), ReadOnlySpan<float>.Empty, 5, 2));

        // Level 0 with latents supplied.
        Assert.Throws<ArgumentException>(
            () => model.DecodeLevelBatched(
                Flatten([prefixEmb, prefixEmb]),
                Flatten([LatentSlice(_f.Result!, 2), LatentSlice(_f.Result!, 4)]),
                0, 2));

        // Non-positive batch.
        Assert.Throws<ArgumentOutOfRangeException>(
            () => model.DecodeLevelBatched(Flatten([prefixEmb, prefixEmb]), [], 0, 0));
    }

    // ---- adapter-level batched prediction ----------------------------------

    [Fact]
    public async Task PredictLevelBatchAsync_BatchedMatchesIndividual_Exactly()
    {
        if (!_f.Available)
        {
            return;
        }

        ManagedConceptGenerator generator = new(new NextConceptTransformer(_f.Weights!));
        IReadOnlyList<GenerationContext> batch = BuildBatch(level: 6);

        IReadOnlyList<LevelCodes> batched = await generator.PredictLevelBatchAsync(batch, CancellationToken.None);
        Assert.Equal(batch.Count, batched.Count);

        for (int i = 0; i < batch.Count; i++)
        {
            LevelCodes individual = await generator.PredictLevelAsync(batch[i], CancellationToken.None);
            Assert.Equal(batched[i].Level, individual.Level);
            Assert.Equal(individual.Codes, batched[i].Codes);
            AssertSoftExact(individual.SoftExpectations ?? throw new InvalidOperationException("expected soft expectations"),
                batched[i].SoftExpectations ?? throw new InvalidOperationException("expected soft expectations"));
        }
    }

    [Fact]
    public async Task PredictLevelBatchAsync_RejectsMixedLevels()
    {
        if (!_f.Available)
        {
            return;
        }

        ManagedConceptGenerator generator = new(new NextConceptTransformer(_f.Weights!));
        GenerationContext a = BuildContext(level: 5, latentAfter: 3);
        GenerationContext b = BuildContext(level: 6, latentAfter: 4);

        await Assert.ThrowsAsync<ArgumentException>(
            () => generator.PredictLevelBatchAsync([a, b], CancellationToken.None));
    }

    [Fact]
    public async Task PredictLevelBatchAsync_EmptyBatch_ReturnsEmpty()
    {
        if (!_f.Available)
        {
            return;
        }

        ManagedConceptGenerator generator = new(new NextConceptTransformer(_f.Weights!));
        IReadOnlyList<LevelCodes> result =
            await generator.PredictLevelBatchAsync([], CancellationToken.None);
        Assert.Empty(result);
    }

    [Fact]
    public async Task PredictLevelBatchAsync_ConcurrentCalls_AreDeterministic()
    {
        if (!_f.Available)
        {
            return;
        }

        ManagedConceptGenerator generator = new(new NextConceptTransformer(_f.Weights!));
        IReadOnlyList<GenerationContext> batch = BuildBatch(level: 6);

        Task<IReadOnlyList<LevelCodes>> RunBatch() =>
            Task.Run(async () => await generator.PredictLevelBatchAsync(batch, CancellationToken.None));

        IReadOnlyList<LevelCodes>[] results = await Task.WhenAll(RunBatch(), RunBatch());
        for (int i = 0; i < results[0].Count; i++)
        {
            Assert.Equal(results[0][i].Codes, results[1][i].Codes);
            AssertSoftExact(
                results[0][i].SoftExpectations ?? throw new InvalidOperationException("expected soft expectations"),
                results[1][i].SoftExpectations ?? throw new InvalidOperationException("expected soft expectations"));
        }
    }

    // ---- pooled reconstruction (scheduler integration) ----------------------

    [Fact]
    public void UpdatePooled_MatchingTarget_BorrowsBuffer()
    {
        if (!_f.Available)
        {
            return;
        }

        IResidualReconstruction reconstruction = new ManagedResidualReconstruction(new NextConceptTransformer(_f.Weights!));
        GenerationContext context = BuildContext(level: 3, latentAfter: 1);
        LevelCodes codes = new(3, _f.ReferenceCodesPerLevel![2]);

        float[] target = new float[89 * 256];
        ReconstructionState pooled = reconstruction.UpdatePooled(context, codes, target);

        Assert.Same(target, pooled.Values); // borrowed, not copied
        ReconstructionState expected = reconstruction.Update(context, codes);
        Assert.True(pooled.Values.AsSpan().SequenceEqual(expected.Values),
            "pooled values differ from Update");
    }

    [Fact]
    public void UpdatePooled_OversizedTarget_ReturnsIsolatedModelState()
    {
        if (!_f.Available)
        {
            return;
        }

        IResidualReconstruction reconstruction = new ManagedResidualReconstruction(new NextConceptTransformer(_f.Weights!));
        GenerationContext context = BuildContext(level: 3, latentAfter: 1);
        LevelCodes codes = new(3, _f.ReferenceCodesPerLevel![2]);

        // The scheduler's bucket buffer (128 x 256) is larger than the model's
        // fixed latent (89 x 256) — the default pooled implementation throws on
        // the mismatch; the override must return the model-shaped state.
        float[] target = new float[128 * 256];
        ReconstructionState pooled = reconstruction.UpdatePooled(context, codes, target);

        Assert.Equal(89 * 256, pooled.Values.Length);
        Assert.Equal(89, pooled.SequenceLength);
        Assert.Equal(256, pooled.Dim);
        ReconstructionState expected = reconstruction.Update(context, codes);
        Assert.True(pooled.Values.AsSpan().SequenceEqual(expected.Values),
            "pooled values differ from Update");
        Assert.All(target, value => Assert.Equal(0f, value)); // untouched target
    }

    // ---- end-to-end scheduler on real tensors --------------------------------

    [Fact]
    public async Task Scheduler_WithManagedBackend_BatchedWaves_ProduceReferenceGrid()
    {
        if (!_f.Available)
        {
            return;
        }

        NcmWeights w = _f.Weights!;
        NcmModelConfig config = w.ToModelConfig();
        NextConceptTransformer model = new(w);
        BatchCountingGenerator counting = new(new ManagedConceptGenerator(model));
        LevelSyncScheduler scheduler = new(
            config,
            counting,
            new ManagedResidualReconstruction(model),
            new ManagedTextDecoder(new NcmDecoder(w)),
            maxBatchSize: 8);

        int[] reversed = (int[])_f.PrefixIds!.Clone();
        Array.Reverse(reversed);

        IReadOnlyList<GenerationResult> results = await scheduler.RunAsync(
        [
            new GenerationRequest
            {
                TargetLength = w.ContextLength,
                PromptTokenIds = _f.PrefixIds,
                Options = new GenerationOptions { EmitPreviews = false },
            },
            new GenerationRequest
            {
                TargetLength = w.ContextLength,
                PromptTokenIds = reversed,
                Options = new GenerationOptions { EmitPreviews = false },
            },
        ]);

        // Request 1 carries the fixture prefix: the hard gate.
        Assert.Equal(_f.ReferenceGrid!, results[0].Text.Text);
        Assert.Equal(_f.ReferenceTokens!, results[0].Text.TokenIds);
        Assert.Equal(_f.ReferenceCodesPerLevel!.Length, results[0].Drafts.Count);
        for (int k = 0; k < results[0].Drafts.Count; k++)
        {
            Assert.Equal(k + 1, results[0].Drafts[k].Level);
            Assert.Equal(_f.ReferenceCodesPerLevel[k], results[0].Drafts[k].Codes);
        }

        // Request 2 has different conditioning (no fixture oracle): structurally
        // valid output through the same batched waves.
        Assert.Equal(config.LevelCount, results[1].Drafts.Count);
        for (int k = 0; k < results[1].Drafts.Count; k++)
        {
            Assert.Equal(config.LevelLengths[k], results[1].Drafts[k].Codes.Count);
        }

        Assert.Equal(w.ContextLength, results[1].Text.TokenIds.Count);

        // Every wave went through the batched path — no fallback to per-request calls.
        Assert.Equal(config.LevelCount, counting.BatchCalls);
        Assert.Equal(0, counting.IndividualCalls);
    }

    // ---- helpers ---------------------------------------------------------------

    /// <summary>z_hat after the given trajectory entry index (input to the next level).</summary>
    private static float[] LatentSlice(NcmGenerationResult result, int afterLevelIndex)
    {
        int stride = 89 * 256;
        float[] slice = new float[stride];
        Array.Copy(result.Zhats, afterLevelIndex * stride, slice, 0, stride);
        return slice;
    }

    private static int[] Shift(int[] ids)
    {
        int[] shifted = new int[ids.Length];
        for (int i = 0; i < ids.Length; i++)
        {
            shifted[i] = ids[(i + 1) % ids.Length];
        }

        return shifted;
    }

    private static float[] Flatten(float[][] rows)
    {
        float[] flat = new float[rows.Length * rows[0].Length];
        for (int i = 0; i < rows.Length; i++)
        {
            rows[i].CopyTo(flat, i * rows[0].Length);
        }

        return flat;
    }

    private GenerationContext BuildContext(int level, int latentAfter)
    {
        NcmWeights w = _f.Weights!;
        float[] latent = level == 1 ? [] : LatentSlice(_f.Result!, latentAfter);
        ReconstructionState state = ReconstructionState.Create(
            level - 1, w.ContextLength, w.EmbedDimLatent,
            latent.Length == 0 ? new float[89 * 256] : latent);
        return new GenerationContext(
            w.ToModelConfig(), state, level,
            new GenerationOptions { EmitPreviews = false },
            _f.PrefixIds);
    }

    private IReadOnlyList<GenerationContext> BuildBatch(int level)
    {
        NcmWeights w = _f.Weights!;
        int[] prefix = _f.PrefixIds!;
        int[] reversed = (int[])prefix.Clone();
        Array.Reverse(reversed);
        int latentAfter = level - 2; // z_hat input to this level

        return
        [
            BuildContext(level, latentAfter),
            BuildContextWithPrefix(level, latentAfter, reversed),
            BuildContextWithPrefix(level, latentAfter, Shift(prefix)),
        ];
    }

    private GenerationContext BuildContextWithPrefix(int level, int latentAfter, int[] prefix)
    {
        NcmWeights w = _f.Weights!;
        float[] latent = LatentSlice(_f.Result!, latentAfter);
        ReconstructionState state = ReconstructionState.Create(
            level - 1, w.ContextLength, w.EmbedDimLatent, latent);
        return new GenerationContext(
            w.ToModelConfig(), state, level,
            new GenerationOptions { EmitPreviews = false },
            prefix);
    }

    private static void AssertSoftExact(ReadOnlyMemory<float> expected, ReadOnlyMemory<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected.Span[i], actual.Span[i]);
        }
    }

    /// <summary>Counts which scheduler path served each wave (test utility).</summary>
    private sealed class BatchCountingGenerator : ILevelBatchedGenerator
    {
        private readonly ILevelBatchedGenerator _inner;

        public BatchCountingGenerator(ILevelBatchedGenerator inner) => _inner = inner;

        public int BatchCalls { get; private set; }
        public int IndividualCalls { get; private set; }

        public Task<LevelCodes> PredictLevelAsync(GenerationContext context, CancellationToken cancellationToken)
        {
            IndividualCalls++;
            return _inner.PredictLevelAsync(context, cancellationToken);
        }

        public Task<IReadOnlyList<LevelCodes>> PredictLevelBatchAsync(
            IReadOnlyList<GenerationContext> contexts,
            CancellationToken cancellationToken)
        {
            BatchCalls++;
            return _inner.PredictLevelBatchAsync(contexts, cancellationToken);
        }
    }
}