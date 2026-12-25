using System.Runtime.CompilerServices;
using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Core;
using EidosLoom.Engine.Model;
using EidosLoom.Tests.Support;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Faza 1: pętla generowania level-by-level — wywołania komponentów,
/// akumulacja stanu, walidacja kodów, strumieniowanie (LevelDraft) i anulowanie.
/// Konfiguracja testowa: K=3, l=[2,4,8], |V_k|=[8,16,32], d=4, L=8.
/// </summary>
public class LevelwiseGeneratorTests
{
    private static readonly NcmModelConfig Config =
        NcmModelConfig.Create(3, new[] { 2, 4, 8 }, new[] { 8, 16, 32 }, 4);

    private const int L = 8;

    private static GenerationRequest Request(GenerationOptions? options = null, IReadOnlyList<int>? prompt = null) =>
        new()
        {
            TargetLength = L,
            Options = options ?? new GenerationOptions(),
            PromptTokenIds = prompt,
        };

    private static LevelwiseGenerator Engine(
        IConceptGenerator g, IResidualReconstruction r, ITextDecoder d) => new(Config, g, r, d);

    private static async Task<List<GenerationEvent>> CollectAsync(IAsyncEnumerable<GenerationEvent> stream)
    {
        var list = new List<GenerationEvent>();
        await foreach (var e in stream)
            list.Add(e);
        return list;
    }

    [Fact]
    public async Task GenerateAsync_CallsGeneratorOncePerLevelInCoarseToFineOrder()
    {
        var gen = new ScriptedGenerator(CodeScript.Correct);
        var result = await Engine(gen, new RecordingReconstruction(), new CountingDecoder())
            .GenerateAsync(Request());

        Assert.Equal(3, gen.Calls.Count);
        Assert.Equal(new[] { 1, 2, 3 }, gen.Calls.Select(c => c.Level));
        Assert.NotNull(result.Text);
    }

    [Fact]
    public async Task GenerateAsync_ProducesDraftPerLevelWithExpectedCodeCounts()
    {
        var gen = new ScriptedGenerator(CodeScript.Correct);
        var result = await Engine(gen, new RecordingReconstruction(), new CountingDecoder())
            .GenerateAsync(Request());

        Assert.Equal(3, result.Drafts.Count);
        Assert.Equal(new[] { 1, 2, 3 }, result.Drafts.Select(d => d.Level));
        Assert.Equal(new[] { 2, 4, 8 }, result.Drafts.Select(d => d.Length));
        Assert.Equal(new[] { 2, 4, 8 }, result.Drafts.Select(d => d.Codes.Count));
        Assert.All(result.Drafts.SelectMany(d => d.Codes), c => Assert.InRange(c, 0, 31));
    }

    [Fact]
    public async Task GenerateAsync_WhenPreviewsDisabled_DecodesFinalStateOnce()
    {
        var decoder = new CountingDecoder();
        var result = await Engine(new ScriptedGenerator(CodeScript.Correct), new RecordingReconstruction(), decoder)
            .GenerateAsync(Request(new GenerationOptions { EmitPreviews = false }));

        Assert.Equal(1, decoder.CallCount);
        Assert.Equal(new[] { 3 }, decoder.DecodedStateLevels);
        Assert.All(result.Drafts, d => Assert.Null(d.Preview));
    }

    [Fact]
    public async Task GenerateAsync_WhenPreviewsEnabled_DecodesEachLevelAndReusesFinal()
    {
        var decoder = new CountingDecoder(state => $"S{state.Level}");
        var result = await Engine(new ScriptedGenerator(CodeScript.Correct), new RecordingReconstruction(), decoder)
            .GenerateAsync(Request(new GenerationOptions { EmitPreviews = true }));

        Assert.Equal(3, decoder.CallCount);
        Assert.Equal(new[] { 1, 2, 3 }, decoder.DecodedStateLevels);
        Assert.Equal(new[] { "S1", "S2", "S3" }, result.Drafts.Select(d => d.Preview));
        Assert.Equal("S3", result.Text.Text);
    }

    [Fact]
    public async Task GenerateAsync_FeedsAccumulatedStateToReconstruction()
    {
        var rec = new RecordingReconstruction();
        await Engine(new ScriptedGenerator(CodeScript.Correct), rec, new CountingDecoder())
            .GenerateAsync(Request());

        // stan wejściowy rekonstrukcji: z^(0)=0 (suma 0), potem z^(1), z^(2) — suma rośnie
        Assert.Equal(new[] { 0, 1, 2 }, rec.SeenStateLevels);
        Assert.Equal(new[] { 2, 4, 8 }, rec.CodeCounts);
        Assert.Equal(0f, rec.SeenValueSums[0]);
        Assert.True(rec.SeenValueSums[1] > rec.SeenValueSums[0]);
        Assert.True(rec.SeenValueSums[2] > rec.SeenValueSums[1]);
        Assert.Equal(3, rec.ReturnedStates[^1].Level);
    }

    [Fact]
    public async Task GenerateAsync_WhenGeneratorReturnsWrongCodeCount_Throws()
    {
        var gen = new ScriptedGenerator(ctx => new LevelCodes(ctx.Level, new[] { 0, 1 })); // zawsze 2 kody
        var engine = Engine(gen, new RecordingReconstruction(), new CountingDecoder());

        await Assert.ThrowsAsync<InvalidOperationException>(() => engine.GenerateAsync(Request()));
    }

    [Fact]
    public async Task GenerateAsync_WhenCodeOutOfRange_Throws()
    {
        // kody o POPRAWNEJ długości poziomu, ale poza zakresem [0, |V_k|)
        var tooBig = new ScriptedGenerator(ctx => new LevelCodes(
            ctx.Level,
            Enumerable.Repeat(999, ctx.Config.LevelLengths[ctx.Level - 1]).ToList()));
        await Assert.ThrowsAsync<InvalidOperationException>(
            () => Engine(tooBig, new RecordingReconstruction(), new CountingDecoder()).GenerateAsync(Request()));

        var negative = new ScriptedGenerator(ctx => new LevelCodes(
            ctx.Level,
            Enumerable.Repeat(-1, ctx.Config.LevelLengths[ctx.Level - 1]).ToList()));
        await Assert.ThrowsAsync<InvalidOperationException>(
            () => Engine(negative, new RecordingReconstruction(), new CountingDecoder()).GenerateAsync(Request()));
    }

    [Fact]
    public async Task GenerateAsync_WhenCancelledBeforeFirstLevel_CallsNothing()
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        var gen = new ScriptedGenerator(CodeScript.Correct);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => Engine(gen, new RecordingReconstruction(), new CountingDecoder())
                .GenerateAsync(Request(), cts.Token));

        Assert.Empty(gen.Calls);
    }

    [Fact]
    public async Task StreamAsync_YieldsDraftEventsThenCompletedEvent()
    {
        var events = await CollectAsync(Engine(
            new ScriptedGenerator(CodeScript.Correct),
            new RecordingReconstruction(),
            new CountingDecoder(state => "final")).StreamAsync(Request()));

        Assert.Equal(4, events.Count);
        Assert.IsType<LevelDraftEvent>(events[0]);
        Assert.IsType<LevelDraftEvent>(events[1]);
        Assert.IsType<LevelDraftEvent>(events[2]);
        var completed = Assert.IsType<GenerationCompletedEvent>(events[3]);

        Assert.Equal("final", completed.Text.Text);
        Assert.Equal(L, completed.Text.TokenIds.Count);
        Assert.Equal(3, completed.Stats.GeneratorCalls);
        Assert.Equal(3, completed.Stats.ReconstructionCalls);
        Assert.Equal(1, completed.Stats.DecoderCalls);
        Assert.True(completed.Stats.TimeToFirstLevel <= completed.Stats.Total);
        Assert.True(completed.Stats.TimeToFirstLevel >= TimeSpan.Zero);
    }

    [Fact]
    public async Task StreamTextAsync_YieldsPreviewPerLevelThenFinalText()
    {
        var texts = new List<string>();
        await foreach (var t in Engine(
            new ScriptedGenerator(CodeScript.Correct),
            new RecordingReconstruction(),
            new CountingDecoder(state => $"S{state.Level}"))
            .StreamTextAsync(Request(new GenerationOptions { EmitPreviews = true })))
        {
            texts.Add(t);
        }

        // podglądy poziomów 1..K +(finalny tekst = dekodowanie z^(K))
        Assert.Equal(new[] { "S1", "S2", "S3", "S3" }, texts);
    }

    [Fact]
    public async Task GenerateAsync_PassesPromptTokenIdsAndZeroInitialStateToGenerator()
    {
        var gen = new ScriptedGenerator(CodeScript.Correct);
        var prompt = new[] { 11, 22, 33 };

        await Engine(gen, new RecordingReconstruction(), new CountingDecoder())
            .GenerateAsync(Request(options: null, prompt: prompt));

        var ctx = gen.Calls[0];
        Assert.Equal(prompt, ctx.PromptTokenIds);
        Assert.Equal(0, ctx.State.Level);
        Assert.All(ctx.State.Values, v => Assert.Equal(0f, v));
    }

    [Fact]
    public async Task GenerateAsync_WhenTargetLengthBelowFinestLevel_Throws()
    {
        var engine = Engine(new ScriptedGenerator(CodeScript.Correct), new RecordingReconstruction(), new CountingDecoder());
        var request = new GenerationRequest { TargetLength = 6, Options = new GenerationOptions() };

        await Assert.ThrowsAsync<ArgumentException>(() => engine.GenerateAsync(request));
    }
}