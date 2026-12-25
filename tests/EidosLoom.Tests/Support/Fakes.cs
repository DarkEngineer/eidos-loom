using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;

namespace EidosLoom.Tests.Support;

/// <summary>Scripted generator — records the context of every call and returns codes per script.</summary>
internal sealed class ScriptedGenerator : IConceptGenerator
{
    private readonly Func<GenerationContext, LevelCodes> _script;

    public List<GenerationContext> Calls { get; } = [];

    public ScriptedGenerator(Func<GenerationContext, LevelCodes> script) => _script = script;

    public Task<LevelCodes> PredictLevelAsync(GenerationContext context, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        Calls.Add(context);
        return Task.FromResult(_script(context));
    }
}

/// <summary>Recording reconstruction — simulates accumulation (adds 1.0 to the state) and records calls.</summary>
internal sealed class RecordingReconstruction : IResidualReconstruction
{
    public List<int> SeenStateLevels { get; } = [];
    public List<int> CodeCounts { get; } = [];
    public List<float> SeenValueSums { get; } = [];
    public List<ReconstructionState> ReturnedStates { get; } = [];

    public ReconstructionState Update(GenerationContext context, LevelCodes codes)
    {
        SeenStateLevels.Add(context.State.Level);
        SeenValueSums.Add(context.State.Values.Sum());
        CodeCounts.Add(codes.Codes.Count);

        var values = (float[])context.State.Values.Clone();
        for (int i = 0; i < values.Length; i++)
            values[i] += 1f;

        var next = ReconstructionState.Create(
            context.Level, context.State.SequenceLength, context.State.Dim, values);
        ReturnedStates.Add(next);
        return next;
    }
}

/// <summary>Counting decoder; text generated from the state by a function.</summary>
internal sealed class CountingDecoder : ITextDecoder
{
    private readonly Func<ReconstructionState, string> _text;

    public int CallCount;
    public List<int> DecodedStateLevels { get; } = [];
    public List<int> TokenCounts { get; } = [];

    public CountingDecoder(Func<ReconstructionState, string>? text = null) =>
        _text = text ?? (_ => "decoded");

    public Task<DecodedText> DecodeAsync(
        ReconstructionState state, GenerationOptions options, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        CallCount++;
        DecodedStateLevels.Add(state.Level);
        var tokens = Enumerable.Range(0, state.SequenceLength).ToList();
        TokenCounts.Add(tokens.Count);
        return Task.FromResult(new DecodedText(tokens, _text(state)));
    }
}

/// <summary>Helper: codes with the correct length and within codebook range.</summary>
internal static class CodeScript
{
    public static LevelCodes Correct(GenerationContext context)
    {
        int level = context.Level;
        int length = context.Config.LevelLengths[level - 1];
        int size = context.Config.CodebookSizes[level - 1];
        var codes = Enumerable.Range(0, length).Select(i => i % size).ToList();
        return new LevelCodes(level, codes);
    }
}

/// <summary>
/// Recording batched generator — returns <see cref="CodeScript.Correct"/> per context and
/// records every batch call (level, batch size, sequence length) for scheduler assertions.
/// Optional callback after each batch (e.g. to trigger cancellation in tests).
/// </summary>
internal sealed class RecordingBatchGenerator : ILevelBatchedGenerator
{
    public List<(int Level, int BatchSize, int SequenceLength)> Calls { get; } = [];

    private readonly Action<int>? _afterBatch;

    public RecordingBatchGenerator(Action<int>? afterBatch = null) => _afterBatch = afterBatch;

    public Task<LevelCodes> PredictLevelAsync(GenerationContext context, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Task.FromResult(CodeScript.Correct(context));
    }

    public Task<IReadOnlyList<LevelCodes>> PredictLevelBatchAsync(
        IReadOnlyList<GenerationContext> contexts, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (contexts.Count == 0)
            return Task.FromResult<IReadOnlyList<LevelCodes>>(Array.Empty<LevelCodes>());

        int level = contexts[0].Level;
        int length = contexts[0].State.SequenceLength;
        foreach (var context in contexts)
        {
            if (context.Level != level || context.State.SequenceLength != length)
                throw new ArgumentException("Batch contexts must share level and state shape.");
        }

        Calls.Add((level, contexts.Count, length));
        _afterBatch?.Invoke(level);

        return Task.FromResult<IReadOnlyList<LevelCodes>>(
            contexts.Select(CodeScript.Correct).ToList());
    }
}