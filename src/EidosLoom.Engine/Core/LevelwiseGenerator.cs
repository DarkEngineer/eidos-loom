using System.Diagnostics;
using System.Runtime.CompilerServices;
using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Core;

/// <summary>
/// Orkiestrator generowania level-by-level (Faza 1 planu):
/// 1. Inicjalizacja z^(0) = 0 o kształcie L×d.
/// 2. Dla k = 1..K: IConceptGenerator (równoległe próbkowanie l_k kodów r_k
///    na podstawie z^(k-1)) → IResidualReconstruction (z^(k) = z^(k-1) + R_k(e_k(r_k)))
///    → opcjonalnie ITextDecoder (podgląd LevelDraft).
/// 3. ITextDecoder dla z^(K) → tokeny + tekst długości L.
/// Obsługuje anulowanie (CancellationToken) i strumieniowanie IAsyncEnumerable.
///
/// Thread-safety: jedna instancja może być współdzielona przez wiele równoległych
/// sesji — StreamAsync/GenerateAsync używają wyłącznie zmiennych lokalnych, a każda
/// enumeracja ma własną maszynę stanu. Współdzielone komponenty (config, backendy)
/// muszą być thread-safe; dostarczone backendy symulowane spełniają ten wymóg.
/// </summary>
public sealed class LevelwiseGenerator
{
    private readonly NcmModelConfig _config;
    private readonly IConceptGenerator _generator;
    private readonly IResidualReconstruction _reconstruction;
    private readonly ITextDecoder _decoder;

    public LevelwiseGenerator(
        NcmModelConfig config,
        IConceptGenerator generator,
        IResidualReconstruction reconstruction,
        ITextDecoder decoder)
    {
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _generator = generator ?? throw new ArgumentNullException(nameof(generator));
        _reconstruction = reconstruction ?? throw new ArgumentNullException(nameof(reconstruction));
        _decoder = decoder ?? throw new ArgumentNullException(nameof(decoder));
    }

    /// <summary>
    /// Pełne strumieniowanie: LevelDraftEvent po każdym poziomie
    /// + GenerationCompletedEvent na końcu.
    /// </summary>
    public async IAsyncEnumerable<GenerationEvent> StreamAsync(
        GenerationRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);

        int finestLevel = _config.LevelLengths[^1];
        if (request.TargetLength < finestLevel)
            throw new ArgumentException(
                $"TargetLength ({request.TargetLength}) must be >= finest level length ({finestLevel}).",
                nameof(request));

        cancellationToken.ThrowIfCancellationRequested();

        var options = request.Options ?? new GenerationOptions();
        var state = ReconstructionState.Zeros(request.TargetLength, _config.ReconstructionDim);
        var drafts = new List<LevelDraft>(_config.LevelCount);
        var stopwatch = Stopwatch.StartNew();
        double generatorMs = 0.0;
        double reconstructionMs = 0.0;
        double decoderMs = 0.0;
        int decoderCalls = 0;
        var timeToFirstLevel = TimeSpan.Zero;
        DecodedText? finalText = null;

        for (int level = 1; level <= _config.LevelCount; level++)
        {
            var context = new GenerationContext(_config, state, level, options, request.PromptTokenIds);

            long timestamp = Stopwatch.GetTimestamp();
            LevelCodes codes = await _generator
                .PredictLevelAsync(context, cancellationToken)
                .ConfigureAwait(false);
            generatorMs += ElapsedMs(timestamp);
            ValidateCodes(level, codes);

            timestamp = Stopwatch.GetTimestamp();
            state = _reconstruction.Update(context, codes);
            reconstructionMs += ElapsedMs(timestamp);

            string? preview = null;
            bool isFinalLevel = level == _config.LevelCount;
            if (options.EmitPreviews || isFinalLevel)
            {
                timestamp = Stopwatch.GetTimestamp();
                DecodedText decoded = await _decoder
                    .DecodeAsync(state, options, cancellationToken)
                    .ConfigureAwait(false);
                decoderMs += ElapsedMs(timestamp);
                decoderCalls++;
                if (options.EmitPreviews)
                    preview = decoded.Text;
                if (isFinalLevel)
                    finalText = decoded;
            }

            if (level == 1)
                timeToFirstLevel = stopwatch.Elapsed;

            var draft = new LevelDraft(
                level, _config.LevelLengths[level - 1], codes.Codes, preview, stopwatch.Elapsed);
            drafts.Add(draft);
            yield return new LevelDraftEvent(draft);
        }

        var stats = new GenerationStats(
            GeneratorCalls: _config.LevelCount,
            ReconstructionCalls: _config.LevelCount,
            DecoderCalls: decoderCalls,
            TimeToFirstLevel: timeToFirstLevel,
            Total: stopwatch.Elapsed,
            GeneratorMs: generatorMs,
            ReconstructionMs: reconstructionMs,
            DecoderMs: decoderMs);

        yield return new GenerationCompletedEvent(finalText!, stats);
    }

    /// <summary>Generowanie bezstrumieniowe — zbiera pełny wynik (tekst + migawki + statystyki).</summary>
    public async Task<GenerationResult> GenerateAsync(
        GenerationRequest request,
        CancellationToken cancellationToken = default)
    {
        var drafts = new List<LevelDraft>();
        DecodedText? text = null;
        GenerationStats? stats = null;

        await foreach (var e in StreamAsync(request, cancellationToken).ConfigureAwait(false))
        {
            switch (e)
            {
                case LevelDraftEvent draftEvent:
                    drafts.Add(draftEvent.Draft);
                    break;
                case GenerationCompletedEvent completed:
                    text = completed.Text;
                    stats = completed.Stats;
                    break;
            }
        }

        return new GenerationResult(text!, stats!, drafts);
    }

    /// <summary>
    /// Strumień tekstu dla UI: podgląd każdego poziomu (gdy EmitPreviews)
    /// + finalny tekst na końcu.
    /// </summary>
    public async IAsyncEnumerable<string> StreamTextAsync(
        GenerationRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await foreach (var e in StreamAsync(request, cancellationToken).ConfigureAwait(false))
        {
            switch (e)
            {
                case LevelDraftEvent { Draft.Preview: not null } draftEvent:
                    yield return draftEvent.Draft.Preview;
                    break;
                case GenerationCompletedEvent completed:
                    yield return completed.Text.Text;
                    break;
            }
        }
    }

    private void ValidateCodes(int level, LevelCodes codes)
    {
        if (codes.Level != level)
            throw new InvalidOperationException(
                $"Generator returned codes for level {codes.Level}, expected {level}.");

        int expectedLength = _config.LevelLengths[level - 1];
        if (codes.Codes.Count != expectedLength)
            throw new InvalidOperationException(
                $"Level {level} must produce {expectedLength} codes, got {codes.Codes.Count}.");

        int codebookSize = _config.CodebookSizes[level - 1];
        foreach (int code in codes.Codes)
        {
            if (code < 0 || code >= codebookSize)
                throw new InvalidOperationException(
                    $"Code {code} at level {level} is out of range [0, {codebookSize}).");
        }
    }

    private static double ElapsedMs(long startTimestamp) =>
        (Stopwatch.GetTimestamp() - startTimestamp) * 1000.0 / Stopwatch.Frequency;
}