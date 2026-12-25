using System.Diagnostics;
using EidosLoom.Engine.Buffers;
using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Scheduling;

/// <summary>
/// Level-synchronous batch scheduler (Phase 2 of the plan). Runs a set of
/// generation requests in waves: every request in a wave sits at the same level
/// k, grouped by length bucket, so each backend call shares one tensor shape
/// (l_k codes × bucket L × d state) instead of mixing shapes in one call.
///
/// - <b>Length bucketing:</b> requests are assigned to the smallest bucket
///   &gt;= max(TargetLength, l_K); generation runs at bucket length and outputs
///   are trimmed back to the requested length.
/// - <b>Buffer pooling:</b> state buffers z^(k) are rented/returned through an
///   optional <see cref="BufferPool{T}"/>; every rented buffer is returned on
///   completion — including cancellation and failure paths (try/finally).
/// - <b>Batching:</b> when the generator implements <see cref="ILevelBatchedGenerator"/>,
///   one call serves a whole (bucket, level) chunk; otherwise the scheduler
///   falls back to per-request calls.
///
/// Thread safety: per-run state is local to <see cref="RunAsync"/>; a scheduler
/// instance can be shared across concurrent runs as long as the pool and
/// backends are thread-safe (they are required to be, by contract).
/// </summary>
public sealed class LevelSyncScheduler
{
    private readonly NcmModelConfig _config;
    private readonly IConceptGenerator _generator;
    private readonly IResidualReconstruction _reconstruction;
    private readonly ITextDecoder _decoder;
    private readonly BufferPool<float>? _pool;
    private readonly LengthBuckets _buckets;
    private readonly int _maxBatchSize;

    public LevelSyncScheduler(
        NcmModelConfig config,
        IConceptGenerator generator,
        IResidualReconstruction reconstruction,
        ITextDecoder decoder,
        BufferPool<float>? statePool = null,
        LengthBuckets? buckets = null,
        int maxBatchSize = 8)
    {
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _generator = generator ?? throw new ArgumentNullException(nameof(generator));
        _reconstruction = reconstruction ?? throw new ArgumentNullException(nameof(reconstruction));
        _decoder = decoder ?? throw new ArgumentNullException(nameof(decoder));
        _pool = statePool;
        _buckets = buckets ?? new LengthBuckets();
        if (maxBatchSize <= 0)
            throw new ArgumentException("Max batch size must be positive.", nameof(maxBatchSize));
        _maxBatchSize = maxBatchSize;
    }

    /// <summary>
    /// Runs all requests through levels 1..K in level-synchronous waves and
    /// returns one <see cref="GenerationResult"/> per request (input order).
    /// </summary>
    public async Task<IReadOnlyList<GenerationResult>> RunAsync(
        IReadOnlyList<GenerationRequest> requests,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(requests);

        if (requests.Count == 0)
            return Array.Empty<GenerationResult>();

        int finestLevel = _config.LevelLengths[^1];
        int dim = _config.ReconstructionDim;

        // Validate and assign buckets before touching any buffers
        var slots = new RequestSlot[requests.Count];
        for (int i = 0; i < requests.Count; i++)
        {
            var request = requests[i];
            if (request.TargetLength <= 0)
                throw new ArgumentException(
                    $"Request {i}: TargetLength must be positive (got {request.TargetLength}).",
                    nameof(requests));

            slots[i] = new RequestSlot
            {
                Request = request,
                OriginalIndex = i,
                BucketLength = _buckets.Assign(request.TargetLength, finestLevel),
            };
        }

        var runStopwatch = Stopwatch.StartNew();

        try
        {
            // Initial states z^(0) = 0 (rented buffers may hold stale data — clear them)
            foreach (var slot in slots)
            {
                int size = slot.BucketLength * dim;
                float[] buffer = _pool?.Rent(size) ?? new float[size];
                Array.Clear(buffer, 0, buffer.Length);
                slot.StateBuffer = buffer;
                slot.State = ReconstructionState.CreateBorrowed(0, slot.BucketLength, dim, buffer);
            }

            // Group slots by bucket (insertion order keeps chunks deterministic)
            var byBucket = new Dictionary<int, List<RequestSlot>>();
            foreach (var slot in slots)
            {
                if (!byBucket.TryGetValue(slot.BucketLength, out var list))
                {
                    list = [];
                    byBucket[slot.BucketLength] = list;
                }
                list.Add(slot);
            }

            for (int level = 1; level <= _config.LevelCount; level++)
            {
                cancellationToken.ThrowIfCancellationRequested();

                foreach (var (_, bucketSlots) in byBucket)
                {
                    for (int start = 0; start < bucketSlots.Count; start += _maxBatchSize)
                    {
                        var chunk = bucketSlots.GetRange(
                            start, Math.Min(_maxBatchSize, bucketSlots.Count - start));

                        var contexts = chunk
                            .Select(slot => new GenerationContext(
                                _config, slot.State, level,
                                slot.Request.Options ?? new GenerationOptions(),
                                slot.Request.PromptTokenIds))
                            .ToList();

                        long genStart = Stopwatch.GetTimestamp();
                        IReadOnlyList<LevelCodes> codesBatch =
                            _generator is ILevelBatchedGenerator batched
                                ? await batched.PredictLevelBatchAsync(contexts, cancellationToken).ConfigureAwait(false)
                                : await PredictSequentiallyAsync(contexts, cancellationToken).ConfigureAwait(false);
                        double generatorMs = MsSince(genStart);

                        if (codesBatch.Count != chunk.Count)
                            throw new InvalidOperationException(
                                $"Generator returned {codesBatch.Count} code sets for a batch of {chunk.Count}.");

                        for (int j = 0; j < chunk.Count; j++)
                        {
                            var slot = chunk[j];
                            ValidateCodes(level, codesBatch[j]);
                            // A shared forward pass is attributed in full to each batch member
                            slot.GeneratorMs += generatorMs;

                            // Pooled reconstruction: rent the next buffer, track it BEFORE the
                            // update (so the finally block can return it on any failure), then
                            // write z^(k) in place and return the previous buffer.
                            int size = slot.BucketLength * dim;
                            float[] nextBuffer = _pool?.Rent(size) ?? new float[size];
                            slot.PendingBuffer = nextBuffer;

                            long recStart = Stopwatch.GetTimestamp();
                            slot.State = _reconstruction.UpdatePooled(contexts[j], codesBatch[j], nextBuffer);
                            slot.ReconstructionMs += MsSince(recStart);

                            if (_pool != null)
                                _pool.Return(slot.StateBuffer!);
                            slot.StateBuffer = nextBuffer;
                            slot.PendingBuffer = null;

                            var options = slot.Request.Options ?? new GenerationOptions();
                            string? preview = null;
                            bool isFinalLevel = level == _config.LevelCount;
                            if (options.EmitPreviews || isFinalLevel)
                            {
                                long decStart = Stopwatch.GetTimestamp();
                                DecodedText decoded = await _decoder
                                    .DecodeAsync(slot.State, options, cancellationToken)
                                    .ConfigureAwait(false);
                                slot.DecoderMs += MsSince(decStart);
                                slot.DecoderCalls++;
                                if (options.EmitPreviews)
                                    preview = decoded.Text;
                                if (isFinalLevel)
                                    slot.FinalText = decoded;
                            }

                            slot.Drafts.Add(new LevelDraft(
                                level, _config.LevelLengths[level - 1], codesBatch[j].Codes,
                                preview, runStopwatch.Elapsed));
                        }
                    }
                }

                if (level == 1)
                {
                    var firstLevelElapsed = runStopwatch.Elapsed;
                    foreach (var slot in slots)
                        slot.TimeToFirstLevel = firstLevelElapsed;
                }
            }

            var results = new GenerationResult[requests.Count];
            foreach (var slot in slots)
            {
                var options = slot.Request.Options ?? new GenerationOptions();
                DecodedText text = slot.FinalText
                    ?? await _decoder.DecodeAsync(slot.State, options, cancellationToken).ConfigureAwait(false);

                // Trim back to the requested length (the bucket may be longer)
                if (text.TokenIds.Count > slot.Request.TargetLength)
                    text = TrimTo(text, slot.Request.TargetLength);

                results[slot.OriginalIndex] = new GenerationResult(
                    text,
                    new GenerationStats(
                        GeneratorCalls: _config.LevelCount,
                        ReconstructionCalls: _config.LevelCount,
                        DecoderCalls: slot.DecoderCalls,
                        TimeToFirstLevel: slot.TimeToFirstLevel,
                        Total: runStopwatch.Elapsed,
                        GeneratorMs: slot.GeneratorMs,
                        ReconstructionMs: slot.ReconstructionMs,
                        DecoderMs: slot.DecoderMs),
                    slot.Drafts);
            }

            return results;
        }
        finally
        {
            // Return every rented buffer — including after cancellation or failure
            if (_pool != null)
            {
                foreach (var slot in slots)
                {
                    if (slot.StateBuffer != null)
                    {
                        _pool.Return(slot.StateBuffer);
                        slot.StateBuffer = null;
                    }
                    if (slot.PendingBuffer != null)
                    {
                        _pool.Return(slot.PendingBuffer);
                        slot.PendingBuffer = null;
                    }
                }
            }
        }
    }

    /// <summary>Fallback for generators without batched support: one call per request, in order.</summary>
    private async Task<IReadOnlyList<LevelCodes>> PredictSequentiallyAsync(
        IReadOnlyList<GenerationContext> contexts,
        CancellationToken cancellationToken)
    {
        var results = new List<LevelCodes>(contexts.Count);
        foreach (var context in contexts)
        {
            cancellationToken.ThrowIfCancellationRequested();
            results.Add(await _generator.PredictLevelAsync(context, cancellationToken).ConfigureAwait(false));
        }
        return results;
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

    /// <summary>
    /// Trims a decoded text to <paramref name="requestedLength"/> tokens.
    /// Simulated-vocabulary tokens are single words, so re-joining the first N
    /// words is exact; production backends should trim inside the
    /// decoder/detokenizer instead.
    /// </summary>
    private static DecodedText TrimTo(DecodedText text, int requestedLength)
    {
        var tokens = text.TokenIds.Take(requestedLength).ToList();
        string trimmedText = string.Join(' ', text.Text.Split(' ').Take(requestedLength));
        return new DecodedText(tokens, trimmedText);
    }

    private static double MsSince(long startTimestamp) =>
        (Stopwatch.GetTimestamp() - startTimestamp) * 1000.0 / Stopwatch.Frequency;

    /// <summary>Mutable per-request run state, local to a single RunAsync invocation.</summary>
    private sealed class RequestSlot
    {
        public required GenerationRequest Request { get; init; }
        public required int OriginalIndex { get; init; }
        public required int BucketLength { get; init; }

        /// <summary>Current state buffer (owned/rented; returned in the finally block).</summary>
        public float[]? StateBuffer { get; set; }

        /// <summary>Buffer rented for the in-flight update — tracked so failures cannot leak it.</summary>
        public float[]? PendingBuffer { get; set; }

        public ReconstructionState State { get; set; } = null!;
        public List<LevelDraft> Drafts { get; } = [];
        public DecodedText? FinalText { get; set; }
        public TimeSpan TimeToFirstLevel { get; set; }
        public int DecoderCalls { get; set; }
        public double GeneratorMs { get; set; }
        public double ReconstructionMs { get; set; }
        public double DecoderMs { get; set; }
    }
}