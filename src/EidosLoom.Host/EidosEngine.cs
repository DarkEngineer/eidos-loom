using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using EidosLoom.Backends.Gpu;
using EidosLoom.Engine.Core;
using EidosLoom.Engine.Metrics;
using EidosLoom.Engine.Model;
using EidosLoom.Gpu;
using EidosLoom.Model;

namespace EidosLoom.Host;

/// <summary>
/// Host facade over the EidosLoom engine pieces (Pillar 1, task A1a): scans a
/// models directory for checkpoints, validates each one, and resolves the
/// compute backend (GPU vendor priority CUDA → ROCm, managed CPU fallback)
/// with honest diagnostics. The registry and the backend decision are made
/// once in <see cref="Create"/>; every property is read-only afterwards, so
/// one instance can serve many concurrent sessions. The run methods
/// (RunAsync / StreamAsync — task A1b) drive generation on the resolved
/// backend: the managed LevelwiseGenerator stack or the GPU decode adapter.
/// Task A2 layers the concurrency policy on top: bounded parallelism (the
/// MaxConcurrentRuns semaphore), named-run cancellation (BeginRun /
/// CancelRunAsync), and run recording (Recorder / Meter).
/// </summary>
public sealed class EidosEngine : IDisposable
{
    private readonly IDisposable? _computeContext;
    private readonly ConcurrentDictionary<string, Lazy<ModelRun>> _runs = new(StringComparer.Ordinal);

    /// <summary>Bounded parallelism: one permit per concurrent run (task A2).</summary>
    private readonly SemaphoreSlim _gate;

    /// <summary>Named runs registered through BeginRun, each owning a CTS (task A2).</summary>
    private readonly ConcurrentDictionary<string, CancellationTokenSource> _activeRuns = new(StringComparer.Ordinal);

    private bool _disposed;

    private EidosEngine(
        IReadOnlyList<RegisteredModel> models,
        IReadOnlyList<string> skipped,
        BackendKind resolvedBackend,
        string? backendReason,
        IDisposable? computeContext,
        int maxConcurrentRuns)
    {
        Models = models;
        Skipped = skipped;
        ResolvedBackend = resolvedBackend;
        BackendReason = backendReason;
        _computeContext = computeContext;
        _gate = new SemaphoreSlim(Math.Max(1, maxConcurrentRuns));
        Recorder = new RunRecorder();
        Meter = new EngineMeter();
        DefaultModel = models.Count > 0 ? models[0] : null;
    }

    /// <summary>Every checkpoint that loaded and validated, ordered by Id (ordinal).</summary>
    public IReadOnlyList<RegisteredModel> Models { get; }

    /// <summary>The first registered model by Id, or null when nothing registered.</summary>
    public RegisteredModel? DefaultModel { get; }

    /// <summary>Checkpoints the registry skipped, each with a human-readable reason.</summary>
    public IReadOnlyList<string> Skipped { get; }

    /// <summary>The backend the options resolved to — what Auto landed on.</summary>
    public BackendKind ResolvedBackend { get; }

    /// <summary>Why the resolution fell back; null on a clean resolution.</summary>
    public string? BackendReason { get; }

    /// <summary>
    /// Records the GenerationStats of every completed run (RunAsync/StreamAsync,
    /// both backends); percentile summaries via Snapshot(). Thread-safe.
    /// </summary>
    public RunRecorder Recorder { get; }

    /// <summary>
    /// System.Diagnostics.Metrics instrumentation for completed runs (meter
    /// "EidosLoom.Engine", tagged with the model id). Attach a MeterListener or
    /// exporter to observe; recording without listeners is cheap. Thread-safe.
    /// </summary>
    public EngineMeter Meter { get; }

    /// <summary>
    /// Runs currently registered through <see cref="BeginRun"/> — the targets of
    /// <see cref="CancelRunAsync"/>. Completed, cancelled, and disposed handles
    /// unregister automatically, so this returns to zero under steady state.
    /// </summary>
    public int ActiveRuns => _activeRuns.Count;

    /// <summary>
    /// Scans the models directory (when set) and resolves the backend. The
    /// registry listing never throws: unreadable or corrupt checkpoints are
    /// skipped with a reason instead, and a missing models directory yields an
    /// empty registry.
    /// </summary>
    /// <exception cref="ArgumentNullException"><paramref name="options"/> is null.</exception>
    public static EidosEngine Create(EidosEngineOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);

        List<string> skipped = [];
        IReadOnlyList<RegisteredModel> models = ScanRegistry(options.ModelsDirectory, skipped);
        (BackendKind backend, string? reason, IDisposable? context) = ResolveBackend(options);
        return new EidosEngine(models, skipped, backend, reason, context, options.MaxConcurrentRuns);
    }

    /// <summary>
    /// Releases the run stacks this engine built lazily (GPU decode adapters),
    /// then the compute context it owns, if any. Double-dispose safe.
    /// </summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;

        // Cancel-not-drain (task A2): in-flight runs are cancelled, not awaited.
        // Each run's own finally unregisters and disposes its CTS as it unwinds.
        foreach (KeyValuePair<string, CancellationTokenSource> pair in _activeRuns)
        {
            TryCancel(pair.Value);
        }

        foreach (Lazy<ModelRun> run in _runs.Values)
        {
            if (run.IsValueCreated)
            {
                run.Value.Dispose();
            }
        }

        _computeContext?.Dispose();
        Meter.Dispose();
    }

    /// <summary>
    /// Runs one full generation on the resolved backend and returns the unified
    /// result. The managed backend drives <see cref="LevelwiseGenerator"/> and
    /// fills Total/StatsText from its statistics; the GPU backends run the
    /// monolithic decode adapter, measure wall time in the facade, and leave
    /// StatsText null (the adapter exposes no phase breakdown — real GPU
    /// streaming arrives in task B3). An unknown modelId throws with the
    /// registered ids listed. Concurrency (task A2): at most MaxConcurrentRuns
    /// generations run at once — the rest queue on the semaphore; every
    /// completed run is recorded (Recorder/Meter). Thread-safe.
    /// </summary>
    /// <param name="modelId">Id of a registered model (a checkpoint directory name).</param>
    /// <param name="request">Generation request; PromptTokenIds rides through to both backends.</param>
    /// <param name="cancellationToken">Cancels the run (managed path mid-flight; GPU path at the boundary).</param>
    /// <exception cref="InvalidOperationException">The modelId is not registered.</exception>
    /// <exception cref="ObjectDisposedException">The engine was disposed.</exception>
    public Task<EidosGenerationResult> RunAsync(
        string modelId,
        GenerationRequest request,
        CancellationToken cancellationToken = default)
        => RunCoreAsync(modelId, request, cancellationToken);

    /// <summary>
    /// RunAsync overload for a registered run: the handle's token cancels the
    /// run (mid-flight on the managed path) and its id is the CancelRunAsync
    /// target. The run unregisters when it completes or is cancelled. One use
    /// per handle: passing the same handle to a second RunAsync leaves that
    /// run unregistered (CancelRunAsync cannot reach it) — dispose the handle
    /// and BeginRun again for a new run (review M3).
    /// </summary>
    /// <exception cref="InvalidOperationException">The modelId is not registered.</exception>
    /// <exception cref="ObjectDisposedException">The engine was disposed.</exception>
    public Task<EidosGenerationResult> RunAsync(string modelId, GenerationRequest request, EidosRunHandle run)
    {
        ArgumentNullException.ThrowIfNull(run);
        return RunCoreAsync(modelId, request, run.Token, run.Id);
    }

    /// <summary>
    /// Registers a cancellable run and returns its handle: pass the handle to
    /// the RunAsync overload to make the run cancellable through
    /// <see cref="CancelRunAsync"/> (or by disposing the handle). A generated
    /// id (Guid "N") is minted when none is supplied. One live registration per
    /// id; completed, cancelled, or disposed handles unregister automatically.
    /// </summary>
    /// <exception cref="InvalidOperationException">The id is already registered live.</exception>
    /// <exception cref="ObjectDisposedException">The engine was disposed.</exception>
    public EidosRunHandle BeginRun(string? runId = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        string id = string.IsNullOrWhiteSpace(runId) ? Guid.NewGuid().ToString("N") : runId;
        CancellationTokenSource cts = new();
        if (!_activeRuns.TryAdd(id, cts))
        {
            cts.Dispose();
            throw new InvalidOperationException($"A run is already registered under id '{id}'.");
        }

        return new EidosRunHandle(this, id, cts);
    }

    /// <summary>
    /// Cancels the run registered under <paramref name="runId"/> (mid-flight on
    /// the managed path; at the boundary on the GPU path). Returns false when
    /// the id is unknown or its run already finished. The run surfaces
    /// OperationCanceledException; the registry entry goes away when the run
    /// unwinds (or immediately, if the handle is disposed). A registered but
    /// never-run handle unregisters only through its own disposal.
    /// </summary>
    public Task<bool> CancelRunAsync(string runId)
    {
        if (_activeRuns.TryGetValue(runId, out CancellationTokenSource? cts))
        {
            try
            {
                cts.Cancel();
                return Task.FromResult(true);
            }
            catch (ObjectDisposedException)
            {
                // The run finished between lookup and cancel — treat as done.
            }
        }

        return Task.FromResult(false);
    }

    /// <summary>
    /// The shared run path: resolves the model stack, takes one semaphore
    /// permit (queued runs wait, never rejected), runs the generation, records
    /// the outcome, and always releases the permit plus unregisters a named
    /// run. Cancellations surface OperationCanceledException and are NOT
    /// recorded (RunRecorder counts completed runs only).
    /// </summary>
    private async Task<EidosGenerationResult> RunCoreAsync(
        string modelId,
        GenerationRequest request,
        CancellationToken cancellationToken,
        string? registeredRunId = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(request);

        bool acquired = false;
        try
        {
            // Model resolution lives inside the try so a pre-generation failure
            // (unknown model id, disposed-engine race) still unregisters a named
            // run — the registry never leaks (review I1).
            ModelRun run = GetOrCreateRun(modelId);

            await _gate.WaitAsync(cancellationToken);
            acquired = true;

            // A run that was queued when the engine got disposed acquires its
            // permit afterwards; re-check so it never touches run-stack
            // resources (review I3). Handle runs are already protected by the
            // token cancellation Dispose issues.
            ObjectDisposedException.ThrowIf(_disposed, this);

            if (run.Engine is not null)
            {
                GenerationResult result = await run.Engine
                    .GenerateAsync(request, cancellationToken)
                    .ConfigureAwait(false);

                EidosGenerationResult managed = new()
                {
                    ModelId = modelId,
                    Backend = ResolvedBackend,
                    Text = result.Text.Text,
                    Codes = FlattenCodes(result.Drafts),
                    Total = result.Stats.Total,
                    StatsText = FormatStats(result.Stats),
                };
                RecordRun(result.Stats, modelId);
                return managed;
            }

            // The decode adapter is synchronous by design (device-verified path);
            // offload it so concurrent sessions do not pin caller threads.
            GpuRun gpu = await Task.Run(
                () => RunGpu(run, request, cancellationToken), cancellationToken);

            EidosGenerationResult gpuResult = new()
            {
                ModelId = modelId,
                Backend = ResolvedBackend,
                Text = gpu.Text,
                Codes = gpu.Codes,
                Total = gpu.Elapsed,
                StatsText = null, // The monolithic adapter exposes no phase breakdown (task B3).
            };
            RecordRun(SynthesizeStats(gpu.Elapsed), modelId);
            return gpuResult;
        }
        finally
        {
            // Release only when the permit was actually taken — a run cancelled
            // while queued never acquired one.
            if (acquired)
            {
                _gate.Release();
            }

            // Unregister even when the run never started (cancelled while
            // queued), so the registry never leaks.
            CompleteRun(registeredRunId);
        }
    }

    /// <summary>Records one completed run into the recorder and the meter (never throws).</summary>
    private void RecordRun(GenerationStats? stats, string modelId)
    {
        if (stats is null)
        {
            return;
        }

        Recorder.Record(stats);
        try
        {
            Meter.Record(stats, modelId);
        }
        catch (ObjectDisposedException)
        {
            // Engine disposed mid-run: the meter is gone; recording is
            // best-effort and must not mask the run's result (review M2).
        }
    }

    /// <summary>
    /// Wall-time-only stats for the monolithic GPU path: the adapter exposes no
    /// phase breakdown (task B3 adds real GPU streaming), so phase counts and
    /// phase durations are zero by construction and the wall clock is real.
    /// </summary>
    private static GenerationStats SynthesizeStats(TimeSpan elapsed) => new(
        GeneratorCalls: 0,
        ReconstructionCalls: 0,
        DecoderCalls: 0,
        TimeToFirstLevel: elapsed,
        Total: elapsed,
        GeneratorMs: 0,
        ReconstructionMs: 0,
        DecoderMs: 0);

    /// <summary>Unregisters a named run when it completes or is cancelled (single-dispose via TryRemove).</summary>
    private void CompleteRun(string? registeredRunId)
    {
        if (registeredRunId is not null
            && _activeRuns.TryRemove(registeredRunId, out CancellationTokenSource? cts))
        {
            cts.Dispose();
        }
    }

    /// <summary>
    /// Removes and disposes a run's CTS — used by handle disposal. Ownership is
    /// decided by TryRemove: whichever of {run completion, handle disposal}
    /// removes the entry first disposes the CTS, so it is disposed exactly
    /// once. On an id-reuse mismatch the newer registration is put back
    /// untouched (review I2).
    /// </summary>
    internal void RemoveRun(string id, CancellationTokenSource cts)
    {
        if (!_activeRuns.TryRemove(id, out CancellationTokenSource? removed))
        {
            return;
        }

        if (ReferenceEquals(removed, cts))
        {
            TryCancel(removed);
            removed.Dispose();
            return;
        }

        // The id was reused between registration and this disposal: the removed
        // entry belongs to a NEWER registration — put it back so the live run
        // stays cancellable (review I2). This handle's own CTS was already
        // disposed by its run's completion (or by an earlier disposal).
        _activeRuns.TryAdd(id, removed);
    }

    /// <summary>Cancels without throwing when the source was already disposed (run finished mid-race).</summary>
    private static void TryCancel(CancellationTokenSource cts)
    {
        try
        {
            cts.Cancel();
        }
        catch (ObjectDisposedException)
        {
            // Already finished — nothing to cancel.
        }
    }

    /// <summary>
    /// Streams generation events on the resolved backend. The managed backend
    /// delegates to <see cref="LevelwiseGenerator.StreamAsync"/> and yields the
    /// real per-level draft events plus the completed event. The GPU backends
    /// are monolithic today: the full generation runs first, then ONE completed
    /// event carrying the final text is yielded (task B3 adds real GPU
    /// streaming — the adapters are off-limits this task). Concurrency (task
    /// A2): one semaphore permit for the whole stream (released early if the
    /// consumer stops enumerating); the completed event's stats are recorded.
    /// Thread-safe.
    /// </summary>
    /// <param name="modelId">Id of a registered model (a checkpoint directory name).</param>
    /// <param name="request">Generation request; PromptTokenIds rides through to both backends.</param>
    /// <param name="cancellationToken">Cancels the stream (managed path mid-flight; GPU path at the boundary).</param>
    /// <exception cref="InvalidOperationException">The modelId is not registered.</exception>
    /// <exception cref="ObjectDisposedException">The engine was disposed.</exception>
    public async IAsyncEnumerable<GenerationEvent> StreamAsync(
        string modelId,
        GenerationRequest request,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(request);

        ModelRun run = GetOrCreateRun(modelId);

        bool acquired = false;
        try
        {
            await _gate.WaitAsync(cancellationToken);
            acquired = true;

            // Post-wait disposal re-check (review I3) — see RunCoreAsync.
            ObjectDisposedException.ThrowIf(_disposed, this);

            if (run.Engine is not null)
            {
                await foreach (GenerationEvent e in run.Engine
                    .StreamAsync(request, cancellationToken)
                    .ConfigureAwait(false))
                {
                    if (e is GenerationCompletedEvent completed)
                    {
                        RecordRun(completed.Stats, modelId);
                    }

                    yield return e;
                }

                yield break;
            }

            // The decode adapter is synchronous by design (device-verified path);
            // offload it so the first MoveNext does not block the consumer.
            GpuRun gpu = await Task.Run(
                () => RunGpu(run, request, cancellationToken), cancellationToken);
            GenerationStats stats = SynthesizeStats(gpu.Elapsed);
            RecordRun(stats, modelId);
            yield return new GenerationCompletedEvent(
                new DecodedText(gpu.TokenIds, gpu.Text),
                stats);
        }
        finally
        {
            // Release only when the permit was actually taken — a stream
            // cancelled while queued never acquired one.
            if (acquired)
            {
                _gate.Release();
            }
        }
    }

    /// <summary>
    /// Resolves the modelId to its run stack, building it once per model in a
    /// thread-safe lazy (concurrent sessions share the stack; the adapters are
    /// stateless per call). Unknown ids throw with the registered ids listed.
    /// </summary>
    private ModelRun GetOrCreateRun(string modelId)
    {
        RegisteredModel? match = null;
        foreach (RegisteredModel candidate in Models)
        {
            if (string.Equals(candidate.Id, modelId, StringComparison.Ordinal))
            {
                match = candidate;
                break;
            }
        }

        if (match is null)
        {
            string registered = Models.Count == 0
                ? "none"
                : string.Join(", ", Models.Select(m => m.Id));
            throw new InvalidOperationException(
                $"Unknown model '{modelId}'. Registered models: {registered}.");
        }

        RegisteredModel model = match;
        return _runs.GetOrAdd(
            modelId,
            id => new Lazy<ModelRun>(
                () => BuildRun(model),
                LazyThreadSafetyMode.ExecutionAndPublication)).Value;
    }

    /// <summary>
    /// Builds the per-model run stack for the resolved backend: the managed
    /// LevelwiseGenerator contract stack, or a GPU decode adapter over this
    /// engine's owned compute context plus the VQ-VAE decoder that turns the
    /// run's own final latent into text.
    /// </summary>
    private ModelRun BuildRun(RegisteredModel model)
    {
        string tokenizerPath = Path.Combine(model.Directory, "tokenizer.safetensors");
        string generatorPath = Path.Combine(model.Directory, "generator.safetensors");
        NcmWeights weights = NcmWeights.Load(tokenizerPath, generatorPath);

        if (ResolvedBackend == BackendKind.Managed)
        {
            NextConceptTransformer transformer = new(weights);
            LevelwiseGenerator engine = new(
                weights.ToModelConfig(),
                new ManagedConceptGenerator(transformer),
                new ManagedResidualReconstruction(transformer),
                new ManagedTextDecoder(new NcmDecoder(weights)));
            return new ModelRun { Weights = weights, Engine = engine };
        }

        NcmDecoder decoder = new(weights);
        return ResolvedBackend switch
        {
            BackendKind.Cuda => new ModelRun
            {
                Weights = weights,
                CudaAdapter = new GpuDecodeAdapter(weights, (GpuComputeContext)_computeContext!),
                Decoder = decoder,
            },
            BackendKind.Rocm => new ModelRun
            {
                Weights = weights,
                RocmAdapter = new RocmDecodeAdapter(weights, (RocmComputeContext)_computeContext!),
                Decoder = decoder,
            },
            _ => throw new InvalidOperationException($"Backend '{ResolvedBackend}' has no run path."),
        };
    }

    /// <summary>Runs the monolithic GPU decode adapter and decodes its final latent.</summary>
    private static GpuRun RunGpu(ModelRun run, GenerationRequest request, CancellationToken cancellationToken)
    {
        // The GPU adapters are synchronous and monolithic — cancellation is
        // honored at the boundary, not mid-flight.
        cancellationToken.ThrowIfCancellationRequested();

        int[] prefix = request.PromptTokenIds?.ToArray() ?? [];
        Stopwatch stopwatch = Stopwatch.StartNew();
        NcmGenerationResult generated = run.CudaAdapter is not null
            ? run.CudaAdapter.Generate(prefix)
            : run.RocmAdapter!.Generate(prefix);

        // Stop after the final decode so the reported wall time covers the
        // whole run (review M1) — SynthesizeStats labels it as such.
        int[] tokenIds = DecodeFinalLatent(run, generated);
        stopwatch.Stop();
        return new GpuRun(SudokuText.Decode(tokenIds), tokenIds, generated.FlatCodes, stopwatch.Elapsed);
    }

    /// <summary>Decodes the GPU run's own final latent through the VQ-VAE decoder.</summary>
    private static int[] DecodeFinalLatent(ModelRun run, NcmGenerationResult generated)
    {
        NcmWeights weights = run.Weights;
        int finalStride = weights.ContextLength * weights.EmbedDimLatent;
        float[] finalLatent = new float[finalStride];
        Array.Copy(generated.Zhats, (weights.NumLevels - 1) * finalStride, finalLatent, 0, finalStride);
        return run.Decoder!.DecodeTokens(finalLatent);
    }

    /// <summary>Flattens the managed per-level draft codes into level order.</summary>
    private static int[] FlattenCodes(IReadOnlyList<LevelDraft> drafts)
    {
        int total = 0;
        foreach (LevelDraft draft in drafts)
        {
            total += draft.Codes.Count;
        }

        int[] flat = new int[total];
        int offset = 0;
        foreach (LevelDraft draft in drafts)
        {
            foreach (int code in draft.Codes)
            {
                flat[offset++] = code;
            }
        }

        return flat;
    }

    private static string FormatStats(GenerationStats stats) =>
        $"NFE {stats.GeneratorCalls} | TTFC {stats.TimeToFirstLevel.TotalMilliseconds:F1} ms | " +
        $"total {stats.Total.TotalMilliseconds:F1} ms | " +
        $"generator {stats.GeneratorMs:F1} ms | reconstruction {stats.ReconstructionMs:F1} ms | " +
        $"decoder {stats.DecoderMs:F1} ms";

    /// <summary>
    /// Loads every immediate subdirectory of <paramref name="modelsDirectory"/>
    /// that holds both checkpoint files, validating each through
    /// <see cref="NcmWeights.Load"/>. A directory missing either file is
    /// skipped silently; a corrupt one is skipped with a reason. Never throws.
    /// </summary>
    private static IReadOnlyList<RegisteredModel> ScanRegistry(string? modelsDirectory, List<string> skipped)
    {
        if (string.IsNullOrWhiteSpace(modelsDirectory))
        {
            return [];
        }

        string[] directories;
        try
        {
            directories = Directory.GetDirectories(modelsDirectory);
        }
        catch (Exception ex)
        {
            skipped.Add($"models directory '{modelsDirectory}' could not be enumerated: {ex.Message}");
            return [];
        }

        List<RegisteredModel> models = [];
        foreach (string directory in directories)
        {
            string id = Path.GetFileName(directory);
            string generatorPath = Path.Combine(directory, "generator.safetensors");
            string tokenizerPath = Path.Combine(directory, "tokenizer.safetensors");
            if (!File.Exists(generatorPath) || !File.Exists(tokenizerPath))
            {
                continue; // Missing pair — silent skip per the registry contract.
            }

            try
            {
                NcmWeights weights = NcmWeights.Load(tokenizerPath, generatorPath);
                models.Add(new RegisteredModel(
                    id,
                    directory,
                    weights.ToModelConfig(),
                    weights.Tokenizer.Count,
                    weights.Generator.Count));
            }
            catch (Exception ex)
            {
                skipped.Add($"'{id}': {ex.Message}");
            }
        }

        models.Sort((a, b) => string.CompareOrdinal(a.Id, b.Id));
        return models;
    }

    /// <summary>
    /// Resolves the backend per the options. Auto reuses GpuDetector's tested
    /// vendor priority (CUDA → ROCm) and verifies the winner by creating its
    /// compute context; an explicit Cuda/Rocm request falls back to Managed
    /// with the probe's reason recorded when the runtime is unavailable.
    /// Never throws.
    /// </summary>
    private static (BackendKind Backend, string? Reason, IDisposable? Context) ResolveBackend(EidosEngineOptions options)
    {
        int deviceIndex = options.DeviceIndex ?? 0;

        if (options.Backend == BackendKind.Managed)
        {
            return (BackendKind.Managed, null, null);
        }

        if (options.Backend == BackendKind.Auto)
        {
            IGpuRuntime? runtime = GpuDetector.PreferredRuntime;
            if (runtime is null)
            {
                return (BackendKind.Managed, "no GPU runtime detected — the CPU backend stays in charge", null);
            }

            return runtime.Vendor switch
            {
                GpuVendor.Cuda => TryCreateContext(BackendKind.Cuda, deviceIndex),
                GpuVendor.Rocm => TryCreateContext(BackendKind.Rocm, deviceIndex),
                _ => (BackendKind.Managed, $"preferred runtime reports vendor {runtime.Vendor}", null),
            };
        }

        // Explicit Cuda / Rocm: verify the runtime actually answers; fall back
        // to Managed with the probe's reason when it does not.
        return options.Backend switch
        {
            BackendKind.Cuda => TryCreateContext(BackendKind.Cuda, deviceIndex),
            BackendKind.Rocm => TryCreateContext(BackendKind.Rocm, deviceIndex),
            _ => (BackendKind.Managed, null, null),
        };
    }

    /// <summary>
    /// Creates the compute context for the requested GPU vendor. The TryCreate
    /// contracts never throw — a failure yields the Managed fallback plus the
    /// probe's reason text.
    /// </summary>
    private static (BackendKind Backend, string? Reason, IDisposable? Context) TryCreateContext(BackendKind kind, int deviceIndex)
    {
        if (kind == BackendKind.Cuda)
        {
            GpuComputeContext? cuda = GpuComputeContext.TryCreate(out string? cudaReason, deviceIndex);
            return cuda is not null
                ? (BackendKind.Cuda, null, cuda)
                : (BackendKind.Managed, cudaReason ?? "CUDA compute context could not be created", null);
        }

        if (kind == BackendKind.Rocm)
        {
            RocmComputeContext? rocm = RocmComputeContext.TryCreate(out string? rocmReason, deviceIndex);
            return rocm is not null
                ? (BackendKind.Rocm, null, rocm)
                : (BackendKind.Managed, rocmReason ?? "ROCm compute context could not be created", null);
        }

        return (BackendKind.Managed, "unsupported backend kind", null);
    }

    /// <summary>
    /// The per-model run stack built lazily on first use and shared by all
    /// concurrent sessions: either the managed LevelwiseGenerator contract
    /// stack, or a GPU decode adapter (plus the VQ-VAE decoder for the final
    /// latent) over this engine's owned compute context. Disposes the GPU
    /// adapter it owns; the managed stack and the weights need no disposal.
    /// </summary>
    private sealed class ModelRun : IDisposable
    {
        public required NcmWeights Weights { get; init; }
        public LevelwiseGenerator? Engine { get; init; }
        public GpuDecodeAdapter? CudaAdapter { get; init; }
        public RocmDecodeAdapter? RocmAdapter { get; init; }
        public NcmDecoder? Decoder { get; init; }

        public void Dispose()
        {
            CudaAdapter?.Dispose();
            RocmAdapter?.Dispose();
        }
    }

    /// <summary>The outcome of one monolithic GPU decode-adapter run.</summary>
    private sealed record GpuRun(string Text, int[] TokenIds, int[] Codes, TimeSpan Elapsed);
}
