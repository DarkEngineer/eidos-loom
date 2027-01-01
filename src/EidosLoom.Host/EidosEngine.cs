using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using EidosLoom.Backends.Gpu;
using EidosLoom.Engine.Core;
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
/// </summary>
public sealed class EidosEngine : IDisposable
{
    private readonly IDisposable? _computeContext;
    private readonly ConcurrentDictionary<string, Lazy<ModelRun>> _runs = new(StringComparer.Ordinal);
    private bool _disposed;

    private EidosEngine(
        IReadOnlyList<RegisteredModel> models,
        IReadOnlyList<string> skipped,
        BackendKind resolvedBackend,
        string? backendReason,
        IDisposable? computeContext)
    {
        Models = models;
        Skipped = skipped;
        ResolvedBackend = resolvedBackend;
        BackendReason = backendReason;
        _computeContext = computeContext;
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
        return new EidosEngine(models, skipped, backend, reason, context);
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
        foreach (Lazy<ModelRun> run in _runs.Values)
        {
            if (run.IsValueCreated)
            {
                run.Value.Dispose();
            }
        }

        _computeContext?.Dispose();
    }

    /// <summary>
    /// Runs one full generation on the resolved backend and returns the unified
    /// result. The managed backend drives <see cref="LevelwiseGenerator"/> and
    /// fills Total/StatsText from its statistics; the GPU backends run the
    /// monolithic decode adapter, measure wall time in the facade, and leave
    /// StatsText null (the adapter exposes no phase breakdown — real GPU
    /// streaming arrives in task B3). An unknown modelId throws with the
    /// registered ids listed. Thread-safe: many concurrent calls share one
    /// engine, each build happens once per model.
    /// </summary>
    /// <param name="modelId">Id of a registered model (a checkpoint directory name).</param>
    /// <param name="request">Generation request; PromptTokenIds rides through to both backends.</param>
    /// <param name="cancellationToken">Cancels the run (managed path mid-flight; GPU path at the boundary).</param>
    /// <exception cref="InvalidOperationException">The modelId is not registered.</exception>
    /// <exception cref="ObjectDisposedException">The engine was disposed.</exception>
    public async Task<EidosGenerationResult> RunAsync(
        string modelId,
        GenerationRequest request,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(request);

        ModelRun run = GetOrCreateRun(modelId);

        if (run.Engine is not null)
        {
            GenerationResult result = await run.Engine
                .GenerateAsync(request, cancellationToken)
                .ConfigureAwait(false);

            return new EidosGenerationResult
            {
                ModelId = modelId,
                Backend = ResolvedBackend,
                Text = result.Text.Text,
                Codes = FlattenCodes(result.Drafts),
                Total = result.Stats.Total,
                StatsText = FormatStats(result.Stats),
            };
        }

        // The decode adapter is synchronous by design (device-verified path);
        // offload it so concurrent sessions do not pin caller threads.
        GpuRun gpu = await Task.Run(
            () => RunGpu(run, request, cancellationToken), cancellationToken);
        return new EidosGenerationResult
        {
            ModelId = modelId,
            Backend = ResolvedBackend,
            Text = gpu.Text,
            Codes = gpu.Codes,
            Total = gpu.Elapsed,
            StatsText = null, // The monolithic adapter exposes no phase breakdown (task B3).
        };
    }

    /// <summary>
    /// Streams generation events on the resolved backend. The managed backend
    /// delegates to <see cref="LevelwiseGenerator.StreamAsync"/> and yields the
    /// real per-level draft events plus the completed event. The GPU backends
    /// are monolithic today: the full generation runs first, then ONE completed
    /// event carrying the final text is yielded (task B3 adds real GPU
    /// streaming — the adapters are off-limits this task). Thread-safe.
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

        if (run.Engine is not null)
        {
            await foreach (GenerationEvent e in run.Engine
                .StreamAsync(request, cancellationToken)
                .ConfigureAwait(false))
            {
                yield return e;
            }

            yield break;
        }

        // The decode adapter is synchronous by design (device-verified path);
        // offload it so the first MoveNext does not block the consumer.
        GpuRun gpu = await Task.Run(
            () => RunGpu(run, request, cancellationToken), cancellationToken);
        yield return new GenerationCompletedEvent(
            new DecodedText(gpu.TokenIds, gpu.Text),
            new GenerationStats(
                GeneratorCalls: 0,
                ReconstructionCalls: 0,
                DecoderCalls: 0,
                TimeToFirstLevel: gpu.Elapsed,
                Total: gpu.Elapsed,
                GeneratorMs: 0,
                ReconstructionMs: 0,
                DecoderMs: 0));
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
        stopwatch.Stop();

        int[] tokenIds = DecodeFinalLatent(run, generated);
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