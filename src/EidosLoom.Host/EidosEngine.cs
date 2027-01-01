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
/// (RunAsync / StreamAsync) arrive in task A1b.
/// </summary>
public sealed class EidosEngine : IDisposable
{
    private readonly IDisposable? _computeContext;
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

    /// <summary>Releases the compute context this engine owns, if any.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _computeContext?.Dispose();
    }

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
}