using EidosLoom.Backends.Gpu;
using EidosLoom.Engine.Model;
using EidosLoom.Gpu;
using EidosLoom.Host;
using EidosLoom.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Pillar 1 task A1b gate: the run surface of the host facade. One
/// RunAsync/StreamAsync call runs a generation on whatever backend the engine
/// resolved — managed contract stack or GPU decode adapter — routes the
/// request, maps the outcome into the unified <see cref="EidosGenerationResult"/>,
/// and stays deterministic for concurrent sessions on one engine. The managed
/// facts join the "Ncm" collection (the checkpoint loads once for the whole
/// collection) and skip when the local weights are absent; the GPU facts
/// device-gate the same way the decode-adapter tests do.
/// </summary>
[Collection("Ncm")]
public sealed class EidosEngineRunTests
{
    private readonly NcmGenerationFixture _f;

    public EidosEngineRunTests(NcmGenerationFixture fixture) => _f = fixture;

    [Fact]
    public async Task RunAsync_UnknownModel_ThrowsWithRegisteredIds()
    {
        // Device-free: a temp registry with no valid checkpoints yields an
        // empty registry; the error must name the unknown model and list what
        // IS registered ("none" here).
        string root = Path.Combine(Path.GetTempPath(), "eidos-loom-a1b-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            using EidosEngine engine = EidosEngine.Create(
                new EidosEngineOptions { Backend = BackendKind.Managed, ModelsDirectory = root });

            InvalidOperationException ex = await Assert.ThrowsAsync<InvalidOperationException>(
                () => engine.RunAsync("no-such-model", new GenerationRequest { TargetLength = 89 }));
            Assert.Contains("no-such-model", ex.Message);
            Assert.Contains("Registered models", ex.Message);
            Assert.Contains("none", ex.Message);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }

        // When the local checkpoint is reachable, the listing must name it.
        string? scanRoot = ResolveScanRoot();
        if (scanRoot is null)
        {
            return;
        }

        using EidosEngine populated = EidosEngine.Create(
            new EidosEngineOptions { Backend = BackendKind.Managed, ModelsDirectory = scanRoot });
        Assert.NotEmpty(populated.Models);

        InvalidOperationException listed = await Assert.ThrowsAsync<InvalidOperationException>(
            () => populated.RunAsync("no-such-model", new GenerationRequest { TargetLength = 89 }));
        Assert.Contains("no-such-model", listed.Message);
        foreach (RegisteredModel model in populated.Models)
        {
            Assert.Contains(model.Id, listed.Message);
        }
    }

    [Fact]
    public async Task RunAsync_ManagedBackend_ProducesReferenceGrid()
    {
        if (!_f.Available)
        {
            return;
        }

        using EidosEngine engine = CreateManagedEngine();
        RegisteredModel model = Assert.Single(engine.Models);

        EidosGenerationResult result = await engine.RunAsync(model.Id, NewRequest());

        Assert.Equal(_f.ReferenceCodesFlat!, result.Codes);
        Assert.Equal(322, result.Codes.Count);
        Assert.Equal(_f.ReferenceGrid!, result.Text);
        Assert.Equal(BackendKind.Managed, result.Backend);
        Assert.NotNull(result.Total);
        Assert.True(result.Total!.Value > TimeSpan.Zero);
        Assert.False(string.IsNullOrWhiteSpace(result.StatsText));
    }

    [Fact]
    public async Task StreamAsync_ManagedBackend_YieldsCompletedWithText()
    {
        if (!_f.Available)
        {
            return;
        }

        using EidosEngine engine = CreateManagedEngine();
        RegisteredModel model = Assert.Single(engine.Models);

        List<GenerationEvent> events = [];
        await foreach (GenerationEvent e in engine.StreamAsync(model.Id, NewRequest()))
        {
            events.Add(e);
        }

        // Level drafts stream as they complete; exactly one completed event
        // closes the run.
        Assert.NotEmpty(events.OfType<LevelDraftEvent>());
        GenerationCompletedEvent completed = Assert.Single(events.OfType<GenerationCompletedEvent>());
        Assert.False(string.IsNullOrWhiteSpace(completed.Text.Text));
        Assert.Equal(_f.ReferenceGrid!, completed.Text.Text);

        // Determinism across entry points: the streamed final text equals the
        // non-streaming run's text for the same request.
        EidosGenerationResult run = await engine.RunAsync(model.Id, NewRequest());
        Assert.Equal(run.Text, completed.Text.Text);
    }

    [Fact]
    public async Task RunAsync_TwoConcurrentCalls_SameSeedSameCodes()
    {
        if (!_f.Available)
        {
            return;
        }

        using EidosEngine engine = CreateManagedEngine();
        RegisteredModel model = Assert.Single(engine.Models);

        // The managed NCM path is greedy and deterministic by construction (the
        // seed is backend-dependent and unused there), so two concurrent runs
        // on one shared engine must agree — and reproduce the reference.
        GenerationRequest request = NewRequest(seed: 7);
        EidosGenerationResult[] results = await Task.WhenAll(
            engine.RunAsync(model.Id, request),
            engine.RunAsync(model.Id, request));

        foreach (EidosGenerationResult result in results)
        {
            Assert.Equal(_f.ReferenceCodesFlat!, result.Codes);
            Assert.Equal(_f.ReferenceGrid!, result.Text);
        }

        Assert.Equal(results[0].Codes, results[1].Codes);
    }

    [Fact]
    public async Task RunAsync_GpuBackend_MatchesAdapterGenerate()
    {
        if (!_f.Available)
        {
            return;
        }

        using EidosEngine engine = EidosEngine.Create(
            new EidosEngineOptions { ModelsDirectory = ResolveScanRoot()! });
        if (engine.ResolvedBackend is not (BackendKind.Cuda or BackendKind.Rocm))
        {
            return; // No GPU runtime on this host — the facade resolved the CPU fallback.
        }

        NcmGenerationResult? direct = TryRunAdapterDirect(engine.ResolvedBackend);
        if (direct is null)
        {
            return; // The device stopped answering between Create and the compare.
        }

        RegisteredModel model = Assert.Single(engine.Models);
        EidosGenerationResult result = await engine.RunAsync(model.Id, NewRequest());

        Assert.Equal(engine.ResolvedBackend, result.Backend);
        Assert.Equal(direct.FlatCodes, result.Codes);
    }

    [Fact]
    public async Task StreamAsync_GpuBackend_YieldsSingleCompletedEvent()
    {
        if (!_f.Available)
        {
            return;
        }

        using EidosEngine engine = EidosEngine.Create(
            new EidosEngineOptions { ModelsDirectory = ResolveScanRoot()! });
        if (engine.ResolvedBackend is not (BackendKind.Cuda or BackendKind.Rocm))
        {
            return; // No GPU runtime on this host — the facade resolved the CPU fallback.
        }

        RegisteredModel model = Assert.Single(engine.Models);
        List<GenerationEvent> events = [];
        await foreach (GenerationEvent e in engine.StreamAsync(model.Id, NewRequest()))
        {
            events.Add(e);
        }

        // The GPU adapters are monolithic today (task B3 adds real GPU
        // streaming): one run yields exactly one completed event carrying the
        // final text — which must be the committed reference grid.
        Assert.Single(events);
        GenerationCompletedEvent completed = Assert.Single(events.OfType<GenerationCompletedEvent>());
        Assert.Equal(_f.ReferenceGrid!, completed.Text.Text);
    }

    /// <summary>
    /// Builds a facade pinned to the pure-managed backend over the local
    /// checkpoint, so the managed facts stay honest on GPU-equipped machines
    /// too. Caller disposes.
    /// </summary>
    private EidosEngine CreateManagedEngine()
    {
        return EidosEngine.Create(new EidosEngineOptions
        {
            Backend = BackendKind.Managed,
            ModelsDirectory = ResolveScanRoot()!,
        });
    }

    /// <summary>
    /// The models-directory scan root for the local checkpoint, or null when
    /// the checkpoint is unreachable (same resolution as the Ncm fixture).
    /// </summary>
    private static string? ResolveScanRoot()
    {
        string modelsDir = Environment.GetEnvironmentVariable("EIDOSLOOM_NCM_DIR")
            ?? Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                ".hermes", "models", "ncm", "sudoku-easy");
        if (!File.Exists(Path.Combine(modelsDir, "generator.safetensors"))
            || !File.Exists(Path.Combine(modelsDir, "tokenizer.safetensors")))
        {
            return null;
        }

        return Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(modelsDir));
    }

    private GenerationRequest NewRequest(int? seed = null) => new()
    {
        TargetLength = _f.Weights!.ContextLength,
        PromptTokenIds = _f.PrefixIds,
        Options = new GenerationOptions { Seed = seed },
    };

    /// <summary>
    /// Runs the decode adapter directly (own compute context, same weights and
    /// prefix) as the comparison reference for the facade GPU facts; null when
    /// the device no longer answers (gate-skip, mirroring the adapter tests).
    /// </summary>
    private NcmGenerationResult? TryRunAdapterDirect(BackendKind backend)
    {
        NcmWeights weights = _f.Weights!;
        if (backend == BackendKind.Cuda)
        {
            GpuComputeContext? context = GpuComputeContext.TryCreate(out string? cudaReason);
            if (context is null)
            {
                Assert.False(string.IsNullOrEmpty(cudaReason));
                return null;
            }

            using (context)
            {
                using GpuDecodeAdapter adapter = new(weights, context);
                return adapter.Generate(_f.PrefixIds);
            }
        }

        RocmComputeContext? rocm = RocmComputeContext.TryCreate(out string? rocmReason);
        if (rocm is null)
        {
            Assert.False(string.IsNullOrEmpty(rocmReason));
            return null;
        }

        using (rocm)
        {
            using RocmDecodeAdapter adapter = new(weights, rocm);
            return adapter.Generate(_f.PrefixIds);
        }
    }
}