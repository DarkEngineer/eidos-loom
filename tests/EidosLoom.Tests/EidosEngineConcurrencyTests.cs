using EidosLoom.Engine.Metrics;
using EidosLoom.Engine.Model;
using EidosLoom.Host;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Pillar 1 task A2 gate: the concurrency policy of the host facade. One
/// engine instance serves many concurrent sessions — bounded parallelism
/// (the MaxConcurrentRuns semaphore), named-run cancellation (BeginRun /
/// CancelRunAsync), cancel-not-drain disposal — and every completed run is
/// recorded (RunRecorder + EngineMeter). The managed facts join the "Ncm"
/// collection (the checkpoint loads once for the whole collection) and skip
/// when the local weights are absent.
/// </summary>
[Collection("Ncm")]
public sealed class EidosEngineConcurrencyTests
{
    private readonly NcmGenerationFixture _f;

    public EidosEngineConcurrencyTests(NcmGenerationFixture fixture) => _f = fixture;

    [Fact]
    public async Task ConcurrentRuns_AllComplete_UnderSemaphoreLimit()
    {
        if (!_f.Available)
        {
            return;
        }

        using EidosEngine engine = CreateManagedEngine(maxConcurrentRuns: 2);
        RegisteredModel model = Assert.Single(engine.Models);
        GenerationRequest request = NewRequest();

        // Six runs through a limit of two: the semaphore queues (never rejects),
        // every run completes, and every run reproduces the reference grid.
        // Concurrency itself is proven structurally (WaitAsync/Release around
        // the generation) and by CancelRun_StopsThatRun_OtherCompletes, where
        // two registered runs demonstrably progress at once.
        // Dispatched on the thread pool: the managed generator never suspends,
        // so direct calls would each run to completion before the next starts —
        // Task.Run makes the semaphore's queuing real (limit 2 → waves).
        List<Task<EidosGenerationResult>> tasks = [];
        for (int i = 0; i < 6; i++)
        {
            EidosRunHandle handle = engine.BeginRun($"conc-{i}");
            tasks.Add(Task.Run(() => engine.RunAsync(model.Id, request, handle)));
        }

        EidosGenerationResult[] results = await Task.WhenAll(tasks);
        foreach (EidosGenerationResult result in results)
        {
            Assert.Equal(_f.ReferenceCodesFlat!, result.Codes);
            Assert.Equal(_f.ReferenceGrid!, result.Text);
        }

        Assert.Equal(0, engine.ActiveRuns);
        Assert.Equal(6, engine.Recorder.Count);
    }

    [Fact]
    public async Task CancelRun_StopsThatRun_OtherCompletes()
    {
        if (!_f.Available)
        {
            return;
        }

        using EidosEngine engine = CreateManagedEngine(maxConcurrentRuns: 1);
        RegisteredModel model = Assert.Single(engine.Models);
        GenerationRequest request = NewRequest();

        // Warm the model stack synchronously (the build takes seconds and would
        // otherwise dominate the timing below); the runs themselves are ~0.3 s.
        await engine.RunAsync(model.Id, NewRequest());

        using EidosRunHandle doomed = engine.BeginRun("doomed");
        using EidosRunHandle survivor = engine.BeginRun("survivor");

        // Limit 1: survivor takes the only permit; doomed queues on the
        // semaphore. The managed generator checks its token per level, so a
        // cancelled token surfaces OperationCanceledException whether the run
        // is queued (WaitAsync) or mid-generation (level check) — either way.
        Task<EidosGenerationResult> survivorTask =
            Task.Run(() => engine.RunAsync(model.Id, request, survivor));
        await Task.Delay(50);
        Task<EidosGenerationResult> doomedTask =
            Task.Run(() => engine.RunAsync(model.Id, request, doomed));

        Assert.True(await engine.CancelRunAsync("doomed"));

        // Both interleavings surface cancellation: queued → the semaphore's
        // cancellation (TaskCanceledException, an OCE subclass); mid-generation
        // → a plain OCE from the per-level token check. ThrowsAny covers both.
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => doomedTask);

        EidosGenerationResult result = await survivorTask;
        Assert.Equal(_f.ReferenceCodesFlat!, result.Codes);
        Assert.Equal(_f.ReferenceGrid!, result.Text);

        // The cancelled run unregistered itself on the way out; the survivor
        // completed and unregistered too.
        Assert.Equal(0, engine.ActiveRuns);
    }

    [Fact]
    public async Task UnknownRunId_CancelReturnsFalse()
    {
        // Device-free: an empty registry (no weights needed) plus a registered
        // but unrun handle exercise the whole cancellation contract.
        using EidosEngine engine = EidosEngine.Create(new EidosEngineOptions
        {
            Backend = BackendKind.Managed,
            ModelsDirectory = ResolveScanRoot(), // null is fine — empty registry.
        });

        Assert.False(await engine.CancelRunAsync("no-such-run"));

        using EidosRunHandle idle = engine.BeginRun("idle");
        Assert.Equal(1, engine.ActiveRuns);
        Assert.True(await engine.CancelRunAsync("idle"));
        Assert.True(idle.Token.IsCancellationRequested);

        // Disposing the handle unregisters it — its id is no longer cancellable.
        idle.Dispose();
        Assert.Equal(0, engine.ActiveRuns);
        Assert.False(await engine.CancelRunAsync("idle"));

        // A duplicate live id is rejected with a message naming the id.
        using EidosRunHandle dup = engine.BeginRun("dup");
        InvalidOperationException duplicate = Assert.Throws<InvalidOperationException>(
            () => engine.BeginRun("dup"));
        Assert.Contains("dup", duplicate.Message);
        Assert.Equal(1, engine.ActiveRuns);
    }

    [Fact]
    public async Task Recorder_CapturesCompletedRun()
    {
        if (!_f.Available)
        {
            return;
        }

        using EidosEngine engine = CreateManagedEngine();
        RegisteredModel model = Assert.Single(engine.Models);

        Assert.Equal(0, engine.Recorder.Count);
        await engine.RunAsync(model.Id, NewRequest());

        Assert.Equal(1, engine.Recorder.Count);
        RunSnapshot snapshot = engine.Recorder.Snapshot();
        Assert.Equal(1, snapshot.Runs);
        Assert.True(snapshot.TotalMs.Max > 0);
        Assert.True(snapshot.Nfe.Max > 0); // NFE = generator calls; real on the managed path.
    }

    [Fact]
    public async Task Dispose_CancelsInFlightRuns()
    {
        if (!_f.Available)
        {
            return;
        }

        EidosEngine engine = CreateManagedEngine(maxConcurrentRuns: 2);
        RegisteredModel model = Assert.Single(engine.Models);

        // Warm the model stack synchronously (the build takes seconds and would
        // otherwise dominate the timing); the run itself is ~0.3 s and checks
        // its token at every level.
        await engine.RunAsync(model.Id, NewRequest());

        using EidosRunHandle handle = engine.BeginRun("in-flight");
        Task<EidosGenerationResult> run =
            Task.Run(() => engine.RunAsync(model.Id, NewRequest(), handle));

        // Let the run get mid-generation (50 ms into a ~300 ms run). The fact
        // assumes the run outlasts the 50 ms window (review M4): a host >6x
        // faster would complete the run first — the ActiveRuns assertion below
        // then fails LOUDLY (not silently), so the assumption stays visible.
        await Task.Delay(50);
        Assert.Equal(1, engine.ActiveRuns);
        Assert.False(handle.Token.IsCancellationRequested);

        // Cancel-not-drain: disposal cancels the in-flight run and returns
        // without waiting for it to unwind.
        engine.Dispose();

        Assert.True(handle.Token.IsCancellationRequested);

        // The cancelled run unwinds on its own — it surfaces cancellation,
        // never a hang. (The managed run stack needs no disposal, so the
        // unwinding run stays safe.)
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => run);
    }

    [Fact]
    public async Task Registry_NoLeakAfterCompletion()
    {
        if (!_f.Available)
        {
            return;
        }

        using EidosEngine engine = CreateManagedEngine(maxConcurrentRuns: 4);
        RegisteredModel model = Assert.Single(engine.Models);

        List<Task<EidosGenerationResult>> tasks = [];
        for (int i = 0; i < 3; i++)
        {
            tasks.Add(engine.RunAsync(model.Id, NewRequest(), engine.BeginRun($"leak-{i}")));
        }

        await Task.WhenAll(tasks);

        // Every completed run unregistered itself — the registry is empty.
        Assert.Equal(0, engine.ActiveRuns);
    }

    [Fact]
    public async Task Registry_UnknownModelRun_UnregistersHandle()
    {
        // Device-free: an empty registry makes every model id unknown, and the
        // unknown-id failure happens before any checkpoint is touched. A run
        // that fails pre-generation must still unregister its handle (review I1).
        using EidosEngine engine = EidosEngine.Create(new EidosEngineOptions
        {
            Backend = BackendKind.Managed,
            ModelsDirectory = ResolveScanRoot(), // null is fine — empty registry.
        });

        using EidosRunHandle handle = engine.BeginRun("orphan");
        GenerationRequest request = new() { TargetLength = 89, PromptTokenIds = [] };

        await Assert.ThrowsAsync<InvalidOperationException>(
            () => engine.RunAsync("no-such-model", request, handle));

        // The failed run unregistered itself — no leak, and the id is free again.
        Assert.Equal(0, engine.ActiveRuns);
        Assert.False(await engine.CancelRunAsync("orphan"));
    }

    /// <summary>
    /// Builds a facade pinned to the pure-managed backend over the local
    /// checkpoint, so the managed facts stay honest on GPU-equipped machines
    /// too. Caller disposes.
    /// </summary>
    private EidosEngine CreateManagedEngine(int maxConcurrentRuns = 4)
    {
        return EidosEngine.Create(new EidosEngineOptions
        {
            Backend = BackendKind.Managed,
            ModelsDirectory = ResolveScanRoot()!,
            MaxConcurrentRuns = maxConcurrentRuns,
        });
    }

    /// <summary>
    /// The models-directory scan root for the local checkpoint, or null when
    /// the checkpoint is unreachable (same resolution as the Ncm fixture and
    /// the A1b run tests).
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

    private GenerationRequest NewRequest() => new()
    {
        TargetLength = _f.Weights!.ContextLength,
        PromptTokenIds = _f.PrefixIds,
    };
}
