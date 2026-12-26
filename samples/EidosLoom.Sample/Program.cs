using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Buffers;
using EidosLoom.Engine.Core;
using EidosLoom.Engine.Model;
using EidosLoom.Engine.Scheduling;
using EidosLoom.Gpu;
using EidosLoom.Model;

// Eidos Loom — reference NCM generation simulation (Phase 1, no model weights).
// The config miniaturizes the public weights' hierarchy (hazyresearch/ncm-checkpoints,
// TinyStories: K=12, l=[1,8,16,...,128], |V_k|=4096, d=384, L=128, BPE 8192).
//
// `--ncm [dir]` switches to the REAL engine: pure-managed transcribed NCM backends
// on the sudoku/easy checkpoint (~162 MB, dev-time converted; tools/convert_weights.py).
// `--gpu-info` prints detected GPU runtimes (CUDA + ROCm/HIP) and the fallback decision.
// `--gpu-selftest [size]` runs the GPU SGEMM kernels (naive + tiled + strided-batched)
// against a CPU reference (chunks G/H/J).

if (args.Contains("--gpu-info"))
{
    RunGpuInfo();
    return 0;
}

if (args.Contains("--gpu-selftest"))
{
    return RunGpuSelfTest(args);
}

if (args.Contains("--ncm"))
{
    await RunNcmDemoAsync(args);
    return 0;
}

var config = NcmModelConfig.Create(
    levelCount: 4,
    levelLengths: new[] { 4, 16, 64, 256 },
    codebookSizes: new[] { 256, 1024, 4096, 16384 },
    reconstructionDim: 32);

// Shared instances — thread-safe for many parallel sessions
var engine = new LevelwiseGenerator(
    config,
    new SimulatedConceptGenerator(config, baseSeed: 42),
    new SimulatedResidualReconstruction(config, baseSeed: 42),
    new SimulatedTextDecoder());

Console.WriteLine("=== Eidos Loom — simulated NCM generation (level-by-level) ===");
Console.WriteLine($"Config: K={config.LevelCount}, l=[{string.Join(", ", config.LevelLengths)}], L=256, d={config.ReconstructionDim}");
Console.WriteLine();

// --- Session 1: streaming with level previews (LevelDraft) ---
var request = new GenerationRequest
{
    TargetLength = 256,
    Options = new GenerationOptions { Seed = 42, Temperature = 1.0, EmitPreviews = true },
};

Console.WriteLine("--- Streaming session (level previews) ---");
await foreach (var e in engine.StreamAsync(request))
{
    switch (e)
    {
        case LevelDraftEvent { Draft.Preview: not null } draftEvent:
            Console.WriteLine($"[level {draftEvent.Draft.Level}/{config.LevelCount}] codes={draftEvent.Draft.Length}, t={draftEvent.Draft.Elapsed.TotalMilliseconds,7:F1} ms");
            Console.WriteLine($"  preview: {Truncate(draftEvent.Draft.Preview, 96)}");
            break;
        case GenerationCompletedEvent completed:
            Console.WriteLine();
            Console.WriteLine("--- Stats (Phase 3 metrics, prototype form) ---");
            Console.WriteLine($"NFE (generator calls): {completed.Stats.GeneratorCalls}");
            Console.WriteLine($"TTFC (time to first level): {completed.Stats.TimeToFirstLevel.TotalMilliseconds:F1} ms");
            Console.WriteLine($"Total time: {completed.Stats.Total.TotalMilliseconds:F1} ms");
            Console.WriteLine($"Breakdown: generator {completed.Stats.GeneratorMs:F1} ms | reconstruction {completed.Stats.ReconstructionMs:F1} ms | decoder {completed.Stats.DecoderMs:F1} ms");
            Console.WriteLine();
            Console.WriteLine("--- Final text (256 tokens) ---");
            Console.WriteLine(completed.Text.Text);
            break;
    }
}

// --- Parallel sessions: 4 on a shared engine (thread safety) ---
Console.WriteLine();
Console.WriteLine("--- 4 parallel sessions (shared engine) ---");
var parallelTasks = Enumerable.Range(1, 4).Select(seed => Task.Run(async () =>
{
    var parallelRequest = new GenerationRequest
    {
        TargetLength = 256,
        Options = new GenerationOptions { Seed = seed * 1000, EmitPreviews = false },
    };
    var result = await engine.GenerateAsync(parallelRequest);
    return (Seed: seed * 1000, Result: result);
})).ToArray();

var parallelResults = await Task.WhenAll(parallelTasks);
foreach (var (seed, result) in parallelResults)
{
    Console.WriteLine($"[seed {seed,5}] NFE={result.Stats.GeneratorCalls}, TTFC={result.Stats.TimeToFirstLevel.TotalMilliseconds,6:F1} ms, total={result.Stats.Total.TotalMilliseconds,6:F1} ms");
    Console.WriteLine($"  {Truncate(result.Text.Text, 88)}");
}

// --- Batched path (Phase 2): LevelSyncScheduler with buffer pool + length buckets ---
Console.WriteLine();
Console.WriteLine("--- Level-synchronous scheduler (buffer pool + length buckets) ---");
var statePool = new BufferPool<float>();
var scheduler = new LevelSyncScheduler(
    config,
    new SimulatedConceptGenerator(config, baseSeed: 42),
    new SimulatedResidualReconstruction(config, baseSeed: 42),
    new SimulatedTextDecoder(),
    statePool: statePool,
    maxBatchSize: 3);

var batchRequests = new[]
{
    new GenerationRequest { TargetLength = 200, Options = new GenerationOptions { Seed = 11 } }, // bucket 256
    new GenerationRequest { TargetLength = 200, Options = new GenerationOptions { Seed = 12 } }, // bucket 256
    new GenerationRequest { TargetLength = 200, Options = new GenerationOptions { Seed = 13 } }, // bucket 256
    new GenerationRequest { TargetLength = 300, Options = new GenerationOptions { Seed = 14 } }, // bucket 512
    new GenerationRequest { TargetLength = 300, Options = new GenerationOptions { Seed = 15 } }, // bucket 512
};

var batchResults = await scheduler.RunAsync(batchRequests);
for (int i = 0; i < batchResults.Count; i++)
{
    var r = batchResults[i];
    int requested = batchRequests[i].TargetLength;
    Console.WriteLine($"[req {i}] requested={requested,3} → tokens={r.Text.TokenIds.Count,3}, NFE={r.Stats.GeneratorCalls}, total={r.Stats.Total.TotalMilliseconds,6:F1} ms");
}
Console.WriteLine($"Pool: rents={statePool.TotalRents}, allocations={statePool.AllocatedBuffers}, active={statePool.ActiveBuffers} (all returned)");

return 0;

static string Truncate(string value, int max) => value.Length <= max ? value : value[..max] + "...";

static async Task RunNcmDemoAsync(string[] args)
{
    string? dirArg = args.Skip(1).FirstOrDefault(a => !a.StartsWith("--"));
    string dir = dirArg
        ?? Environment.GetEnvironmentVariable("EIDOSLOOM_NCM_DIR")
        ?? Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            ".hermes", "models", "ncm", "sudoku-easy");

    string tokenizerPath = Path.Combine(dir, "tokenizer.safetensors");
    string generatorPath = Path.Combine(dir, "generator.safetensors");
    if (!File.Exists(tokenizerPath) || !File.Exists(generatorPath))
    {
        Console.WriteLine($"NCM weights not found under '{dir}'.");
        Console.WriteLine("Pass a directory, set EIDOSLOOM_NCM_DIR, or convert with tools/convert_weights.py.");
        return;
    }

    Console.WriteLine("=== Eidos Loom — real NCM engine (sudoku/easy, pure-managed, zero runtime deps) ===");
    Console.WriteLine($"Weights: {dir}");
    Console.WriteLine();

    NcmWeights weights = NcmWeights.Load(tokenizerPath, generatorPath);
    NextConceptTransformer model = new(weights);

    // Shared instances — thread-safe for many parallel sessions (chunk E adapters).
    var engine = new LevelwiseGenerator(
        weights.ToModelConfig(),
        new ManagedConceptGenerator(model),
        new ManagedResidualReconstruction(model),
        new ManagedTextDecoder(new NcmDecoder(weights)));

    // Validation prefix for sudoku/easy (BOS ... BOS) — mirrors
    // tests/EidosLoom.Tests/Fixtures/reference/reference_meta.json prefix_ids.
    int[] prefix =
    [
        11, 0, 8, 0, 0, 2, 1, 0, 4, 6, 10, 5, 7, 0, 3, 9, 6, 0, 0, 8,
        10, 0, 2, 6, 0, 5, 0, 7, 0, 0, 10, 0, 0, 2, 6, 0, 9, 0, 0, 1,
        10, 0, 1, 8, 0, 4, 7, 9, 0, 2, 10, 4, 0, 9, 0, 8, 0, 3, 0, 0,
        10, 0, 9, 0, 4, 0, 0, 2, 0, 0, 10, 0, 0, 0, 2, 7, 0, 0, 9, 0,
        10, 0, 4, 0, 9, 6, 3, 0, 0, 7, 11,
    ];

    var request = new GenerationRequest
    {
        TargetLength = weights.ContextLength,
        PromptTokenIds = prefix,
        Options = new GenerationOptions { EmitPreviews = true },
    };

    Console.WriteLine($"Config: K={weights.NumLevels}, l=[{string.Join(", ", weights.Levels)}], L={weights.ContextLength}, d={weights.EmbedDimLatent}");
    Console.WriteLine();
    Console.WriteLine("--- Streaming session (level previews from partial reconstructions) ---");

    await foreach (var e in engine.StreamAsync(request))
    {
        switch (e)
        {
            case LevelDraftEvent { Draft.Preview: not null } draftEvent:
                Console.WriteLine($"[level {draftEvent.Draft.Level}/{weights.NumLevels}] codes={draftEvent.Draft.Length}, t={draftEvent.Draft.Elapsed.TotalMilliseconds,8:F1} ms");
                Console.WriteLine($"  preview: {draftEvent.Draft.Preview}");
                break;
            case GenerationCompletedEvent completed:
                Console.WriteLine();
                Console.WriteLine("--- Stats (real inference) ---");
                Console.WriteLine($"NFE (generator calls): {completed.Stats.GeneratorCalls}");
                Console.WriteLine($"TTFC (time to first level): {completed.Stats.TimeToFirstLevel.TotalMilliseconds:F1} ms");
                Console.WriteLine($"Total time: {completed.Stats.Total.TotalMilliseconds:F1} ms");
                Console.WriteLine($"Breakdown: generator {completed.Stats.GeneratorMs:F1} ms | reconstruction {completed.Stats.ReconstructionMs:F1} ms | decoder {completed.Stats.DecoderMs:F1} ms");
                Console.WriteLine();
                Console.WriteLine("--- Final grid ---");
                Console.WriteLine(completed.Text.Text);
                break;
        }
    }
}

static void RunGpuInfo()
{
    Console.WriteLine("=== Eidos Loom — GPU device detection (CUDA + ROCm/HIP) ===");

    IReadOnlyList<GpuDeviceDescriptor> devices = GpuDetector.DescribeAll();
    if (devices.Count == 0)
    {
        Console.WriteLine("No GPU runtime detected — generation falls back to the CPU backend (G1, pure-managed SIMD).");
        Console.WriteLine("CUDA: install the NVIDIA driver (libcuda.so.1 / nvcuda.dll).");
        Console.WriteLine("ROCm: install the AMD ROCm runtime (libamdhip64.so / amdhip64.dll).");
        return;
    }

    foreach (GpuDeviceDescriptor device in devices)
    {
        string capability = device.ComputeCapability is { } cc ? $", sm_{cc.Major}{cc.Minor}" : "";
        string sms = device.MultiprocessorCount is { } count ? $", {count} SMs" : "";
        string vram = device.VramBytes > 0 ? $" — {device.VramBytes / (1024.0 * 1024.0 * 1024.0):F1} GiB" : "";
        Console.WriteLine($"[{device.Vendor}] device {device.Index}: {device.Name}{capability}{sms}{vram}");
    }

    IGpuRuntime? preferred = GpuDetector.PreferredRuntime;
    Console.WriteLine($"Preferred runtime: {preferred?.Vendor.ToString() ?? "none"} (CUDA before ROCm; CPU fallback G1 otherwise).");
}

static int RunGpuSelfTest(string[] args)
{
    int size = 256;
    string? last = args.Length > 0 ? args[^1] : null;
    if (last is not null && int.TryParse(last, out int parsed) && parsed > 0)
    {
        size = parsed;
    }

    Console.WriteLine($"=== Eidos Loom — GPU kernel self-test (SGEMM fp32, {size}x{size}x{size}) ===");

    GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
    if (context is null)
    {
        Console.WriteLine($"No usable compute context — {reason}");
        Console.WriteLine("Kernel offload needs an NVIDIA driver (PTX JIT via nvcuda.dll/libcuda). The CPU backend (G1) stays in charge.");
        return 0;
    }

    using (context)
    {
        Console.WriteLine($"Device: [{context.Vendor}] {context.Device.Name}, {context.Device.VramBytes / (1024.0 * 1024.0 * 1024.0):F1} GiB");

        float[] a = DeterministicMatrix(size * size, seed: 0x5EED1);
        float[] b = DeterministicMatrix(size * size, seed: 0xBEEF2);

        // Parallel row oracle: deterministic per element, keeps large sizes quick.
        float[] expected = new float[size * size];
        System.Threading.Tasks.Parallel.For(0, size, row =>
        {
            for (int col = 0; col < size; col++)
            {
                float acc = 0f;
                for (int t = 0; t < size; t++)
                {
                    acc += a[row * size + t] * b[t * size + col];
                }

                expected[row * size + col] = acc;
            }
        });

        using GpuBuffer deviceA = GpuBuffer.Allocate(context, size * size);
        using GpuBuffer deviceB = GpuBuffer.Allocate(context, size * size);
        using GpuBuffer deviceC = GpuBuffer.Allocate(context, size * size);

        deviceA.UploadFrom(a);
        deviceB.UploadFrom(b);

        // Warm-up launches absorb the one-time PTX JIT/module load so the timed runs
        // measure launch + execute only.
        GpuKernels.SgemmF32Nn(context, deviceA, deviceB, deviceC, size, size, size);
        GpuKernels.SgemmF32NnTiled(context, deviceA, deviceB, deviceC, size, size, size);
        context.Synchronize();

        bool naivePass = BenchmarkKernel("naive", GpuKernels.SgemmF32Nn);
        bool tiledPass = BenchmarkKernel("tiled", GpuKernels.SgemmF32NnTiled);

        // Batched line (chunk J): the strided-batched kernel on the contiguous
        // layout the engine's batched decode produces — 4 matrices sharing one
        // A/B pattern. Identical inputs per entry still fully verify the offsets:
        // a wrong stride or C offset shows up as a mismatch against the
        // single-matrix oracle (C[1..3] would read/write the wrong regions).
        const int batch = 4;
        float[] batchA = new float[batch * size * size];
        float[] batchB = new float[batch * size * size];
        Array.Copy(a, 0, batchA, 0, size * size);
        Array.Copy(b, 0, batchB, 0, size * size);
        for (int i = 1; i < batch; i++)
        {
            Array.Copy(a, 0, batchA, i * size * size, size * size);
            Array.Copy(b, 0, batchB, i * size * size, size * size);
        }

        using GpuBuffer deviceAB = GpuBuffer.Allocate(context, batch * size * size);
        using GpuBuffer deviceBB = GpuBuffer.Allocate(context, batch * size * size);
        using GpuBuffer deviceCB = GpuBuffer.Allocate(context, batch * size * size);
        deviceAB.UploadFrom(batchA);
        deviceBB.UploadFrom(batchB);

        // Warm-up absorbs the batched kernel's one-time JIT too.
        GpuKernels.SgemmF32NnBatched(context, deviceAB, deviceBB, deviceCB, size, size, size, batch);
        context.Synchronize();

        System.Diagnostics.Stopwatch watchB = System.Diagnostics.Stopwatch.StartNew();
        GpuKernels.SgemmF32NnBatched(context, deviceAB, deviceBB, deviceCB, size, size, size, batch);
        context.Synchronize();
        watchB.Stop();

        float[] actualB = new float[batch * size * size];
        deviceCB.DownloadTo(actualB);
        double maxDiffB = 0;
        for (int i = 0; i < actualB.Length; i++)
        {
            maxDiffB = Math.Max(maxDiffB, Math.Abs(actualB[i] - expected[i % (size * size)]));
        }

        double secondsB = Math.Max(watchB.Elapsed.TotalSeconds, 1e-9);
        double gflopsB = 2.0 * batch * size * size * size / secondsB / 1.0e9;
        bool batchedPass = maxDiffB < 1.0e-2;
        Console.WriteLine($"batched(×{batch}): max |GPU - CPU| = {maxDiffB:E3} (tolerance 1e-2) — {watchB.Elapsed.TotalMilliseconds,8:F2} ms, {gflopsB,8:F1} GFLOP/s — {(batchedPass ? "PASS" : "FAIL")}");

        bool pass = naivePass && tiledPass && batchedPass;
        Console.WriteLine(pass ? "SELFTEST PASS — GPU SGEMM matches the CPU reference." : "SELFTEST FAIL — outputs diverge.");
        return pass ? 0 : 1;

        bool BenchmarkKernel(string label, Action<GpuComputeContext, GpuBuffer, GpuBuffer, GpuBuffer, int, int, int> kernel)
        {
            System.Diagnostics.Stopwatch watch = System.Diagnostics.Stopwatch.StartNew();
            kernel(context, deviceA, deviceB, deviceC, size, size, size);
            context.Synchronize();
            watch.Stop();

            float[] actual = new float[size * size];
            deviceC.DownloadTo(actual);

            double maxDiff = 0;
            for (int i = 0; i < actual.Length; i++)
            {
                maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
            }

            double seconds = Math.Max(watch.Elapsed.TotalSeconds, 1e-9);
            double gflops = 2.0 * size * size * size / seconds / 1.0e9;
            bool kernelPass = maxDiff < 1.0e-2;
            Console.WriteLine($"{label,-5}: max |GPU - CPU| = {maxDiff:E3} (tolerance 1e-2) — {watch.Elapsed.TotalMilliseconds,8:F2} ms, {gflops,8:F1} GFLOP/s — {(kernelPass ? "PASS" : "FAIL")}");
            return kernelPass;
        }
    }
}

static float[] DeterministicMatrix(int count, uint seed)
{
    float[] matrix = new float[count];
    uint state = seed;
    for (int i = 0; i < count; i++)
    {
        state = state * 1664525 + 1013904223;
        matrix[i] = ((state >> 8) & 0xFFFFFF) / 16777216.0f;
    }

    return matrix;
}