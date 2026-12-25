using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Buffers;
using EidosLoom.Engine.Core;
using EidosLoom.Engine.Model;
using EidosLoom.Engine.Scheduling;

// Eidos Loom — reference NCM generation simulation (Phase 1, no model weights).
// The config miniaturizes the public weights' hierarchy (hazyresearch/ncm-checkpoints,
// TinyStories: K=12, l=[1,8,16,...,128], |V_k|=4096, d=384, L=128, BPE 8192).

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

static string Truncate(string value, int max) => value.Length <= max ? value : value[..max] + "...";