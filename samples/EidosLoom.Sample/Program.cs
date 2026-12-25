using System.Diagnostics;
using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Core;
using EidosLoom.Engine.Model;

// Eidos Loom — referencyjna symulacja generowania NCM (Faza 1, bez wag modelu).
// Konfiguracja miniaturyzuje hierarchię publicznych wag (hazyresearch/ncm-checkpoints,
// TinyStories: K=12, l=[1,8,16,...,128], |V_k|=4096, d=384, L=128, BPE 8192).

var config = NcmModelConfig.Create(
    levelCount: 4,
    levelLengths: new[] { 4, 16, 64, 256 },
    codebookSizes: new[] { 256, 1024, 4096, 16384 },
    reconstructionDim: 32);

// Współdzielone instancje — thread-safe dla wielu równoległych sesji
var engine = new LevelwiseGenerator(
    config,
    new SimulatedConceptGenerator(config, baseSeed: 42),
    new SimulatedResidualReconstruction(config, baseSeed: 42),
    new SimulatedTextDecoder());

Console.WriteLine("=== Eidos Loom — symulowana generacja NCM (level-by-level) ===");
Console.WriteLine($"Konfiguracja: K={config.LevelCount}, l=[{string.Join(", ", config.LevelLengths)}], L=256, d={config.ReconstructionDim}");
Console.WriteLine();

// --- Sesja 1: strumieniowanie z podglądami poziomów (LevelDraft) ---
var request = new GenerationRequest
{
    TargetLength = 256,
    Options = new GenerationOptions { Seed = 42, Temperature = 1.0, EmitPreviews = true },
};

Console.WriteLine("--- Sesja strumieniowa (podglądy poziomów) ---");
await foreach (var e in engine.StreamAsync(request))
{
    switch (e)
    {
        case LevelDraftEvent { Draft.Preview: not null } draftEvent:
            Console.WriteLine($"[poziom {draftEvent.Draft.Level}/{config.LevelCount}] kody={draftEvent.Draft.Length}, t={draftEvent.Draft.Elapsed.TotalMilliseconds,7:F1} ms");
            Console.WriteLine($"  podglad: {Truncate(draftEvent.Draft.Preview, 96)}");
            break;
        case GenerationCompletedEvent completed:
            Console.WriteLine();
            Console.WriteLine("--- Statystyki (metryki Fazy 3 w formie prototypowej) ---");
            Console.WriteLine($"NFE (wywolania generatora): {completed.Stats.GeneratorCalls}");
            Console.WriteLine($"TTFC (czas do pierwszego poziomu): {completed.Stats.TimeToFirstLevel.TotalMilliseconds:F1} ms");
            Console.WriteLine($"Czas calkowity: {completed.Stats.Total.TotalMilliseconds:F1} ms");
            Console.WriteLine($"Rozbicie: generator {completed.Stats.GeneratorMs:F1} ms | rekonstrukcja {completed.Stats.ReconstructionMs:F1} ms | dekoder {completed.Stats.DecoderMs:F1} ms");
            Console.WriteLine();
            Console.WriteLine("--- Finalny tekst (256 tokenow) ---");
            Console.WriteLine(completed.Text.Text);
            break;
    }
}

// --- Sesje rownolegle: 4 na wspoldzielonym silniku (thread-safety) ---
Console.WriteLine();
Console.WriteLine("--- 4 sesje rownolegle (wspoldzieleny silnik) ---");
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

static string Truncate(string value, int max) => value.Length <= max ? value : value[..max] + "...";