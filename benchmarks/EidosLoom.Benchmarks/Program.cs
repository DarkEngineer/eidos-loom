using BenchmarkDotNet.Running;
using EidosLoom.Benchmarks;

// Phase 3 benchmark harness (see docs/benchmarks.md). Examples:
//   dotnet run -c Release                          # full matrix
//   dotnet run -c Release -- --filter '*Update*'
//   dotnet run -c Release -- --job Dry             # smoke run
//   dotnet run -c Release -- --stats               # RunRecorder p50/p95/p99 demo
if (args.Contains("--stats"))
{
    StatsDemo.Run();
    return;
}

BenchmarkSwitcher.FromAssembly(typeof(GenerationBenchmarks).Assembly).Run(args);