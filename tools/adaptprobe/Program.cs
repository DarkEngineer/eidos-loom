using System.Diagnostics;
using EidosLoom.Backends.Gpu;
using EidosLoom.Gpu;
using EidosLoom.Model;

// Chunk AA pre-flight probe (throwaway dev tool, not part of the solution).
// Times the CUDA decode adapter's full 12-level ladder on the real device.
// Resolves the xUnit "[1 s]" timing question: a ~74 GFLOP ladder cannot fit in
// 1 s on an RTX 3060 (fp32 peak ~11 TFLOP/s, naive kernels far below), so
// either the gated fact no-ops or the FLOP model is wrong. This prints the
// wall time directly — no test framework, no fixture in the loop.
internal static class AdaptProbe
{
    private static int Main()
    {
        Console.WriteLine("=== EidosLoom adapter probe (chunk AA pre-flight) ===");

        string modelsDir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            ".hermes", "models", "ncm", "sudoku-easy");
        string tokenizerPath = Path.Combine(modelsDir, "tokenizer.safetensors");
        string generatorPath = Path.Combine(modelsDir, "generator.safetensors");
        if (!File.Exists(tokenizerPath) || !File.Exists(generatorPath))
        {
            Console.WriteLine($"weights not found under {modelsDir}");
            return 1;
        }

        Stopwatch total = Stopwatch.StartNew();
        NcmWeights w = NcmWeights.Load(tokenizerPath, generatorPath);
        Console.WriteLine($"weights loaded in {total.ElapsedMilliseconds} ms: " +
                          $"{w.NumLevels} levels, {w.TargetPositions} positions, prefix {w.PrefixLen}, " +
                          $"{w.NumLayers} layers, mlp {w.MlpHidden}");

        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Console.WriteLine($"TryCreate FAILED (no CUDA runtime/device): {reason}");
            return 1;
        }

        using (context)
        {
            Console.WriteLine($"TryCreate OK - Vendor = {context.Vendor}");

            // The reference prefix (from the test fixture metadata when present);
            // any valid prefix times the same shapes, so fall back to zeros.
            int[] prefix = LoadPrefix(w.PrefixLen);
            Console.WriteLine($"prefix: {(prefix == null ? "synthetic zeros" : "reference fixture")}");

            Stopwatch ctorSw = Stopwatch.StartNew();
            using GpuDecodeAdapter adapter = new(w, context);
            ctorSw.Stop();
            Console.WriteLine($"adapter ctor (weight upload): {ctorSw.ElapsedMilliseconds} ms");

            NcmGenerationResult result;
            Stopwatch genSw = Stopwatch.StartNew();
            result = adapter.Generate(prefix ?? new int[w.PrefixLen]);
            genSw.Stop();
            Console.WriteLine($">>> Generate (full 12-level ladder): {genSw.ElapsedMilliseconds} ms <<<");

            // Proof the ladder really ran: deterministic fingerprints + the
            // decoded grid (compare against the committed reference when the
            // real prefix was used).
            Console.WriteLine($"codes[0..9]: {string.Join(",", result.FlatCodes.Take(10))}");
            Console.WriteLine($"zhats[0..3]: {string.Join(",", result.Zhats.Take(4).Select(z => z.ToString("E3")))}");

            NcmDecoder decoder = new(w);
            int finalStride = w.ContextLength * w.EmbedDimLatent;
            float[] finalLatent = new float[finalStride];
            Array.Copy(result.Zhats, (w.NumLevels - 1) * finalStride, finalLatent, 0, finalStride);
            string grid = SudokuText.Decode(decoder.DecodeTokens(finalLatent));
            Console.WriteLine($"grid: {grid}");
            Console.WriteLine($"expected reference grid: 983721546|574396128|126854739|752639481|318547962|469182375|697418253|831275694|245963817");
            Console.WriteLine($"grid match: {(prefix != null && grid == "983721546|574396128|126854739|752639481|318547962|469182375|697418253|831275694|245963817" ? "YES (reference prefix)" : "n/a (synthetic prefix — grid differs by design)")}");

            Console.WriteLine($"total: {total.ElapsedMilliseconds} ms");

            // Single-GEMM ground truth: the QKV projection shape at mid-ladder
            // t. Resolves the TFLOP/s question — if the naive kernel really runs
            // at ~90 TFLOP/s the FLOP model needs revisiting; if it runs at a
            // plausible 2-10 TFLOP/s, the 836 ms ladder cannot contain 78 GFLOP.
            {
                const int m = 130, k = 512, n = 1536;
                float[] a = new float[m * k];
                float[] b = new float[n * k];
                for (int i = 0; i < a.Length; i++) a[i] = (float)((i * 2654435761u) % 1000) / 1000f - 0.5f;
                for (int i = 0; i < b.Length; i++) b[i] = (float)((i * 40503u) % 1000) / 1000f - 0.5f;

                using GpuBuffer da = GpuBuffer.Allocate(context, a.Length);
                da.UploadFrom(a);
                using GpuBuffer db = GpuBuffer.Allocate(context, b.Length);
                db.UploadFrom(b);
                using GpuBuffer dc = GpuBuffer.Allocate(context, m * n);

                GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, da, db, dc, m, k, n);
                context.Synchronize(); // JIT + warm-up

                const int iters = 200;
                Stopwatch gemmSw = Stopwatch.StartNew();
                for (int it = 0; it < iters; it++)
                {
                    GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, da, db, dc, m, k, n);
                }

                context.Synchronize();
                gemmSw.Stop();
                double perCallMs = gemmSw.Elapsed.TotalMilliseconds / iters;
                double flop = 2.0 * m * n * k;
                Console.WriteLine($"QKV GEMM (m={m} k={k} n={n}, {iters} iters): {perCallMs:F3} ms/call " +
                                  $"=> {flop / (perCallMs / 1000.0) / 1e12:F2} TFLOP/s effective " +
                                  $"(RTX 3060 Laptop fp32 peak ~11-13)");
            }
        }

        return 0;
    }

    /// <summary>The reference prefix from the test fixture metadata, or null when absent.</summary>
    private static int[]? LoadPrefix(int prefixLen)
    {
        // The test assembly's output dir carries the committed reference fixtures.
        string[] candidates =
        [
            Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..",
                "tests", "EidosLoom.Tests", "bin", "Debug", "net11.0",
                "Fixtures", "reference", "reference_meta.json"),
            Path.Combine(AppContext.BaseDirectory, "Fixtures", "reference", "reference_meta.json"),
        ];

        foreach (string path in candidates)
        {
            if (File.Exists(path))
            {
                using System.Text.Json.JsonDocument doc =
                    System.Text.Json.JsonDocument.Parse(File.ReadAllText(path));
                int[] ids = doc.RootElement.GetProperty("prefix_ids")
                    .EnumerateArray().Select(e => e.GetInt32()).ToArray();
                if (ids.Length == prefixLen)
                {
                    return ids;
                }
            }
        }

        return null;
    }
}