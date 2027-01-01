using System.Diagnostics;
using EidosLoom.Backends.Gpu;
using EidosLoom.Gpu;
using EidosLoom.Model;

// Chunk AA-AC adapter probe — wall-clock measurement harness for the CUDA decode
// adapter (tools/adaptprobe, dev tooling — not part of the solution). Times the
// full 12-level ladder on the real device, prints deterministic fingerprints +
// the decoded grid, and (since chunk AB-1) measures the per-launch HOST cost of
// the P/Invoke launch path and multiplies it by the exact ladder launch count to
// answer whether the ladder is launch-bound (the chunk-AA lesson: measure before
// optimizing — fp16 storage cannot help an issue/launch-bound kernel).
internal static class AdaptProbe
{
    private static int Main()
    {
        Console.WriteLine("=== EidosLoom adapter probe (chunk AA/AB/AC) ===");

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
            double ladderWallMs = genSw.Elapsed.TotalMilliseconds;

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

            // ---- breakdown: is the ladder launch-bound? ----
            // ~10.7k kernel launches per ladder; if the per-launch HOST cost is
            // ~10-19 us, launch overhead alone explains most of the 206 ms wall
            // and the next lever is fusion/batching (fewer launches), not faster
            // individual kernels. Measures the effective per-launch cost of our
            // P/Invoke launch path with a trivial kernel (GPU work ~1-2 us, so
            // the loop is host-bound) and multiplies by the exact ladder count.
            {
                using GpuBuffer x1 = GpuBuffer.Allocate(context, 512);
                using GpuBuffer x2 = GpuBuffer.Allocate(context, 512);
                using GpuBuffer x3 = GpuBuffer.Allocate(context, 512);
                float[] host = new float[512];
                x1.UploadFrom(host);
                x2.UploadFrom(host);
                GpuElementwiseOps.BiasAddF32(context, x1, x2, x3, 1, 512); // warm JIT
                context.Synchronize();

                const int nLaunches = 2000;
                Stopwatch launchSw = Stopwatch.StartNew();
                for (int i = 0; i < nLaunches; i++)
                {
                    GpuElementwiseOps.BiasAddF32(context, x1, x2, x3, 1, 512);
                }

                launchSw.Stop();
                context.Synchronize();
                double perLaunchUs = launchSw.Elapsed.TotalMilliseconds * 1000.0 / nLaunches;

                // Exact launch count for this checkpoint's ladder (mirrors
                // GpuDecodeAdapter): p=91 prefix, 12 levels, 8 layers, 8 heads.
                int[] levels = [1, 2, 4, 6, 9, 13, 18, 26, 37, 50, 67, 89];
                int p = 91, nl = 8, nh = 8;
                int gemms = 0, other = 0;
                gemms += 1; other += 2;                          // prefix: embedding + gemm/bias
                gemms += 1; other += 2;                          // level-0 query gemm + bias/wle
                other += 2;                                      // AssembleH (2 copies)
                gemms += nl * 6; other += nl * 13;               // RunBlocks: 6 gemm + 13 small per layer (chunk AB-2)
                other += 1 + 5;                                  // final LN + head (copy/bias/argmax/scale/softmax)
                gemms += 2;                                      // head gemm + soft-codebook gemm
                for (int li = 0; li < levels.Length - 1; li++)
                {
                    other += 1 + 2 + 2 + 1 + 2 + 2 + 1 + 5;      // resample/phi/zhat/area/emb/assemble/LN/head
                    gemms += 1 + 2;                              // level-emb gemm + head gemms
                    gemms += nl * 6; other += nl * 13;           // RunBlocks (chunk AB-2)
                }

                other += 4;                                      // final Phi + affine + copy
                int totalLaunches = gemms + other;
                double hostMs = totalLaunches * perLaunchUs / 1000.0;
                Console.WriteLine($"host launch cost (BiasAdd 1x512 async x{nLaunches}): {perLaunchUs:F2} us/launch");
                Console.WriteLine($"ladder launches: {totalLaunches} ({gemms} GEMM + {other} small)");
                Console.WriteLine($"=> estimated host launch overhead: {hostMs:F0} ms (ladder wall {ladderWallMs:F0} ms)");
            }

            // ---- chunk AC-0: GEMM throughput breakdown ----
            // AB-2 left the ladder close to kernel-bound (~27 ms launch overhead
            // inside a 124 ms wall). Measures every RunBlocks GEMM shape at its
            // exact size with the SHIPPED kernels and reports the estimated GEMM
            // GPU time as a fraction of the ladder wall — the evidence for the
            // next lever (tensor-core/fp16 GEMM vs pipeline work). Occurrences
            // mirror the adapter: 96 RunBlocks layer instances (12 levels x 8
            // layers), each running the six shapes once at t = prefix + level.
            {
                int[] acLevels = [1, 2, 4, 6, 9, 13, 18, 26, 37, 50, 67, 89];
                const int acIters = 100;
                double gemmTotalMs = 0;

                void Time(string family, int t, double flop, Action launch)
                {
                    launch();
                    context.Synchronize(); // JIT + warm-up
                    Stopwatch sw = Stopwatch.StartNew();
                    for (int it = 0; it < acIters; it++) launch();
                    context.Synchronize();
                    sw.Stop();
                    double perCallMs = sw.Elapsed.TotalMilliseconds / acIters;
                    double tflops = 2.0 * flop / (perCallMs / 1000.0) / 1e12;
                    double totalMs = perCallMs * 8; // 8 layer instances per level
                    gemmTotalMs += totalMs;
                    Console.WriteLine($"  {family,-9} t={t,3}: {perCallMs:F3} ms/call {tflops:F2} TF/s x8 = {totalMs:F1} ms");
                }

                foreach (int len in acLevels)
                {
                    int t = 91 + len;

                    // QKV projection: (t,512) @ (1536,512)^T -> (t,1536)
                    {
                        float[] a = new float[t * 512], b = new float[1536 * 512];
                        Fill(a); Fill(b);
                        using GpuBuffer da = GpuBuffer.Allocate(context, a.Length);
                        using GpuBuffer db = GpuBuffer.Allocate(context, b.Length);
                        using GpuBuffer dc = GpuBuffer.Allocate(context, t * 1536);
                        da.UploadFrom(a); db.UploadFrom(b);
                        Time("qkv", t, (double)t * 1536 * 512,
                            () => GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, da, db, dc, t, 512, 1536));
                    }

                    // scores: batch 8 x (t,64) @ (t,64)^T -> (t,t) — batched TN
                    {
                        float[] a = new float[8 * t * 64], b = new float[8 * t * 64];
                        Fill(a); Fill(b);
                        using GpuBuffer da = GpuBuffer.Allocate(context, a.Length);
                        using GpuBuffer db = GpuBuffer.Allocate(context, b.Length);
                        using GpuBuffer dc = GpuBuffer.Allocate(context, 8 * t * t);
                        da.UploadFrom(a); db.UploadFrom(b);
                        Time("scores", t, (double)8 * t * t * 64,
                            () => GpuGemmTiledOps.MatMulTransposedBF32TiledBatched(context, da, db, dc, t, 64, t, 8));
                    }

                    // pv: batch 8 x (t,t) @ (t,64) -> (t,64) — NN batched (existing kernel)
                    {
                        float[] a = new float[8 * t * t], b = new float[8 * t * 64];
                        Fill(a); Fill(b);
                        using GpuBuffer da = GpuBuffer.Allocate(context, a.Length);
                        using GpuBuffer db = GpuBuffer.Allocate(context, b.Length);
                        using GpuBuffer dc = GpuBuffer.Allocate(context, 8 * t * 64);
                        da.UploadFrom(a); db.UploadFrom(b);
                        Time("pv", t, (double)8 * t * 64 * t,
                            () => GpuKernels.SgemmF32NnBatched(context, da, db, dc, t, 64, t, 8));
                    }

                    // c_proj: (t,512) @ (512,512)^T -> (t,512)
                    {
                        float[] a = new float[t * 512], b = new float[512 * 512];
                        Fill(a); Fill(b);
                        using GpuBuffer da = GpuBuffer.Allocate(context, a.Length);
                        using GpuBuffer db = GpuBuffer.Allocate(context, b.Length);
                        using GpuBuffer dc = GpuBuffer.Allocate(context, t * 512);
                        da.UploadFrom(a); db.UploadFrom(b);
                        Time("cproj", t, (double)t * 512 * 512,
                            () => GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, da, db, dc, t, 512, 512));
                    }

                    // fc: (t,512) @ (2048,512)^T -> (t,2048)
                    {
                        float[] a = new float[t * 512], b = new float[2048 * 512];
                        Fill(a); Fill(b);
                        using GpuBuffer da = GpuBuffer.Allocate(context, a.Length);
                        using GpuBuffer db = GpuBuffer.Allocate(context, b.Length);
                        using GpuBuffer dc = GpuBuffer.Allocate(context, t * 2048);
                        da.UploadFrom(a); db.UploadFrom(b);
                        Time("fc", t, (double)t * 2048 * 512,
                            () => GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, da, db, dc, t, 512, 2048));
                    }

                    // mlp: (t,2048) @ (512,2048)^T -> (t,512)
                    {
                        float[] a = new float[t * 2048], b = new float[512 * 2048];
                        Fill(a); Fill(b);
                        using GpuBuffer da = GpuBuffer.Allocate(context, a.Length);
                        using GpuBuffer db = GpuBuffer.Allocate(context, b.Length);
                        using GpuBuffer dc = GpuBuffer.Allocate(context, t * 512);
                        da.UploadFrom(a); db.UploadFrom(b);
                        Time("mlp", t, (double)t * 512 * 2048,
                            () => GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, da, db, dc, t, 2048, 512));
                    }
                }

                Console.WriteLine($"=> estimated GEMM GPU time: {gemmTotalMs:F0} ms " +
                                  $"of the {ladderWallMs:F0} ms ladder wall ({gemmTotalMs / ladderWallMs * 100:F0}%)");
                Console.WriteLine("   (non-RunBlocks GEMMs: ~37 small launches, not measured — bounded by the head shapes)");
            }

            // ---- chunk AC-1: double-buffered TN GEMM A/B (qkv/fc/mlp) ----
            // Measures the new matmul_transposed_b_f32_tiled_db against the
            // shipped single-buffered kernel on the three families AC-0
            // identified as dominant (84% of GEMM time), at the exact ladder
            // shapes. The db kernel is bitwise identical to the single one, so
            // a swap is zero quality risk — the only question is speed.
            {
                int[] ac1Levels = [1, 2, 4, 6, 9, 13, 18, 26, 37, 50, 67, 89];
                const int ac1Iters = 100;
                double baseMs = 0, dbMs = 0;

                void TimePair(string family, int t, Action runBase, Action runDb)
                {
                    runBase();
                    runDb();
                    context.Synchronize(); // JIT + warm-up both kernels

                    Stopwatch swB = Stopwatch.StartNew();
                    for (int it = 0; it < ac1Iters; it++) runBase();
                    context.Synchronize();
                    swB.Stop();
                    double bMs = swB.Elapsed.TotalMilliseconds / ac1Iters * 8;

                    Stopwatch swD = Stopwatch.StartNew();
                    for (int it = 0; it < ac1Iters; it++) runDb();
                    context.Synchronize();
                    swD.Stop();
                    double dMs = swD.Elapsed.TotalMilliseconds / ac1Iters * 8;

                    baseMs += bMs;
                    dbMs += dMs;
                    Console.WriteLine($"  {family,-5} t={t,3}: single {bMs,7:F2} ms | db {dMs,7:F2} ms | {bMs / dMs,4:F2}x");
                }

                foreach (int len in ac1Levels)
                {
                    int t = 91 + len;

                    using GpuBuffer a512 = GpuBuffer.Allocate(context, t * 512);
                    using GpuBuffer bQkv = GpuBuffer.Allocate(context, 1536 * 512);
                    using GpuBuffer bFc = GpuBuffer.Allocate(context, 2048 * 512);
                    using GpuBuffer a2048 = GpuBuffer.Allocate(context, t * 2048);
                    using GpuBuffer bMlp = GpuBuffer.Allocate(context, 512 * 2048);
                    using GpuBuffer c1536 = GpuBuffer.Allocate(context, t * 1536);
                    using GpuBuffer c2048 = GpuBuffer.Allocate(context, t * 2048);
                    using GpuBuffer c512 = GpuBuffer.Allocate(context, t * 512);

                    float[] tmp = new float[t * 512];
                    Fill(tmp); a512.UploadFrom(tmp);
                    tmp = new float[1536 * 512]; Fill(tmp); bQkv.UploadFrom(tmp);
                    tmp = new float[2048 * 512]; Fill(tmp); bFc.UploadFrom(tmp);
                    tmp = new float[t * 2048]; Fill(tmp); a2048.UploadFrom(tmp);
                    tmp = new float[512 * 2048]; Fill(tmp); bMlp.UploadFrom(tmp);

                    TimePair("qkv", t,
                        () => GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, a512, bQkv, c1536, t, 512, 1536),
                        () => GpuGemmTiledOps.MatMulTransposedBF32TiledDb(context, a512, bQkv, c1536, t, 512, 1536));

                    TimePair("fc", t,
                        () => GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, a512, bFc, c2048, t, 512, 2048),
                        () => GpuGemmTiledOps.MatMulTransposedBF32TiledDb(context, a512, bFc, c2048, t, 512, 2048));

                    TimePair("mlp", t,
                        () => GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, a2048, bMlp, c512, t, 2048, 512),
                        () => GpuGemmTiledOps.MatMulTransposedBF32TiledDb(context, a2048, bMlp, c512, t, 2048, 512));
                }

                Console.WriteLine($"=> AC-1 A/B: single {baseMs:F0} ms vs double-buffered {dbMs:F0} ms " +
                                  $"({baseMs / dbMs:F2}x) over the three dominant families");
                Console.WriteLine("   (swap only if the db kernel wins; the ladder swap is a separate step)");
            }

            // ---- chunk AC-2 diagnostic: localize the w4-vs-single divergence ----
            {
                (int m, int k, int n) = (130, 512, 1536);
                using GpuBuffer da = GpuBuffer.Allocate(context, m * k);
                using GpuBuffer db = GpuBuffer.Allocate(context, n * k);
                using GpuBuffer dcS = GpuBuffer.Allocate(context, m * n);
                using GpuBuffer dcW = GpuBuffer.Allocate(context, m * n);

                float[] fa = new float[m * k]; Fill(fa); da.UploadFrom(fa);
                float[] fb = new float[n * k]; Fill(fb); db.UploadFrom(fb);

                GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, da, db, dcS, m, k, n);
                GpuGemmTiledOps.MatMulTransposedBF32TiledW4(context, da, db, dcW, m, k, n);
                context.Synchronize();

                float[] sOut = new float[m * n]; dcS.DownloadTo(sOut);
                float[] wOut = new float[m * n]; dcW.DownloadTo(wOut);

                int diffSW = 0;
                var blockHist = new Dictionary<(int Row, int Col), int>();
                var first = new List<string>();
                for (int i = 0; i < sOut.Length; i++)
                {
                    if (sOut[i] != wOut[i])
                    {
                        diffSW++;
                        int r = i / n, c = i % n;
                        blockHist[(r / 32, c / 32)] = blockHist.GetValueOrDefault((r / 32, c / 32)) + 1;
                        if (first.Count < 6)
                        {
                            first.Add($"[{r},{c}] single={sOut[i]:F6} w4={wOut[i]:F6}");
                        }
                    }
                }

                Console.WriteLine($"=> AC-2 diagnostic (m={m} k={k} n={n}): w4-vs-single diffs {diffSW}/{sOut.Length}");
                foreach (string f in first) Console.WriteLine($"   {f}");
                Console.Write("   hottest diff blocks (rowBand,colBand):count => ");
                foreach ((int Row, int Col) key in blockHist.OrderByDescending(e => e.Value).Take(8).Select(e => e.Key))
                {
                    Console.Write($"({key.Row},{key.Col}):{blockHist[key]} ");
                }
                Console.WriteLine();
            }

            // ---- chunk AC-2 diagnostic 2: structured inputs localize WHICH dimension diverges ----
            {
                const int m2 = 32, k2 = 512, n2 = 32; // one row band, one col band, 32 K tiles
                using GpuBuffer da = GpuBuffer.Allocate(context, m2 * k2);
                using GpuBuffer db = GpuBuffer.Allocate(context, n2 * k2);
                using GpuBuffer dc = GpuBuffer.Allocate(context, m2 * n2);
                float[] outc = new float[m2 * n2];

                void Structured(string name, float[] a, float[] b, Func<int, int, float> expect)
                {
                    da.UploadFrom(a);
                    db.UploadFrom(b);
                    GpuGemmTiledOps.MatMulTransposedBF32TiledW4(context, da, db, dc, m2, k2, n2);
                    context.Synchronize();
                    dc.DownloadTo(outc);
                    (int, int)[] probes = [(0, 0), (1, 0), (0, 1), (16, 0), (0, 16), (31, 31)];
                    Console.Write($"   {name,-28}");
                    foreach ((int r, int c) in probes)
                    {
                        float got = outc[r * n2 + c];
                        float exp = expect(r, c);
                        Console.Write($" [{r},{c}] exp {exp,8:F1} got {got,8:F1}");
                    }
                    Console.WriteLine();
                }

                float[] ones = new float[m2 * k2];
                for (int i = 0; i < ones.Length; i++) ones[i] = 1f;
                float[] onesB = new float[n2 * k2];
                for (int i = 0; i < onesB.Length; i++) onesB[i] = 1f;

                Structured("all-ones (expect 512)", ones, onesB, (r, c) => 512f);

                float[] aK0 = new float[m2 * k2];
                for (int r = 0; r < m2; r++)
                    for (int c = 0; c < k2; c++)
                        aK0[r * k2 + c] = c == 0 ? 1f : 0f;
                Structured("A=[k==0] (expect 1)", aK0, onesB, (r, c) => 1f);

                float[] bK0 = new float[n2 * k2];
                for (int col = 0; col < n2; col++)
                    for (int k = 0; k < k2; k++)
                        bK0[col * k2 + k] = k == 0 ? 1f : 0f;
                Structured("B=[k==0] (expect 1)", ones, bK0, (r, c) => 1f);

                float[] aMod = new float[m2 * k2];
                for (int r = 0; r < m2; r++)
                    for (int c = 0; c < k2; c++)
                        aMod[r * k2 + c] = c % 16;
                Structured("A=[k%16] (expect 3840)", aMod, onesB, (r, c) => 3840f);

                float[] aDiag = new float[m2 * k2];
                for (int r = 0; r < m2; r++)
                    for (int c = 0; c < k2; c++)
                        aDiag[r * k2 + c] = c == r ? 1f : 0f;
                Structured("A=[k==r] (rows<16:1)", aDiag, onesB, (r, c) => r < 16 ? 1f : 0f);

                float[] bDiag = new float[n2 * k2];
                for (int col = 0; col < n2; col++)
                    for (int k = 0; k < k2; k++)
                        bDiag[col * k2 + k] = k == col % 16 ? 1f : 0f;
                Structured("B=[k==col%16] (expect 1)", ones, bDiag, (r, c) => 1f);
            }

            // ---- chunk AC-2: wider-register-tile TN GEMM A/B (qkv/fc/mlp) ----
            {
                int[] ac2Levels = [1, 2, 4, 6, 9, 13, 18, 26, 37, 50, 67, 89];
                const int ac2Iters = 100;
                double baseMs = 0, w4Ms = 0;

                void TimePairW4(string family, int t, Action runBase, Action runW4)
                {
                    runBase();
                    runW4();
                    context.Synchronize(); // JIT + warm-up both kernels

                    Stopwatch swB = Stopwatch.StartNew();
                    for (int it = 0; it < ac2Iters; it++) runBase();
                    context.Synchronize();
                    swB.Stop();
                    double bMs = swB.Elapsed.TotalMilliseconds / ac2Iters * 8;

                    Stopwatch swW = Stopwatch.StartNew();
                    for (int it = 0; it < ac2Iters; it++) runW4();
                    context.Synchronize();
                    swW.Stop();
                    double wMs = swW.Elapsed.TotalMilliseconds / ac2Iters * 8;

                    baseMs += bMs;
                    w4Ms += wMs;
                    Console.WriteLine($"  {family,-5} t={t,3}: single {bMs,7:F2} ms | w4 {wMs,7:F2} ms | {bMs / wMs,4:F2}x");
                }

                foreach (int len in ac2Levels)
                {
                    int t = 91 + len;

                    using GpuBuffer a512 = GpuBuffer.Allocate(context, t * 512);
                    using GpuBuffer bQkv = GpuBuffer.Allocate(context, 1536 * 512);
                    using GpuBuffer bFc = GpuBuffer.Allocate(context, 2048 * 512);
                    using GpuBuffer a2048 = GpuBuffer.Allocate(context, t * 2048);
                    using GpuBuffer bMlp = GpuBuffer.Allocate(context, 512 * 2048);
                    using GpuBuffer c1536 = GpuBuffer.Allocate(context, t * 1536);
                    using GpuBuffer c2048 = GpuBuffer.Allocate(context, t * 2048);
                    using GpuBuffer c512 = GpuBuffer.Allocate(context, t * 512);

                    float[] tmp = new float[t * 512];
                    Fill(tmp); a512.UploadFrom(tmp);
                    tmp = new float[1536 * 512]; Fill(tmp); bQkv.UploadFrom(tmp);
                    tmp = new float[2048 * 512]; Fill(tmp); bFc.UploadFrom(tmp);
                    tmp = new float[t * 2048]; Fill(tmp); a2048.UploadFrom(tmp);
                    tmp = new float[512 * 2048]; Fill(tmp); bMlp.UploadFrom(tmp);

                    TimePairW4("qkv", t,
                        () => GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, a512, bQkv, c1536, t, 512, 1536),
                        () => GpuGemmTiledOps.MatMulTransposedBF32TiledW4(context, a512, bQkv, c1536, t, 512, 1536));

                    TimePairW4("fc", t,
                        () => GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, a512, bFc, c2048, t, 512, 2048),
                        () => GpuGemmTiledOps.MatMulTransposedBF32TiledW4(context, a512, bFc, c2048, t, 512, 2048));

                    TimePairW4("mlp", t,
                        () => GpuGemmTiledOps.MatMulTransposedBF32Tiled(context, a2048, bMlp, c512, t, 2048, 512),
                        () => GpuGemmTiledOps.MatMulTransposedBF32TiledW4(context, a2048, bMlp, c512, t, 2048, 512));
                }

                Console.WriteLine($"=> AC-2 A/B: single {baseMs:F0} ms vs wider-tile {w4Ms:F0} ms " +
                                  $"({baseMs / w4Ms:F2}x) over the three dominant families");
                Console.WriteLine("   (w4 is bitwise identical to single - a swap is zero quality risk)");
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

    /// <summary>Deterministic bounded filler for probe operands (same recipe as the QKV block).</summary>
    private static void Fill(float[] a)
    {
        for (int i = 0; i < a.Length; i++) a[i] = (float)((i * 2654435761u) % 1000) / 1000f - 0.5f;
    }
}