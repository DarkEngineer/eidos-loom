using EidosLoom.Backends.Managed.Tensors;
using EidosLoom.Gpu;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk AB-1 — CUDA parity for the fused attention-prep kernel: the per-head
/// gather + q/k RMSNorm + rope sequence (7 launches per head, 56 per layer —
/// the launch-count driver of the decode ladder, measured at 13.25 us/launch)
/// collapses into ONE launch. The kernel mirrors the shipped rmsnorm_f32 and
/// rope_apply semantics exactly (y = x/sqrt(mean(x^2)+eps)*w; split-half rope
/// rotation) and composes them against the managed oracles (NormOps.RmsNorm +
/// RopeOps.Apply) per head. Output layout is head-major: (nh, t, hd) so the
/// per-head scores/pv GEMMs keep reading contiguous (t, hd) operands.
/// </summary>
public class GpuCudaAttentionPrepTests
{
    [Fact]
    public void QkvPrepF32_MatchesManagedKernel_WhenAvailable()
    {
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            // Checkpoint constants (sudoku/easy): g=512, hd=64, nh=8. Rows cover
            // the ladder's small/mid/large sequences (t = prefix + level length).
            const int g = 512, hd = 64, nh = 8;
            const float eps = 1e-6f;
            int[] rows = [92, 130, 180];

            foreach (int t in rows)
            {
                float[] qkv = DeterministicMatrix(t * 3 * g, seed: (uint)(11 + t));
                float[] qnW = DeterministicMatrix(hd, seed: 101u);
                float[] knW = DeterministicMatrix(hd, seed: 202u);

                int[] positions = new int[t];
                for (int i = 0; i < t; i++)
                {
                    positions[i] = i;
                }

                float[] cos = new float[t * hd];
                float[] sin = new float[t * hd];
                RopeOps.BuildTables(positions, hd, 10000f, cos, sin);

                // Managed oracle per head: slice -> RmsNorm -> rope (q, k); v is a plain gather.
                float[] qRotExp = new float[nh * t * hd];
                float[] kRotExp = new float[nh * t * hd];
                float[] vExp = new float[nh * t * hd];
                float[] qRows = new float[t * hd];
                float[] kRows = new float[t * hd];
                float[] qNormed = new float[t * hd];
                float[] kNormed = new float[t * hd];
                float[] ropeOut = new float[t * hd];
                for (int h = 0; h < nh; h++)
                {
                    for (int r = 0; r < t; r++)
                    {
                        Array.Copy(qkv, r * 3 * g + h * hd, qRows, r * hd, hd);
                        Array.Copy(qkv, r * 3 * g + g + h * hd, kRows, r * hd, hd);
                        Array.Copy(qkv, r * 3 * g + 2 * g + h * hd, vExp, (h * t + r) * hd, hd);
                    }

                    NormOps.RmsNorm(qRows, qNormed, t, hd, qnW, eps);
                    RopeOps.Apply(qNormed, t, hd, cos, sin, ropeOut);
                    Array.Copy(ropeOut, 0, qRotExp, h * t * hd, t * hd);

                    NormOps.RmsNorm(kRows, kNormed, t, hd, knW, eps);
                    RopeOps.Apply(kNormed, t, hd, cos, sin, ropeOut);
                    Array.Copy(ropeOut, 0, kRotExp, h * t * hd, t * hd);
                }

                using GpuBuffer dQkv = GpuBuffer.Allocate(context, t * 3 * g);
                using GpuBuffer dQnW = GpuBuffer.Allocate(context, hd);
                using GpuBuffer dKnW = GpuBuffer.Allocate(context, hd);
                using GpuBuffer dCos = GpuBuffer.Allocate(context, t * hd);
                using GpuBuffer dSin = GpuBuffer.Allocate(context, t * hd);
                using GpuBuffer dQ = GpuBuffer.Allocate(context, nh * t * hd);
                using GpuBuffer dK = GpuBuffer.Allocate(context, nh * t * hd);
                using GpuBuffer dV = GpuBuffer.Allocate(context, nh * t * hd);
                dQkv.UploadFrom(qkv);
                dQnW.UploadFrom(qnW);
                dKnW.UploadFrom(knW);
                dCos.UploadFrom(cos);
                dSin.UploadFrom(sin);

                GpuAttentionPrepOps.QkvPrepF32(context, dQkv, dQnW, dKnW, dCos, dSin, dQ, dK, dV, t, g, hd, nh, eps);
                context.Synchronize();

                float[] qAct = new float[nh * t * hd];
                float[] kAct = new float[nh * t * hd];
                float[] vAct = new float[nh * t * hd];
                dQ.DownloadTo(qAct);
                dK.DownloadTo(kAct);
                dV.DownloadTo(vAct);

                double maxQ = Compare(qAct, qRotExp);
                double maxK = Compare(kAct, kRotExp);
                double maxV = Compare(vAct, vExp);
                Assert.True(
                    maxQ < 1.0e-2 && maxK < 1.0e-2 && maxV < 1.0e-2,
                    $"qkv prep (t={t}): max abs diff q={maxQ:E2} k={maxK:E2} v={maxV:E2} exceeds 1e-2");
                Assert.True(qAct.Any(x => x != 0f), $"qkv prep (t={t}) produced all-zero Q — it did not run");
            }
        }
    }

    [Fact]
    public void HeadScatterAllF32_MatchesHostIndexOracle_WhenAvailable()
    {
        // Chunk AB-2: the fused scatter (8 per-head launches -> 1) copies the
        // head-major pv output (nh, t, hd) into the interleaved (t, nh*hd)
        // attention buffer: out[r, h*hd + d] = in[h, r, d]. A pure index copy,
        // so the oracle is bit-exact.
        GpuComputeContext? context = GpuComputeContext.TryCreate(out string? reason);
        if (context is null)
        {
            Assert.False(string.IsNullOrEmpty(reason));
            return;
        }

        using (context)
        {
            const int g = 512, hd = 64, nh = 8;
            int[] rows = [92, 180];

            foreach (int t in rows)
            {
                float[] vIn = DeterministicMatrix(nh * t * hd, seed: (uint)(31 + t));
                float[] expected = new float[t * g];
                for (int r = 0; r < t; r++)
                {
                    for (int h = 0; h < nh; h++)
                    {
                        for (int d = 0; d < hd; d++)
                        {
                            expected[r * g + h * hd + d] = vIn[(h * t + r) * hd + d];
                        }
                    }
                }

                using GpuBuffer dIn = GpuBuffer.Allocate(context, nh * t * hd);
                using GpuBuffer dOut = GpuBuffer.Allocate(context, t * g);
                dIn.UploadFrom(vIn);

                GpuAttentionPrepOps.HeadScatterAllF32(context, dIn, dOut, t, g, hd, nh);
                context.Synchronize();

                float[] actual = new float[t * g];
                dOut.DownloadTo(actual);

                Assert.True(
                    actual.Any(x => x != 0f),
                    $"head scatter (t={t}) produced all-zero output — it did not run");
                Assert.True(
                    actual.SequenceEqual(expected),
                    $"head scatter (t={t}): output differs from the exact index oracle");
            }
        }
    }

    private static double Compare(float[] actual, float[] expected)
    {
        double max = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            max = Math.Max(max, Math.Abs(actual[i] - expected[i]));
        }

        return max;
    }

    private static float[] DeterministicMatrix(int count, uint seed)
    {
        // Mirrors GpuCudaGemmTests: a bounded, reproducible LCG filler so the oracle
        // and the kernel see identical inputs without external state.
        float[] matrix = new float[count];
        uint state = seed;
        for (int i = 0; i < count; i++)
        {
            state = state * 1664525 + 1013904223;
            matrix[i] = ((state >> 8) & 0xFFFFFF) / 16777216.0f;
        }

        return matrix;
    }
}