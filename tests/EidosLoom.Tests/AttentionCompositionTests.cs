using EidosLoom.Backends.Managed.Tensors;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk B: full per-block attention math composed from the chunk A kernels plus
/// RopeOps — c_attn -> split q/k/v -> per-head qk RMSNorm -> RoPE -> block-diagonal
/// masked SDPA (default scale 1/sqrt(head_dim)) -> c_proj — validated against an
/// fp64 torch fixture from tools/gen_tensor_fixtures.py. This is exactly the
/// composition the model layer (chunk C) will use per block.
/// </summary>
public sealed class AttentionCompositionTests
{
    private const double Tol = 1e-4;
    private const int T = 6, C = 8, H = 2, HD = 4;

    [Fact]
    public void AttentionBlock_ToyScale_MatchesTorchSdpa()
    {
        float[] wCa = { -1.24f, -0.2002f, 0.4f, -1.3479f, 2.6484f, -1.2006f, 0.4581f, -0.4192f, 0.6786f, -0.9373f, -0.4984f, -0.8854f, 0.9433f, -0.0025f, -0.3488f, -0.7336f, 0.8898f, -0.7853f, 0.099f, -0.1127f, -0.5268f, 0.3941f, -0.7615f, -1.7555f, -0.5405f, -0.5417f, -0.0254f, 2.2684f, 1.3026f, 1.2202f, -0.0255f, 0.2358f, 0.0959f, -0.3561f, -0.892f, -1.7454f, 0.066f, -0.8961f, -0.2429f, -0.2726f, -0.1843f, -0.7533f, -0.3216f, -1.6201f, -3.1728f, 1.33f, -0.0598f, -1.1683f, -0.6831f, -0.0903f, -1.2379f, 1.1513f, 0.693f, 0.5633f, -0.94f, -1.0226f, 0.1878f, 1.9009f, 1.1827f, -0.0682f, 0.2526f, -0.5113f, -1.794f, -0.7581f, -0.9436f, 0.8831f, 1.66f, -0.7377f, -0.933f, 0.6094f, -1.051f, -0.4f, 0.4139f, -1.063f, -1.3003f, 0.4225f, -0.5105f, -0.966f, -0.2113f, -1.0409f, -0.9f, 0.4648f, 0.6103f, -0.8758f, -1.4831f, 0.1059f, -0.308f, 0.2406f, 0.5666f, -0.3536f, 0.6637f, -0.7801f, 0.5203f, 1.8911f, 1.1359f, 1.315f, 0.3891f, -0.494f, -0.7096f, 1.0063f, 0.3503f, -1.2113f, 1.2377f, -0.41f, 0.7914f, 0.7558f, 2.0473f, 0.5675f, -1.4388f, 1.1236f, 0.2929f, 0.5578f, -0.3692f, 0.1157f, -0.4105f, -0.144f, 0.5911f, 1.3482f, 1.3906f, -1.2264f, -0.6795f, 1.5751f, -0.7717f, 0.4078f, -0.1134f, 0.2877f, 0.3132f, -0.8702f, -0.6316f, -0.3135f, 0.5693f, -0.1406f, -0.186f, 0.9781f, 0.355f, 0.4064f, 0.3443f, -0.7851f, -1.2787f, 0.8009f, 0.9324f, -1.5764f, 0.8041f, -0.4842f, -0.064f, 0.6815f, -0.5796f, 0.3728f, 0.1796f, -1.4407f, 0.4073f, 0.6798f, 1.7474f, 1.253f, -0.3509f, 1.3647f, 0.8106f, 1.3486f, 0.0679f, -0.4101f, -0.7945f, -0.3568f, -0.5335f, 2.7756f, -0.5344f, -1.1234f, 0.1762f, -0.3544f, -0.1179f, -0.3312f, 0.6467f, 0.0905f, -0.4042f, 1.1155f, -0.5868f, -0.4239f, -0.5459f, -0.4258f, -0.5884f, 1.1594f, 0.6711f, -1.5878f, 0.8127f, 0.0094f, 1.2011f, 0.9855f, 0.2922f, -0.0736f, -0.9464f, 0.0652f, -0.1565f, -1.7122f };  // [24,8]
        float[] bCa = { 1.574f, -0.1203f, 0.3939f, 0.7261f, -0.2112f, -0.1629f, 2.7782f, -0.5408f, -0.2479f, -1.0332f, 0.0586f, -0.2976f, -0.7754f, 0.4821f, 0.0447f, -0.7975f, 1.7358f, -0.8379f, -0.1263f, 0.4105f, 1.1336f, 1.3112f, 0.1754f, -0.409f };
        float[] wCp = { 1.0022f, 0.7489f, 0.1366f, 0.9456f, 0.9673f, 1.3281f, -0.3509f, -1.0503f, 0.9812f, 0.1163f, 0.3796f, 0.2531f, 0.1478f, 1.588f, -0.8725f, -1.5369f, 0.3329f, -1.4911f, -1.3464f, -1.5844f, -1.1323f, 1.1558f, 0.9344f, -0.0524f, -0.8438f, 0.9785f, 1.0453f, 0.9554f, 0.0466f, 0.4736f, 1.1521f, -0.6106f, 0.7629f, 0.8541f, 0.9932f, 0.2617f, -0.4226f, -0.7949f, 0.4469f, 0.9035f, -1.4177f, 0.0112f, 1.75f, 0.7421f, -1.5675f, -2.693f, 1.1816f, -1.5807f, -1.4011f, 0.8054f, -0.4299f, 0.7792f, -0.9625f, -1.0421f, 0.4937f, 0.7323f, -0.8005f, 1.453f, -0.3971f, -0.9721f, 0.673f, 0.4213f, 0.1769f, 1.1623f };  // [8,8]
        float[] bCp = { 0.9714f, -0.6052f, 0.4375f, -1.157f, 0.0112f, -1.4332f, -1.1194f, 0.6403f };
        float[] qn = { 1.1983f, 0.846775f, 0.826825f, 1.204725f };  // [4]
        float[] kn = { 0.978625f, 1.080575f, 1.02045f, 1.251525f };
        float[] x = { 0.0835f, -2.087f, 0.1219f, 0.8812f, -0.0803f, -1.0102f, 0.4558f, 1.2614f, 1.6426f, -1.0052f, 1.1535f, 0.2719f, 1.0835f, -1.3304f, 0.253f, 0.0332f, -1.1915f, -3.3713f, -1.1966f, 0.5543f, -0.187f, 0.374f, -1.1693f, -1.2486f, 0.9925f, 1.6112f, -1.6852f, -0.1576f, -0.2593f, -1.1007f, -0.2296f, -1.9571f, -1.7583f, -1.0374f, -0.6557f, 1.0338f, -0.4499f, 0.5329f, -0.7615f, -1.8754f, 0.7652f, -0.5708f, -0.1064f, -0.226f, -0.8389f, -0.1415f, 0.8147f, 0.3411f };  // [6,8]
        double[] expected = { 10.6867346617, 4.81238042156, -2.99391339892, 6.05791021945, -0.88222079595, -4.76601135667, -6.2265365528, 4.49243942334, 11.8043361755, 7.3484494003, 5.13517972216, 0.281884470635, -4.96882983148, -17.0706402474, -11.8951140567, 7.65578567144, 9.33132970283, 4.84323118716, -0.21513671032, 3.93841894177, 0.0265620540489, -5.42671761255, -8.82387072791, 5.3669391917, 1.44345155661, -6.09117918532, -2.72212529786, -1.85619161568, 3.19132605686, -13.5617557575, -0.139625517676, 8.18734070314, 6.86129086796, 2.6960682753, 0.122666166965, -0.947078720464, -0.663179110649, -12.5905175234, -6.96272734624, 2.77449736097, 5.28633113713, 1.10652277846, -4.74857131018, 3.15739529277, 0.70739091032, -2.85922942819, 0.0607690506336, 2.42568823836 };  // [6,8] = 48 values

        // c_attn: (6,8) @ (24,8)^T + b -> (6,24); q/k/v occupy column blocks [0,C), [C,2C), [2C,3C).
        var qkv = new float[T * (3 * C)];
        DenseOps.Linear(x, T, C, wCa, 3 * C, bCa, qkv);

        // RoPE tables for the per-block position pattern [0,1,2,0,1,2].
        var cos = new float[T * HD];
        var sin = new float[T * HD];
        RopeOps.BuildTables(new[] { 0, 1, 2, 0, 1, 2 }, HD, 10000f, cos, sin);

        // Block-diagonal additive mask: two 3x3 blocks, -inf elsewhere.
        var mask = new float[T, T];
        for (int i = 0; i < T; i++)
        {
            for (int j = 0; j < T; j++)
            {
                mask[i, j] = ((i < 3) == (j < 3)) ? 0f : float.NegativeInfinity;
            }
        }

        var y = new float[T * C];
        var qHead = new float[T * HD];
        var kHead = new float[T * HD];
        var vHead = new float[T * HD];
        var qNorm = new float[T * HD];
        var kNorm = new float[T * HD];
        var scores = new float[T * T];
        var probs = new float[T * T];
        var headOut = new float[T * HD];

        for (int h = 0; h < H; h++)
        {
            for (int t = 0; t < T; t++)
            {
                for (int d = 0; d < HD; d++)
                {
                    qHead[t * HD + d] = qkv[t * (3 * C) + h * HD + d];
                    kHead[t * HD + d] = qkv[t * (3 * C) + C + h * HD + d];
                    vHead[t * HD + d] = qkv[t * (3 * C) + 2 * C + h * HD + d];
                }
            }

            // qk RMSNorm (eps 1e-6), then rotary embedding.
            NormOps.RmsNorm(qHead, qNorm, T, HD, qn, 1e-6f);
            NormOps.RmsNorm(kHead, kNorm, T, HD, kn, 1e-6f);
            RopeOps.Apply(qNorm, T, HD, cos, sin, qHead);
            RopeOps.Apply(kNorm, T, HD, cos, sin, kHead);

            // scores = q @ k^T * scale (SDPA default 1/sqrt(head_dim)) + mask, then softmax.
            DenseOps.MatMulTransposedB(qHead, T, HD, kHead, T, scores);
            const float scale = 1f / 2f;
            for (int i = 0; i < T; i++)
            {
                for (int j = 0; j < T; j++)
                {
                    scores[i * T + j] = scores[i * T + j] * scale + mask[i, j];
                }
            }
            ActivationOps.SoftmaxRows(scores, probs, T, T);

            // probs @ v -> head output; scatter back into (T, C).
            DenseOps.MatMul(probs, T, T, vHead, HD, headOut);
            for (int t = 0; t < T; t++)
            {
                for (int d = 0; d < HD; d++)
                {
                    y[t * C + h * HD + d] = headOut[t * HD + d];
                }
            }
        }

        var result = new float[T * C];
        DenseOps.Linear(y, T, C, wCp, C, bCp, result);
        AssertNear(result, expected);
    }

    private static void AssertNear(float[] actual, double[] expected, double tol = Tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(actual[i] - expected[i]) <= tol,
                $"index {i}: actual {actual[i]} vs expected {expected[i]}");
        }
    }
}