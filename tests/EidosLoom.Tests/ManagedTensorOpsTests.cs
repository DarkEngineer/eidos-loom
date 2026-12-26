using EidosLoom.Backends.Managed.Tensors;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Kernel-layer tests for the pure-managed NCM backend (Phase 5).
///
/// Expected values are generated from torch (fp64, CPU) by tools/gen_tensor_fixtures.py
/// and pasted below; tolerances absorb fp32 rounding and the Abramowitz-Stegun erf
/// approximation used by <see cref="ActivationOps.Erf"/>. Convention across kernels:
/// row-major spans, optional weight/bias vectors are passed as empty spans when absent.
/// </summary>
public sealed class ManagedTensorOpsTests
{
    private const double Tol = 1e-4;

    private static void AssertNear(float[] actual, double[] expected, double tol = Tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(actual[i] - expected[i]) <= tol,
                $"index {i}: actual {actual[i]} vs expected {expected[i]} (diff {Math.Abs(actual[i] - expected[i]):G})");
        }
    }

    // Pattern inputs for the 89-length resample cases; mirrors gen_tensor_fixtures.py:
    // x[l,d] = ((l*13 + d*7) % 23)/10 - 1  (D=4)   and   ((l*3 + d*5) % 11)/5 - 1  (D=2).
    private static float[] Pattern89x4()
    {
        var x = new float[89 * 4];
        for (int l = 0; l < 89; l++)
            for (int d = 0; d < 4; d++)
                x[l * 4 + d] = (((l * 13 + d * 7) % 23) / 10f) - 1f;
        return x;
    }

    private static float[] Pattern89x2()
    {
        var x = new float[89 * 2];
        for (int l = 0; l < 89; l++)
            for (int d = 0; d < 2; d++)
                x[l * 2 + d] = (((l * 3 + d * 5) % 11) / 5f) - 1f;
        return x;
    }

    // ---------------- DenseOps ----------------

    [Fact]
    public void Linear_WithBias_MatchesTorch()
    {
        // [2,3] @ [4,3]^T + [4] -> [2,4]
        float[] x = { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f };
        float[] w = { 0.7f, -0.3f, 0.2f, 0.1f, 0.9f, -0.4f, -0.5f, 0.6f, 0.3f, 0.2f, 0.2f, 0.8f };
        float[] b = { 0.05f, -0.15f, 0.25f, -0.35f };
        var y = new float[2 * 4];
        DenseOps.Linear(x, 2, 3, w, 4, b, y);
        AssertNear(y, new double[] { 0.12, -0.08, 0.41, -0.05, 0.3, 0.1, 0.53, 0.31 });
    }

    [Fact]
    public void Linear_NoBias_MatchesTorch()
    {
        // [2,3] @ [3,3]^T -> [2,3]; empty bias span = no bias
        float[] x = { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f };
        float[] w = { 0.2f, -0.4f, 0.6f, 0.3f, 0.1f, -0.2f, -0.5f, 0.4f, 0.1f };
        var y = new float[2 * 3];
        DenseOps.Linear(x, 2, 3, w, 3, ReadOnlySpan<float>.Empty, y);
        AssertNear(y, new double[] { 0.12, -0.01, 0.06, 0.24, 0.05, 0.06 });
    }

    [Fact]
    public void MatMul_2x3_3x2_MatchesTorch()
    {
        // [2,3] @ [3,2] -> [2,2]
        float[] a = { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f };
        float[] b = { 0.7f, 0.1f, -0.3f, 0.9f, 0.2f, 0.4f }; // [3,2] row-major
        var c = new float[2 * 2];
        DenseOps.MatMul(a, 2, 3, b, 2, c);
        AssertNear(c, new double[] { 0.07, 0.31, 0.25, 0.73 });
    }

    [Fact]
    public void MatMulTransposedB_3x4_5x4_MatchesTorch()
    {
        // [3,4] @ [5,4]^T -> [3,5]
        float[] a = { 0.738f, 1.946f, -0.7f, -1.302f, -0.513f, -0.27f, 0.246f, 0.484f, 0.45f, -0.957f, 1.501f, -0.314f };
        float[] b = { -1.223f, 0.516f, 0.115f, 0.163f, -0.525f, -0.025f, -0.678f, 1.554f, 0.971f, -0.874f, 0.546f, -0.028f, 0.248f, -0.233f, 0.45f, 0.673f, 1.229f, 0.225f, 0.56f, 0.459f };
        var c = new float[3 * 5];
        DenseOps.MatMulTransposedB(a, 3, 4, b, 5, c);
        AssertNear(c, new double[] { -0.191164, -1.984808, -1.32995, -1.46164, 0.355234, 0.595261, 0.861423, -0.141379, 0.372118, -0.331311, -0.922729, -1.717959, 2.101706, 0.798709, 1.034159 });
    }

    [Fact]
    public void MatMul_8x16_16x4_Seeded_MatchesTorch()
    {
        // Realistic GEMM shape from torch.Generator().manual_seed(7).
        float[] a = { 0.0662675397f, 0.0469915552f, 1.83653863f, 1.3676904f, 1.12135866f, 1.8597472f, 0.601229003f, 0.737829575f, -0.806781544f, -0.798347503f, 0.767773905f, 0.517355517f, 1.9642473f, 0.448138985f, 0.580363757f, -1.04921461f, 0.128772066f, -0.291041471f, 0.458016954f, 1.69327498f, 1.45745494f, 1.93221486f, -1.44181399f, 0.727760348f, -0.100015747f, -2.42925191f, -0.152131623f, -2.69091711f, 1.74210503f, -0.523961021f, -0.28387899f, 0.452575502f, -1.26914477f, 1.28464345f, -0.558236489f, -0.336695641f, 0.11198907f, 0.159632835f, 0.575208102f, -0.56663041f, 0.673824647f, -0.937172865f, 0.728059044f, 0.0446567112f, 0.639632867f, 0.317215058f, -1.52904642f, 0.731957798f, 1.23498284f, 0.976004977f, 0.134331982f, -0.0816469177f, 0.208594546f, -1.71962241f, 0.538946725f, -2.21938643f, -0.373216467f, -1.54412642f, -0.16284188f, -0.969268998f, -0.654110262f, -1.37891374f, -1.42456522f, -0.427569531f, -0.322597643f, 0.254630688f, -0.254291475f, 1.08851455f, -0.535348973f, -0.810038503f, -0.818075492f, -0.0597058875f, 1.38047129f, 1.19613092f, 0.734312721f, -0.20718237f, 1.09649634f, -0.337371469f, 0.418162421f, 1.20082134f, 1.196713f, 0.163500587f, -1.22356045f, -1.02733227f, -0.0105234858f, -1.3956528f, -0.782966873f, -1.15912561f, 2.10657666f, 1.58457067f, 1.13331311f, 3.15795166f, 0.127569565f, 1.38347627f, 0.560087154f, 1.30307857f, -1.70535472f, -0.335636821f, 0.662370268f, -0.485618241f, -1.2898058f, -0.317702929f, -1.49884526f, -1.23142288f, -0.0201712699f, 2.17946889f, -0.669554241f, -0.108452596f, -1.36369815f, -0.746899696f, -0.0279795698f, -2.02327129f, 1.73738574f, -0.661412796f, 0.59663437f, 1.86626064f, 0.932842582f, 2.20375413f, 1.55341616f, 0.474969426f, -1.05651635f, 1.43861068f, 1.36909544f, 0.0861840891f, 0.560228439f, -0.495866819f, -1.96274454f, 0.712067603f };
        float[] b = { -0.0449031585f, -1.05056146f, 0.54350829f, -1.08639599f, 0.0421302664f, -0.672764782f, 0.0622449789f, -2.58114552f, 0.421873856f, -1.0886761f, -0.68770628f, 0.375627926f, -0.09815548f, 1.06427524f, -0.761093803f, -1.4457018f, 0.604596078f, -1.19170477f, -1.51436223f, -0.977046298f, 0.828676756f, -0.558633498f, 0.0600873304f, 0.456662927f, -1.04895089f, -0.93103031f, -1.10463579f, -0.912643211f, 0.14897431f, 0.0901423968f, -1.16546043f, -1.32652264f, 1.42110999f, 0.0824466707f, -0.0420497673f, 0.662820947f, 1.39940915f, -1.45498622f, -0.961295514f, 0.437543859f, -0.428487241f, 0.56702324f, -1.55829936f, 0.239631398f, 1.71660362f, 2.30473811f, 0.653439911f, 0.333591585f, -0.0879609322f, 0.766607432f, 1.03426877f, -0.270386859f, -1.46727491f, 0.785577228f, 0.948668755f, -0.118532434f, 2.05112894f, 0.189477364f, -0.617724638f, 0.0455566869f, -0.152255559f, -0.336235697f, -0.851725604f, -0.429623482f };
        var c = new float[8 * 4];
        DenseOps.MatMul(a, 8, 16, b, 4, c);
        AssertNear(c, new double[] { 1.15310420454, 1.52985903015, -2.44059904868, -3.8890135898, -4.01918420085, -2.08818450727, -0.985582176388, -4.53538785557, -4.93776802977, 2.04779667457, 0.946120556202, -1.83855680492, -7.20591267856, -3.99814880333, 2.65374240005, -3.05554587695, 3.70421275333, 2.01304259392, -2.03237472964, -0.205122650687, 8.07923837303, 6.92978123645, 3.10605626224, 3.61045286607, 5.32377066309, -0.981081283667, 2.49111277013, 9.85526634008, -2.58874575697, -5.56651721205, -7.17804099452, -4.80909661504 }, tol: 1e-3);
    }

    [Fact]
    public void Embedding_Gathers_Rows()
    {
        // table (5,3) pattern; ids [2,0,4,2,1]
        float[] table = { -0.6f, 0f, 0.6f, 0.4f, -0.4f, 0.2f, 0f, 0.6f, -0.2f, -0.4f, 0.2f, -0.6f, 0.6f, -0.2f, 0.4f };
        int[] ids = { 2, 0, 4, 2, 1 };
        var rows = new float[5 * 3];
        DenseOps.Embedding(table, 5, 3, ids, rows);
        AssertNear(rows, new double[] { 0, 0.6, -0.2, -0.6, 0, 0.6, 0.6, -0.2, 0.4, 0, 0.6, -0.2, 0.4, -0.4, 0.2 });
    }

    [Fact]
    public void ArgMax_PicksFirstMax()
    {
        // Fixture rows (3,4): no ties.
        float[] rows = { 0.1f, 0.9f, 0.3f, 0.2f, 5f, 1f, -1f, 2f, -2f, -3f, -4f, -5f };
        var idx = new int[3];
        DenseOps.ArgMaxRows(rows, 3, 4, idx);
        Assert.Equal(new[] { 1, 0, 0 }, idx);

        // Ties resolve to the FIRST maximal index (numpy/torch argmax semantics).
        float[] tieRow = { 0.4f, 0.7f, 0.7f, 0.2f };
        Assert.Equal(1, DenseOps.ArgMax(tieRow));
    }

    // ---------------- NormOps ----------------

    [Fact]
    public void LayerNorm_Affine_MatchesTorch()
    {
        // eps 1e-5, biased variance, weight+bias
        float[] x = { 1f, 2f, 3f, 4f, -1f, 0.5f, 2f, -0.5f };
        float[] w = { 1.1f, 0.9f, 1.05f, 0.95f };
        float[] b = { 0.1f, -0.2f, 0.05f, 0.3f };
        var y = new float[8];
        NormOps.LayerNorm(x, y, 2, 4, w, b, 1e-5f);
        AssertNear(y, new double[] { -1.37579896197, -0.602490625991, 0.519572396989, 1.57455364897, -1.10019382414, -0.00360464695896, 1.65389538317, -0.321918617963 });
    }

    [Fact]
    public void LayerNorm_Plain_MatchesTorch()
    {
        // eps 1e-6, no affine (vae encoder path)
        float[] x = { 1f, 2f, 3f, 4f, -1f, 0.5f, 2f, -0.5f };
        var y = new float[8];
        NormOps.LayerNorm(x, y, 2, 4, ReadOnlySpan<float>.Empty, ReadOnlySpan<float>.Empty, 1e-6f);
        AssertNear(y, new double[] { -1.34164024984, -0.447213416615, 0.447213416615, 1.34164024984, -1.09108903553, 0.218217807105, 1.52752464974, -0.654653421316 });
    }

    [Fact]
    public void RmsNorm_Weighted_MatchesTorch()
    {
        // eps 1e-6, no centering (q/k norm path)
        float[] x = { 1f, 2f, 3f, 4f, -1f, 0.5f, 2f, -0.5f };
        float[] w = { 1.1f, 0.9f, 1.05f, 0.95f };
        var y = new float[8];
        NormOps.RmsNorm(x, y, 2, 4, w, 1e-6f);
        AssertNear(y, new double[] { 0.40166318206, 0.657267025188, 1.15021729408, 1.38756371984, -0.938082810844, 0.383761149891, 1.79088536616, -0.405081213773 });
    }

    [Fact]
    public void RmsNorm_Plain_MatchesTorch()
    {
        // eps 1e-5, no affine
        float[] x = { 1f, 2f, 3f, 4f, -1f, 0.5f, 2f, -0.5f };
        var y = new float[8];
        NormOps.RmsNorm(x, y, 2, 4, ReadOnlySpan<float>.Empty, 1e-5f);
        AssertNear(y, new double[] { 0.365148128238, 0.730296256476, 1.09544438471, 1.46059251295, -0.852799764338, 0.426399882169, 1.70559952868, -0.426399882169 });
    }

    // ---------------- ActivationOps ----------------

    [Fact]
    public void Softmax_Normalizes_Rows()
    {
        // [2,5]
        float[] x = { 0.1f, 0.9f, 0.3f, 0.9f, 0.2f, -2f, 1f, 0.5f, -1f, 3f };
        var y = new float[10];
        ActivationOps.SoftmaxRows(x, y, 2, 5);
        AssertNear(y, new double[] { 0.128573449381, 0.286145473914, 0.1570399657, 0.286145473914, 0.142095637092, 0.00542300902577, 0.108924048022, 0.0660657747053, 0.0147412668903, 0.804845901357 });
        // rows must sum to 1
        Assert.True(Math.Abs(y[0] + y[1] + y[2] + y[3] + y[4] - 1.0) < Tol);
        Assert.True(Math.Abs(y[5] + y[6] + y[7] + y[8] + y[9] - 1.0) < Tol);
    }

    [Fact]
    public void Gelu_Exact_Erf_MatchesTorch()
    {
        // torch F.gelu default (approximate='none')
        float[] x = { -3f, -1.5f, -0.5f, -0.1f, 0.05f, 0.1f, 0.5f, 1.5f, 3f, 5f };
        var y = new float[10];
        ActivationOps.Gelu(x, y);
        AssertNear(y, new double[] { -0.00404969409489, -0.100210801903, -0.154268769363, -0.0460172162723, 0.0259969402919, 0.0539827837277, 0.345731230637, 1.3997891981, 2.99595030591, 4.99999856674 });
    }

    [Fact]
    public void Erf_Matches_MathErf()
    {
        // Abramowitz-Stegun 7.1.26 approximation vs math.erf (|err| <= 1.5e-7)
        float[] x = { -0.3f, 0.3f, -1.0f, 1.0f, -2.5f, 2.5f };
        double[] expected = { -0.328626759459, 0.328626759459, -0.84270079295, 0.84270079295, -0.999593047983, 0.999593047983 };
        for (int i = 0; i < x.Length; i++)
        {
            Assert.True(Math.Abs(ActivationOps.Erf(x[i]) - expected[i]) <= 1e-6,
                $"erf({x[i]}) = {ActivationOps.Erf(x[i])} vs {expected[i]}");
        }
    }

    // ---------------- ResampleOps ----------------

    [Fact]
    public void InterpolateLinear_3To7_MatchesTorch()
    {
        // (len, channels) = (3,2) -> (7,2); align_corners=False semantics
        float[] x = { 0.2f, -0.4f, 1.3f, 0.7f, -0.9f, 2.1f };
        var y = new float[7 * 2];
        ResampleOps.InterpolateLinear(x, 3, 7, 2, y);
        AssertNear(y, new double[] { 0.2, -0.4, 0.357142857143, -0.242857142857, 0.828571428571, 0.228571428571, 1.3, 0.7, 0.357142857143, 1.3, -0.585714285714, 1.9, -0.9, 2.1 });
    }

    [Fact]
    public void InterpolateLinear_89To2_Pattern_MatchesTorch()
    {
        // The real resample case: level 11 latent (89) -> level 0 preview length (2).
        float[] x = Pattern89x4();
        var y = new float[2 * 4];
        ResampleOps.InterpolateLinear(x, 89, 2, 4, y);
        AssertNear(y, new double[] { 0.25, 0.375, -0.65, 0.05, 0.025, 0.15, 0.85, -0.175 });
    }

    [Fact]
    public void InterpolateArea_89To2_Pattern_MatchesTorch()
    {
        // adaptive_avg_pool1d bins: [0,45) and [45,89)
        float[] x = Pattern89x4();
        var y = new float[2 * 4];
        ResampleOps.InterpolateArea(x, 89, 2, 4, y);
        AssertNear(y, new double[] { 0.102222222222, 0.0866666666667, 0.122222222222, 0.106666666667, 0.108888888889, 0.0933333333333, 0.0777777777778, 0.113333333333 });
    }

    [Fact]
    public void InterpolateArea_5To2_OverlappingBins_MatchesTorch()
    {
        // Non-integer ratio: torch adaptive pooling bins may overlap ([0,3) and [2,5)).
        float[] x = { 0.3f, -0.2f, 1.1f, 0.7f, 0.4f, -0.6f, -1.2f, 0.9f, 0.2f, 0.5f, 0.5f, 0.5f, -0.4f, 1.3f, 0.8f };
        var y = new float[2 * 3];
        ResampleOps.InterpolateArea(x, 5, 2, 3, y);
        AssertNear(y, new double[] { -0.0666666666667, 0.366666666667, 0.233333333333, -0.366666666667, 0.9, 0.5 });
    }

    [Fact]
    public void InterpolateArea_89To1_GlobalAverage_MatchesTorch()
    {
        // Level-0 preview collapses the whole sequence (pattern: ((l*3 + d*5) % 11)/5 - 1).
        float[] x = Pattern89x2();
        var y = new float[2];
        ResampleOps.InterpolateArea(x, 89, 1, 2, y);
        AssertNear(y, new double[] { -0.0112359550562, 6.23720800351e-18 });
    }

    [Fact]
    public void InterpolateArea_4To2_MatchesTorch()
    {
        // Integer ratio: contiguous disjoint bins [0,2) and [2,4).
        float[] x = { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, -0.7f, 0.8f, -0.9f, 1f, -1f, 0.5f };
        var y = new float[2 * 3];
        ResampleOps.InterpolateArea(x, 4, 2, 3, y);
        AssertNear(y, new double[] { 0.25, 0.35, 0.45, 0.15, -0.1, -0.2 });
    }
}