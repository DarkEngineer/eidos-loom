using EidosLoom.Backends.Managed.Tensors;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Chunk B: RoPE table construction (precompute_rope_cos_sin) and rotary application
/// (apply_rotary_emb), validated against fp64 torch fixtures from
/// tools/gen_tensor_fixtures.py.
/// </summary>
public sealed class RopeOpsTests
{
    private const double Tol = 1e-4;

    [Fact]
    public void BuildTables_MatchesTorchFixture()
    {
        double[] expectedCos = { 1, 1, 1, 1, 1, 1, 1, 1, 0.540302305868, 0.995004165278, 0.999950000417, 0.9999995, 0.540302305868, 0.995004165278, 0.999950000417, 0.9999995, -0.416146836547, 0.980066577841, 0.999800006667, 0.999998000001, -0.416146836547, 0.980066577841, 0.999800006667, 0.999998000001, -0.994367460928, -0.947721602131, 0.613745749489, 0.995862356501, -0.994367460928, -0.947721602131, 0.613745749489, 0.995862356501, -0.62644444791, -0.974843621404, 0.605820156643, 0.995770984129, -0.62644444791, -0.974843621404, 0.605820156643, 0.995770984129, 0.0132466055206, 0.708042864342, -0.996927718457, 0.94860438691, 0.0132466055206, 0.708042864342, -0.996927718457, 0.94860438691 };  // [6,8]
        double[] expectedSin = { 0, 0, 0, 0, 0, 0, 0, 0, 0.841470984808, 0.0998334166468, 0.00999983333417, 0.000999999833333, 0.841470984808, 0.0998334166468, 0.00999983333417, 0.000999999833333, 0.909297426826, 0.198669330795, 0.0199986666933, 0.00199999866667, 0.909297426826, 0.198669330795, 0.0199986666933, 0.00199999866667, 0.105987511751, 0.319098362349, 0.78950373969, 0.0908744568258, 0.105987511751, 0.319098362349, 0.78950373969, 0.0908744568258, -0.779466069616, 0.2228899141, 0.795601620036, 0.0918702735791, -0.779466069616, 0.2228899141, 0.795601620036, 0.0918702735791, 0.999912259872, 0.70616945718, -0.0783270334709, 0.316464401054, 0.999912259872, 0.70616945718, -0.0783270334709, 0.316464401054 };  // [6,8]

        int[] positions = { 0, 1, 2, 91, 92, 322 };
        var cos = new float[positions.Length * 8];
        var sin = new float[positions.Length * 8];
        RopeOps.BuildTables(positions, 8, 10000f, cos, sin);

        AssertNear(cos, expectedCos);
        AssertNear(sin, expectedSin);
    }

    [Fact]
    public void Apply_MatchesTorchFixture()
    {
        float[] x = { 0.14f, -0.6559f, 1.4054f, -0.9226f, -1.0817f, 0.0676f, -0.8245f, 0.6662f, -1.0445f, -0.7239f, 0.4379f, 0.0122f, 1.1153f, 0.9801f, 0.1916f, -1.4552f };  // [2,8]
        double[] expected = { 0.14, -0.6559, 1.4054, -0.9226, -1.0817, 0.0676, -0.8245, 0.6662, 0.920408941083, 0.373307362844, 0.117490347177, 0.144390030322, -1.2197219852, -1.15985724675, 0.463317373212, -1.44807023281 };

        // Row 0 uses table row 0 (position 0 -> identity), row 1 uses row 3 of the
        // full table (position 91).
        var fullCos = new float[6 * 8];
        var fullSin = new float[6 * 8];
        RopeOps.BuildTables(new[] { 0, 1, 2, 91, 92, 322 }, 8, 10000f, fullCos, fullSin);
        var cos = new float[2 * 8];
        var sin = new float[2 * 8];
        fullCos.AsSpan(0, 8).CopyTo(cos);
        fullCos.AsSpan(3 * 8, 8).CopyTo(cos.AsSpan(8));
        fullSin.AsSpan(0, 8).CopyTo(sin);
        fullSin.AsSpan(3 * 8, 8).CopyTo(sin.AsSpan(8));

        var y = new float[2 * 8];
        RopeOps.Apply(x, 2, 8, cos, sin, y);
        AssertNear(y, expected);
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