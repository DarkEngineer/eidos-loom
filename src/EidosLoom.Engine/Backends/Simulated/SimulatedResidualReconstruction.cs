using System.Threading;
using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Backends.Simulated;

/// <summary>
/// Reference simulated residual reconstruction: codebooks V_k as deterministic
/// pseudo-random tables (|V_k| × d), and operator R_k simulated as linear
/// interpolation of embedding vectors from l_k rows to L rows
/// (stand-in for the paper's learned up-projection, eq. 8):
/// z^(k) = z^(k-1) + R_k(e_k(r_k)).
/// Thread safety: lazy table build via LazyInitializer.EnsureInitialized —
/// the instance can be shared across parallel sessions.
/// Phase 2 adds <see cref="UpdatePooled"/>: in-place writes into a caller-provided
/// buffer (values identical to <see cref="Update"/>), for pooled scheduler runs.
/// </summary>
public sealed class SimulatedResidualReconstruction : IResidualReconstruction
{
    private readonly NcmModelConfig _config;
    private readonly int _baseSeed;
    private float[][]? _tables;

    public SimulatedResidualReconstruction(NcmModelConfig config, int baseSeed = 0)
    {
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _baseSeed = baseSeed;
    }

    public ReconstructionState Update(GenerationContext context, LevelCodes codes)
    {
        Validate(context, codes);

        var previous = context.State;
        int length = previous.SequenceLength;
        int dim = previous.Dim;

        var values = (float[])previous.Values.Clone();
        Accumulate(values, context, codes, length, dim);

        return ReconstructionState.Create(context.Level, length, dim, values);
    }

    public ReconstructionState UpdatePooled(GenerationContext context, LevelCodes codes, float[] target)
    {
        Validate(context, codes);
        ArgumentNullException.ThrowIfNull(target);

        var previous = context.State;
        int length = previous.SequenceLength;
        int dim = previous.Dim;
        int expected = length * dim;

        if (target.Length != expected)
            throw new ArgumentException(
                $"Target length ({target.Length}) must match state size ({expected}).", nameof(target));

        if (ReferenceEquals(target, previous.Values))
            throw new ArgumentException(
                "Target buffer must not alias the previous state's values.", nameof(target));

        // In-place: previous values + interpolated code contributions
        Array.Copy(previous.Values, target, expected);
        Accumulate(target, context, codes, length, dim);

        return ReconstructionState.CreateBorrowed(context.Level, length, dim, target);
    }

    private void Validate(GenerationContext context, LevelCodes codes)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(codes.Codes);

        int level = context.Level;
        if (level < 1 || level > _config.LevelCount)
            throw new ArgumentOutOfRangeException(nameof(context), $"Level {level} outside 1..{_config.LevelCount}.");

        int expectedLength = _config.LevelLengths[level - 1];
        if (codes.Codes.Count != expectedLength)
            throw new ArgumentException(
                $"Level {level} expects {expectedLength} codes, got {codes.Codes.Count}.", nameof(codes));
    }

    /// <summary>R_k(e_k(r_k)): interpolate l_k selected embeddings into L contribution rows, added in place.</summary>
    private void Accumulate(float[] destination, GenerationContext context, LevelCodes codes, int length, int dim)
    {
        int level = context.Level;
        float[] table = GetTable(level);
        int ell = _config.LevelLengths[level - 1];

        for (int i = 0; i < length; i++)
        {
            double position = (double)i * ell / length;
            int j0 = (int)position;
            int j1 = Math.Min(j0 + 1, ell - 1);
            float frac = (float)(position - j0);

            int code0 = codes.Codes[j0];
            int code1 = codes.Codes[j1];
            int row0 = code0 * dim;
            int row1 = code1 * dim;

            for (int c = 0; c < dim; c++)
            {
                float e0 = table[row0 + c];
                float e1 = table[row1 + c];
                destination[i * dim + c] += e0 + (e1 - e0) * frac;
            }
        }
    }

    private float[] GetTable(int level)
    {
        var tables = LazyInitializer.EnsureInitialized(ref _tables, BuildTables);
        return tables[level - 1];
    }

    private float[][] BuildTables()
    {
        var tables = new float[_config.LevelCount][];
        for (int k = 0; k < _config.LevelCount; k++)
        {
            int size = _config.CodebookSizes[k];
            int dim = _config.ReconstructionDim;
            var rng = new Random(unchecked(_baseSeed * 7919 + k * 104729 + 13));
            var table = new float[size * dim];
            for (int i = 0; i < table.Length; i++)
                table[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            tables[k] = table;
        }
        return tables;
    }
}