using System.Threading;
using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Backends.Simulated;

/// <summary>
/// Referencyjna symulowana rekonstrukcja rezydualna: książki kodowe V_k jako
/// deterministyczne tablice pseudo-losowe (|V_k| × d), a operator R_k
/// symulowany liniową interpolacją wektorów embeddingów z l_k wierszy do L
/// wierszy (odpowiednik uczonej up-projekcji z papera, eq. 8):
/// z^(k) = z^(k-1) + R_k(e_k(r_k)).
/// Thread-safety: leniwa budowa tablic przez LazyInitializer.EnsureInitialized —
/// instancja może być współdzielona między równoległymi sesjami.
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
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(codes.Codes);

        int level = context.Level;
        if (level < 1 || level > _config.LevelCount)
            throw new ArgumentOutOfRangeException(nameof(context), $"Level {level} outside 1..{_config.LevelCount}.");

        int expectedLength = _config.LevelLengths[level - 1];
        if (codes.Codes.Count != expectedLength)
            throw new ArgumentException(
                $"Level {level} expects {expectedLength} codes, got {codes.Codes.Count}.", nameof(codes));

        float[] table = GetTable(level);
        var previous = context.State;
        int length = previous.SequenceLength;
        int dim = previous.Dim;
        int ell = expectedLength;

        var values = (float[])previous.Values.Clone();

        // R_k: interpolacja l_k wybranych embeddingów do L wierszy wkładu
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
                values[i * dim + c] += e0 + (e1 - e0) * frac;
            }
        }

        return ReconstructionState.Create(level, length, dim, values);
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