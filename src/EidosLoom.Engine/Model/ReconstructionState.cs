namespace EidosLoom.Engine.Model;

/// <summary>
/// Kumulatywna rekonstrukcja z^(k) (arXiv:2610.14162, równanie 8):
/// kształt L×d przechowywany wiersz-majorowo. Obiekt niemutowalny —
/// <c>IResidualReconstruction.Update</c> zwraca nowy stan, co zapewnia
/// bezpieczeństwo wątkowe przy późniejszym level-synchronous batchingu (Faza 2).
/// </summary>
public sealed class ReconstructionState
{
    /// <summary>Liczba zastosowanych poziomów (0 = stan początkowy z^(0) = 0).</summary>
    public int Level { get; }

    /// <summary>Długość sekwencji L (liczba wierszy).</summary>
    public int SequenceLength { get; }

    /// <summary>Wymiar latenty d (liczba kolumn).</summary>
    public int Dim { get; }

    /// <summary>Wartości w układzie wiersz-majorowym (L·d). Silnik traktuje tablicę jako tylko-do-odczytu.</summary>
    public float[] Values { get; }

    private ReconstructionState(int level, int sequenceLength, int dim, float[] values)
    {
        Level = level;
        SequenceLength = sequenceLength;
        Dim = dim;
        Values = values;
    }

    /// <summary>Tworzy stan początkowy z^(0) = 0 o kształcie L×d.</summary>
    public static ReconstructionState Zeros(int length, int dim)
    {
        if (length <= 0)
            throw new ArgumentException("Sequence length must be positive.", nameof(length));

        if (dim <= 0)
            throw new ArgumentException("Latent dim must be positive.", nameof(dim));

        return new ReconstructionState(0, length, dim, new float[length * dim]);
    }

    /// <summary>
    /// Tworzy stan z gotowymi wartościami (dla implementacji backendów rekonstrukcji).
    /// Wymaga: level >= 0, shape > 0, values.Length == sequenceLength * dim.
    /// Tablica jest KOPIOWANA — stan jest w pełni odizolowany od wywołującego,
    /// więc ten sam state object może być bezpiecznie współdzielony między sesjami.
    /// </summary>
    public static ReconstructionState Create(int level, int sequenceLength, int dim, float[] values)
    {
        if (level < 0)
            throw new ArgumentException("Level must be non-negative.", nameof(level));

        if (sequenceLength <= 0)
            throw new ArgumentException("Sequence length must be positive.", nameof(sequenceLength));

        if (dim <= 0)
            throw new ArgumentException("Latent dim must be positive.", nameof(dim));

        ArgumentNullException.ThrowIfNull(values);

        if (values.Length != sequenceLength * dim)
            throw new ArgumentException(
                $"Values length ({values.Length}) must equal sequenceLength * dim ({sequenceLength * dim}).",
                nameof(values));

        return new ReconstructionState(level, sequenceLength, dim, (float[])values.Clone());
    }
}