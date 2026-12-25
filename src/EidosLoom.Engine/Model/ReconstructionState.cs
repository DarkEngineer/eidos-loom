namespace EidosLoom.Engine.Model;

/// <summary>
/// Cumulative reconstruction z^(k) (arXiv:2610.14162, equation 8):
/// L×d shape stored row-major. Immutable object —
/// <c>IResidualReconstruction.Update</c> returns a new state, which provides
/// thread safety for later level-synchronous batching (Phase 2).
/// </summary>
public sealed class ReconstructionState
{
    /// <summary>Number of applied levels (0 = initial state z^(0) = 0).</summary>
    public int Level { get; }

    /// <summary>Sequence length L (number of rows).</summary>
    public int SequenceLength { get; }

    /// <summary>Latent dim d (number of columns).</summary>
    public int Dim { get; }

    /// <summary>Values in row-major layout (L·d). The engine treats the array as read-only.</summary>
    public float[] Values { get; }

    private ReconstructionState(int level, int sequenceLength, int dim, float[] values)
    {
        Level = level;
        SequenceLength = sequenceLength;
        Dim = dim;
        Values = values;
    }

    /// <summary>Creates the initial state z^(0) = 0 with shape L×d.</summary>
    public static ReconstructionState Zeros(int length, int dim)
    {
        if (length <= 0)
            throw new ArgumentException("Sequence length must be positive.", nameof(length));

        if (dim <= 0)
            throw new ArgumentException("Latent dim must be positive.", nameof(dim));

        return new ReconstructionState(0, length, dim, new float[length * dim]);
    }

    /// <summary>
    /// Creates a state from ready values (for reconstruction backend implementations).
    /// Requires: level >= 0, shape > 0, values.Length == sequenceLength * dim.
    /// The array is COPIED — the state is fully isolated from the caller,
    /// so the same state object can be safely shared across sessions.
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

    /// <summary>
    /// Creates a state that BORROWS the given buffer (no copy). Ownership stays
    /// with the caller: the array must stay alive and unmodified for the lifetime
    /// of the state, and may be returned to a <see cref="Buffers.BufferPool{T}"/>
    /// once the state is discarded.
    /// </summary>
    public static ReconstructionState CreateBorrowed(int level, int sequenceLength, int dim, float[] values)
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

        return new ReconstructionState(level, sequenceLength, dim, values);
    }
}