namespace EidosLoom.Backends.Managed.Weights;

/// <summary>
/// A single tensor from a safetensors-style file: dtype code, shape, and an owned
/// copy of its data. Files are loaded whole (the ~160 MB sudoku/easy checkpoints
/// fit comfortably in memory; the GPU path later moves tensors off the managed
/// heap, so nothing here is performance-critical).
/// </summary>
public sealed class SafetensorsTensor
{
    private readonly float[]? _floats;
    private readonly long[]? _ints;

    internal SafetensorsTensor(string dtype, int[] shape, float[]? floats, long[]? ints)
    {
        Dtype = dtype;
        Shape = shape;
        _floats = floats;
        _ints = ints;
    }

    /// <summary>
    /// Builds an F32 tensor from caller-supplied data — the quantization
    /// ablation path synthesizes modified tensors through this (the reader's
    /// constructor stays internal).
    /// </summary>
    public static SafetensorsTensor FromFloats(int[] shape, float[] data)
        => new("F32", shape, data, null);

    /// <summary>Tensor dtype code as stored in the header ("F32", "I64", ...).</summary>
    public string Dtype { get; }

    /// <summary>Tensor shape (row-major, outermost first).</summary>
    public int[] Shape { get; }

    /// <summary>Number of elements.</summary>
    public int Length => _floats?.Length ?? _ints?.Length ?? throw new InvalidOperationException("Tensor carries no data.");

    /// <summary>The data as float32; throws when the tensor is not F32.</summary>
    public float[] AsFloats() => _floats ?? throw new InvalidOperationException($"Tensor dtype is {Dtype}, not F32.");

    /// <summary>The data as int64; throws when the tensor is not I64.</summary>
    public long[] AsInt64() => _ints ?? throw new InvalidOperationException($"Tensor dtype is {Dtype}, not I64.");
}